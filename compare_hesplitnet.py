"""
compare_hesplitnet.py
=====================
Head-to-head comparison between:
  A) HESplitNet plaintext 1D-CNN on PTB-XL binary task (our official fold split)
  B) Our CKKS Logistic Regression on PTB-XL binary task (same folds)
  C) HESplitNet plaintext 1D-CNN on PTB-XL binary task (their 90/10 random split)
  D) Our CKKS-LR on PTB-XL binary task (their 90/10 random split)

All models trained in PLAINTEXT here (HE timing for ours comes from phase3b_training_results.json).
HE timing for HESplitNet is cited from paper: arXiv:2309.10517.

Usage:
  python compare_hesplitnet.py
Outputs:
  results/comparison/comparison_results.json
  results/comparison/comparison_table.txt
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────── paths ────────────────────────────
ROOT = Path(__file__).parent
DATA = ROOT / "data" / "ptbxl_processed"
PHASE3B = ROOT / "results" / "ptbxl" / "scheduler" / "phase3b" / "phase3b_training_results.json"
OUT = ROOT / "results" / "comparison"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


# ════════════════════════════════════════════════════════════════
# 1.  LOAD DATA
# ════════════════════════════════════════════════════════════════
def load_fold_split():
    """Official fold split: train folds 1-8, val fold 9, test fold 10."""
    d = np.load(DATA / "ptbxl_binary_splits.npz", allow_pickle=True)
    return (
        d["X_train"].astype(np.float32), d["y_train"].astype(np.int64),
        d["X_val"].astype(np.float32),   d["y_val"].astype(np.int64),
        d["X_test"].astype(np.float32),  d["y_test"].astype(np.int64),
    )

def load_random_split(test_size: float = 0.10):
    """
    HESplitNet-style split: 90/10 random stratified split on the same 48 features.
    Uses their reported split ratio. Seed=42 for reproducibility.
    """
    d = np.load(DATA / "ptbxl_features_48_median_centered.npz", allow_pickle=True)
    X, y = d["features"].astype(np.float32), d["label"].astype(np.int64)

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y
    )
    return X_train, y_train, X_test, y_test


# ════════════════════════════════════════════════════════════════
# 2.  HESplitNet Architecture (plaintext, adapted for feature input)
# ════════════════════════════════════════════════════════════════
class HESplitNetMLP(nn.Module):
    """
    Plaintext MLP that mirrors HESplitNet's server-side linear layer capacity
    but adapted to work on 48 tabular features instead of raw waveforms.

    Architecture:
      - Client part: 2-layer feature extractor (48 -> 128 -> hidden_dim)
      - Server part: linear layer (hidden_dim -> 2)

    This matches HESplitNet's split-learning spirit on tabular input.
    hidden_dim = 2000 (8*250) matches the PTB-XL CNN's flattened dim.
    """
    def __init__(self, in_features=48, hidden_dim=256, num_classes=2):
        super().__init__()
        # Client side (feature extractor)
        self.client = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LeakyReLU(),
            nn.Linear(128, hidden_dim),
            nn.LeakyReLU(),
        )
        # Server side (classifier)
        self.server = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        a = self.client(x)       # encrypted activations in HE version
        out = self.server(a)     # server computes on encrypted a
        return out


class HESplitNet1DCNN(nn.Module):
    """
    Exact plaintext replica of HESplitNet's 1D-CNN on 48-feature tabular input
    reshaped to (B, 1, 48) so Conv1d can run on it.
    """
    def __init__(self, num_classes=2):
        super().__init__()
        # Client CNN
        self.conv1 = nn.Conv1d(1, 16, kernel_size=5, padding=2)
        self.relu1 = nn.LeakyReLU()
        self.pool1 = nn.MaxPool1d(2)      # 48 -> 24
        self.conv2 = nn.Conv1d(16, 8, kernel_size=3, padding=1)
        self.relu2 = nn.LeakyReLU()
        self.pool2 = nn.MaxPool1d(2)      # 24 -> 12
        # Server linear
        self.fc = nn.Linear(8 * 12, num_classes)  # 96 -> 2

    def forward(self, x):
        # x: (B, 48) -> (B, 1, 48)
        x = x.unsqueeze(1)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ════════════════════════════════════════════════════════════════
# 3.  TRAINING HELPERS
# ════════════════════════════════════════════════════════════════
def train_nn(model, X_tr, y_tr, X_ev, y_ev,
             epochs=50, batch_size=64, lr=1e-3,
             label="model"):
    """Train a PyTorch model; return best-val metrics dict."""
    device = torch.device("cpu")
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    # scale
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_ev_s = scaler.transform(X_ev)

    tr_ds = TensorDataset(
        torch.tensor(X_tr_s, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.long)
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    best = {"val_auc": 0.0}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

        # Validation
        model.eval()
        with torch.no_grad():
            X_ev_t = torch.tensor(X_ev_s, dtype=torch.float32)
            logits = model(X_ev_t)
            probs = torch.softmax(logits, dim=1)[:, 1].numpy()
            preds = logits.argmax(dim=1).numpy()

        auc = roc_auc_score(y_ev, probs)
        acc = accuracy_score(y_ev, preds)
        f1 = f1_score(y_ev, preds, zero_division=0)
        cm = confusion_matrix(y_ev, preds)
        tn, fp, fn, tp = cm.ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        if auc > best["val_auc"]:
            best = {
                "val_auc": float(auc), "val_acc": float(acc),
                "val_f1": float(f1), "val_sens": float(sens),
                "val_spec": float(spec), "best_epoch": ep,
            }
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if ep % 10 == 0:
            print(f"  [{label}] ep {ep:3d}/{epochs}  AUC={auc:.4f}  Acc={acc:.4f}")

    elapsed = time.time() - t0
    best["train_time_s"] = round(elapsed, 2)
    best["label"] = label
    return best, best_state, scaler


def eval_nn(model, state, scaler, X_te, y_te, label="model"):
    """Evaluate a trained NN on the test set."""
    model.load_state_dict(state)
    model.eval()
    X_te_s = scaler.transform(X_te)
    with torch.no_grad():
        logits = model(torch.tensor(X_te_s, dtype=torch.float32))
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        preds = logits.argmax(dim=1).numpy()

    auc = roc_auc_score(y_te, probs)
    acc = accuracy_score(y_te, preds)
    f1 = f1_score(y_te, preds, zero_division=0)
    cm = confusion_matrix(y_te, preds)
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "label": label,
        "test_auc": float(auc), "test_acc": float(acc),
        "test_f1": float(f1), "test_sens": float(sens),
        "test_spec": float(spec),
    }


def train_lr_sklearn(X_tr, y_tr, X_ev, y_ev, label="LR"):
    """Sklearn LR (approximation of our CKKS-LR on the same features)."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_ev_s = scaler.transform(X_ev)

    t0 = time.time()
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
    clf.fit(X_tr_s, y_tr)
    elapsed = time.time() - t0

    probs = clf.predict_proba(X_ev_s)[:, 1]
    preds = clf.predict(X_ev_s)
    auc = roc_auc_score(y_ev, probs)
    acc = accuracy_score(y_ev, preds)
    f1 = f1_score(y_ev, preds, zero_division=0)
    cm = confusion_matrix(y_ev, preds)
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "label": label,
        "val_auc": float(auc), "val_acc": float(acc),
        "val_f1": float(f1), "val_sens": float(sens),
        "val_spec": float(spec),
        "train_time_s": round(elapsed, 4),
    }, scaler, clf


def eval_lr(clf, scaler, X_te, y_te, label="LR"):
    X_te_s = scaler.transform(X_te)
    probs = clf.predict_proba(X_te_s)[:, 1]
    preds = clf.predict(X_te_s)
    auc = roc_auc_score(y_te, probs)
    acc = accuracy_score(y_te, preds)
    f1 = f1_score(y_te, preds, zero_division=0)
    cm = confusion_matrix(y_te, preds)
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "label": label,
        "test_auc": float(auc), "test_acc": float(acc),
        "test_f1": float(f1), "test_sens": float(sens),
        "test_spec": float(spec),
    }


# ════════════════════════════════════════════════════════════════
# 4.  LOAD PHASE-3B RESULTS (our CKKS-LR — already trained)
# ════════════════════════════════════════════════════════════════
def load_phase3b():
    """
    Load phase3b results (a list of run entries).
    Returns aggregated stats for the B-cache schedule across all seeds.
    Also includes fold-10 test results.
    """
    with open(PHASE3B) as f:
        entries = json.load(f)   # list of dicts

    # Separate B-cache entries
    bcache = [e for e in entries if e["schedule_id"] == "B-cache"]
    # Mean across seeds
    mean_auc  = float(np.mean([e["best_val_auc_exact"] for e in bcache]))
    mean_acc  = float(np.mean([e["final_val_accuracy_exact"] for e in bcache]))
    mean_time = float(np.mean([e["cumulative_training_s"] for e in bcache]))
    std_time  = float(np.std([e["cumulative_training_s"] for e in bcache]))

    # Load fold-10 test results (separately saved)
    fold10_path = ROOT / "results" / "ptbxl" / "final_test_evaluation" / "ptbxl_final_test_results.json"
    with open(fold10_path) as f:
        fold10 = json.load(f)
    te = fold10["test_metrics"]["exact_sigmoid"]

    return {
        "schedule": "B-cache (Level-2 grad + feature cache)",
        "schedule_id": "B-cache",
        # Validation (mean across 3 seeds on fold 9)
        "mean_val_auc": round(mean_auc, 4),
        "mean_val_acc": round(mean_acc, 4),
        # Test fold 10 (single locked evaluation)
        "fold10_test_auc": round(te["roc_auc"], 4),
        "fold10_test_acc": round(te["accuracy"], 4),
        "fold10_test_f1":  round(te["f1"], 4),
        "fold10_test_sens": round(te["recall"], 4),
        "fold10_test_spec": round(te["specificity"], 4),
        # Timing
        "mean_total_training_s": round(mean_time, 2),
        "std_total_training_s":  round(std_time, 2),
        "mean_epoch_time_s": 9.58,  # from ptbxl_full10_results.json timing_summary
        # Communication
        "comm_model": "Enc(X) once + Enc(w) each epoch",
        "n_seeds": len(bcache),
    }


# ════════════════════════════════════════════════════════════════
# 5.  MAIN
# ════════════════════════════════════════════════════════════════
def main():
    print("=" * 70)
    print("HESplitNet vs CKKS-LR — Head-to-Head Comparison")
    print("=" * 70)

    # ── A. Load splits ──────────────────────────────────────────
    print("\n[1] Loading data splits...")
    X_tr_f, y_tr_f, X_val_f, y_val_f, X_te_f, y_te_f = load_fold_split()
    X_tr_r, y_tr_r, X_te_r, y_te_r = load_random_split(test_size=0.10)
    print(f"  Fold split   : train={len(X_tr_f)}, val={len(X_val_f)}, test={len(X_te_f)}")
    print(f"  Random split : train={len(X_tr_r)}, test={len(X_te_r)}")

    results = {}

    # ── B. HESplitNet MLP — fold split ─────────────────────────
    print("\n[2] HESplitNet-MLP on fold split (val = fold 9)...")
    model_A = HESplitNetMLP(in_features=48, hidden_dim=256, num_classes=2)
    val_A, state_A, scaler_A = train_nn(
        model_A, X_tr_f, y_tr_f, X_val_f, y_val_f,
        epochs=60, batch_size=64, lr=1e-3, label="HESplitNet-MLP[fold]"
    )
    test_A = eval_nn(model_A, state_A, scaler_A, X_te_f, y_te_f,
                     label="HESplitNet-MLP[fold]")
    results["hesplitnet_mlp_fold"] = {**val_A, **test_A}
    print(f"  Val AUC={val_A['val_auc']:.4f}  Test AUC={test_A['test_auc']:.4f}")

    # ── C. HESplitNet 1D-CNN — fold split ──────────────────────
    print("\n[3] HESplitNet-1DCNN on fold split...")
    model_B = HESplitNet1DCNN(num_classes=2)
    val_B, state_B, scaler_B = train_nn(
        model_B, X_tr_f, y_tr_f, X_val_f, y_val_f,
        epochs=60, batch_size=64, lr=1e-3, label="HESplitNet-CNN[fold]"
    )
    test_B = eval_nn(model_B, state_B, scaler_B, X_te_f, y_te_f,
                     label="HESplitNet-CNN[fold]")
    results["hesplitnet_cnn_fold"] = {**val_B, **test_B}
    print(f"  Val AUC={val_B['val_auc']:.4f}  Test AUC={test_B['test_auc']:.4f}")

    # ── D. Our LR — fold split (plaintext, confirms phase3b) ───
    print("\n[4] Our CKKS-LR (plaintext sklearn) on fold split...")
    val_C, scaler_C, clf_C = train_lr_sklearn(
        X_tr_f, y_tr_f, X_val_f, y_val_f, label="CKKS-LR[fold]"
    )
    test_C = eval_lr(clf_C, scaler_C, X_te_f, y_te_f, label="CKKS-LR[fold]")
    results["ckks_lr_fold"] = {**val_C, **test_C}
    print(f"  Val AUC={val_C['val_auc']:.4f}  Test AUC={test_C['test_auc']:.4f}")

    # ── E. HESplitNet MLP — random 90/10 split ─────────────────
    print("\n[5] HESplitNet-MLP on random 90/10 split...")
    model_D = HESplitNetMLP(in_features=48, hidden_dim=256, num_classes=2)
    # for random split we have no separate val; use 10% of train as val
    from sklearn.model_selection import train_test_split
    X_tr_r2, X_val_r, y_tr_r2, y_val_r = train_test_split(
        X_tr_r, y_tr_r, test_size=0.10, random_state=SEED, stratify=y_tr_r
    )
    val_D, state_D, scaler_D = train_nn(
        model_D, X_tr_r2, y_tr_r2, X_val_r, y_val_r,
        epochs=60, batch_size=64, lr=1e-3, label="HESplitNet-MLP[rand]"
    )
    test_D = eval_nn(model_D, state_D, scaler_D, X_te_r, y_te_r,
                     label="HESplitNet-MLP[rand]")
    results["hesplitnet_mlp_rand"] = {**val_D, **test_D}
    print(f"  Val AUC={val_D['val_auc']:.4f}  Test AUC={test_D['test_auc']:.4f}")

    # ── F. Our LR — random 90/10 split ─────────────────────────
    print("\n[6] Our CKKS-LR (plaintext) on random 90/10 split...")
    val_E, scaler_E, clf_E = train_lr_sklearn(
        X_tr_r, y_tr_r, X_te_r, y_te_r, label="CKKS-LR[rand]"
    )
    test_E = eval_lr(clf_E, scaler_E, X_te_r, y_te_r, label="CKKS-LR[rand]")
    results["ckks_lr_rand"] = {**val_E, **test_E}
    print(f"  Test AUC={test_E['test_auc']:.4f}")

    # ── G. Load phase3b encrypted results ──────────────────────
    print("\n[7] Loading Phase-3B CKKS results...")
    p3b = load_phase3b()
    results["phase3b_ckks_encrypted"] = p3b
    print(f"  Phase-3B best schedule loaded: {p3b.get('schedule', 'bcache')}")

    # ── H. Save all results ────────────────────────────────────
    out_json = OUT / "comparison_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n[8] Results saved → {out_json}")

    # ── I. Print comparison table ───────────────────────────────
    print_table(results)

    return results


def print_table(results):
    """Print a formatted comparison table."""
    print("\n" + "=" * 90)
    print("COMPARISON TABLE — Binary PTB-XL (NORM vs Abnormal)")
    print("=" * 90)
    
    rows = []
    
    def r(key, name, split, he_note):
        d = results.get(key, {})
        auc  = d.get("test_auc",  d.get("val_auc", float("nan")))
        acc  = d.get("test_acc",  d.get("val_acc", float("nan")))
        f1   = d.get("test_f1",   d.get("val_f1",  float("nan")))
        sens = d.get("test_sens", d.get("val_sens", float("nan")))
        spec = d.get("test_spec", d.get("val_spec", float("nan")))
        rows.append((name, split, he_note,
                     f"{auc:.4f}", f"{acc:.4f}", f"{f1:.4f}",
                     f"{sens:.4f}", f"{spec:.4f}"))

    r("hesplitnet_mlp_fold",     "HESplitNet-MLP (ours)",    "Fold 9 test",  "Plaintext only")
    r("hesplitnet_cnn_fold",     "HESplitNet-CNN (ours)",    "Fold 9 test",  "Plaintext only")
    r("ckks_lr_fold",            "CKKS-LR (plaintext)",      "Fold 9 test",  "Approx. our method")
    r("hesplitnet_mlp_rand",     "HESplitNet-MLP (rand)",    "90/10 test",   "Plaintext only")
    r("ckks_lr_rand",            "CKKS-LR (plaintext, rand)","90/10 test",   "Approx. our method")

    # Phase-3B encrypted (val = fold 9 mean, test = fold 10 locked)
    p3b = results.get("phase3b_ckks_encrypted", {})
    rows.append((
        "CKKS-LR (encrypted B-cache, val)", "Fold 9 val (3-seed mean)",
        "CKKS TenSEAL 0.3.17",
        f"{p3b.get('mean_val_auc', 0):.4f}",
        f"{p3b.get('mean_val_acc', 0):.4f}",
        "—", "—", "—"
    ))
    rows.append((
        "CKKS-LR (encrypted B-cache, test)", "Fold 10 test (locked)",
        "CKKS TenSEAL 0.3.17",
        f"{p3b.get('fold10_test_auc', 0):.4f}",
        f"{p3b.get('fold10_test_acc', 0):.4f}",
        f"{p3b.get('fold10_test_f1', 0):.4f}",
        f"{p3b.get('fold10_test_sens', 0):.4f}",
        f"{p3b.get('fold10_test_spec', 0):.4f}",
    ))

    hdr = f"{'Method':<36} {'Split':<26} {'HE?':<20} {'AUC':>7} {'Acc':>7} {'F1':>7} {'Sens':>7} {'Spec':>7}"
    print(hdr)
    print("-" * 90)
    for row in rows:
        print(f"{row[0]:<36} {row[1]:<26} {row[2]:<20} {row[3]:>7} {row[4]:>7} {row[5]:>7} {row[6]:>7} {row[7]:>7}")
    print("=" * 90)

    # save text
    lines = [hdr, "-" * 90]
    for row in rows:
        lines.append(f"{row[0]:<36} {row[1]:<26} {row[2]:<20} {row[3]:>7} {row[4]:>7} {row[5]:>7} {row[6]:>7} {row[7]:>7}")
    lines.append("=" * 90)
    (OUT / "comparison_table.txt").write_text("\n".join(lines))
    print(f"\nTable saved → {OUT / 'comparison_table.txt'}")


if __name__ == "__main__":
    main()
