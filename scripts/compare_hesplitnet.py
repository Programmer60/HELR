"""
compare_hesplitnet.py
=====================
Reconciled benchmark comparison on the PTB-XL binary task (NORM vs Abnormal)
using the patient-disjoint official fold split (Folds 1-8 train, Fold 9 val,
Fold 10 locked test) and identical binary labels across all experiments.

Compares:
  1. HESplitNet ECGConv1D (plaintext, raw 12x1000 waveforms) — loaded from
     results/comparison/hesplitnet_cnn_binary_results.json (run_hesplitnet_binary.py).
  2. MLP on 48 median-centered features (plaintext, our implementation).
  3. 1D-CNN on 48 median-centered features (plaintext, our implementation).
  4. Plaintext LR (L-BFGS, with bias) on 48 median-centered features.
  5. Matched Plaintext Poly-LR (10 ep, P3, GD lr=0.05, l2=0.01, clip=1.0, no bias)
     — exact plaintext reference matching CKKS-LR's gradient-error bound.
  6. Encrypted CKKS-LR (Phase-3B B-cache, Seed-42 Epoch-10 checkpoint):
     - Pre-specified threshold t = 0.500 (from locked ptbxl_final_test_results.json)
     - Fold-9-selected accuracy-optimal threshold t* (applied to Fold 10).
  7. Historical reference context:
     - Uncentered 48-feature sklearn LR (data/ptbxl_processed/baseline_metrics.json)
     - Khan et al. (arXiv:2309.10517) published 5-class raw-waveform HESplitNet figures.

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ptbxl_processed"
PHASE3B = ROOT / "results" / "ptbxl" / "scheduler" / "phase3b" / "phase3b_training_results.json"
PHASE3B_SUM = ROOT / "results" / "ptbxl" / "scheduler" / "phase3b" / "phase3b_analysis_summary.json"
FOLD10_JSON = ROOT / "results" / "ptbxl" / "final_test_evaluation" / "ptbxl_final_test_results.json"
CKPT_BEST = ROOT / "results" / "ptbxl" / "encrypted_training_full10" / "best_validation_weights.npy"
WAVEFORM_JSON = ROOT / "results" / "comparison" / "hesplitnet_cnn_binary_results.json"
OUT = ROOT / "results" / "comparison"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
POLY3 = {"c0": 0.5, "c1": 0.15012, "c3": -0.001593}


def true_sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def poly_sigmoid(z: np.ndarray) -> np.ndarray:
    return POLY3["c0"] + POLY3["c1"] * z + POLY3["c3"] * (z ** 3)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sens": float(recall_score(y_true, y_pred, zero_division=0)),
        "spec": float(spec),
        "prec": float(precision_score(y_true, y_pred, zero_division=0)),
    }


def select_fold9_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Select probability threshold maximizing Fold-9 validation accuracy."""
    best_t, best_acc = 0.5, -1.0
    for t in np.linspace(0.20, 0.80, 121):
        acc = accuracy_score(y_val, (p_val >= t).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_t = float(round(t, 3))
    return best_t


def load_median_centered_folds():
    """Load Variant-3 median-centered 48 features split by official patient-wise folds."""
    d = np.load(DATA / "ptbxl_features_48_median_centered.npz", allow_pickle=True)
    feats = d["features"].astype(np.float64)
    folds = d["strat_fold"]
    y_all = d["label"].astype(np.int64)

    tr_m = np.isin(folds, np.arange(1, 9))
    va_m = folds == 9
    te_m = folds == 10

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(feats[tr_m])
    X_va = scaler.transform(feats[va_m])
    X_te = scaler.transform(feats[te_m])
    return X_tr, y_all[tr_m], X_va, y_all[va_m], X_te, y_all[te_m]


class TabularMLP(nn.Module):
    """Plaintext 3-layer MLP on 48 summary features (our implementation)."""

    def __init__(self, in_features: int = 48, hidden_dim: int = 256, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LeakyReLU(),
            nn.Linear(128, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class Tabular1DCNN(nn.Module):
    """Plaintext compact 1D-CNN on 48 summary features reshaped as (B, 1, 48)."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=5, padding=2)
        self.relu1 = nn.LeakyReLU()
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(16, 8, kernel_size=3, padding=1)
        self.relu2 = nn.LeakyReLU()
        self.pool2 = nn.MaxPool1d(2)
        self.fc = nn.Linear(8 * 12, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.view(x.size(0), -1)
        return self.fc(x)


def train_eval_nn(model, X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=60, batch_size=64, lr=1e-3, label="NN"):
    """Train NN on pre-standardized training fold, pick checkpoint & threshold on Fold 9, eval once on Fold 10."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    tr_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_auc, best_ep, best_state, best_p_va = -1.0, 0, None, None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            p_va = torch.softmax(model(torch.tensor(X_va, dtype=torch.float32)), dim=1)[:, 1].numpy()
        auc = roc_auc_score(y_va, p_va)
        if auc > best_auc:
            best_auc = auc
            best_ep = ep
            best_p_va = p_va.copy()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 20 == 0:
            print(f"  [{label}] ep {ep:2d}/{epochs}  val_AUC={auc:.4f}")
    train_s = time.perf_counter() - t0

    thr_f9 = select_fold9_threshold(y_va, best_p_va)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_te = torch.softmax(model(torch.tensor(X_te, dtype=torch.float32)), dim=1)[:, 1].numpy()

    return {
        "label": label,
        "best_epoch": best_ep,
        "train_time_s": round(train_s, 2),
        "fold9_selected_threshold": thr_f9,
        "val_t05": compute_metrics(y_va, best_p_va, 0.5),
        "val_t9": compute_metrics(y_va, best_p_va, thr_f9),
        "test_t05": compute_metrics(y_te, p_te, 0.5),
        "test_t9": compute_metrics(y_te, p_te, thr_f9),
    }


def train_eval_matched_plaintext_poly_lr(X_tr, y_tr, X_va, y_va, X_te, y_te):
    """Exact double-precision plaintext polynomial LR matching CKKS-LR hyperparameters."""
    rng = np.random.default_rng(SEED)
    w = rng.uniform(-0.05, 0.05, size=X_tr.shape[1]).astype(np.float64)
    lr, l2, clip = 0.05, 0.01, 1.0
    n_tr = len(X_tr)

    t0 = time.perf_counter()
    for _ in range(10):
        z = X_tr @ w
        p = poly_sigmoid(z)
        err = p - y_tr.astype(np.float64)
        g = (X_tr.T @ err) / n_tr + l2 * w
        gn = float(np.linalg.norm(g))
        if gn > clip:
            g = g * (clip / gn)
        w = w - lr * g
    train_s = time.perf_counter() - t0

    p_va = true_sigmoid(X_va @ w)
    p_te = true_sigmoid(X_te @ w)
    thr_f9 = select_fold9_threshold(y_va, p_va)

    w_ckks = np.load(CKPT_BEST)
    max_w_diff = float(np.max(np.abs(w_ckks - w)))

    return {
        "label": "Matched Plaintext Poly-LR (10 ep, P3, GD, no bias)",
        "weight_l2_norm": float(np.linalg.norm(w)),
        "max_abs_w_diff_vs_ckks_best": max_w_diff,
        "train_time_s": round(train_s, 4),
        "fold9_selected_threshold": thr_f9,
        "val_t05": compute_metrics(y_va, p_va, 0.5),
        "val_t9": compute_metrics(y_va, p_va, thr_f9),
        "test_t05": compute_metrics(y_te, p_te, 0.5),
        "test_t9": compute_metrics(y_te, p_te, thr_f9),
    }


def train_eval_sklearn_lr_median(X_tr, y_tr, X_va, y_va, X_te, y_te):
    """Converged L-BFGS LogisticRegression (with intercept) on median-centered 48 features."""
    t0 = time.perf_counter()
    clf = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=SEED)
    clf.fit(X_tr, y_tr)
    train_s = time.perf_counter() - t0

    p_va = clf.predict_proba(X_va)[:, 1]
    p_te = clf.predict_proba(X_te)[:, 1]
    thr_f9 = select_fold9_threshold(y_va, p_va)

    return {
        "label": "Plaintext LR (L-BFGS, with bias, 48 median-centered)",
        "train_time_s": round(train_s, 4),
        "fold9_selected_threshold": thr_f9,
        "val_t05": compute_metrics(y_va, p_va, 0.5),
        "val_t9": compute_metrics(y_va, p_va, thr_f9),
        "test_t05": compute_metrics(y_te, p_te, 0.5),
        "test_t9": compute_metrics(y_te, p_te, thr_f9),
    }


def evaluate_frozen_ckks_lr(X_va, y_va, X_te, y_te):
    """Evaluate frozen Epoch-10 Seed-42 CKKS weights and load Phase-3B timing summary."""
    with open(PHASE3B) as f:
        entries = json.load(f)
    bcache = [e for e in entries if e["schedule_id"] == "B-cache"]
    with open(PHASE3B_SUM) as f:
        sum_b = json.load(f)["schedule_stats"]["B-cache"]
    with open(FOLD10_JSON) as f:
        fold10 = json.load(f)

    w_ckks = np.load(CKPT_BEST)
    p_va = true_sigmoid(X_va @ w_ckks)
    p_te = true_sigmoid(X_te @ w_ckks)
    thr_f9 = select_fold9_threshold(y_va, p_va)

    te_t05 = compute_metrics(y_te, p_te, 0.5)
    # Cross-check bitwise match against locked ptbxl_final_test_results.json
    locked_te = fold10["test_metrics"]["exact_sigmoid"]
    assert abs(te_t05["roc_auc" if False else "auc"] - locked_te["roc_auc"]) < 1e-12
    assert abs(te_t05["acc"] - locked_te["accuracy"]) < 1e-12

    return {
        "label": "CKKS-LR B-cache (Seed-42 Epoch-10, encrypted train)",
        "checkpoint_epoch": fold10["checkpoint"]["best_epoch"],
        "weight_l2_norm": float(np.linalg.norm(w_ckks)),
        "mean_cum_time_3seed_s": round(sum_b["cum_time_mean"], 2),
        "pop_std_cum_time_3seed_s": round(float(np.std([e["cumulative_training_s"] for e in bcache], ddof=0)), 2),
        "mean_loop_epoch_3seed_s": round(sum_b["epoch_time_mean"], 2),
        "mean_val_auc_3seed": round(sum_b["val_auc_mean"], 4),
        "mean_val_acc_3seed_t05": round(float(np.mean([e["final_val_accuracy_exact"] for e in bcache])), 4),
        "fold9_selected_threshold": thr_f9,
        "val_t05": compute_metrics(y_va, p_va, 0.5),
        "val_t9": compute_metrics(y_va, p_va, thr_f9),
        "test_t05": te_t05,
        "test_t9": compute_metrics(y_te, p_te, thr_f9),
    }


def main():
    print("=" * 80)
    print("Reconciled PTB-XL Binary Comparison (Official Folds 1-8 / 9 / 10)")
    print("=" * 80)

    X_tr, y_tr, X_va, y_va, X_te, y_te = load_median_centered_folds()
    print(f"Median-centered 48 features: train={len(X_tr)}, val={len(X_va)}, test={len(X_te)}")

    results = {}

    print("\n[1] MLP on 48 median-centered features (plaintext)...")
    results["mlp_48_median"] = train_eval_nn(
        TabularMLP(48, 256, 2), X_tr, y_tr, X_va, y_va, X_te, y_te,
        epochs=60, batch_size=64, lr=1e-3, label="MLP on 48 features (plaintext, our impl.)"
    )

    print("\n[2] 1D-CNN on 48 median-centered features (plaintext)...")
    results["cnn_48_median"] = train_eval_nn(
        Tabular1DCNN(2), X_tr, y_tr, X_va, y_va, X_te, y_te,
        epochs=60, batch_size=64, lr=1e-3, label="1D-CNN on 48 features (plaintext, our impl.)"
    )

    print("\n[3] Converged Plaintext LR (L-BFGS, with bias) on 48 median-centered features...")
    results["lr_sklearn_median"] = train_eval_sklearn_lr_median(X_tr, y_tr, X_va, y_va, X_te, y_te)

    print("\n[4] Matched Plaintext Poly-LR (10 ep, P3, GD lr=0.05, l2=0.01, no bias)...")
    results["lr_matched_plaintext"] = train_eval_matched_plaintext_poly_lr(X_tr, y_tr, X_va, y_va, X_te, y_te)
    print(f"  max|w_ckks - w_pt| = {results['lr_matched_plaintext']['max_abs_w_diff_vs_ckks_best']:.2e}")

    print("\n[5] Frozen CKKS-LR B-cache (Seed-42 Epoch-10, 3-seed Phase-3B timing)...")
    results["ckks_lr_bcache"] = evaluate_frozen_ckks_lr(X_va, y_va, X_te, y_te)

    print("\n[6] Historical uncentered baseline & raw-waveform HESplitNet ECGConv1D...")
    with open(DATA / "baseline_metrics.json") as f:
        bm = json.load(f)["metrics"]["test"]
    results["baseline_uncentered_lr"] = bm

    if WAVEFORM_JSON.exists():
        with open(WAVEFORM_JSON) as f:
            results["hesplitnet_waveform_binary"] = json.load(f)

    results["hesplitnet_paper_5class_ref"] = {
        "citation": "Khan et al., PST 2023 / arXiv:2309.10517",
        "plaintext_acc": 0.6768,
        "ckks_accs_table1": [0.6542, 0.6422, 0.6523, 0.6533],
        "epoch_time_range_s": [7605, 72534],
        "note": "5-class raw 12x1000 waveforms, fold-10 split (~90/10); not directly comparable to binary tabular LR",
    }

    out_json = OUT / "comparison_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    lines = []
    lines.append("=" * 108)
    lines.append("RECONCILED BINARY PTB-XL COMPARISON (Official Fold 10 Test, N=2,158; Thresholds from Fold 9 unless t=0.500)")
    lines.append("=" * 108)
    hdr = f"{'Model':<48} {'Input':<14} {'Thr':>6} {'AUC':>7} {'Acc':>7} {'F1':>7} {'Sens':>7} {'Spec':>7}"
    lines.append(hdr)
    lines.append("-" * 108)

    def fmt_row(name, inp, thr_str, m):
        return (
            f"{name:<48} {inp:<14} {thr_str:>6} "
            f"{m['auc']:>7.4f} {m['acc']:>7.4f} {m['f1']:>7.4f} {m['sens']:>7.4f} {m['spec']:>7.4f}"
        )

    if "hesplitnet_waveform_binary" in results:
        hw = results["hesplitnet_waveform_binary"]
        lines.append(fmt_row("HESplitNet ECGConv1D (plaintext)", "Raw 12x1000", "0.500", hw["test_metrics"]))
        if "test_metrics_tuned" in hw:
            lines.append(fmt_row("HESplitNet ECGConv1D (plaintext, thr*)", "Raw 12x1000", f"{hw['fold9_selected_threshold']:.3f}", hw["test_metrics_tuned"]))

    for key, short in [
        ("mlp_48_median", "MLP on 48 features (plaintext, our impl.)"),
        ("cnn_48_median", "1D-CNN on 48 features (plaintext, our impl.)"),
        ("lr_sklearn_median", "Plaintext LR (L-BFGS, with bias)"),
        ("lr_matched_plaintext", "Matched Plaintext Poly-LR (10 ep, no bias)"),
        ("ckks_lr_bcache", "CKKS-LR B-cache (Seed-42 Ep-10, thr=0.500)"),
    ]:
        r = results[key]
        lines.append(fmt_row(short, "48 med-ctr", "0.500", r["test_t05"]))
    ck = results["ckks_lr_bcache"]
    lines.append(fmt_row("CKKS-LR B-cache (Seed-42 Ep-10, Fold-9 thr*)", "48 med-ctr", f"{ck['fold9_selected_threshold']:.3f}", ck["test_t9"]))
    lines.append("-" * 108)
    lines.append(f"Historical baseline_metrics.json (48 uncentered, L-BFGS): AUC={bm['roc_auc']:.4f}, Acc={bm['accuracy']:.4f}, F1={bm['f1_abnormal']:.4f}")
    lines.append("Khan et al. (arXiv:2309.10517, 5-class raw 12x1000): Plaintext Acc=0.6768; CKKS Acc=0.6542, 0.6422, 0.6523, 0.6533; 7,605-72,534 s/epoch")
    lines.append("=" * 108)

    table_str = "\n".join(lines)
    print("\n" + table_str)
    (OUT / "comparison_table.txt").write_text(table_str, encoding="utf-8")
    print(f"\nSaved -> {out_json}")


if __name__ == "__main__":
    main()
