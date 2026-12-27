"""
run_hesplitnet_binary.py
========================
Trains HESplitNet's exact ECGConv1D architecture (from train_local_ptbxl.ipynb)
on the PTB-XL binary task (NORM vs Abnormal) using the official fold split.

Architecture (unchanged from their paper):
  conv1(in=12, out=16, k=7, pad=3) → LeakyReLU → MaxPool1d(2)
  conv2(in=16, out=8,  k=5, pad=2) → LeakyReLU → MaxPool1d(2)
  linear(8*250=2000, num_classes)

For binary:  num_classes = 2, output size 2 (same training protocol).

Usage:
    python run_hesplitnet_binary.py

Outputs:
    results/comparison/hesplitnet_cnn_binary_results.json
"""

import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score, confusion_matrix
)

# ── config ───────────────────────────────────────────────────────
SEED       = 42
EPOCHS     = 60
BATCH_SIZE = 32
LR         = 1e-3
NUM_CLASSES = 2

ROOT    = Path(__file__).resolve().parents[1]
HDF5    = ROOT / "HESplitNet" / "data"
OUT_DIR = ROOT / "results" / "comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)


# ── HESplitNet ECGConv1D (exact from their notebook) ─────────────
class ECGConv1D(nn.Module):
    """
    Exact replica of HESplitNet's ECGConv1D for PTB-XL.
    Input:  (B, 12, 1000)   — 12 leads, 1000 time-steps (100 Hz, 10 s)
    Output: (B, num_classes)
    """
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.conv1 = nn.Conv1d(12, 16, kernel_size=7, padding=3)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(16, 8,  kernel_size=5, padding=2)
        self.pool2 = nn.MaxPool1d(2)
        # 1000 → 500 (pool1) → 250 (pool2) × 8 channels = 2000
        self.fc = nn.Linear(8 * 250, num_classes)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x):
        x = self.pool1(self.act(self.conv1(x)))
        x = self.pool2(self.act(self.conv2(x)))
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ── helpers ──────────────────────────────────────────────────────
def metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    return {
        "auc":  round(roc_auc_score(y_true, y_prob), 4),
        "acc":  round(accuracy_score(y_true, y_pred), 4),
        "f1":   round(f1_score(y_true, y_pred, zero_division=0), 4),
        "sens": round(tp / (tp + fn) if (tp + fn) > 0 else 0.0, 4),
        "spec": round(spec, 4),
    }


def load_hdf5_waveforms(hdf5_path, x_key, y_key):
    with h5py.File(hdf5_path, "r") as f:
        X = f[x_key][:]
        y = f[y_key][:]
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


# ── training ─────────────────────────────────────────────────────
def train_and_evaluate():
    train_hdf5 = HDF5 / "ptbxl_binary_train.hdf5"
    val_hdf5   = HDF5 / "ptbxl_binary_val.hdf5"
    test_hdf5  = HDF5 / "ptbxl_binary_test.hdf5"

    if not train_hdf5.exists():
        raise FileNotFoundError(
            f"{train_hdf5} not found. Run make_ptbxl_hdf5.py first."
        )

    print("Loading waveforms …")
    X_tr, y_tr = load_hdf5_waveforms(train_hdf5, "X_train", "y_train")
    X_val, y_val = load_hdf5_waveforms(val_hdf5,  "X_val",   "y_val")
    X_te, y_te  = load_hdf5_waveforms(test_hdf5,  "X_test",  "y_test")
    print(f"  train={X_tr.shape}, val={X_val.shape}, test={X_te.shape}")

    # Per-lead standardization fitted strictly on training split (folds 1-8)
    mu  = X_tr.mean(dim=(0, 2), keepdim=True)   # (1, 12, 1)
    std = X_tr.std(dim=(0, 2), keepdim=True) + 1e-6
    X_tr  = (X_tr  - mu) / std
    X_val = (X_val - mu) / std
    X_te  = (X_te  - mu) / std

    tr_loader  = DataLoader(TensorDataset(X_tr, y_tr),   batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE)
    te_loader  = DataLoader(TensorDataset(X_te,  y_te),  batch_size=BATCH_SIZE)

    model = ECGConv1D(num_classes=NUM_CLASSES)
    opt   = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_val_auc   = -1.0
    best_state     = None
    history        = []
    t0             = time.time()

    print(f"\nTraining ECGConv1D for {EPOCHS} epochs …")
    for epoch in range(1, EPOCHS + 1):
        # ── train ──
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()

        # ── validate ──
        model.eval()
        all_prob, all_true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                prob = torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy()
                all_prob.extend(prob)
                all_true.extend(yb.numpy())

        val_auc = roc_auc_score(all_true, all_prob)
        val_pred = (np.array(all_prob) >= 0.5).astype(int)
        val_acc  = accuracy_score(all_true, val_pred)
        history.append({"epoch": epoch, "val_auc": round(val_auc, 4), "val_acc": round(val_acc, 4)})

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:3d}: val_AUC={val_auc:.4f}  val_acc={val_acc:.4f}  "
                  f"[{elapsed:.0f}s elapsed]")

    # ── val metrics at best epoch + Fold-9 threshold selection ──
    best_ep = max(history, key=lambda h: h["val_auc"])
    model.load_state_dict(best_state)
    model.eval()
    vp, vt = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            pr = torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy()
            vp.extend(pr)
            vt.extend(yb.numpy())
    vp_arr = np.array(vp)
    vt_arr = np.array(vt)
    val_m = metrics(vt_arr, (vp_arr >= 0.5).astype(int), vp_arr)

    best_thr, best_thr_acc = 0.5, -1.0
    for cand in np.linspace(0.20, 0.80, 121):
        acc_c = accuracy_score(vt_arr, (vp_arr >= cand).astype(int))
        if acc_c > best_thr_acc:
            best_thr_acc = acc_c
            best_thr = float(round(cand, 3))
    val_m_tuned = metrics(vt_arr, (vp_arr >= best_thr).astype(int), vp_arr)

    # ── test (once, fold 10 locked) ──
    all_prob, all_pred, all_true = [], [], []
    with torch.no_grad():
        for xb, yb in te_loader:
            logits = model(xb)
            prob   = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            pred   = torch.argmax(logits, dim=1).cpu().numpy()
            all_prob.extend(prob)
            all_pred.extend(pred)
            all_true.extend(yb.numpy())

    all_prob_arr = np.array(all_prob)
    all_true_arr = np.array(all_true)
    test_m = metrics(all_true_arr, all_pred, all_prob_arr)
    test_m_tuned = metrics(all_true_arr, (all_prob_arr >= best_thr).astype(int), all_prob_arr)
    total_time = time.time() - t0

    results = {
        "model": "HESplitNet ECGConv1D (plaintext, raw 12x1000 waveforms)",
        "task":  "Binary NORM vs Abnormal (exact match to project policy)",
        "split": "Official fold split (train folds 1-8, val fold 9, test fold 10)",
        "seed":  SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
        "standardization": "Per-lead mean/std fitted on folds 1-8",
        "best_epoch": best_ep["epoch"],
        "best_val_auc": best_ep["val_auc"],
        "fold9_selected_threshold": best_thr,
        "val_metrics":  val_m,
        "val_metrics_tuned": val_m_tuned,
        "test_metrics": test_m,
        "test_metrics_tuned": test_m_tuned,
        "total_training_s": round(total_time, 2),
        "history": history,
    }

    out = OUT_DIR / "hesplitnet_cnn_binary_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Best val epoch : {best_ep['epoch']}  val_AUC={best_ep['val_auc']:.4f}  Fold-9 thr*={best_thr:.3f}")
    print(f"Val  (t=0.500) AUC={val_m['auc']:.4f}  Acc={val_m['acc']:.4f}  F1={val_m['f1']:.4f}")
    print(f"Test (t=0.500) AUC={test_m['auc']:.4f}  Acc={test_m['acc']:.4f}  F1={test_m['f1']:.4f}  "
          f"Sens={test_m['sens']:.4f}  Spec={test_m['spec']:.4f}")
    print(f"Test (t={best_thr:.3f}) AUC={test_m_tuned['auc']:.4f}  Acc={test_m_tuned['acc']:.4f}  "
          f"F1={test_m_tuned['f1']:.4f}  Sens={test_m_tuned['sens']:.4f}  Spec={test_m_tuned['spec']:.4f}")
    print(f"Total training time: {total_time:.1f}s")
    print(f"Results saved → {out}")
    return results


if __name__ == "__main__":
    train_and_evaluate()
