"""
make_ptbxl_hdf5.py
==================
Replicates HESplitNet's exact PTB-XL preprocessing (from their
notebooks/ptbxl_processing.ipynb) to produce ptbxl_train.hdf5 and
ptbxl_test.hdf5 (5-class, their split: fold 10 = test).

Also produces binary-label variants for our comparison:
  ptbxl_binary_train.hdf5  (folds 1-8)
  ptbxl_binary_val.hdf5    (fold 9)
  ptbxl_binary_test.hdf5   (fold 10 — locked)

Usage:
    python make_ptbxl_hdf5.py

Requirements: wfdb, h5py, pandas, numpy (all in main venv).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import h5py
import wfdb

# ── paths ────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
PTBXL_DIR = ROOT / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3" \
                 / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
HDF5_OUT   = ROOT / "HESplitNet" / "data"

HDF5_OUT.mkdir(parents=True, exist_ok=True)

# ── HESplitNet class map (from their ptbxl_processing.ipynb) ─────
CLASS_MAP = {
    "NORM": 0,
    "CD":   1,
    "MI":   2,
    "HYP":  3,
    "STTC": 4,
}

SAMPLING_RATE = 100  # Hz


def load_raw_signal(row, ptbxl_dir, sr=100):
    """Load one 12-lead ECG waveform at given sampling rate."""
    fname = row["filename_lr"] if sr == 100 else row["filename_hr"]
    path  = str(ptbxl_dir / fname)
    signal, _ = wfdb.rdsamp(path)
    return signal  # shape (1000, 12) for 100Hz, 10 s


# ── binary label helper matching preprocess_ptbxl.py ─────────────
def build_label_binary(scp_dict, scp_statements_diag):
    """
    Match project binary policy:
      0 = NORM only among mapped diagnostic statements (diagnostic == 1)
      1 = at least one non-NORM diagnostic class present
    Returns None if no mapped diagnostic class exists.
    """
    classes = set()
    for code in scp_dict:
        if code in scp_statements_diag.index:
            diag_class = str(scp_statements_diag.loc[code, "diagnostic_class"]).strip()
            if diag_class in CLASS_MAP:
                classes.add(diag_class)
    if not classes:
        return None
    return 1 if any(c != "NORM" for c in classes) else 0


def build_label_5class(scp_dict, scp_statements):
    """
    Map SCP codes to the 5 HESplitNet superclasses.
    Returns the first matched class (by SCP code likelihood, highest first),
    or None if no known class is found.
    HESplitNet takes the *first* class only and drops multi-class ambiguities.
    """
    # scp_dict: { 'code': likelihood, ... }
    # scp_statements: DataFrame indexed by code, column 'diagnostic_class'
    class_hits = {}
    for code, likelihood in scp_dict.items():
        if code in scp_statements.index:
            diag_class = str(scp_statements.loc[code, "diagnostic_class"]).strip()
            if diag_class in CLASS_MAP:
                # keep highest-likelihood code per class
                prev = class_hits.get(diag_class, 0)
                class_hits[diag_class] = max(prev, likelihood)

    if not class_hits:
        return None
    # choose the class with the highest likelihood
    best_class = max(class_hits, key=class_hits.get)
    return CLASS_MAP[best_class]


def main():
    db_csv = PTBXL_DIR / "ptbxl_database.csv"
    scp_csv = PTBXL_DIR / "scp_statements.csv"

    if not db_csv.exists():
        print(f"ERROR: cannot find {db_csv}")
        sys.exit(1)

    print("Loading ptbxl_database.csv …")
    df = pd.read_csv(db_csv, index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(eval)

    print("Loading scp_statements.csv …")
    scp_df = pd.read_csv(scp_csv, index_col=0)
    scp_diag = scp_df[scp_df["diagnostic"].fillna(0).astype(int) == 1]

    # ── assign 5-class and binary labels ─────────────────────────
    print("Assigning 5-class and binary labels …")
    df["label_5"] = [build_label_5class(row["scp_codes"], scp_df) for _, row in df.iterrows()]
    df["label_bin"] = [build_label_binary(row["scp_codes"], scp_diag) for _, row in df.iterrows()]

    # Drop records without a valid class label
    df = df[df["label_5"].notna() & df["label_bin"].notna()].copy()
    df["label_5"] = df["label_5"].astype(int)
    df["label_bin"] = df["label_bin"].astype(int)
    print(f"  Records with valid 5-class & binary label: {len(df)}")
    print(f"  NORM={(df['label_bin']==0).sum()}  Abnormal={(df['label_bin']==1).sum()}")

    # ── HESplitNet split: fold 10 = test, rest = train ───────────
    # strat_fold is 1-indexed 1..10
    mask_test  = df["strat_fold"] == 10
    mask_train = ~mask_test
    df_train_5 = df[mask_train]
    df_test_5  = df[mask_test]
    print(f"\n  5-class split: train={len(df_train_5)}, test={len(df_test_5)}")

    # ── binary fold split: folds 1-8 train, fold 9 val, fold 10 test
    df_train_b = df[df["strat_fold"].between(1, 8)]
    df_val_b   = df[df["strat_fold"] == 9]
    df_test_b  = df[df["strat_fold"] == 10]
    print(f"  Binary split: train={len(df_train_b)}, val={len(df_val_b)}, test={len(df_test_b)}")

    # ── load waveforms ───────────────────────────────────────────
    def load_waveforms(sub_df, label_col, description):
        n = len(sub_df)
        X = np.zeros((n, 12, 1000), dtype=np.float32)
        y = sub_df[label_col].values.astype(np.int64)
        for i, (_, row) in enumerate(sub_df.iterrows()):
            if i % 500 == 0:
                print(f"    {description}: {i}/{n} …")
            sig = load_raw_signal(row, PTBXL_DIR, sr=SAMPLING_RATE)
            # sig shape: (1000, 12) → transpose to (12, 1000)
            X[i] = sig.T.astype(np.float32)
        return X, y

    # ── 5-class HESplitNet HDF5 ──────────────────────────────────
    print("\nLoading 5-class TRAIN waveforms …")
    X_tr5, y_tr5 = load_waveforms(df_train_5, "label_5", "5cls-train")

    print("\nLoading 5-class TEST waveforms …")
    X_te5, y_te5 = load_waveforms(df_test_5,  "label_5", "5cls-test")

    out5_train = HDF5_OUT / "ptbxl_train.hdf5"
    out5_test  = HDF5_OUT / "ptbxl_test.hdf5"
    with h5py.File(out5_train, "w") as f:
        f.create_dataset("X_train", data=X_tr5, compression="gzip")
        f.create_dataset("y_train", data=y_tr5)
    print(f"  Saved {out5_train}  X={X_tr5.shape}")

    with h5py.File(out5_test, "w") as f:
        f.create_dataset("X_test", data=X_te5, compression="gzip")
        f.create_dataset("y_test", data=y_te5)
    print(f"  Saved {out5_test}   X={X_te5.shape}")

    # ── binary split HDF5 ────────────────────────────────────────
    print("\nLoading binary TRAIN waveforms (folds 1-8) …")
    X_trb, y_trb = load_waveforms(df_train_b, "label_bin", "bin-train")

    print("\nLoading binary VAL waveforms (fold 9) …")
    X_vb, y_vb   = load_waveforms(df_val_b,   "label_bin", "bin-val")

    print("\nLoading binary TEST waveforms (fold 10, LOCKED) …")
    X_teb, y_teb = load_waveforms(df_test_b,  "label_bin", "bin-test")

    with h5py.File(HDF5_OUT / "ptbxl_binary_train.hdf5", "w") as f:
        f.create_dataset("X_train", data=X_trb, compression="gzip")
        f.create_dataset("y_train", data=y_trb)
    print(f"  Saved ptbxl_binary_train.hdf5  X={X_trb.shape}")

    with h5py.File(HDF5_OUT / "ptbxl_binary_val.hdf5", "w") as f:
        f.create_dataset("X_val", data=X_vb, compression="gzip")
        f.create_dataset("y_val", data=y_vb)
    print(f"  Saved ptbxl_binary_val.hdf5    X={X_vb.shape}")

    with h5py.File(HDF5_OUT / "ptbxl_binary_test.hdf5", "w") as f:
        f.create_dataset("X_test", data=X_teb, compression="gzip")
        f.create_dataset("y_test", data=y_teb)
    print(f"  Saved ptbxl_binary_test.hdf5   X={X_teb.shape}")

    print("\nDone. All HDF5 files written.")


if __name__ == "__main__":
    main()
