# Reproducibility Guide

This document describes how to reproduce the preprocessing, baseline evaluation, microbenchmarks, and scheduler training experiments. It distinguishes **frozen results** (produced on the benchmark machine and archived) from **independently re-producible results** (commands that can be re-run to generate matching or comparable outputs).

---

## Experimental Freeze Policy

The following artifacts are **frozen** and must not be modified. Any researcher intending to reproduce or extend results should treat these as read-only ground truth:

| Frozen Artifact | Path |
|:---|:---|
| Phase 3B training results (12 runs) | `results/ptbxl/scheduler/phase3b/phase3b_training_results.json` |
| Execution context latencies | `results/ptbxl/scheduler/phase3a/execution_context_latencies.json` |
| Full 10-epoch convergence trace (Seed 42, B-cache) | `results/ptbxl/encrypted_training_full10/ptbxl_full10_results.json` |
| Preprocessed data artifacts | `data/ptbxl_processed/` |

**Fold 10 (Test Set) Restriction:** The locked test set (PTB-XL Fold 10, 2,158 records) must not be accessed during any reproduction or extension of training or validation experiments. It exists solely for final evaluation and was not used during the experiments reported in this paper.

---

## Step 0: Obtain the PTB-XL Dataset

PTB-XL is publicly available from PhysioNet under a Creative Commons Attribution 4.0 licence.

```bash
# Download PTB-XL v1.0.3 from PhysioNet
# URL: https://physionet.org/content/ptb-xl/1.0.3/
# Total compressed size: approximately 1.8 GB
```

After download and extraction, the dataset root directory should contain:
- `ptbxl_database.csv` — record metadata with diagnostic labels
- `records100/` — 100 Hz ECG waveform files (.dat/.hea pairs)
- `scp_statements.csv` — SCP diagnostic code definitions

The expected directory structure used by the preprocessing script:

```
MinorProject/
└── ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/
    └── ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/
        ├── ptbxl_database.csv
        ├── records100/
        └── scp_statements.csv
```

---

## Step 1: Preprocess PTB-XL and Extract Features

**Script:** `scripts/preprocess_ptbxl.py`

This script reads all 21,799 PTB-XL records, computes 48 morphological features (mean, std, min, max per lead across 12 leads), applies the project-specific binary labelling (Normal vs Abnormal), creates stratified splits using the official PTB-XL fold assignments, fits a StandardScaler on the training folds only, and writes the processed artifacts to `data/ptbxl_processed/`.

```bash
cd MinorProject
python scripts/preprocess_ptbxl.py \
  "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3" \
  data/ptbxl_processed
```

**Expected outputs:**
```
data/ptbxl_processed/
├── ptbxl_features_48.csv                       # 21,388 records × 48 features + metadata
├── ptbxl_binary_splits.npz                     # Train/val/test arrays (Folds 1-8/9/10)
├── standard_scaler_train_only.joblib           # Scaler fitted on Folds 1-8 only
├── preprocessing_summary.json                  # Record counts, patient counts, splits
└── baseline_logistic_regression.joblib         # Plaintext sklearn LR baseline model
```

**Expected record counts (verified against frozen `preprocessing_summary.json`):**

| Split | Folds | Records | Normal | Abnormal |
|:---|:---:|:---:|:---:|:---:|
| Training | 1–8 | 17,084 | 7,243 | 9,841 |
| Validation | 9 | 2,146 | 914 | 1,232 |
| Test | 10 | 2,158 | 912 | 1,246 |
| **Total** | | **21,388** | **8,069** | **12,319** |

**Patient isolation:** Zero patient overlap across all three splits (verified by the preprocessing script).

---

## Step 2: Validate Preprocessed Artifacts

**Script:** `scripts/validate_ptbxl_preprocessing.py`

Performs 12 strict assertions on the preprocessed artifacts independently of the preprocessing script. Run this before proceeding to experiments.

```bash
python scripts/validate_ptbxl_preprocessing.py data/ptbxl_processed
```

**Assertions checked:**
1. File existence (CSV, NPZ, Scaler joblib, Summary JSON)
2. CSV columns: exactly 48 named feature columns in expected order
3. NPZ contents, shapes, and dtypes
4. All feature values and scaled arrays strictly finite
5. Binary labels belong to `{0, 1}`
6. Train, val, test splits non-empty
7. Record counts consistent across CSV, NPZ, and summary JSON
8. Patient ID sets strictly disjoint across splits
9. No duplicate ECG IDs
10. Scaler fitted on training data only (recomputed and verified)
11. Accounting consistency: total records = eligible - excluded
12. Class distribution (warns if any split is single-class)

---

## Step 3: Plaintext Baseline

**Script:** `scripts/baseline_ptbxl.py`

Trains and evaluates a plaintext sklearn logistic regression on the preprocessed features. Provides the plaintext upper-bound reference for classification performance.

```bash
python scripts/baseline_ptbxl.py data/ptbxl_processed
```

**Frozen baseline metrics** (from `data/ptbxl_processed/baseline_metrics.json`):

| Split | ROC-AUC | Accuracy |
|:---|:---:|:---:|
| Train | 0.7773 | 0.7112 |
| Validation | 0.7711 | 0.7041 |
| Test | 0.7463 | 0.6942 |

> **Note:** These are plaintext sklearn results without encryption overhead. The CKKS-assisted training results are in EXPERIMENTS.md. Validation ROC-AUC in the CKKS-assisted setting (0.7842 ± 0.0041) is comparable to but not identical to the plaintext baseline, because the CKKS model uses different hyperparameters (learning rate 0.05, L₂ λ = 0.01, 10 epochs, no-intercept).

---

## Step 4: CKKS Microbenchmarks

### 4a. Operation-Level Latency Profiling

**Script:** `benchmarks/profile_level_latencies.py`

Benchmarks each CKKS primitive (Ct×Ct, Ct×Pt, rescale, ModSwitch, rotation/slot-sum, weight encryption, decryption) across all supported RNS modulus levels. Each operation is sampled ≥ 30 times in steady-state within a persistent process.

```bash
python benchmarks/profile_level_latencies.py
```

**Output:** `results/ptbxl/scheduler/microbenchmark_results.json`

> ⚠️ **Runtime warning:** This benchmark is time-consuming (~30–60 minutes depending on hardware). The frozen results are already in `results/ptbxl/scheduler/phase3a/execution_context_latencies.json`.

### 4b. Execution Context Profiling

**Script:** `benchmarks/profile_execution_contexts.py`

Characterises the latency difference between a **persistent worker** (long-lived process, warm caches) and a **fresh worker** (ephemeral subprocess, cold start). Used to calibrate CostModel_v2 for the execution context.

```bash
python benchmarks/profile_execution_contexts.py
```

**Output:** `results/ptbxl/scheduler/phase3a/execution_context_latencies.json`

---

## Step 5: Cost Model Offline Tests

```bash
python -m pytest tests/test_cost_model_v2.py tests/test_phase3b_scheduler.py -v
```

These tests do not require a TenSEAL context (no CKKS encryption performed). They verify:
- CostModel_v2 schedule predictions and ordering
- WorkloadPolicy feasibility constraints (memory budget, numerical error guard, breakeven horizon)
- Cached vs repeated alignment accounting

---

## Step 6: Scheduler Training Grid (Phase 3B)

**Script:** `benchmarks/run_workload_grid.py`

Executes all four schedule configurations × three random seeds × 10 epochs = 12 complete training runs. Each run:
1. Builds a TenSEAL CKKS context with the standard parameter set.
2. Encrypts the 17,084 training features and labels into ciphertexts.
3. Trains for 10 epochs according to the schedule (feature alignment strategy, gradient entry level).
4. Measures epoch times, gradient times, gradient numerical error vs plaintext reference, and validation metrics.
5. Records all results to JSON.

```bash
# Run all four schedules (A-repeat, A-cache, B-repeat, B-cache) × 3 seeds
python benchmarks/run_workload_grid.py
```

**Expected output:** `results/ptbxl/scheduler/phase3b/phase3b_training_results.json`

> ⚠️ **Runtime:** The full 12-run grid takes approximately 25–30 minutes on the benchmark hardware (8-core AMD64, 3.2 GHz). Single-run runtimes range from 83 s (B-cache, Seed 123) to 151 s (A-repeat, Seed 123).

> ⚠️ **Hardware dependency:** Runtimes scale approximately linearly with per-operation latency. On different hardware, the absolute runtimes will differ, but the **schedule ranking** (B-cache < B-repeat < A-cache < A-repeat) is expected to be preserved as long as the same CKKS parameter set is used.

---

## Step 7: Regenerate Paper Figures

```bash
python scripts/generate_figures_v2.py
```

**Prerequisites:** Frozen JSON artifacts must be present in their expected locations (they are already in the repository).

**Output figures** (300 DPI, written to repository root):
- `fig1_convergence.png` — Validation metrics and gradient fidelity (10 epochs, Seed 42, B-cache)
- `fig2_cumulative_time.png` — Cumulative training time by schedule and seed
- `fig4_latency_vs_level.png` — CKKS operation latency vs RNS modulus level
- `fig5_predicted_vs_measured.png` — CostModel_v2 predicted vs measured runtimes

---

## Reproducing the Paper Figures Exactly

The frozen JSON files in the repository contain all data used to generate the paper figures. Running `python scripts/generate_figures_v2.py` will reproduce the figures exactly (bar system-level rendering differences in font metrics).

The figure plotting script reads directly from:
- `results/ptbxl/scheduler/phase3b/phase3b_training_results.json`
- `results/ptbxl/scheduler/phase3a/execution_context_latencies.json`
- `results/ptbxl/encrypted_training_full10/ptbxl_full10_results.json`

---

## Compile the Paper (Overleaf)

The submission-ready LaTeX package is `overleaf_project.zip`. Upload it to [Overleaf](https://www.overleaf.com) and compile with `pdfLaTeX`. No local TeX Live installation is required. All figures and bibliography entries are included in the ZIP.

**ZIP contents:**
```
main.tex                    # Root document (IEEEtran, conference mode)
paper_with_graphs.tex       # Identical copy (backup)
references.bib              # 19 bibliography entries
fig1_convergence.png        # 300 DPI
fig2_cumulative_time.png    # 300 DPI
fig4_latency_vs_level.png   # 300 DPI
fig5_predicted_vs_measured.png  # 300 DPI
```
