# Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data

**Authors:** Shivam Mishra, Vikas Sharma  
**Affiliation:** Department of Computer Science and Engineering, NIT Uttarakhand, Srinagar, India

---

## Overview

This repository accompanies the research paper *"Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data."*

The project investigates whether **workload-aware scheduling of CKKS ciphertext operations** can meaningfully reduce training time for homomorphically encrypted logistic regression without sacrificing numerical precision or classification performance. Two scheduling dimensions are studied:

1. **Gradient-entry modulus level** — evaluating gradient dot products at Level 3 (Condition A) versus Level 2 (Condition B).
2. **Feature-alignment policy** — re-aligning encrypted feature columns every epoch (`repeated`) versus caching aligned ciphertexts once and reusing them (`cached`).

A profile-guided analytical cost model (`CostModel_v2`) predicts total training time before execution and selects the optimal schedule subject to memory and numerical-error constraints.

### Key Results (Frozen Experimental Artifacts)

| Schedule | Cumulative Time (s) | ROC-AUC | Accuracy |
|:---|:---:|:---:|:---:|
| A-repeat (baseline) | 136.07 ± 11.68 | 0.7842 ± 0.0041 | 0.6990 ± 0.0029 |
| A-cache | 126.29 ± 6.08 | 0.7842 ± 0.0041 | 0.6990 ± 0.0029 |
| B-repeat | 115.10 ± 14.62 | 0.7842 ± 0.0041 | 0.6990 ± 0.0029 |
| **B-cache (optimal)** | **86.11 ± 4.09** | **0.7842 ± 0.0041** | **0.6990 ± 0.0029** |

> All values are population mean ± population standard deviation over three random seeds (42, 123, 2026), 10 epochs per run. Source: `results/ptbxl/scheduler/phase3b/phase3b_training_results.json`.

**Primary speedup:** B-cache achieves a seed-matched mean speedup of **1.589 ± 0.200×** over the A-repeat baseline (aggregate speedup: 1.580×).

### Trust Boundary

> **Important:** This is **CKKS-assisted** privacy-preserving training, not ciphertext-only optimizer training. Encrypted gradient ciphertexts are returned to and **decrypted at the hospital** (trusted client). The SGD weight update, L₂ regularization, and gradient norm clipping are performed in plaintext on the decrypted gradient. This design avoids expensive homomorphic division and clipping operations. It does **not** provide differential privacy.

---

## Contributions

1. End-to-end CKKS-assisted logistic regression pipeline on 48-feature PTB-XL ECG representations using SIMD-packed encrypted data.
2. Experimental comparison of four scheduling configurations across three random seeds and ten training epochs.
3. `CostModel_v2`: a profile-guided, context-aware analytical cost model that correctly ranks all four schedules and breaks even after two epochs.
4. Full matched numerical fidelity audit: maximum coordinate-wise gradient error against a double-precision plaintext reference is **7.28 × 10⁻⁶** across all 12 runs, well below the 10⁻⁴ tolerance threshold.

---

## Architecture

```
Hospital (Trusted Client)                   Cloud CSP (Untrusted)
────────────────────────────                ─────────────────────────────
sk, pk, evk generated locally              Receives: pk, evk, Enc(X), Enc(y)
Enc(X): 144 feature ciphertexts ──setup──▶ Stores encrypted features/labels
Enc(y):   3 label ciphertexts   ──setup──▶

Each epoch:
Enc(w_t): 48 weight ciphertexts ──────────▶ Forward pass: Enc(z) = Enc(X·w_t)
                                             Poly activation: Enc(P₃(z))
                                             Error: Enc(e) = Enc(P₃(z) - y)
                                             Level adjust (Cond. B only)
                                             Feature align (or reuse cached)
                                             Gradient: 144 Enc(g) ciphertexts
Decrypt Enc(g) with sk          ◀──────────  Return 144 gradient ciphertexts
Aggregate, L₂ regularize
Clip gradient norm (plaintext)
SGD update: w_{t+1} = w_t - η·ḡ_t
Re-encrypt w_{t+1} → next epoch
```

---

## Repository Structure

```
MinorProject/
├── preprocess_ptbxl.py              # PTB-XL feature extraction and split creation
├── validate_ptbxl_preprocessing.py # Independent preprocessing audit (12 assertions)
├── baseline_ptbxl.py               # Plaintext sklearn LR baseline on preprocessed data
│
├── benchmarks/
│   ├── profile_level_latencies.py    # Microbenchmark: CKKS op latency vs RNS level
│   ├── profile_execution_contexts.py # Microbenchmark: persistent vs fresh subprocess
│   ├── run_workload_grid.py          # Phase 2 & Phase 3B: 4-schedule × 3-seed training
│   └── validate_cost_model_v2.py     # Phase 3A: held-out boundary validation of CostModel_v2
│
├── src/scheduler/
│   ├── cost_model_v2.py             # CostModel_v2: profile-guided analytical cost model
│   └── workload_policy.py           # WorkloadPolicy: schedule selection with constraints
│
├── tests/
│   ├── test_cost_model.py           # Unit/integration tests for CostModel v1
│   ├── test_cost_model_v2.py        # Unit/integration tests for CostModel_v2
│   ├── test_phase2_scheduler.py     # Tests for Phase 2 workload grid scheduler
│   └── test_phase3b_scheduler.py    # Offline policy tests (12 tests, no TenSEAL required)
│
├── scripts/
│   └── generate_figures_v2.py       # Regenerates all 4 paper figures from frozen JSON
│
├── data/ptbxl_processed/            # Preprocessed artifacts (generated by preprocess_ptbxl.py)
│   ├── ptbxl_features_48.csv
│   ├── ptbxl_binary_splits.npz
│   ├── standard_scaler_train_only.joblib
│   ├── baseline_metrics.json
│   └── preprocessing_summary.json
│
├── results/ptbxl/
│   ├── scheduler/phase3a/
│   │   └── execution_context_latencies.json  # Frozen microbenchmark latencies
│   ├── scheduler/phase3b/
│   │   └── phase3b_training_results.json     # Frozen training results (12 runs)
│   └── encrypted_training_full10/
│       └── ptbxl_full10_results.json         # Frozen single-run convergence trace
│
├── main.tex                         # Overleaf root manuscript (IEEEtran)
├── references.bib                   # 19-entry bibliography
├── overleaf_project.zip             # Submission-ready Overleaf package
├── fig1_convergence.png             # Training convergence & gradient fidelity
├── fig2_cumulative_time.png         # Schedule × seed cumulative runtimes
├── fig3_epoch_breakdown.png         # Per-stage epoch time breakdown
├── fig4_latency_vs_level.png        # CKKS operation latency vs RNS level
├── fig5_predicted_vs_measured.png   # CostModel_v2 predicted vs measured
├── fig6_policy_horizon.png          # Policy decisions across epoch horizons
│
└── docs/
    └── paper_refinement/            # Phase 1D audit and changelog records
```

---

## Citation

If you use this code or results, please cite the accompanying paper:

```
Mishra, S. and Sharma, V. (2026). Workload-Aware Runtime Scheduling for CKKS-Based
Privacy-Preserving Logistic Regression on PTB-XL ECG Data.
NIT Uttarakhand, Department of Computer Science and Engineering.
```

---

## Licence

Code is provided for academic research purposes. PTB-XL data is separately licensed under [Creative Commons Attribution 4.0](https://physionet.org/content/ptb-xl/1.0.3/).
