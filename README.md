# Workload-Aware RNS-CKKS Scheduling for Privacy-Preserving ECG Logistic Regression

**Authors:** Shivam Mishra, Vikas Sharma  
**Affiliation:** Department of Computer Science and Engineering, NIT Uttarakhand, India  

This repository contains the implementation, calibrated runtime cost model, reproducible benchmarks, frozen experiment artifacts, and accompanying IEEE manuscript for **workload-aware scheduling of RNS-CKKS homomorphic logistic regression training** on the **PTB-XL 12-lead ECG** dataset ($N = 21{,}388$ eligible records, $D = 48$ features).

<p align="center">
  <img src="paper/figures/fig_architecture.png" alt="Client-Cloud CKKS Architecture" width="90%">
</p>

---

## Why This Project Matters

Homomorphic encryption (CKKS) lets a hospital offload training computations to an untrusted cloud without exposing plaintext patient waveforms or secret keys, but ciphertext multiplications and Galois slot rotations scale linearly with the active RNS modulus prime count $k$. Standard training circuits incur avoidable overhead in two places:

1. **Modulus-Level Over-Provisioning (RQ1):** Prediction-error ciphertexts enter high-fanout gradient dot products at post-activation level $L_3$ instead of stepping down one extra prime to $L_2$.
2. **Repeated Feature Alignment (RQ2):** Static encrypted feature columns are re-aligned from $L_7$ down to $L_{\mathrm{grad}}$ on every training epoch instead of once at setup.

We formulate four execution plans crossing gradient-entry level ($L_3$ vs. $L_2$) with alignment strategy (`repeated` vs. `cached`), ranked prior to execution by an operation-profiled analytical cost model and memory-budget planner (`CostModelV2` + `WorkloadSchedulerPolicy`).

---

## Key Empirical Results (PTB-XL, 10 Epochs, 3 Matched Seeds)

| Execution Plan | Gradient Entry | Alignment Cache | Cumulative Time (s) | Mean Epoch (s) | Speedup vs. Baseline | Fold-9 Val. ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `A-repeat` (baseline) | $L_3$ (3 primes) | None (`0 MB`) | `136.07` `[100.54, 171.60]` | `13.61` | `1.00x` | `0.7842` |
| `A-cache` | $L_3$ (3 primes) | `108 MB` | `126.29` `[107.81, 144.77]` | `12.41` | `1.08x` | `0.7842` |
| `B-repeat` | $L_2$ (2 primes) | None (`0 MB`) | `115.10` `[70.62, 159.59]` | `11.51` | `1.21x` | `0.7842` |
| **`B-cache` (optimal)** | **$L_2$ (2 primes)** | **`72 MB`** | **`86.11`** `[73.68, 98.54]` | **`8.37`** | **`1.59x`** `[0.98, 2.20]` | **`0.7842`** |

<p align="center">
  <img src="paper/figures/fig3_epoch_breakdown_v3.png" alt="Per-Epoch Stage Breakdown" width="78%">
</p>

### Highlights
- **Speedup & Fidelity:** Stepping gradients down from $L_3 \to L_2$ cuts cached gradient dot-product runtime from `7.58 s` to `3.85 s/epoch` (`1.97x` stage speedup), while one-time setup alignment (`2.42 s`) amortizes at `0.99–1.04` epochs ($E \ge 2$). Max coordinate-wise gradient deviation from double-precision plaintext stays $\le 7.28 \times 10^{-6}$ across all 120 epochs.
- **Cost-Model Accuracy:** Across 52 measured multi-repetition plans (4 PTB-XL 10-epoch plans + 48 held-out boundary plans), `CostModelV2` achieves $R^2 = 0.92$, Spearman rank correlation $\rho = 0.998$ ($\rho = 1.000$ on PTB-XL), and **`0.00%` planner decision regret**.
- **Communication & Classification Trade-Off:** Transfers `~0.20 GB` at setup and `~0.10 GB/epoch` under Condition B. On locked Test Fold 10 ($N = 2{,}158$), `CKKS-LR` matches its plaintext polynomial control identically (**ROC-AUC `0.7670`**, accuracy `0.6766`), outperforming uncentered converged plaintext LR (`0.7463`) while trading capacity below raw-waveform `HESplitNet ECGConv1D` (`0.8977`) and tabular MLP (`0.8623`) for orders-of-magnitude lower compute and bandwidth.

---

## Trust Boundary

> **Important Scope Note:** This system implements **CKKS-assisted** outsourced training, not ciphertext-only training. Secret keys $sk$, raw patient records, $L_2$ regularization, gradient norm clipping, and full-batch gradient descent weight updates remain strictly on the **trusted hospital client**. Plaintext gradients never return to the server, blocking IND-CPA$^D$ key-recovery oracle exposure, though active malicious verification and differential privacy are outside the semi-honest single-CSP scope.

---

## Repository Structure

```text
├── README.md                              # Project overview, verified results & quickstart
├── requirements.txt                       # Pinned runtime and test dependencies
├── src/
│   └── scheduler/
│       ├── cost_model.py                  # Analytical CKKS cost model (v1)
│       ├── cost_model_v2.py               # Execution-context-aware analytical model (CostModelV2)
│       └── workload_policy.py             # Constraint-aware schedule selector (RAM & depth checks)
├── scripts/
│   ├── preprocess_ptbxl.py                # PTB-XL v1.0.3 extraction, median centering & Fold 1-8/9/10 splits
│   ├── validate_ptbxl_preprocessing.py    # 12-assertion dataset & zero-overlap audit
│   ├── baseline_ptbxl.py                  # Plaintext sklearn L-BFGS logistic regression baseline
│   ├── make_ptbxl_hdf5.py                 # Raw 12x1000 HDF5 export for same-split waveform CNNs
│   ├── run_hesplitnet_binary.py           # Same-split HESplitNet ECGConv1D binary benchmark
│   ├── compare_hesplitnet.py              # Full Fold-10 comparison (CNN, MLP, L-BFGS, Poly-LR, CKKS-LR)
│   ├── generate_architecture.py           # Reproduces vector fig_architecture.pdf & PNG preview
│   └── generate_figures.py                # Reproduces Figs. 1-6 from frozen JSONs in results/
├── benchmarks/
│   ├── profile_level_latencies.py         # CKKS primitive microbenchmarks across RNS levels L7..L1
│   ├── profile_execution_contexts.py      # Persistent vs. fresh subprocess worker calibration
│   ├── run_workload_grid.py               # 4-plan x 3-seed PTB-XL training & Phase 2 grid runner
│   └── validate_cost_model_v2.py          # Phase 3A 48-plan boundary grid validation
├── tests/                                 # Offline pytest suite (48 unit & policy tests)
├── results/
│   ├── ptbxl/                             # Frozen PTB-XL training, calibration, scheduler & Fold-10 outputs
│   └── comparison/                        # Same-split Fold-10 benchmark JSONs
├── paper/
│   ├── main.tex                           # Publication-ready IEEEtran manuscript (with clickable hyperref)
│   ├── references.bib                     # 39-entry BibTeX bibliography
│   └── figures/                           # Vector architecture PDF + publication PNGs (300 DPI)
└── docs/
    ├── INTERVIEW_GUIDE.md                 # End-to-end walkthrough & interviewer Q&A prep
    ├── ARCHITECTURE.md                    # System design & RNS-CKKS level-progression diagrams
    ├── EXPERIMENTS.md                     # Detailed protocol & verified metrics
    ├── ENVIRONMENT.md                     # Hardware, OS & pinned library specifications
    ├── LIMITATIONS.md                     # Threat model & validity boundaries
    ├── REPRODUCIBILITY.md                 # Step-by-step reproduction commands
    └── ptbxl/                             # Phase-by-phase engineering & freeze audit logs
```

---

## Quickstart

### 1. Environment & Offline Unit Tests (No TenSEAL Context Required)
```bash
python -m venv venv
# Windows: venv\Scripts\activate   |   Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

# Run all 48 unit tests for CostModel, CostModelV2 & WorkloadSchedulerPolicy
pytest -v tests/
```

### 2. Regenerate All Paper Figures from Frozen Results
```bash
python scripts/generate_architecture.py
python scripts/generate_figures.py
```

### 3. Reproduce PTB-XL Preprocessing & Benchmarks (Requires PTB-XL Download)
Download [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) from PhysioNet and run:
```bash
python scripts/preprocess_ptbxl.py <path-to-ptbxl-1.0.3> data/ptbxl_processed
python scripts/validate_ptbxl_preprocessing.py data/ptbxl_processed
python scripts/baseline_ptbxl.py data/ptbxl_processed
```
Full instructions for microbenchmarks, cost-model validation, and same-split waveform baselines are documented in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Deep-Dive Documentation
- **Want to explain this project clearly in an interview?** Start with [`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md).
- **System architecture & cryptographic parameters:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`paper/main.tex`](paper/main.tex).
- **Full verified numbers & experimental controls:** [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Licence
Code and documentation are provided for academic and research purposes. PTB-XL v1.0.3 is publicly licensed under [Creative Commons Attribution 4.0 (CC BY 4.0)](https://physionet.org/content/ptb-xl/1.0.3/).
