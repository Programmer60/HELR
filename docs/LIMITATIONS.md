# Limitations

This document describes the security assumptions, cryptographic approximation limitations, computational constraints, and experimental limitations of this project. It is intended to help researchers correctly scope and interpret the results.

---

## 1. Trust Boundary and Privacy Model

### 1.1 CKKS-Assisted, Not Ciphertext-Only Training

This implementation is **CKKS-assisted** logistic regression training, not ciphertext-only optimizer training. Specifically:

- Gradient ciphertexts are returned to the hospital (trusted client) and **decrypted** at the end of each epoch.
- The SGD weight update, L₂ regularization, and gradient norm clipping are computed **in plaintext** using the decrypted gradient vector.
- The updated weights are re-encrypted and transmitted to the cloud for the next epoch.

This design avoids the need for homomorphic division (required to normalize the gradient inside the ciphertext) and homomorphic clipping (which would require computing a ciphertext norm), both of which are expensive and error-prone in CKKS.

**Practical implication:** A dishonest cloud service provider that can intercept gradient ciphertexts during transmission, or that learns the gradient values through side-channel leakage, may learn information about the training data. The security guarantee covers the cloud provider's inability to decrypt ciphertexts it holds at rest or during computation — not the entire gradient communication channel.

### 1.2 No Differential Privacy

This project does **not** implement differential privacy. Gradient clipping (`C = 1.0`) is used as a training stability mechanism to bound the gradient-vector norm at each step. It does not provide the probabilistic indistinguishability guarantee of differential privacy. No Gaussian or Laplace noise is added to gradients.

### 1.3 Security Assumptions

- Security rests on the **Ring Learning with Errors (RLWE)** hardness assumption under uniform ternary secrets and discrete Gaussian noise, as specified in the HomomorphicEncryption.org Standard.
- For N = 16,384 and 360-bit total modulus, the HE Standard estimates 128-bit post-quantum security. This estimate holds under the stated assumptions for currently known quantum algorithms.
- Security guarantees apply to static key exposure, not to adaptive chosen-ciphertext attacks or timing side-channels during computation.
- Key material (secret key `sk`) is generated and retained exclusively at the hospital. The cloud receives only public key `pk` and evaluation keys `evk`.

---

## 2. Polynomial Approximation Limitations

### 2.1 P₃(z) is Accurate Only on [−8, 8]

The degree-3 polynomial P₃(z) = 0.5 + 0.15012z − 0.001593z³ is a Chebyshev-series approximation of the sigmoid function calibrated over the interval [−8, 8]. Outside this interval, P₃(z) **diverges rapidly**:

- P₃(z) is not globally bounded.
- P₃(z) is not accurate outside its design interval.
- The maximum polynomial activation approximation error across the 17,084 training logits was **30.6293**, dominated by the small fraction of logits lying far outside [−8, 8].

### 2.2 Empirical Logit Distribution (Not a Universal Guarantee)

Under the trained CKKS model weights, 99.96% of the evaluated training logits (17,077 of 17,084) fell within [−8, 8], with seven training logits outside this interval.

**This is an empirical observation for the specific trained model on the specific training set.** It does not establish:
- A universal bound on all logits for all weights or datasets.
- Automatic generalization to validation, test, or future training iterations.
- A mathematical guarantee from L₂ regularization or gradient clipping.

Gradient clipping constrains the gradient-vector **norm** at each training step, not individual logit values or weight norms directly.

### 2.3 Three Distinct Error Sources

Researchers must distinguish three conceptually separate error sources:

| Error Source | Magnitude in This Project | Scope |
|:---|:---:|:---|
| CKKS arithmetic precision drift (ciphertext vs plaintext polynomial) | ≤ 7.28 × 10⁻⁶ (max AE) | Numerical fidelity of homomorphic arithmetic |
| P₃(z) approximation error vs exact sigmoid σ(z) | 0.19317 (max AE at calibration, within [−8,8]) | Algebraic approximation error |
| Downstream classification performance | ROC-AUC 0.7842, Accuracy 0.6990 | Task-level metric (validation Fold 9) |

The low CKKS arithmetic error does not eliminate the algebraic approximation error of P₃(z) relative to σ(z), and neither error directly determines classification performance.

---

## 3. Computational Constraints

### 3.1 Hardware Dependence of Runtimes

All reported runtimes were measured on a specific machine:

- **CPU:** AMD64 Family 25 Model 80 Stepping 0 (AuthenticAMD), 8 physical / 16 logical cores, max 3,201 MHz
- **OS:** Windows 11 (10.0.26200)
- **TenSEAL / SEAL:** CPU-only, single-threaded CKKS evaluation

CKKS operation latency scales approximately linearly with polynomial ring arithmetic. On different hardware, absolute runtimes will differ. The **schedule ranking** (B-cache < B-repeat < A-cache < A-repeat) is expected to generalize to other CPU platforms for the same parameter set, but this has not been verified experimentally.

### 3.2 No GPU Acceleration

Neither TenSEAL 0.3.17 nor Microsoft SEAL uses GPU acceleration. All encrypted computations are CPU-bound. GPU-accelerated CKKS backends (e.g., cuFHE, Chimera, PEGASUS) are not part of this implementation and are not benchmarked.

### 3.3 Single-Threaded CKKS Context

The CKKS context is shared across all batch operations within an epoch. Parallelism across batches or features is not exploited at the CKKS level. Batch-level parallelism (e.g., distributing 3 batches across 3 CPU threads) could reduce epoch time further but is not implemented.

### 3.4 Cost Model Under-Prediction

`CostModel_v2` systematically under-predicts absolute training runtimes by 11–20% across all four schedules. This bias arises from Python-level memory allocation overheads, garbage collection, and inter-process communication that are not captured in the micro-benchmarked primitive latencies. The model accurately predicts the schedule **rank order** (Spearman ρ = 1.000 over the four tested schedules on this workload) but should not be treated as an accurate absolute runtime predictor.

---

## 4. Experimental Limitations

### 4.1 Single Workload

All experiments were conducted on a single workload configuration:
- Dataset: PTB-XL v1.0.3, 48 features, 17,084 training records
- Model: degree-3 logistic regression with no intercept
- Epoch count: 10

The scheduling conclusions (B-cache is optimal) are valid for this workload. Generalization to:
- Other epoch counts (a different E may change the caching breakeven)
- Other feature dimensions or batch sizes
- Deeper polynomial degrees (degree 5 or higher)
- Other datasets or tasks

...is not established by these experiments.

### 4.2 Small Seed Count

Three random seeds (42, 123, 2026) are used for the matched experiment. The resulting seed-matched speedup standard deviation (±0.200×) reflects run-to-run variability on this hardware. A larger number of seeds would provide tighter estimates.

### 4.3 No Cross-Hardware Validation

The microbenchmarks and training grid were run exclusively on the stated AMD64 Windows 11 machine. Performance characteristics on ARM, RISC-V, or cloud-instance hardware may differ.

### 4.4 Validation Metrics Only; Test Set Locked

All classification metrics reported in this paper are on the **validation set (Fold 9)**. The locked test set (Fold 10, 2,158 records) was not used in any reported evaluation. Validation ROC-AUC (0.7842) may differ from test ROC-AUC.

### 4.5 Classification Task Scope

The binary Normal vs Abnormal screening task defined in this project is **not the official PTB-XL benchmark endpoint**. Official PTB-XL benchmarks use multi-label classification across 71 diagnostic classes. The results in this paper should not be compared to official PTB-XL leaderboard entries.

### 4.6 Historical Seed Runtime Discrepancy

Earlier internal reports referenced cumulative runtimes of 122.38 s, 134.19 s, and 151.63 s for A-repeat across three seeds. These values cannot be recovered by transposing or rounding the frozen JSON values (122.3596 s, 150.8984 s, 134.9462 s). Their origin remains unresolved. The JSON artifact values are the authoritative source of truth.

---

## 5. Scope of Novelty Claims

This project does **not** claim to introduce:
- A new cryptographic scheme or FHE compiler.
- A new polynomial approximation method for sigmoid.
- A solution generalizable to arbitrary FHE workloads or hardware.
- Differential privacy or any form of gradient perturbation-based privacy.

The contribution is narrowly scoped: demonstrating that workload-aware selection of two scheduling parameters (gradient entry level and feature alignment policy) reduces measured training wall-clock time by 1.589× on this specific workload while preserving reported numerical precision and validation metrics.
