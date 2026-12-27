# Experiments

This document describes the experimental design, CKKS parameters, polynomial approximation, schedule definitions, benchmark methodology, and frozen result artifacts.

---

## 1. CKKS Cryptographic Parameters

All experiments use the following parameter set, verified against the [HomomorphicEncryption.org Standard](https://homomorphicencryption.org/standard/) for 128-bit post-quantum security:

| Parameter | Value | Notes |
|:---|:---:|:---|
| Scheme | CKKS | Approximate arithmetic over real-valued vectors |
| Polynomial modulus degree | N = 16,384 | Satisfies 128-bit security for 360-bit total modulus |
| Coefficient modulus chain | [60, 40, 40, 40, 40, 40, 40, 60] bits | 360 bits total; 300 bits active data |
| Scaling factor | Δ = 2⁴⁰ | ~10 decimal digits of precision |
| SIMD slot capacity | 8,192 | N/2 complex slots; real part used |
| Starting ciphertext level | L₇ | 7 active data primes after key-switching prime reservation |
| Library | TenSEAL 0.3.17 | Python wrapper over Microsoft SEAL |

**Active prime accounting:** The final 60-bit prime in the chain is reserved by Microsoft SEAL for key-switching (relinearization, Galois rotations) and is not counted among the 7 active data primes of a fresh ciphertext. Fresh ciphertexts therefore start at Level 7 with 300 active modulus bits.

**Level progression:** Each `Ct×Ct` multiplication followed by rescale drops the ciphertext level by 1. The TenSEAL API convention used here defines Level k as having k active primes; `get_levels(enc)` returns `coeff_modulus_size()`.

---

## 2. Dataset and Feature Extraction

**Dataset:** PTB-XL v1.0.3 (PhysioNet), 12-lead ECG recordings, 10 seconds at 100 Hz.

**Binary screening task:** A record is labelled **Normal (0)** if all mapped SCP diagnostic classes are `NORM`. It is labelled **Abnormal (1)** if at least one mapped diagnostic class other than `NORM` is present. Records with no mapped diagnostic class are excluded.

**Feature extraction:** For each of the 12 ECG leads, four statistics are computed over the 1,000-sample signal (mean, std, min, max), yielding **48 features** per record.

**Feature names (in order):**
```
I_mean, I_std, I_min, I_max, II_mean, II_std, II_min, II_max,
III_mean, III_std, III_min, III_max, AVR_mean, AVR_std, AVR_min, AVR_max,
AVL_mean, AVL_std, AVL_min, AVL_max, AVF_mean, AVF_std, AVF_min, AVF_max,
V1_mean, V1_std, V1_min, V1_max, V2_mean, V2_std, V2_min, V2_max,
V3_mean, V3_std, V3_min, V3_max, V4_mean, V4_std, V4_min, V4_max,
V5_mean, V5_std, V5_min, V5_max, V6_mean, V6_std, V6_min, V6_max
```

**Preprocessing:**
- StandardScaler fitted on training Folds 1–8 only; applied to validation and test.
- Zero patient overlap across Train / Val / Test splits (verified).
- Waveform read failures: 0 (all 21,388 eligible records processed successfully).

**Splits:**

| Split | Folds | Records | Normal | Abnormal | Unique Patients |
|:---|:---:|:---:|:---:|:---:|:---:|
| Training | 1–8 | 17,084 | 7,243 | 9,841 | 14,823 |
| Validation | 9 | 2,146 | 914 | 1,232 | 1,917 |
| Test | 10 | 2,158 | 912 | 1,246 | 1,877 |

> **Test split (Fold 10):** The locked test set was not used in any training or validation experiments reported in this paper.

---

## 3. SIMD Batching

With N = 16,384 and 8,192 slots per ciphertext:

- 17,084 training records are packed across **B = 3 batches** (8,192 + 8,192 + 700).
- Batch 3 has 7,492 zero-padded slots (features and labels both zero-padded).
- Encrypted weight vector w_t is broadcast-encrypted: each of the D = 48 weights is duplicated into all 8,192 slots of its ciphertext.

**Zero-padding correctness:** At padded slots, z_i = 0, P₃(0) = 0.5, error e_i = 0.5 − 0 = 0.5. Since padded feature values are zero, e_i × x_i,j = 0.5 × 0.0 = 0.0. Zero-padded slots contribute zero to the slot sum, and normalization by the exact unpadded count N = 17,084 is mathematically exact.

---

## 4. Encrypted Logistic Regression Circuit

### 4.1 Polynomial Sigmoid Approximation

The CKKS arithmetic circuit cannot evaluate the sigmoid function directly. A degree-3 minimax polynomial approximation is used:

```
P₃(z) = 0.5 + 0.15012z − 0.001593z³
```

Coefficients c₀ = 0.5, c₁ = 0.15012, c₃ = −0.001593 are from a Chebyshev series approximation over [−8, 8].

**Power-basis circuit evaluation (not Chebyshev basis):**
1. z² = z ×_ct z → rescale (Level 7 → 5)
2. z³ = z² ×_ct burn(z, 1) → rescale (Level 5 → 4)
3. t₃ = z³ ×_pt c₃ → rescale (Level 4 → 3)
4. t₁ = burn(z, 2) ×_pt c₁ → rescale at (Level 3)
5. P₃(z) = t₃ + t₁ + c₀ at Level 3

The result Enc(P₃(z)) lives at Level 3 (3 active primes, 140 modulus bits).

### 4.2 Level Accounting Table

| Circuit Stage | Condition A Entry Level | Condition B Entry Level |
|:---|:---:|:---:|
| Fresh ciphertext | L₇ | L₇ |
| After z² (Ct×Ct + rescale) | L₅ | L₅ |
| After z³ (Ct×Ct + rescale) | L₄ | L₄ |
| After cubic term (×_pt + rescale) | L₃ | L₃ |
| Enc(P₃(z)) | L₃ | L₃ |
| Enc(error e) | L₃ | L₃ |
| Level adjustment | — (none) | L₃ → L₂ (×_pt 1.0 + auto-rescale) |
| Feature alignment (burn_X burns) | L₇ → L₃ (4 burns) | L₇ → L₂ (5 burns) |
| Gradient dot product | Evaluated at L₃ | Evaluated at L₂ |
| Returned gradient ciphertexts | Decrypted at L₂ | Decrypted at L₁ |

> Condition B uses `multiply_plain` with scalar 1.0 followed by TenSEAL's automatic `rescale_to_next` to advance from L₃ to L₂. This is not a bare `mod_switch_to_next` (not exposed in TenSEAL's CKKS API).

### 4.3 Gradient Computation

For feature j and batch b:

```
Enc(g_{j,b}) = slot_sum( Enc(e_b) ×_ct Enc(X_{j,b}) )
```

The hospital decrypts the 144 returned gradient ciphertexts (3 batches × 48 features), aggregates across batches, and normalizes:

```
g_unreg,t = (1/N) × Σ_{b=1}^{3} g_{t,b}
```

### 4.4 Regularization, Clipping, and SGD (Plaintext at Hospital)

```python
g_t = g_unreg,t + λ * w_t            # L₂ regularization, λ = 0.01
ḡ_t = g_t * min(1, C / ||g_t||₂)    # Global L₂ norm clipping, C = 1.0
w_{t+1} = w_t - η * ḡ_t             # SGD update, η = 0.05
```

All three operations are performed in plaintext using the decrypted gradient. No ciphertext division or clipping is performed.

---

## 5. Schedule Definitions

| Schedule ID | Condition | Gradient Entry Level | Feature Burns | Alignment |
|:---|:---:|:---:|:---:|:---:|
| **A-repeat** | A | Level 3 | 4 burns / epoch | Repeated |
| **A-cache** | A | Level 3 | 4 burns (epoch 0 only) | Cached |
| **B-repeat** | B | Level 2 | 5 burns / epoch | Repeated |
| **B-cache** | B | Level 2 | 5 burns (epoch 0 only) | Cached |

**Caching invariant:** In `cached` schedules, the 144 aligned feature ciphertexts (3 batches × 48 features, at the target modulus level) are stored in CSP RAM after epoch 0. All subsequent epochs reuse them without re-alignment. The setup alignment time is recorded separately and not included in the per-epoch cumulative training time.

---

## 6. CostModel_v2 — Analytical Cost Model

**Module:** `src/scheduler/cost_model_v2.py`

**Formulation:**
```
T_total(S, E) = T_setup(S) + Σ_{t=1}^{E} T_epoch(S, t)
```

Where `T_epoch` is decomposed as:
```
T_epoch = T_weight_enc(D)
        + T_fwd(B, D)
        + T_poly(B, deg)
        + T_err(B)
        + T_ladj(B, S)       # level adjustment (Cond. B only)
        + T_align(B, D, S, epoch_idx)  # 0 for epoch > 1 in cached schedules
        + T_grad(B, D, level)
        + T_dec(B, D, level)
```

Each primitive latency is calibrated from the frozen microbenchmark profile (`execution_context_latencies.json`) under a specified `ExecutionContext` (`persistent_worker` or `fresh_worker`).

**Feasibility constraints:**
- Valid CKKS modulus-chain state (multiplicative depth ≥ required circuit depth)
- Maximum gradient absolute error ≤ 10⁻⁴
- Memory budget: memory_required_mb ≤ memory_budget_mb
- Caching selected only when T_total(cached) < T_total(repeated) over the planned epoch horizon

**Policy decision interface:** `src/scheduler/workload_policy.py`

```python
from src.scheduler.cost_model_v2 import CKKSCostModelV2
from src.scheduler.workload_policy import WorkloadPolicy

model = CKKSCostModelV2(profile_path="results/ptbxl/scheduler/phase3a/execution_context_latencies.json")
policy = WorkloadPolicy(model)
plan = policy.select(N=17084, D=48, epochs=10, memory_budget_mb=512)
print(plan.schedule_id)  # Expected: "B-cache"
```

---

## 7. Benchmark Methodology

**Training grid:** 4 schedules × 3 seeds (42, 123, 2026) × 10 epochs = **12 complete training runs**.

**Matching:** All 12 runs use identical training data, feature preprocessing, and CKKS parameters. The only difference is the schedule (gradient entry level + alignment strategy). Random seed controls the initial weight vector.

**Gradient numerical fidelity check:** Each epoch, the decrypted homomorphic gradient is compared coordinate-wise against a matched double-precision plaintext reference gradient (using the same w_t, same X, same y, exact sigmoid). The maximum absolute error (AE) is recorded.

**Evaluation metric:** Validation ROC-AUC and accuracy are evaluated after each epoch using the decrypted weights against the validation set (Fold 9, 2,146 records), using the exact (non-polynomial) sigmoid for calibration-fair evaluation.

**Hardware:** AMD64 Family 25, 8 physical / 16 logical cores, 3.2 GHz max, Windows 11. TenSEAL 0.3.17 / Microsoft SEAL CPU-only.

---

## 8. Frozen Experimental Results

> All values in this section are **frozen** and sourced directly from JSON artifacts. Do not modify the JSON files.

### 8.1 Schedule Runtime and Validation Metrics

Source: `results/ptbxl/scheduler/phase3b/phase3b_training_results.json`

Values are population mean ± population standard deviation over seeds {42, 123, 2026}. Sample standard deviations (ddof=1) are shown in brackets.

| Schedule | Gradient Entry | Cumulative Time (s) | Mean Epoch (s) | Mean Gradient (s) | ROC-AUC | Accuracy |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| A-repeat | Level 3 | 136.07 ± 11.68 [14.30] | 13.61 ± 1.17 [1.43] | 7.07 ± 0.61 [0.75] | 0.7842 ± 0.0041 | 0.6990 ± 0.0029 |
| A-cache | Level 3 | 126.29 ± 6.08 [7.44] | 12.41 ± 0.59 [0.72] | 7.58 ± 0.40 [0.49] | 0.7842 ± 0.0041 | 0.6990 ± 0.0029 |
| B-repeat | Level 2 | 115.10 ± 14.62 [17.91] | 11.51 ± 1.46 [1.79] | 4.12 ± 0.52 [0.64] | 0.7842 ± 0.0041 | 0.6990 ± 0.0029 |
| B-cache | Level 2 | **86.11 ± 4.09 [5.00]** | 8.37 ± 0.39 [0.48] | 3.85 ± 0.20 [0.24] | 0.7842 ± 0.0041 | 0.6990 ± 0.0029 |

### 8.2 Seed-Matched Speedup Ratios

| Comparison | Seed 42 | Seed 123 | Seed 2026 | Mean ± pop. SD | Agg. Ratio |
|:---|:---:|:---:|:---:|:---:|:---:|
| A-repeat / B-repeat | 0.901 | 1.424 | 1.303 | 1.209 ± 0.223 | 1.182 |
| A-cache / B-cache | 1.421 | 1.574 | 1.410 | 1.468 ± 0.075 | 1.467 |
| A-repeat / A-cache | 0.937 | 1.155 | 1.147 | 1.080 ± 0.101 | 1.077 |
| B-repeat / B-cache | 1.477 | 1.277 | 1.241 | 1.332 ± 0.104 | 1.337 |
| **A-repeat / B-cache** | **1.332** | **1.819** | **1.617** | **1.589 ± 0.200** | **1.580** |

> **Speedup distinction:** The 1.589× speedup is the seed-matched mean end-to-end cumulative training speedup. The aggregate speedup (ratio of aggregate mean runtimes) is 1.580×. These are distinct statistics.

### 8.3 Gradient Numerical Fidelity

| Metric | Value | Source |
|:---|:---:|:---|
| Max gradient AE (across all 12 runs, all epochs) | 7.284 × 10⁻⁶ | `phase3b_training_results.json` |
| Tolerance threshold | 1.0 × 10⁻⁴ | Configured engineering tolerance |
| All runs passed tolerance | Yes | — |

### 8.4 CKKS Operation Latency vs RNS Modulus Level

Source: `results/ptbxl/scheduler/phase3a/execution_context_latencies.json`

**Ct×Ct Multiply + Rescale (persistent worker, mean ms):**

| Level | Mean (ms) |
|:---:|:---:|
| L7 → L6 | 20.4 |
| L6 → L5 | 15.7 |
| L5 → L4 | 13.5 |
| L4 → L3 | 10.3 |
| L3 → L2 | 6.4 |
| L2 → L1 | 4.0 |

**Gradient dot product (slot-sum of Ct×Ct, persistent worker):**

| Level | Persistent Mean (ms) | Fresh Mean (ms) |
|:---:|:---:|:---:|
| L3 → L2 | 43.7 | 42.5 |
| L2 → L1 | 22.4 | 22.9 |
| **Isolated speedup** | **1.95×** | **1.86×** |

> **Isolated vs end-to-end speedup:** The 1.95× figure is the speedup for the gradient dot product primitive alone (L3 vs L2, persistent context). The 1.589× figure is the end-to-end cumulative training speedup, which includes forward pass, weight encryption, decryption, alignment, and all other stages.

### 8.5 Single-Run Convergence Trace (Seed 42, B-cache, 10 Epochs)

Source: `results/ptbxl/encrypted_training_full10/ptbxl_full10_results.json`

| Epoch | Val ROC-AUC | Val Accuracy | Max Grad AE |
|:---:|:---:|:---:|:---:|
| 1 | 0.6160 | 0.5834 | 6.868 × 10⁻⁶ |
| 10 | 0.7899 | 0.7022 | 4.336 × 10⁻⁶ |

**Configuration:** learning_rate = 0.05, l2_lambda = 0.01, grad_clip_threshold = 1.0, seed = 42, features = 48, training_samples = 17,084, batches = 3, slot_capacity = 8,192, Condition B (Level 2 gradient).

### 8.6 CostModel_v2 Prediction Accuracy

| Schedule | Measured Mean (s) | Predicted (s) | Under-prediction |
|:---|:---:|:---:|:---:|
| A-repeat | 136.07 | 121.29 | 10.9% |
| A-cache | 126.29 | 105.78 | 16.2% |
| B-repeat | 115.10 | 91.81 | 20.2% |
| B-cache | 86.11 | 74.22 | 13.8% |

The model under-predicts absolute runtimes (10–20%) due to Python-level memory allocation overheads not captured in the primitive latency profile. However, the predicted **rank order** (B-cache < B-repeat < A-cache < A-repeat) matches the measured rank order exactly (Spearman ρ = 1.000 over the four tested schedules).
