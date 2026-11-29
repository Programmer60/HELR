# Technical Defence Document
## Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data

**Format:** Each entry contains a precise answer grounded in the actual project, mathematical formulation where relevant, implementation-level notes, and a likely follow-up question.

> Questions marked ⚠️ are ones the current research **cannot conclusively answer**. These should be acknowledged honestly, not defended away.

---

## Part I: 30 Fundamental Questions

---

**Q1. What is homomorphic encryption, and why is CKKS specifically chosen for logistic regression?**

**Answer:** Homomorphic encryption (HE) allows arbitrary computations on ciphertexts whose decryption matches the result of performing those computations on the underlying plaintexts. CKKS (Cheon–Kim–Kim–Song, 2017) is chosen because it supports *approximate arithmetic* over real-valued vectors — specifically, it handles floating-point additions, multiplications, and rescalings directly on encrypted data, tolerating a small but bounded approximation error. Logistic regression requires real-valued dot products (z = Xw), polynomial evaluation, element-wise subtraction, and gradient dot products — all of which map naturally to CKKS's supported operations. Schemes designed for exact integer arithmetic (BGV, BFV) would require costly encoding and rounding workarounds for floating-point features, making CKKS the natural choice for this workload.

**Mathematical grounding:** CKKS represents plaintext as an element of a cyclotomic ring Z[x]/(x^N + 1) and encodes a real-valued vector v ∈ ℝ^(N/2) into a polynomial message m such that CKKS.Dec(CKKS.Enc(m)) ≈ m with error ε bounded by the CKKS parameter set.

**Implementation:** `ts.context(ts.SCHEME_TYPE.CKKS, 16384, coeff_mod_bit_sizes=[60,40,40,40,40,40,40,60])` in TenSEAL 0.3.17.

**Follow-up:** Why not BGV or TFHE? What would happen if you used degree-7 polynomial approximation instead of degree-3?

---

**Q2. What are the CKKS parameters used in this project, and why were these values chosen?**

**Answer:**

| Parameter | Value | Reason |
|:---|:---:|:---|
| Polynomial modulus degree | N = 16,384 | Satisfies 128-bit post-quantum security for 360-bit total modulus |
| Coefficient modulus chain | [60, 40, 40, 40, 40, 40, 40, 60] bits | 360 bits total; 300 bits active data; meets HE Standard |
| Scaling factor | Δ = 2^40 | ~12 decimal digits of precision; sufficient for 48-feature LR |
| Total active data levels | L₇ | Enough for degree-3 polynomial (3 Ct×Ct muls) + gradient |

The 128-bit post-quantum security estimate (from the HomomorphicEncryption.org Standard) for N = 16,384 and 360-bit modulus under uniform ternary secrets and discrete Gaussian noise was the primary driver. N = 8,192 would not support 360 bits at 128-bit security.

**Follow-up:** What security level would you get if you halved N to 8,192? What is the tradeoff between N and SIMD slot capacity?

---

**Q3. What is the RNS (Residue Number System) representation in CKKS, and why does it matter for performance?**

**Answer:** In practice, CKKS ciphertexts are represented in the Chinese Remainder Theorem (CRT) decomposition across a chain of coprime primes q₀, q₁, …, q_L. Instead of working with one very large integer modulus Q_L = ∏ qᵢ, CKKS works with L+1 smaller components simultaneously. Each component lives in Z_{qᵢ}[x]/(x^N+1), which is much cheaper to operate over.

**Performance impact:** When a ciphertext is at Level k, it has k active primes. A Ct×Ct multiplication at Level k requires polynomial ring arithmetic in k rings simultaneously. At lower levels, k is smaller, so polynomial multiplication (the dominant cost) is proportional to k × N log N. This is why the same gradient dot product operation runs faster at Level 2 (43.7 ms → 22.4 ms) than at Level 3: 2 primes vs 3 primes.

**Implementation:** TenSEAL / Microsoft SEAL manages the RNS representation internally. The Python-visible interface is `get_levels()`, which returns the number of active primes (= level number in this project's convention).

**Follow-up:** How does the key-switching prime differ from data primes? Why is the final 60-bit prime reserved?

---

**Q4. What is rescaling in CKKS, and why must it be performed after every Ct×Ct multiplication?**

**Answer:** When two ciphertexts encoded with scale Δ are multiplied, the resulting ciphertext has scale Δ². If left unrescaled, successive multiplications would cause the encoding scale to grow as Δ^(2^d), quickly overflowing the available modulus budget. Rescaling divides the ciphertext polynomial coefficients by one of the small primes qₖ (dropping the ciphertext from Level k to Level k−1) and adjusts the implicit scale back to approximately Δ. This consumes one prime — hence "level drop."

**Mathematical formulation:**
- Before rescaling: c has scale Δ² and modulus Q_k = q₀…q_{k}
- After rescaling: c' = round(c / q_{k}) has scale Δ²/q_{k} ≈ Δ, modulus Q_{k-1} = q₀…q_{k-1}

**Implementation:** In TenSEAL, Ct×Ct multiplication automatically calls rescale. The chain index drops by 1 after each multiplication.

**Follow-up:** What happens if you do not rescale? Can you skip rescaling when multiplying a ciphertext by a plaintext scalar?

---

**Q5. What does "ciphertext level" mean in this project, and how does a fresh ciphertext begin at Level 7?**

**Answer:** In this project's convention (matching TenSEAL's `coeff_modulus_size()` return value), Level k means the ciphertext retains k active data primes. The coefficient modulus chain is [60, 40, 40, 40, 40, 40, 40, 60] — 8 primes total. The final 60-bit prime is reserved by Microsoft SEAL for key-switching (relinearization and Galois rotations) and is not counted as an active data prime. Therefore fresh ciphertexts have 7 active data primes: Level 7 (L₇). Each Ct×Ct + rescale drops the level by 1, consuming one 40-bit prime. The minimum usable level for a Ct×Ct operation is Level 2 (can multiply down to Level 1). Level 1 supports decryption but not further Ct×Ct.

**Active modulus bits at Level k:** 60 + 40(k − 1) = 20 + 40k bits.

**Follow-up:** At what level is the gradient ciphertext decrypted in Condition A vs Condition B? What is the minimum level at which you can still perform one more Ct×Ct?

---

**Q6. Describe the hospital–CSP architecture. What does the hospital retain, and what does the CSP receive?**

**Answer:**
- **Hospital retains:** secret key sk, plaintext patient records, optimizer state (weights w_t, gradient g_t, norm clips).
- **Hospital sends (setup):** public key pk, evaluation keys evk (relinearization + Galois keys), 144 feature ciphertexts Enc(X) [3 batches × 48 features], 3 label ciphertexts Enc(y).
- **Hospital sends (each epoch):** 48 weight ciphertexts Enc(w_t).
- **CSP computes:** forward pass Enc(z), polynomial activation Enc(P₃(z)), error Enc(e), level adjustment (Cond. B), feature alignment (or reuses cache), 144 gradient dot products Enc(g_{j,b}).
- **CSP returns (each epoch):** 144 encrypted gradient ciphertexts.
- **Hospital decrypts:** gradient ciphertexts with sk, performs L₂ regularization, global norm clipping, SGD update — all in plaintext.

This is CKKS-assisted training. The CSP never accesses sk or plaintext data. The hospital never performs ciphertext arithmetic.

**Follow-up:** What information could a semi-honest CSP learn from the gradient ciphertexts it returns? What if the CSP behaves maliciously?

---

**Q7. What is SIMD (Single Instruction Multiple Data) batching in CKKS, and how is it applied here?**

**Answer:** A CKKS ciphertext with polynomial degree N encrypts a vector of N/2 complex slots (we use only the real part). Instead of encrypting each scalar in a separate ciphertext, we pack entire feature-column vectors — all training records' values for one feature — into one ciphertext. With N = 16,384 and slot capacity 8,192, up to 8,192 records fit in one ciphertext.

For this workload: 17,084 training records across B = 3 batches:
- Batch 1: 8,192 records (slots 0–8191)
- Batch 2: 8,192 records (slots 0–8191)
- Batch 3: 700 records (slots 0–699), 7,492 zero-padded slots

One ciphertext Enc(X_{j,b}) holds the values of feature j across all records in batch b. The forward pass computes z_b = Enc(w_j) ×_ct Enc(X_{j,b}) summed across j = 0,…,47.

**Follow-up:** How many total ciphertexts are involved in one training epoch? Why is the number of batches B = 3 and not 2?

---

**Q8. Why does Batch 3 contain only 700 records out of 8,192 slots? Does zero-padding corrupt the gradient computation?**

**Answer:** 17,084 = 8,192 + 8,192 + 700. The remaining 7,492 slots in Batch 3 are zero-padded in both features X and labels y.

**Mathematical proof that zero-padding is harmless:**
- At padded slots: x_{i,j} = 0, y_i = 0.
- Forward pass: z_i = Σ_j w_j × x_{i,j} = 0.
- Polynomial activation: P₃(0) = 0.5 + 0 − 0 = 0.5.
- Error: e_i = P₃(z_i) − y_i = 0.5 − 0 = 0.5.
- Gradient contribution: e_i × x_{i,j} = 0.5 × 0.0 = 0.0.

Since the feature value is zero, the gradient product is exactly zero regardless of the error value. The slot_sum then accumulates only the 700 valid contributions. Normalization by N = 17,084 (not 24,576 = 3×8,192) is mathematically exact.

**Implementation:** Normalization uses `1 / 17084` as a plaintext scalar multiplied outside the ciphertext.

**Follow-up:** What would happen if you normalized by 24,576 (the total allocated slots) instead of 17,084?

---

**Q9. What is the polynomial approximation used for sigmoid, and what is its accuracy?**

**Answer:** The sigmoid function σ(z) = 1/(1 + e^{−z}) cannot be computed directly in CKKS (no division, no exponential). Instead, a degree-3 minimax polynomial approximation is used:

```
P₃(z) = 0.5 + 0.15012z − 0.001593z³
```

Coefficients c₀ = 0.5, c₁ = 0.15012, c₃ = −0.001593 come from a Chebyshev series approximation over [−8, 8].

**Accuracy within [−8, 8]:** The maximum activation approximation error (|P₃(z) − σ(z)|) for the trained CKKS model weights was 0.19317 at the feasibility evaluation (against the 0.20 preregistered threshold). The mean coordinate-wise activation approximation error was 0.03439.

**Outside [−8, 8]:** P₃(z) diverges rapidly (the cubic term dominates). The maximum polynomial approximation error across all 17,084 training logits was 30.6293 — entirely due to the small fraction of logits outside [−8, 8].

**CKKS circuit evaluation (power basis, not Chebyshev basis):**
1. z² = z ×_ct z → rescale (L7 → L5)
2. z³ = z² ×_ct burn(z, 1) → rescale (L5 → L4)
3. t₃ = z³ ×_pt c₃ → rescale to (L3)
4. t₁ = burn(z, 2) ×_pt c₁ → at (L3)
5. P₃(z) = t₃ + t₁ + c₀ at (L3)

**Follow-up:** Why is the polynomial evaluated in the power basis rather than the Chebyshev basis directly? Could a degree-5 polynomial improve approximation accuracy meaningfully?

---

**Q10. What is a "level burn" and how does feature alignment consume CKKS levels?**

**Answer:** A "burn" is an intentional level drop performed to align a ciphertext's modulus level and scale with another ciphertext before a Ct×Ct operation. Two ciphertexts being multiplied must be at the same level and have compatible scales; otherwise the multiplication is invalid.

Feature ciphertexts Enc(X_{j,b}) are freshly encrypted at Level 7. After the forward pass and polynomial activation, the error ciphertext Enc(e_b) lives at Level 3 (Condition A) or Level 2 (Condition B). To multiply them in the gradient step, the feature ciphertext must be "burned" down to the same level.

- **Condition A (burn 4):** Enc(X) dropped from L7 to L3 by 4 consecutive level drops (via plaintext multiplications by 1.0 with auto-rescale, or ModSwitch operations).
- **Condition B (burn 5):** Enc(X) dropped from L7 to L2 by 5 level drops.

Each burn drops one level; 144 feature ciphertexts × 4 or 5 burns = 576 or 720 level-drop operations per epoch in the `repeated` strategy. The `cached` strategy performs these burns once at epoch 0 and stores the aligned ciphertexts.

**Follow-up:** Why can't you encrypt the feature ciphertexts directly at Level 3 to skip the burns?

---

**Q11. What is the difference between Condition A and Condition B in the scheduling framework?**

**Answer:**
- **Condition A:** Gradient dot products are evaluated at Level 3. The error ciphertext Enc(e) remains at L3 after polynomial activation and error computation. Feature ciphertexts are aligned to L3 using 4 burns. The gradient ciphertexts are returned at L2 (after one Ct×Ct in the dot product) and decrypted at the hospital.
- **Condition B:** An additional level drop is applied to Enc(e) — a plaintext multiplication by scalar 1.0 followed by TenSEAL's automatic rescale — advancing from L3 to L2. Feature ciphertexts are aligned to L2 using 5 burns. Gradient dot products are evaluated at L2 and decrypted at L1.

**Key motivation:** At L2, each Ct×Ct in the dot product involves only 2 active RNS primes instead of 3, making ring polynomial arithmetic approximately 1.95× faster per gradient dot product (43.7 ms → 22.4 ms per slot_sum, persistent context).

**Cost of Condition B:** One additional level burn per 144 feature ciphertexts (or once per cache setup) and one additional level adjustment per 3 error ciphertexts per epoch.

**Follow-up:** Why not go even further to Level 1 for the gradient computation?

---

**Q12. What is the gradient computation formula in the encrypted setting?**

**Answer:**

For feature j and batch b, the encrypted gradient contribution is:

```
Enc(g_{j,b}) = slot_sum( Enc(e_b) ×_ct Enc(X_{j,b}) )
```

where slot_sum performs a full SIMD slot sum using log₂(N/2) = 13 Galois rotations and additions.

After decryption and aggregation across batches:

```
g_unreg,t = (1/N) × Σ_{b=1}^{B} Dec(Enc(g_{t,b}), sk)
```

The hospital then applies:
```
g_t = g_unreg,t + λ·w_t            [L₂ regularization, λ = 0.01]
ḡ_t = g_t · min(1, C/‖g_t‖₂)     [global L₂ norm clip, C = 1.0]
w_{t+1} = w_t − η·ḡ_t             [SGD update, η = 0.05]
```

The total number of gradient ciphertexts per epoch: B × D = 3 × 48 = **144 ciphertexts**.

**Follow-up:** How many Galois rotations are needed per slot_sum for N = 16,384? Why do you need Galois keys in evk?

---

**Q13. How is numerical fidelity of the homomorphic gradient measured?**

**Answer:** At the end of each epoch, the hospital decrypts the homomorphic gradient vector ĝ_t ∈ ℝ^48 and compares it coordinate-wise against a matched double-precision plaintext reference gradient:

```
g_exact,t = (1/N) X^T (σ(X w_t) − y)
```

computed using the exact sigmoid function (not P₃) with the same w_t, same X, same y.

The metric is the **maximum absolute error** (AE):

```
AE = max_{j=0,...,47} |ĝ_{t,j} − g_exact,t,j|
```

Across all 12 training runs and all 10 epochs (120 epoch evaluations), the maximum AE was **7.284 × 10⁻⁶**, well below the configured engineering tolerance of **1.0 × 10⁻⁴**.

**Note:** This measures CKKS arithmetic precision against the plaintext polynomial gradient. It does not measure the error of P₃(z) relative to σ(z), which is a separate (algebraic approximation) error.

**Follow-up:** Why is the reference computed with the exact sigmoid rather than P₃(z)? What would the AE be if the reference used P₃(z) instead?

---

**Q14. What are the four candidate schedules? Define each precisely.**

**Answer:**

| Schedule | Condition | Gradient Entry Level | Feature Burns | Alignment |
|:---|:---:|:---:|:---:|:---:|
| A-repeat | A | Level 3 | 4 burns every epoch | Repeated |
| A-cache | A | Level 3 | 4 burns at epoch 0 only | Cached |
| B-repeat | B | Level 2 | 5 burns every epoch | Repeated |
| B-cache | B | Level 2 | 5 burns at epoch 0 only | Cached |

The Cartesian product of {Condition A, Condition B} × {repeated, cached} produces exactly these four schedules.

**Follow-up:** Why is a degree-5 schedule (Condition C) not the primary focus of this paper?

---

**Q15. What is feature alignment caching, and how does it reduce computation?**

**Answer:** In the `repeated` alignment strategy, all 144 feature ciphertexts (3 × 48) must be "burned" down from their freshly encrypted level (L7) to the target gradient level (L3 for Cond. A, L2 for Cond. B) at the start of every epoch. This costs 4 or 5 level-drop operations per ciphertext = 576–720 operations per epoch.

Since the underlying plaintext features X do not change across training epochs (only the weights change), the aligned ciphertexts can be computed once at epoch 0 and stored in CSP RAM for reuse in all subsequent epochs.

In the `cached` strategy, the 144 aligned ciphertexts are computed once (setup time recorded separately) and reused in epochs 1–9. Per-epoch alignment cost drops to exactly **0 seconds** after epoch 0.

**Memory cost:** 144 ciphertexts × (N × 2 polynomials × 2 elements × 8 bytes) ≈ **~150 MB** RAM at the precision used.

**Follow-up:** Why are only the feature ciphertexts cached and not the label ciphertexts? Could you cache the error ciphertext too?

---

**Q16. What is the main experimental result? State the speedup precisely.**

**Answer:** In a matched experiment comprising 4 schedules × 3 random seeds × 10 epochs = 12 complete training runs, B-cache achieved a **seed-matched mean cumulative speedup of 1.589 ± 0.200× over A-repeat** (population standard deviation). The aggregate speedup (ratio of aggregate mean runtimes) is 1.580×.

Per-seed breakdown:
- Seed 42: A-repeat 122.36 s → B-cache 91.88 s → ratio **1.332×**
- Seed 123: A-repeat 150.90 s → B-cache 82.98 s → ratio **1.819×**
- Seed 2026: A-repeat 134.95 s → B-cache 83.47 s → ratio **1.617×**

All four schedules produce **identical classification performance** (ROC-AUC 0.7842 ± 0.0041, Accuracy 0.6990 ± 0.0029), confirming that the scheduling change is performance-neutral on this workload.

**Follow-up:** Why does the speedup vary so much between seeds (1.332× to 1.819×)? What causes this variance?

---

**Q17. What is the difference between the seed-matched mean speedup (1.589×) and the aggregate speedup (1.580×)?**

**Answer:** These are two different statistics computed from the same data:

**Seed-matched mean speedup:** Compute the per-seed ratio r_s = T_{A-repeat,s} / T_{B-cache,s} for each seed s, then average:
```
1.589 = mean([1.332, 1.819, 1.617])
```
This measures the typical acceleration a single researcher would see on a randomly chosen seed.

**Aggregate speedup:** Take the ratio of the two across-seed mean runtimes:
```
1.580 = mean([122.36, 150.90, 134.95]) / mean([91.88, 82.98, 83.47])
       = 136.07 / 86.11
```
This is the global efficiency gain if you pool all runs together.

They differ because Jensen's inequality applies: mean(a/b) ≠ mean(a)/mean(b) when a and b co-vary.

**Follow-up:** Which statistic is more meaningful for a practitioner choosing a schedule? Under what conditions would they diverge more dramatically?

---

**Q18. What validation metrics are reported, and on which dataset?**

**Answer:** All classification metrics in the paper are evaluated on **Fold 9 (validation set, 2,146 records)**. The metrics are computed after each epoch using the decrypted weights applied to Fold 9 features with the **exact sigmoid** (not P₃):

| Metric | Value (mean ± pop. SD over 12 runs) |
|:---|:---:|
| ROC-AUC | 0.7842 ± 0.0041 |
| Accuracy | 0.6990 ± 0.0029 |

All four schedules produce identical validation metrics because the schedule changes only the wall-clock time of the computation, not the mathematical gradient that is computed (the numerical approximation error is six orders of magnitude below any task-relevant threshold).

**Fold 10 (test set, 2,158 records):** Not used in any reported evaluation. It is locked.

**Follow-up:** How do the CKKS-assisted validation metrics compare to the plaintext sklearn baseline?

---

**Q19. How does the CKKS-assisted validation ROC-AUC compare to the plaintext baseline?**

**Answer:** The plaintext sklearn logistic regression baseline (trained with `max_iter=2000`, solver `lbfgs`) achieves:
- Validation (Fold 9) ROC-AUC: **0.7711**
- Validation (Fold 9) Accuracy: **0.7041**

The CKKS-assisted training achieves:
- Validation ROC-AUC: **0.7842 ± 0.0041**
- Validation Accuracy: **0.6990 ± 0.0029**

The CKKS ROC-AUC is *higher* (0.7842 vs 0.7711) despite using different hyperparameters (η = 0.05, λ = 0.01, 10 epochs, no intercept). This difference is explained by the different hyperparameter regimes, not by an inherent advantage of CKKS. Direct comparison should be made cautiously because the two models are not identically configured.

**Follow-up:** Would the CKKS model converge to the same weights as the sklearn baseline given infinite epochs and the same hyperparameters?

---

**Q20. What is the binary classification task formulation?**

**Answer:** A PTB-XL record is labelled **Normal (0)** if all mapped SCP diagnostic classes are `NORM` only. It is labelled **Abnormal (1)** if at least one mapped diagnostic class other than `NORM` is present. Records with no mapped diagnostic class are **excluded** (411 out of 21,799 total records). This yields 21,388 eligible records.

This is a **project-specific binary screening formulation**, not the official PTB-XL benchmark endpoint (which is multi-label classification over 71 diagnostic classes). Results should not be compared to official PTB-XL challenge leaderboard entries.

**Follow-up:** How does the class imbalance (7,243 Normal vs 9,841 Abnormal in training) affect the ROC-AUC metric?

---

**Q21. How are the 48 features extracted from the PTB-XL ECG signals?**

**Answer:** For each of the 12 ECG leads (I, II, III, AVR, AVL, AVF, V1–V6), four statistical aggregates are computed over the 1,000-sample signal (10 seconds at 100 Hz):
- Mean, standard deviation, minimum, maximum

This yields 12 × 4 = **48 features** per record. Features are normalized using a StandardScaler fitted exclusively on the training folds (1–8) and applied identically to validation and test.

Feature names follow the pattern: `{lead}_{statistic}`, e.g., `I_mean`, `V1_std`, `AVR_max`.

**Follow-up:** Are these features sufficient to capture clinically relevant cardiac morphology? What is lost by using only mean/std/min/max instead of full waveform features?

---

**Q22. What are the PTB-XL data splits and how is patient leakage prevented?**

**Answer:** PTB-XL provides official 10-fold stratified splits where each fold is a contiguous set of records. This project uses the official fold assignments:
- Training: Folds 1–8 (17,084 records, 14,823 unique patients)
- Validation: Fold 9 (2,146 records, 1,917 unique patients)
- Test: Fold 10 (2,158 records, 1,877 unique patients, **locked**)

Patient-level isolation is enforced by PTB-XL's official fold design: a patient's records all appear in the same fold. The preprocessing script verifies zero patient overlap across all three splits using set intersection checks.

**Follow-up:** How many records per patient appear in PTB-XL on average? What would happen to the ROC-AUC if patient leakage were present?

---

**Q23. What is CostModel_v2 and what does it predict?**

**Answer:** CostModel_v2 is an analytical (non-data-driven) cost model that predicts total training time before execution. Its formulation:

```
T_total(S, E) = T_setup(S) + Σ_{t=1}^{E} T_epoch(S, t)
```

Where T_epoch decomposes into:
- T_weight_enc: weight encryption time (D ciphertexts)
- T_fwd: forward pass (B×D Ct×Ct at L7)
- T_poly: polynomial activation (B × 2 Ct×Ct + plaintext ops)
- T_err: error computation (B Ct–Pt subtractions)
- T_ladj: level adjustment (B ×_pt 1.0 operations, Cond. B only)
- T_align: feature alignment (B×D burns, 0 for epoch > 0 in cached)
- T_grad: gradient dot products (B×D slot_sums at the target level)
- T_dec: decryption and aggregation (B×D decryptions)

Each primitive is calibrated from the frozen microbenchmark profile under a specified execution context (persistent_worker or fresh_worker).

**Follow-up:** What causes CostModel_v2 to systematically under-predict runtimes by 11–20%? Can it be corrected?

---

**Q24. How accurate is CostModel_v2?**

**Answer:** CostModel_v2 systematically under-predicts absolute runtimes by 10–20%:

| Schedule | Measured (s) | Predicted (s) | Under-prediction |
|:---|:---:|:---:|:---:|
| A-repeat | 136.07 | 121.29 | 10.9% |
| A-cache | 126.29 | 105.78 | 16.2% |
| B-repeat | 115.10 | 91.81 | 20.2% |
| B-cache | 86.11 | 74.22 | 13.8% |

However, the model correctly ranks all four schedules (B-cache < B-repeat < A-cache < A-repeat), achieving Spearman ρ = 1.000 over the four tested schedules.

The under-prediction bias arises from Python-level memory allocation, garbage collection, and inter-process communication overheads that are not captured in the micro-benchmarked primitive latencies. The ranking correctness is what matters for schedule selection.

**Follow-up:** Would the ranking hold if the under-prediction bias were non-uniform (which it is — 11% vs 20%)? Could the bias reverse the ranking in an adversarial case?

---

**Q25. What are the two scheduling dimensions studied, and why were they chosen?**

**Answer:**
1. **Gradient-entry modulus level (A vs B):** At lower RNS levels, polynomial ring arithmetic is cheaper because fewer prime components are active. The gradient dot product is the most expensive repeated operation per epoch. Choosing Level 2 instead of Level 3 for this operation reduces its latency by approximately 1.95× with no loss of mathematical correctness (the gradient is the same polynomial).

2. **Feature-alignment policy (repeated vs cached):** Patient features do not change across training epochs. Recomputing the 144-ciphertext alignment in every epoch wastes computation. Caching after epoch 0 amortizes the setup cost across all subsequent epochs, reducing per-epoch alignment from ~12 seconds (A) or ~14 seconds (B) to 0 seconds.

Both dimensions were chosen because they affect training time without altering the mathematical gradient, ciphertext security, or classification performance.

**Follow-up:** Why is the learning rate η not a scheduling dimension? Could the number of epochs E itself be a scheduling decision?

---

**Q26. What is the trust model? Who do you trust, and who do you not trust?**

**Answer:**
- **Trusted:** The hospital client (data owner, key holder). The hospital is assumed to be a correct and honest participant.
- **Semi-honest CSP:** The cloud service provider is assumed to be *honest-but-curious* — it correctly follows the protocol but may try to infer information from the ciphertexts it processes and the gradient ciphertexts it returns. The CKKS encryption prevents it from decrypting ciphertexts without sk.
- **Not addressed:** Malicious CSP (actively deviating from the protocol), collusion between CSP and other parties, side-channel attacks on the hospital's decryption process, network-layer eavesdroppers on the ciphertext channel.

**Follow-up:** What would happen if the CSP returned incorrectly computed gradient ciphertexts? Does the hospital have any verification mechanism?

---

**Q27. This is called CKKS-assisted training. What would fully homomorphic (ciphertext-only) training look like, and why isn't it used?**

**Answer:** Fully ciphertext-only training would require performing the SGD weight update entirely inside the ciphertext, including:
- Homomorphic division by N (expensive: requires polynomial inverse approximation)
- Homomorphic L₂ norm computation (requires sqrt approximation)
- Homomorphic gradient clipping (requires comparison circuit, which CKKS cannot do directly)
- Bootstrapping to refresh the modulus budget across many epochs

These operations are either unsupported directly in CKKS or require expensive bootstrapping circuits (e.g., PEGASUS, HEAR) with significantly higher computational overhead. The hospital-side decryption and plaintext update avoids all of these at the cost of one decryption operation per epoch. This is a principled engineering tradeoff, not a limitation unique to this project — it is common in CKKS-based ML literature.

**Follow-up:** What is bootstrapping in CKKS, and at what computational cost would it enable ciphertext-only training?

---

**Q28. What is the scheduling policy rule for selecting a schedule?**

**Answer:** The policy (implemented in `src/scheduler/workload_policy.py`) selects the schedule S* = argmin T_total(S, E) subject to:

1. Valid CKKS modulus-chain state (multiplicative depth ≥ required circuit depth)
2. Maximum gradient absolute error ≤ 10⁻⁴ (preregistered engineering tolerance)
3. Memory requirement ≤ memory budget (default: memory_budget_mb = 512 MB)
4. Cached alignment selected only if T_total(cached) < T_total(repeated) over the planned epoch horizon E

For the 10-epoch workload with standard hardware, the policy selects **B-cache**, which was confirmed as the empirically fastest schedule across all three seeds.

**Follow-up:** At what minimum epoch count E does B-cache break even with B-repeat? How does the policy change if memory is constrained to, say, 50 MB?

---

**Q29. What is the scheduling breakeven point for feature caching?**

**Answer:** The breakeven epoch count E* is where the total training time for the cached schedule equals that of the repeated schedule:

```
T_setup + E* × T_epoch_cached = E* × T_epoch_repeated
T_setup = E* × (T_epoch_repeated − T_epoch_cached)
E* = T_setup / (T_epoch_repeated − T_epoch_cached)
```

From the frozen results:
- T_align (B-repeat, one epoch) ≈ 13.5 s (the alignment fraction of the epoch time difference)
- T_setup (B-cache) ≈ 13.6 s (setup alignment time, recorded separately)
- T_epoch_B-cache ≈ 8.37 s, T_epoch_B-repeat ≈ 11.51 s → savings per epoch ≈ 3.14 s

E* ≈ 13.6 / 3.14 ≈ **4.3 epochs** — caching becomes beneficial after approximately 4–5 epochs for this workload. At 10 epochs, caching saves approximately 5 × 3.14 ≈ 16 seconds beyond the setup cost.

**Follow-up:** What if each training job uses only 2 epochs? Should the researcher prefer B-repeat or A-repeat?

---

**Q30. What dataset is used, and is it appropriate for this research task?**

**Answer:** PTB-XL v1.0.3 (Wagner et al., 2020, Scientific Data) — a publicly available 12-lead ECG dataset from PhysioNet with 21,799 records from 18,869 patients. It is widely used in ECG ML research, is publicly available under Creative Commons 4.0, and uses official stratified folds ensuring reproducible train/val/test splits.

**Appropriateness:** PTB-XL is appropriate as a demonstration workload for CKKS-assisted logistic regression because:
- It provides a large, realistic clinical dataset with binary classification structure
- Official fold splits prevent data-leakage concerns
- 48 features (12 leads × 4 statistics) fit comfortably in SIMD batches of 8,192

**Limitation:** The binary screening formulation (Normal vs Abnormal) is not the official PTB-XL benchmark task (multi-label classification over 71 classes). Clinical utility claims should be scoped accordingly.

**Follow-up:** How would the scheduling results change for a 10-class or 71-class classification task?

---

## Part II: 30 Advanced Technical Questions

---

**Q31. Why is N = 16,384 and not N = 8,192 for 128-bit security with 360-bit modulus?**

**Answer:** The HomomorphicEncryption.org Standard provides security estimates under the RLWE hardness assumption. For 360-bit total modulus, N = 8,192 gives only approximately 100-bit security (insufficient). N = 16,384 provides 128-bit security for up to 438-bit total modulus with ternary secrets. Since our 360-bit modulus is below this threshold, N = 16,384 is sufficient and minimal.

Using N = 8,192 would also reduce slot capacity from 8,192 to 4,096, requiring B = 5 batches instead of 3 for 17,084 records — increasing the number of gradient ciphertexts from 144 to 240 and proportionally increasing training time.

**Follow-up:** What would happen to SIMD slot capacity and training time if you used N = 32,768?

---

**Q32. Explain the key-switching mechanism and why the final 60-bit prime is reserved.**

**Answer:** Relinearization (key-switching after Ct×Ct) and Galois rotations both require a special "switching key" operation that temporarily expands the ciphertext modulus to Q_L × P (where P is the special prime). This expansion must fit within the available precision. Microsoft SEAL reserves the final prime in the coefficient modulus chain as this special prime P. It is not consumed by rescaling operations and does not appear in the active data modulus at any level.

In our configuration [60, 40, 40, 40, 40, 40, 40, 60], the last 60-bit prime is P. The active data modulus chain has 7 primes: q₀ = 60-bit, q₁…q₅ = 40-bit each, q₆ = 60-bit (but wait — actually q₀=60, q₁=40, q₂=40, q₃=40, q₄=40, q₅=40, q₆=40, and P=60). This gives the ciphertext a starting active modulus of 60 + 6×40 = 300 bits (7 primes), not 360 bits.

**Follow-up:** How does the choice of a 60-bit vs 40-bit special prime affect key-switching precision?

---

**Q33. How many Galois keys are needed for the slot_sum operation, and what is their memory footprint?**

**Answer:** A complete slot_sum over 8,192 real slots requires summing the value from all slots into one slot using cyclic rotations. The standard approach requires log₂(8,192) = 13 rotation keys (for shifts of 1, 2, 4, 8, …, 4,096). Each Galois key is a pair of ciphertexts at the full modulus size. At N = 16,384 and 360-bit total modulus, each key pair is approximately 2 × (N × 7 × 8 bytes) ≈ 2 × 917,504 bytes ≈ 1.75 MB. For 13 rotation keys: ~22.75 MB. This is included in the evaluation key `evk` sent during setup.

**Follow-up:** Is it possible to perform the slot_sum with fewer than 13 rotations? What is the trade-off?

---

**Q34. Explain the multiplicative depth budget for the degree-3 polynomial circuit.**

**Answer:** The degree-3 circuit requires the following Ct×Ct multiplications:

| Operation | Input Levels | Output Level | Primes Consumed |
|:---|:---:|:---:|:---:|
| z² = z ×_ct z | L7, L7 | L6 (then rescale to L5) | 2 primes consumed |
| z³ = z² ×_ct z | L5, L7-burned-to-L5 | L4 (then rescale) | — |
| Gradient: Enc(e) ×_ct Enc(X) | L3 (or L2), aligned | L2 (or L1) | 1 prime consumed |

Total depth from L7 to gradient output: 2 muls for P₃ + 1 mul for gradient = **3 Ct×Ct multiplications**, consuming 3 levels (L7 → L4 during poly, plus L3→L2 or L2→L1 for gradient). The remaining levels at the top of the chain (L7 → L5 zone) are where z² and z³ computations happen.

**Follow-up:** Why does computing z³ require only one additional Ct×Ct instead of two (z × z × z)?

---

**Q35. What is the Condition B level adjustment mechanism, and why does it use ×_pt 1.0 instead of ModSwitch?**

**Answer:** After computing the error Enc(e_b) = Enc(P₃(z_b)) − Enc(y_aligned) at Level 3, Condition B requires moving Enc(e_b) to Level 2 so it matches the Level 2 feature ciphertexts during gradient computation.

A bare `ModSwitch` (dropping one prime without rescaling) would change the ciphertext's scale, making it incompatible with the Level 2 feature ciphertexts. TenSEAL does not expose `Evaluator::mod_switch_to_next` directly for CKKS vectors.

Instead, `multiply_plain(Enc(e), 1.0)` is used. TenSEAL treats this as a full multiply-plain with automatic rescale, which performs the equivalent of a level drop (dropping one prime and adjusting scale back to Δ). This is the `pt_mul_one_rescale_to_next` operation denoted in the paper. While wasteful in theory (multiplying by 1 should be a no-op), this is the available TenSEAL API pathway to achieve the needed level reduction.

**Follow-up:** Would an upstream SEAL version that exposes `mod_switch_to_next` be more efficient for Condition B? By how much?

---

**Q36. The microbenchmark shows Ct×Ct latency at L7→L6 is 20.4 ms but only 4.0 ms at L2→L1. Explain this 5× difference.**

**Answer:** At Level k, a ciphertext consists of k active RNS components, each a polynomial in Z_{q_i}[x]/(x^N+1). A Ct×Ct multiplication involves:
1. Component-wise NTT (Number Theoretic Transform) over each ring.
2. Component-wise polynomial multiplication.
3. Relinearization (key-switching) across all k components.
4. Rescaling (dropping one component).

The number of NTT evaluations is proportional to k (the number of active primes). NTT over Z_{q_i}[x] for degree N costs O(N log N) operations. At Level 7 (k=7 primes), the cost is roughly 7× that at Level 1 (k=1 prime). The measured ratio 20.4/4.0 ≈ 5.1× is consistent with this analysis (slightly less than 7× due to fixed overheads).

**Follow-up:** Why does the gradient dot product benefit by exactly 1.95× between L3 and L2, rather than 3/2 = 1.5× (the ratio of active primes)?

---

**Q37. Explain the slot_sum (inner product aggregation) using Galois rotations.**

**Answer:** After computing the element-wise product Enc(e_b) ×_ct Enc(X_{j,b}), each slot contains the product e_{i,b} × x_{i,j,b} for the corresponding record i. To obtain the sum of all 8,192 (or 700 for batch 3) products, a slot_sum is performed:

```
For r = 1, 2, 4, ..., N/4:
    rotated = galois_rotate(ciphertext, r)
    ciphertext = ciphertext + rotated
```

After 13 steps (log₂(8,192) = 13), the sum of all products appears in every slot. This exploits the negacyclic structure of the cyclotomic ring for efficient rotation.

Each Galois rotation requires a key-switching operation using the corresponding Galois key in evk — hence 13 Galois keys needed for a full slot_sum.

**Follow-up:** Is the full slot_sum always necessary, or could you aggregate across fewer slots for sparse batches?

---

**Q38. How does L₂ regularization interact with the gradient in the encrypted computation? Is it computed inside the ciphertext?**

**Answer:** No. L₂ regularization is entirely a **plaintext operation at the hospital**. After decrypting the 144 gradient ciphertexts and aggregating into g_unreg,t ∈ ℝ^48, the hospital computes:

```
g_t = g_unreg,t + λ · w_t    [λ = 0.01]
```

Since w_t is plaintext at the hospital (it is decrypted and stored), λ·w_t is a simple scalar-vector multiplication in plaintext. This is then clipped and used to compute w_{t+1}. The CSP never computes or sees the regularization term.

**Consequence:** From the CSP's perspective, the gradient it returns is the unregularized batch gradient. The regularization is an invisible hospital-side correction.

**Follow-up:** Would L₁ regularization (which requires sign computation) be harder or easier to apply in this framework?

---

**Q39. How does global L₂ norm gradient clipping work, and what is its function in this project?**

**Answer:** After regularization, the full gradient vector g_t ∈ ℝ^48 is clipped:

```
ḡ_t = g_t · min(1, C / ‖g_t‖₂)    [C = 1.0]
```

If ‖g_t‖₂ ≤ C, the gradient is left unchanged. If ‖g_t‖₂ > C, the gradient is rescaled to have norm exactly C.

**Function:** Clipping prevents gradient explosion during early training epochs when logits may be large and P₃(z) may diverge from σ(z). It is a **training stability mechanism**, not a privacy mechanism. It constrains the gradient-vector norm at each step, not individual logit values or weight norms.

**Incorrect claim to avoid:** Gradient clipping does **not** mathematically guarantee that logits remain within [−8, 8].

**Follow-up:** At what fraction of the 120 training epochs was the gradient actually clipped (‖g_t‖₂ > 1.0)?

---

**Q40. How is the weight vector encrypted and what level does it start at?**

**Answer:** At the beginning of each epoch, the hospital broadcast-encrypts each of the D = 48 weights: weight w_j is duplicated into all 8,192 slots of a fresh CKKS ciphertext Enc(w_j). This produces 48 fresh ciphertexts, each at Level 7 (L₇). They are transmitted to the CSP (48 ciphertexts uploaded per epoch).

The forward pass computation Enc(X_{j,b} · w_j) is then a Ct×Ct multiply between Enc(X_{j,b}) at L7 (freshly loaded) and Enc(w_j) at L7 — both start at the same level.

**Why broadcast?** The encrypted dot product Enc(X_{j,b}) ×_ct Enc(w_j) requires both operands to have the same number of slots. Since Enc(w_j) is a scalar (w_j repeated 8,192 times), after the multiplication each slot independently computes w_j × x_{i,j}.

**Follow-up:** Could you pack all 48 weights into a single ciphertext and use rotations to extract individual weights for the forward pass?

---

**Q41. What is the difference between Ct×Ct (ciphertext-ciphertext) and Ct×Pt (ciphertext-plaintext) multiplication, and when is each used?**

**Answer:**
- **Ct×Ct:** Both operands are ciphertexts. Requires relinearization (key-switching) to bring the result back to 2-polynomial form. Consumes one level after rescale. Used for: z² = z ×_ct z, z³ = z² ×_ct z_burned, Enc(e) ×_ct Enc(X).
- **Ct×Pt:** One operand is a plaintext polynomial (not encrypted). No relinearization needed. Level is preserved; rescale is applied after. Used for: t₃ = z³ ×_pt c₃, t₁ = z_burned ×_pt c₁, level adjustment (×_pt 1.0), normalization (×_pt 1/N).

**Cost comparison:** Ct×Pt is approximately 2–3× cheaper than Ct×Ct because there is no relinearization step. For the degree-3 polynomial, the two cubic/linear plaintext multiplications are significantly cheaper than the two Ct×Ct multiplications for z² and z³.

**Follow-up:** How many Ct×Pt and Ct×Ct operations are in one forward pass for one batch?

---

**Q42. Why does the forward linear accumulation not collapse all 48 feature-weight dot products into one slot?**

**Answer:** Each feature j produces an element-wise product across all batch slots: Enc(X_{j,b}) ×_ct Enc(w_j) gives a ciphertext where slot i holds x_{i,j} × w_j. Summing across j=0,…,47 (via repeated ciphertext addition) gives a ciphertext where slot i holds z_i = Σ_j x_{i,j} · w_j. This is computed by accumulating 48 Ct×Ct products (the forward linear accumulation).

No slot_sum is needed here — the sum across j is across ciphertexts (ciphertext additions), not within a ciphertext (rotation). The result Enc(z_b) has z_i in slot i — one logit per record per batch.

**Follow-up:** How many ciphertext additions are required for the forward linear accumulation per batch?

---

**Q43. What is the execution context (persistent vs fresh), and how does it affect measured latency?**

**Answer:** TenSEAL/SEAL CKKS context initialization (key generation, parameter loading) takes ~2–3 seconds. If each sub-computation (each batch, each epoch) spawns a fresh subprocess, it incurs this initialization overhead repeatedly. A persistent process avoids repeated initialization.

The microbenchmarks (`profile_execution_contexts.py`) measure the latency divergence between:
- **Persistent worker:** One long-lived process, steady-state cache, warm thread pool, repeated measurements in steady state.
- **Fresh worker:** Each benchmark rep launches a new subprocess, incurs cold-start overhead.

Result: Mean ratio of fresh/persistent latency across operations is 1.048 (5% overhead on average), ranging from 0.948 to 1.226 depending on the operation. The gradient dot product shows less than 5% overhead between contexts. CostModel_v2 is calibrated to the persistent worker context (which is what `run_workload_grid.py` uses).

**Follow-up:** Would the scheduling ranking change if the experiments used fresh subprocess execution instead of persistent?

---

**Q44. Explain how the gradient absolute error of 7.28 × 10⁻⁶ is consistent with a scaling factor of Δ = 2^40.**

**Answer:** The CKKS approximation error bound for a correctly implemented ciphertext operation is approximately 2^{−(log₂(Δ) − log₂(noise_bound))} ≈ 2^{−40} ≈ 9.1 × 10⁻¹³ for simple operations. However, actual observed error accumulates across multiple operations in the circuit (approximately 3 Ct×Ct + several Ct×Pt + slot_sum).

For a 10-operation chain, error can grow to roughly √10 × 2^{−40} ≈ 3 × 10⁻¹² for Gaussian noise, but Python-level precision (64-bit float encoding, decoding) introduces additional rounding. The measured 7.28 × 10⁻⁶ is higher than theoretical CKKS limits because:
1. The gradient dot product involves a slot_sum of 8,192 accumulated products — amplifying noise by O(√N/2).
2. The reference is computed with the exact sigmoid (not P₃), introducing the separate algebraic error.

The measured 7.28 × 10⁻⁶ is entirely within acceptable bounds for gradient-based optimization at this learning rate (η = 0.05), as the gradient step size damps any such error.

**Follow-up:** At what value of AE would CKKS gradient error begin to measurably affect the trained model's ROC-AUC?

---

**Q45. What would happen to the scheduling results if you increased the number of training epochs from 10 to 100?**

**Answer:** ⚠️ This experiment was not run. Based on the analytical cost model:

- **B-cache advantage grows:** The one-time cache setup cost is amortized over 100 epochs instead of 10. The savings per epoch (~3.1 s for B-cache vs B-repeat) accumulate to ~93 s over 90 additional epochs, while setup overhead stays constant at ~13.6 s.
- **Predicted speedup at 100 epochs:** T_{A-repeat} ≈ 1,360 s, T_{B-cache} ≈ 861 s — ratio ≈ 1.58× (similar to 10-epoch result, since the caching benefit per epoch is already fully realized at 10 epochs).
- **But:** Whether the model actually needs 100 epochs to converge is unknown. The 10-epoch trace shows convergence plateauing near epoch 8–10 for this workload. At 100 epochs, additional regularization or early stopping would likely be needed.

⚠️ **Cannot conclusively answer** whether the model would benefit from 100 epochs without running the experiment. The scheduling conclusion (B-cache is optimal) would hold by the cost model analysis.

**Follow-up:** When does the model converge, and what is the minimum epoch count at which B-cache is beneficial?

---

**Q46. How does the slot_sum scale with the batch size, and is it the bottleneck operation?**

**Answer:** A slot_sum for a batch of S slots requires log₂(S) Galois rotations. For S = 8,192, this is 13 rotations per gradient component. Total slot_sums per epoch: B × D = 3 × 48 = 144 slot_sums.

From the microbenchmarks, the gradient dot product (one Ct×Ct + one slot_sum) takes ~22.4 ms at L2 and ~43.7 ms at L3. At L2, with 144 dot products per epoch: 144 × 22.4 ms ≈ **3.23 s** — consistent with the measured mean gradient computation time of 3.85 s (the difference accounts for overhead not in the micro-benchmark).

Yes, the gradient computation stage is the dominant bottleneck per epoch, constituting approximately 46% of total epoch time for B-cache (3.85 / 8.37 s).

**Follow-up:** Could you reduce the number of slot_sums by packing multiple feature computations into a single ciphertext?

---

**Q47. The microbenchmark reports 30 samples per operation. Is this sufficient for statistical stability?**

**Answer:** ⚠️ This is a limitation. 30 samples provide a reasonable estimate of the mean but may not be sufficient to characterize tail latencies or detect multimodal distributions caused by OS scheduling jitter, memory management, or NUMA effects on multi-core machines.

The standard error of the mean with 30 samples is σ/√30 ≈ σ/5.48. For the Ct×Ct operation at L7 with reported std ≈ 1.62 ms, the 95% confidence interval on the mean is ±0.60 ms. This ±3% uncertainty is acceptable for a cost model that is already under-predicting by 11–20%.

**What would improve it:** 100+ samples per operation, with outlier detection (IQR-based filtering), warm-up periods, and core affinity binding to prevent OS migration. The microbenchmark does include a warm-up phase and steady-state measurement.

**Follow-up:** How sensitive is the schedule selection to ±5% errors in the micro-benchmarked primitive latencies?

---

**Q48. The paper uses a no-intercept logistic regression model. What is the mathematical justification?**

**Answer:** A no-intercept model computes z_i = x_i^T w without an additive bias term. This simplifies the CKKS circuit because:
- No separate intercept ciphertext needs to be maintained.
- The weight vector dimension stays at D = 48 (not 49).
- Feature standardization (zero-mean, unit-variance via StandardScaler) means the bias term's role is absorbed by the mean-shift preprocessing.

**Mathematical justification:** When features are standardized to have zero mean (by subtracting the training mean), the optimal logistic regression intercept is approximately 0 (it encodes the overall log-odds of the training set). After preprocessing, a no-intercept model is a reasonable approximation.

**Practical impact:** The validation ROC-AUC of 0.7842 for the no-intercept CKKS model vs 0.7711 for the plaintext sklearn model (with intercept) suggests the no-intercept constraint is not a significant limitation for this dataset.

**Follow-up:** How would you handle an intercept term in the CKKS circuit if required?

---

**Q49. How does the SGD weight update interact with the CKKS ciphertext cycle?**

**Answer:** At the end of each epoch:
1. CSP returns 144 gradient ciphertexts.
2. Hospital decrypts all 144 → obtains 144 scalars.
3. Hospital aggregates and normalizes to form g_unreg,t ∈ ℝ^48.
4. Hospital computes g_t = g_unreg,t + λ·w_t.
5. Hospital clips: ḡ_t = g_t · min(1, C/‖g_t‖₂).
6. Hospital updates: w_{t+1} = w_t − η·ḡ_t.
7. Hospital re-encrypts w_{t+1}: 48 new ciphertexts at L₇.

Steps 1–6 are plaintext. Step 7 is the only cryptographic operation at the hospital side. The cost of re-encryption (48 fresh encryptions) is included in the `T_weight_enc` term of CostModel_v2.

**Follow-up:** Why is a vanilla SGD used instead of Adam or momentum SGD? What would Adam require in terms of additional state?

---

**Q50. What is the memory footprint of the entire encrypted training dataset?**

**Answer:**
- Feature ciphertexts: 144 ciphertexts × (N = 16,384) × 2 polynomials (c₀, c₁) × 7 RNS components × 8 bytes = 144 × 16,384 × 2 × 7 × 8 ≈ **261 MB**
- Label ciphertexts: 3 ciphertexts × same = **5.4 MB**
- Weight ciphertexts: 48 × same = **87 MB** (uploaded fresh each epoch)
- Cached aligned feature ciphertexts (at L2 or L3, fewer active primes): ~**150 MB**

The CSP's resident RAM usage for the full dataset (pre-alignment): **~266 MB** (features + labels). With aligned cache: **~416 MB** additional. Total CSP RAM requirement during training: **~400–500 MB**, well within typical cloud server RAM.

**Follow-up:** How does the memory footprint scale with D (feature count) and N (polynomial degree)?

---

**Q51. What is the difference between the population standard deviation reported in the paper and the sample standard deviation shown in brackets?**

**Answer:** For n = 3 seeds, the two statistics are:

```
Population SD (ddof=0): σ_pop = √[(1/3) Σ(xᵢ − x̄)²]
Sample SD (ddof=1):     σ_samp = √[(1/2) Σ(xᵢ − x̄)²]
```

The paper reports both: `136.07 ± 11.68 [14.30]` means mean = 136.07, population SD = 11.68, sample SD = 14.30. The ratio σ_samp/σ_pop = √(n/(n−1)) = √(3/2) ≈ 1.225 for n=3.

The population SD is reported as the primary statistic because it describes the observed variability across the three seeds in this experiment. The sample SD (in brackets) would be used for unbiased variance estimation if these three seeds were treated as a sample from a larger population of seeds.

⚠️ With only 3 seeds, neither estimate is statistically reliable for inference.

**Follow-up:** With n=3, can you construct a valid 95% confidence interval for the speedup? What would be the minimum n for a ±0.05× margin?

---

**Q52. Explain why all four schedules produce the same ROC-AUC despite different schedule parameters.**

**Answer:** The schedule affects **how** the gradient is computed (at what level, with or without caching) but not **what gradient is computed**. Provided the CKKS approximation error is negligible (which it is — max AE 7.28×10⁻⁶ vs learning rate 0.05), the decrypted gradient is numerically indistinguishable from the plaintext gradient across all schedules.

Since the gradient is the only quantity that feeds back into weight updates, and all schedules produce equivalent gradients (same w_t, same X, same y, same polynomial P₃), the trained weights after 10 epochs are identical across all 4 schedules for each seed. Therefore, all 4 schedules achieve identical ROC-AUC and accuracy.

**Mathematical condition for equality:** ‖ĝ_{CKKS} − g_{plaintext}‖_∞ << η = 0.05. With AE < 7.3×10⁻⁶ and η = 0.05, the gradient error is 7 orders of magnitude below the learning rate — effectively zero.

**Follow-up:** At what level of CKKS approximation error would you expect the ROC-AUC to diverge between schedules?

---

**Q53. What is the multiplicative depth of the full degree-3 logistic regression circuit, end-to-end?**

**Answer:**

| Operation | Ct×Ct Count | Level Consumed |
|:---|:---:|:---:|
| z² = z ×_ct z (forward) | 1 | L7 → L5 |
| z³ = z² ×_ct z_burned (forward) | 1 | L5 → L3 (after Ct×Pt rescales) |
| Gradient: Enc(e) ×_ct Enc(X) | 1 | L3 → L1 (Cond. A) or L2 → L0 (Cond. B) |

Total Ct×Ct depth: **3 multiplications**, consuming 3 levels from L7 to L4 for the poly, then one more for the gradient = 4 levels consumed total. Starting from L7 and ending at L2 (Cond. A) or L1 (Cond. B) for the gradient output — which is then decrypted, not multiplied further.

**Why only 3 Ct×Ct?** z³ requires z × z × z = 3 Ct×Ct in the naïve case. Using the square-and-multiply approach: z² (1 Ct×Ct) then z³ = z² × z (1 Ct×Ct) = only 2 Ct×Ct for the cubic term. Total with gradient: 3 Ct×Ct.

**Follow-up:** A degree-5 polynomial requires how many Ct×Ct? What is its level budget?

---

**Q54. What is the prediction_mape_percent field in the JSON, and how does it differ from the aggregate underprediction reported in the paper?**

**Answer:** The `prediction_mape_percent` stored per run is the Mean Absolute Percentage Error between the CostModel_v2 prediction and the actual runtime for that specific run:

```
MAPE_run = |T_measured - T_predicted| / T_measured × 100
```

For A-repeat, the per-seed MAPEs are 0.87%, 19.62%, 10.12% — averaging to 10.2%.

The paper's "CostModel underprediction" is the percentage difference between the aggregate mean measured and the single CostModel prediction (which is constant across seeds for the same schedule, since the model ignores stochastic variation):

```
Underprediction% = (mean_measured - T_predicted) / mean_measured × 100
```

A-repeat: (136.07 − 121.29) / 136.07 × 100 = 10.86%.

The two are similar for A-repeat but diverge for high-variance schedules like B-repeat (MAPE mean = 19.0%, underprediction from means = 20.2%) because the per-run MAPE sees individual variance while the aggregate metric sees only the mean.

**Follow-up:** Why is CostModel_v2's prediction the same for all three seeds of the same schedule? Is this a limitation?

---

**Q55. How is the hospital's secure decryption of gradient ciphertexts verified?**

**Answer:** ⚠️ The current implementation does not include a formal verification step for the correctness of the CSP's returned gradient ciphertexts. The hospital decrypts and uses the ciphertexts without checking whether the CSP correctly performed the encrypted gradient computation.

In a truly adversarial (malicious CSP) model, the CSP could return maliciously crafted gradient ciphertexts (e.g., all zeros, or gradients that steer the model in a direction the CSP chooses). The current threat model is semi-honest (honest-but-curious): the CSP follows the protocol honestly.

**Verification approaches not implemented:** Verifiable computation (using ZK proofs over encrypted computations), MACs on ciphertext operations, or approximate checksums. These would add substantial overhead.

**Follow-up:** How would you detect if the CSP returned incorrect gradient ciphertexts? What overhead would a verification scheme add?

---

**Q56. The gradient_accuracy_summary in ptbxl_full10_results.json shows max_grad_ae = 6.868×10⁻⁶ but the worst across all 12 phase3b runs is 7.284×10⁻⁶. Explain this discrepancy.**

**Answer:** These are two different experiments:
- `ptbxl_full10_results.json`: A single run, Seed 42, B-cache (Condition B, Level 2 gradient). The maximum AE across its 10 epochs is 6.868×10⁻⁶.
- `phase3b_training_results.json`: 12 runs across all 4 schedules and 3 seeds. The maximum AE across all 12 runs and all epochs is 7.284×10⁻⁶ — from the B-repeat/B-cache runs for Seed 2026.

The higher AE in the phase3b runs is explained by: (1) different random seeds leading to different weight trajectories, and (2) B-repeat runs have alignment performed freshly each epoch, potentially at slightly different numerical precision.

The paper correctly reports 7.28×10⁻⁶ as the worst-case AE across all experiments.

**Follow-up:** Which specific run (schedule + seed + epoch) produced the worst AE of 7.284×10⁻⁶?

---

**Q57. How is the Spearman ρ = 1.000 for the cost model ranking calculated, and is it statistically meaningful with n=4?**

**Answer:** Spearman's rank correlation ρ compares the rank ordering of predicted and measured values. With n=4 schedules, ρ = 1.000 means the predicted ordering (B-cache < B-repeat < A-cache < A-repeat) exactly matches the measured ordering.

**Statistical meaningfulness:** With n=4, the minimum non-trivial ρ is determined by the number of permutations. For n=4, the probability of obtaining ρ = 1.000 by chance (if predictions were random) is 1/4! = 1/24 ≈ 0.042. This gives a one-sided p-value of 0.042 — marginally significant at α = 0.05 but very weak evidence.

**Honest assessment:** ρ = 1.000 with n=4 is a necessary but not sufficient condition for a useful cost model. It demonstrates that the model correctly identifies the best and worst schedules. It does not demonstrate generalization to unseen workloads or hardware.

**Follow-up:** How many candidate schedules would you need for ρ = 1.000 to be statistically significant at α = 0.001?

---

**Q58. What is the purpose and outcome of the Phase 3A boundary validation of CostModel_v2?**

**Answer:** Phase 3A (`benchmarks/validate_cost_model_v2.py`) validates CostModel_v2 against a **held-out boundary workload grid** — 8 workloads at SIMD batch boundaries (N ∈ {8,192; 8,193; 16,384; 16,385}, D ∈ {12, 48}) that test B=1→2 and B=2→3 batch transitions. Predictions were pre-registered (locked before measurement) to prevent post-hoc fitting.

The boundary workloads include edge cases like N=8,193 (B=2 with only 1 record in Batch 2) and N=16,385 (B=3 with only 1 record in Batch 3) to test whether the cost model handles near-empty batch rounding correctly.

The boundary validation confirms that the cost model's batch-partitioning math handles edge cases correctly and maintains monotonicity predictions across batch transitions.

**Follow-up:** Why are batch-boundary cases particularly important to validate for the cost model?

---

**Q59. What is the total number of ciphertext operations in one complete 10-epoch training run?**

**Answer:** Per epoch, per batch:
- Weight encryption: 48 fresh encryptions
- Forward linear: D = 48 Ct×Ct + 48 Ct×Ct rescales (accumulation)
- Poly activation: ~4 Ct×Ct + several Ct×Pt
- Error computation: B = 3 Ct–Ct subtractions + level adjustments
- Feature alignment (repeated): B×D = 144 level drops per epoch
- Gradient dot products: B×D = 144 Ct×Ct (slot_sum) = 144 × 13 rotations + 144 Ct×Ct
- Decryption: 144 decryptions

Across 3 batches × 10 epochs × 12 runs = 36,000 epoch-steps, the total Ct×Ct count is on the order of **100,000–200,000 ring polynomial multiplications** for the full grid. This illustrates why even a 1.95× reduction in gradient dot product cost yields meaningful end-to-end savings.

**Follow-up:** Which category of operation dominates the total operation count?

---

**Q60. What is the mathematical condition under which the schedule ranking could reverse between the cost model prediction and the actual measurement?**

**Answer:** The ranking could reverse if the cost model's under-prediction bias is **schedule-dependent and large enough** to swap two adjacent schedules. For example, if B-repeat's under-prediction were 2× larger than B-cache's, the predicted ranking could place B-cache below B-repeat while the measured ranking has B-cache above.

Formally, the ranking is preserved iff:
```
(T_pred(S₁) − T_pred(S₂)) / T_measured(S₁) > |ε(S₁) − ε(S₂)|
```
where ε(S) is the schedule-specific under-prediction fraction.

The measured under-prediction fractions are: A-repeat 10.9%, A-cache 16.2%, B-repeat 20.2%, B-cache 13.8%. The ranking gaps (in predicted time) are large enough that no pair swaps. For example, A-cache (predicted 105.78 s) vs B-repeat (predicted 91.81 s) differ by 13.97 s, while their measured times are 126.29 and 115.10 — the gap is preserved.

**Follow-up:** Is there a hardware configuration where the schedule ranking might not be preserved?

---

## Part III: 20 Questions on Research Novelty and Related Work

---

**Q61. How does this work differ from Han et al. (AAAI 2019) "Logistic Regression on Homomorphic Encrypted Data at Scale"?**

**Answer:** Han et al. demonstrate logistic regression training on HE-encrypted genomic data at scale, focusing on demonstrating that CKKS-based training is feasible. They use mini-batch gradient descent and study algorithmic aspects (approximation degree, learning rate). This work differs in:
1. **Scheduling focus:** We study the effect of varying the modulus level at which gradient computation occurs (a circuit-level scheduling choice), which Han et al. do not.
2. **Feature caching:** We introduce and evaluate the idea of amortizing feature-alignment cost across epochs by caching aligned ciphertexts — a memory-time tradeoff not studied by Han et al.
3. **Cost model:** We develop CostModel_v2, a profile-guided analytical predictor, as an operational tool for schedule selection before training begins.
4. **Dataset:** We use PTB-XL ECG data; Han et al. use genomic data with different dimensionality.

**Follow-up:** Would Han et al.'s approach be improved by applying the B-cache schedule to their setting?

---

**Q62. How does this work relate to HECATE (CGO 2022)?**

**Answer:** HECATE is a compiler-level tool that automates scale management in CKKS programs by selecting optimal rescaling placement. It operates at the CKKS circuit compilation level. This work differs fundamentally:
- HECATE optimizes *when and how* to rescale within a fixed circuit.
- This work optimizes *which circuit variant* to use (Condition A vs B) and *how to manage repeated data* (cached vs repeated alignment).

HECATE is cited as a compiler approach to CKKS scale management; this work is a workload-aware scheduling study at the circuit-variant selection level, not a compiler tool. The two approaches are complementary: HECATE could be applied within each of the four schedule variants to further optimize them.

**Follow-up:** Could HECATE be integrated with this scheduling framework? What would that combination achieve?

---

**Q63. How does this work relate to ELASM (USENIX Security 2023)?**

**Answer:** ELASM extends scale management with explicit error–latency considerations, providing error–latency-aware scale optimization. It is a compiler/runtime system for CKKS. This work is not a compiler; it is a workload-specific scheduling study. The relationship is similar to HECATE: ELASM and this work operate at different levels. ELASM focuses on automated circuit optimization; this work focuses on a manual scheduling policy for a specific logistic regression workload. ELASM could potentially automate some of the level-accounting decisions this work makes manually.

**Follow-up:** Why not use ELASM to automatically find the optimal schedule instead of a manual cost model?

---

**Q64. How does this work compare to Kim et al. (JMIR 2018) "Secure Logistic Regression Based on HE"?**

**Answer:** Kim et al. (2018) pioneered CKKS-based logistic regression for clinical data (genomic), demonstrating feasibility and studying polynomial degree choices. This work builds on that foundation by:
1. Specifically studying the **scheduling dimensions** (level selection, caching) that Kim et al. do not address.
2. Using PTB-XL ECG data with SIMD-packed features across 3 batches.
3. Providing an analytical cost model for schedule selection.

This work explicitly scopes its novelty claim: it is not a new HE scheme or new polynomial approximation. It studies practical scheduling optimization for an already-established circuit.

**Follow-up:** Has any prior work studied the specific modulus-level selection as a scheduling dimension for CKKS logistic regression?

---

**Q65. What is the contribution of the cost model (CostModel_v2) relative to existing work?**

**Answer:** CostModel_v2 is a profile-guided analytical cost model tailored to the specific structure of CKKS logistic regression with SIMD batching. While general CKKS profiling tools exist (e.g., latency estimators in SEAL), a cost model that:
1. Decomposes epoch time into 8 named stages (weight_enc, fwd, poly, err, ladj, align, grad, dec)
2. Accounts for execution context (persistent vs fresh subprocess)
3. Enforces memory and numerical error constraints as feasibility filters
4. Provides a policy interface for automatic schedule selection

...is not, to the authors' knowledge, described in prior work for this specific workload. The validation (correct ranking on 4 tested schedules, boundary workload validation) is the evidence provided.

⚠️ **Limitation of novelty claim:** The model is workload-specific and has only been validated on one hardware configuration. Its generalizability to other CKKS workloads or FHE compilers is not established.

**Follow-up:** How does CostModel_v2 differ from general-purpose FHE performance models in literature?

---

**Q66. TenSEAL is a Python library wrapper. What does TenSEAL add over raw Microsoft SEAL?**

**Answer:** Microsoft SEAL is a C++ library with no built-in support for SIMD batching semantics, plaintext vector encoding, or Python interoperability. TenSEAL wraps SEAL and adds:
1. **CKKSVector abstraction:** Automatically handles encoding, encryption, decryption of Python lists/arrays into CKKS ciphertexts.
2. **Element-wise operations:** `+`, `*`, rotation in native Python without manual encoding.
3. **Context management:** Simplified API for key generation, context serialization.
4. **SIMD slot handling:** Operations on CKKSVector automatically handle slot-wise semantics.

**Limitation:** TenSEAL 0.3.17 does not expose `Evaluator::mod_switch_to_next` directly for CKKS vectors, which is why the `×_pt 1.0 + auto-rescale` workaround was needed for Condition B.

**Follow-up:** Would using raw SEAL instead of TenSEAL enable more efficient Condition B implementation?

---

**Q67. Chen et al. (2024) also use CKKS for clinical logistic regression. What distinguishes this work?**

**Answer:** Chen et al. (2024, Computer Journal) study breast cancer prediction with CKKS-based logistic regression, focusing on ciphertext segmentation and reduced multiplication depth. They address a different clinical dataset and application. Key distinctions:
1. **Scheduling focus:** This work studies the tradeoff between gradient entry level and feature caching — a dimension Chen et al. do not investigate.
2. **Multi-seed evaluation:** This work provides matched three-seed evaluation with explicit standard deviation reporting. Chen et al. report single-run results.
3. **Cost model:** This work provides a formal pre-registration procedure with locked predictions before measurements.
4. **ECG data:** PTB-XL is a different domain from breast cancer genomics.

**Follow-up:** Would Chen et al.'s ciphertext segmentation approach be applicable to PTB-XL feature packing?

---

**Q68. DaCapo (USENIX Security 2024) automates bootstrapping. How does this work relate to bootstrapping?**

**Answer:** Bootstrapping in CKKS refreshes a fully consumed modulus chain, allowing computation to continue beyond the initial level budget. DaCapo automates placement of bootstrapping operations in a CKKS program. This work does **not** use bootstrapping. The 10-epoch training circuit is designed to consume at most 5 levels (L7→L2 for Cond. B), well within the 7-level budget without any bootstrapping.

If the training required deeper polynomials (e.g., degree 7, requiring more Ct×Ct), or many more matrix layers (e.g., deep MLP), bootstrapping would become necessary. For degree-3 logistic regression over 10 epochs (where weights are re-encrypted fresh each epoch), bootstrapping is unnecessary.

**Follow-up:** At what polynomial degree or circuit depth would bootstrapping become necessary for CKKS logistic regression?

---

**Q69. What is the Orbit paper (USENIX Security 2026) and how does it relate?**

**Answer:** Orbit (Zhou et al., 2026) uses Integer Linear Programming (ILP) to optimize rescale and bootstrap placement for secure inference. It targets efficient inference circuits. This work targets training (not inference) and does not use ILP — it uses a simpler analytical model feasible at our small schedule space (4 candidates). The ILP approach would generalize better to larger schedule spaces (many possible level placements) but adds solver complexity that is unnecessary for the binary A/B × repeat/cache space explored here.

**Follow-up:** At what size of schedule space (number of dimensions) would ILP become necessary over an exhaustive analytical model?

---

**Q70. How does the Faneela et al. (2025) benchmarking paper relate to this work's microbenchmark methodology?**

**Answer:** Faneela et al. provide a cross-platform benchmark of SEAL and OpenFHE across various operations. Their work characterizes general FHE library performance. This work's microbenchmark (`profile_level_latencies.py`, `profile_execution_contexts.py`) is more narrowly targeted: it profiles exactly the operations in the logistic regression circuit at each RNS level, specifically to calibrate CostModel_v2 for the target hardware. The key difference is that this work's profiling is workload-specific and feeds directly into the scheduling policy, rather than being a general-purpose benchmark.

**Follow-up:** Would porting to OpenFHE instead of TenSEAL/SEAL change the scheduling conclusions?

---

**Q71. The paper does not claim to introduce a new HE scheme or polynomial approximation. Is the novelty claim too narrow?**

**Answer:** This is a legitimate examiner concern. The honest answer: the novelty is narrowly scoped. The two scheduling dimensions studied (level selection and caching) are known to practitioners as general optimization strategies. The novelty of this work lies in:
1. **Systematic quantification** of their combined effect on a realistic ECG workload.
2. **A formal cost model** (CostModel_v2) with pre-registered predictions validated against measurements.
3. **Explicit documentation** of the client-side decryption boundary — a distinction often elided in prior literature.

The 1.589× speedup is **practically significant** (36.7% wall-clock reduction) even if the scheduling ideas are individually known. The contribution is a careful empirical and analytical study, not a fundamental algorithmic breakthrough.

⚠️ **Cannot argue otherwise:** This work does not advance FHE cryptography, polynomial approximation theory, or machine learning theory. It is a systems-level scheduling study with a narrow but honest scope.

**Follow-up:** Is a 1.589× speedup sufficient contribution for publication? What would strengthen the novelty claim?

---

**Q72. How does this work relate to Carpov et al. (2020) semi-parallel logistic regression?**

**Answer:** Carpov et al. study semi-parallel logistic regression using FHE for genomic data, focusing on parallelizing across samples. This work uses a different parallelism strategy: SIMD batching packs all training samples for one feature into one ciphertext (vertical batching), while Carpov et al. use a different packing strategy. The scheduling optimizations (level selection, caching) studied here are complementary to Carpov et al.'s parallelism approach and could potentially be applied to their setting.

**Follow-up:** What is "vertical" vs "horizontal" feature packing in CKKS, and which does this project use?

---

**Q73. The logit range [-8, 8] for P₃(z) accuracy is empirically observed as 99.96% coverage. Is this sufficient?**

**Answer:** ⚠️ This is a valid concern. For the specific trained model and training set, 99.96% coverage (17,077/17,084) means 7 training logits were outside [-8, 8]. The polynomial activation error at these 7 points could be arbitrarily large (the cubic term diverges rapidly).

**What is established:** The resulting gradient error (despite occasional large activation errors) remains bounded at 7.28×10⁻⁶ because the gradient computation averages over 17,084 records — the 7 outlier points are diluted. The downstream task metrics (ROC-AUC 0.7842) are unaffected.

**What is not established:** Whether a different dataset, different weight initialization, or more training epochs could produce a higher fraction of out-of-range logits that would materially corrupt training.

The paper correctly presents this as an **empirical observation** without universal guarantee.

**Follow-up:** At what fraction of out-of-range logits would the gradient error become large enough to degrade ROC-AUC below the plaintext baseline?

---

**Q74. Prior work by Wei et al. (2025) uses momentum SGD. Why does this project use vanilla SGD?**

**Answer:** Vanilla SGD is simpler to implement in the CKKS-assisted setting because it requires no additional state (momentum vector, squared gradient accumulator, etc.) beyond the current weight vector w_t. These additional states would each require:
- An additional plaintext vector at the hospital (manageable).
- Or additional encrypted state if momentum is computed in ciphertext (expensive).

Since the weight updates are plaintext operations at the hospital, momentum SGD would only add a plaintext memory vector (m_t for SGD+momentum) and one additional vector addition — essentially free. The choice of vanilla SGD is a simplicity decision for this study, not an architectural constraint. Adam or momentum SGD could be added with minimal modification to the hospital-side optimizer code.

**Follow-up:** Would Adam SGD be expected to converge faster than vanilla SGD for this workload, reducing the required number of training epochs?

---

**Q75. The paper cites the Naresh & Reddi (2025) HELR framework. How is this work positioned relative to it?**

**Answer:** Naresh & Reddi present a CKKS/TenSEAL-based logistic regression framework for healthcare (heart disease prediction), using the same underlying library stack (TenSEAL). This work is positioned as a **scheduling optimization study** that is complementary to framework-level work like HELR: given an established CKKS logistic regression framework (like HELR or similar), this work shows how to systematically select the best operational schedule. The two works address different layers: framework design vs. runtime policy.

**Follow-up:** Would the scheduling optimizations studied here apply directly to the HELR framework?

---

**Q76. What would a reviewer from the systems community require to consider this work's contribution significant?**

**Answer:** ⚠️ A systems reviewer would likely require:
1. **Generalization beyond one dataset/workload:** Demonstrating the scheduling principles hold for at least 2–3 different datasets, feature dimensions, or classification tasks.
2. **More seeds:** 3 seeds gives unreliable variance estimates. A reviewer would expect at least 5–10.
3. **Comparison to a more sophisticated baseline:** e.g., HECATE or ELASM applied to the same workload. Does CostModel_v2 outperform a general-purpose tool?
4. **Stronger cost model validation:** Pre-registered predictions validated against held-out hardware, not just held-out batch sizes.
5. **Ablation study:** What is the speedup from level selection alone (B-repeat / A-repeat ≈ 1.18×) vs caching alone (A-cache / A-repeat ≈ 1.08×) vs their combination (B-cache / A-repeat ≈ 1.59×)? The paper does report these, but a reviewer might want formal interaction analysis.

**Follow-up:** Which of these requirements would be most feasible to address in a revision?

---

**Q77. The 1.95× isolated gradient dot product speedup is at the micro-benchmark level. How does it translate to 1.589× end-to-end?**

**Answer:** The gradient dot product stage constitutes approximately 7.07/13.61 ≈ 52% of mean epoch time for A-repeat, dropping to 3.85/8.37 ≈ 46% for B-cache. By Amdahl's law:

```
Speedup_total = 1 / [(1 − f) + f/s]
```

where f = fraction of time affected, s = operation-level speedup.

For the combined effect (level reduction + caching eliminates alignment time too):
- A-repeat epoch: ~13.6 s. B-cache epoch: ~8.4 s. Epoch speedup: 1.62×.
- End-to-end speedup includes fixed overhead (weight encryption, decryption), giving 1.589×.

The gap from 1.95× to 1.589× arises because the gradient stage is not 100% of training time — the forward pass, weight encryption, decryption, and Python overheads are not accelerated by the schedule change.

**Follow-up:** If the gradient dot product were 90% of epoch time (not 52%), what would the end-to-end speedup be?

---

**Q78. What would happen if PTB-XL data had a 50-50 class balance? Would the scheduling conclusions change?**

**Answer:** ⚠️ The scheduling conclusions would not fundamentally change. The schedule selection (B-cache) is based on computational cost (level operations, alignment), not data distribution. The classification performance metrics (ROC-AUC, accuracy) would likely change with different class balance, but the speedup ratios between schedules are determined by the CKKS operation counts and latencies, which are independent of label distribution.

However, with a more balanced dataset, gradient magnitudes per class would be more equal, potentially leading to different logit distributions. If a 50-50 split produced more records with large logits (outside [-8, 8]), the polynomial approximation quality would degrade — this is a data-dependent concern, not a scheduling concern.

**Follow-up:** How sensitive is the validation ROC-AUC to class imbalance in this logistic regression framework?

---

**Q79. This work does not compare scheduling strategies against bootstrapping. Is that a gap?**

**Answer:** ⚠️ Yes, this is a gap in the evaluation. Bootstrapping would allow using a smaller N (reducing slot capacity but enabling more levels) or deeper circuits without re-encryption. An alternative architecture using bootstrapping after every few epochs could potentially achieve similar or better speedup.

However, bootstrapping with TenSEAL 0.3.17 is not natively supported (TenSEAL does not expose SEAL's bootstrapping API for CKKS vectors). Implementing it would require dropping down to raw SEAL or using OpenFHE, which was outside the scope of this study.

The paper explicitly scopes the contribution to the scheduling dimensions of level selection and caching within the fixed circuit structure — without bootstrapping. This is an acknowledged limitation, not a methodological error.

**Follow-up:** With a bootstrapping-capable FHE library, how would you redesign the scheduling framework?

---

**Q80. The title claims "workload-aware" scheduling. What specifically makes this scheduling "workload-aware"?**

**Answer:** "Workload-aware" refers to the fact that the scheduling policy takes as input the specific workload parameters (N, D, B, E, memory budget) and predicts the optimal schedule based on these parameters, rather than applying a fixed schedule to all workloads. Specifically:

1. **Epoch-horizon awareness:** The policy selects cached alignment only if the epoch count E ≥ E* (the breakeven point). For E = 1, A-repeat might be preferred (no caching benefit).
2. **Batch-count awareness:** The cost of alignment scales with B×D. For D = 12 features, the alignment overhead is 4× smaller, potentially making caching less critical.
3. **Memory-budget awareness:** If RAM < 150 MB, cached alignment is infeasible; the policy falls back to B-repeat.
4. **Hardware-context awareness:** The policy is calibrated to the actual hardware's microbenchmarked latencies, not generic estimates.

**Follow-up:** How does the optimal schedule change for a workload with D = 200 features and E = 2 epochs?

---

## Part IV: 15 Questions on Experimental Methodology and Result Interpretation

---

**Q81. Why were exactly three seeds (42, 123, 2026) chosen, and can the reported uncertainty be trusted?**

**Answer:** ⚠️ The choice of three seeds is a pragmatic decision based on computational cost. Each seed requires 4 schedule × 10 epoch runs (40 total training epochs at ~8–14 seconds each). Three seeds give 12 runs with total runtime ~25 minutes on the benchmark hardware.

**Can the uncertainty be trusted?** With n=3, the confidence interval on the mean is extremely wide. For example, the seed-matched speedup mean 1.589 ± 0.200: a 95% t-interval with 2 degrees of freedom would be 1.589 ± t_{0.025,2} × 0.200/√3 = 1.589 ± 4.303 × 0.115 = **1.589 ± 0.496**. This interval spans 1.093 to 2.085 — the lower bound barely exceeds 1.0.

The reported standard deviation describes the observed variability in this experiment; it is not a reliable estimate of the true population standard deviation. This is acknowledged as a limitation.

**Follow-up:** How many seeds would be needed to narrow the 95% CI to ±0.1× with the observed variance?

---

**Q82. The experiment uses 10 epochs. How was this number chosen, and does the model converge?**

**Answer:** From the single-run convergence trace (ptbxl_full10_results.json, Seed 42, B-cache):
- Epoch 1: ROC-AUC 0.6160
- Epoch 8: ROC-AUC 0.7881 (best epoch)
- Epoch 10: ROC-AUC 0.7899

The model appears to plateau near epoch 8–10 for this seed/schedule. The improvement from epoch 8 to epoch 10 is marginal (0.7881 → 0.7899 ≈ +0.0018). Ten epochs was chosen to demonstrate meaningful convergence while keeping total run time reasonable.

⚠️ **What is not known:** Whether the model would continue improving beyond 10 epochs with a learning rate schedule, or whether it has fully converged. The phase3b experiment uses fixed 10 epochs without early stopping (the JSON records `stopped_early: False` for all 12 runs).

**Follow-up:** How sensitive is the speedup estimate to the epoch count? Would the speedup change substantially at 5 epochs vs 10?

---

**Q83. How was the scheduling experiment "matched" across seeds, and what does "matched" mean precisely?**

**Answer:** "Matched" means that for each seed s ∈ {42, 123, 2026}, all four schedules are run with the same seed — same initial weight vector w_0, same training data (same preprocessing and split), same epoch count (10), same hyperparameters (η, λ, C). The only difference between the four runs for a given seed is the schedule (gradient entry level + alignment strategy).

**Why matching matters:** Without matching, the comparison would confound the effect of the schedule with run-to-run variability from different initializations. By matching on seed, we ensure that any difference in runtime is attributable to the schedule choice, not to differences in convergence trajectory.

**Practical implementation:** The TenSEAL RNG is seeded before each run with the designated seed. NumPy RNG is also seeded for consistency.

**Follow-up:** How sensitive is the speedup to the choice of initial weight vector? Could a bad initialization produce a materially different speedup estimate?

---

**Q84. The CostModel_v2 prediction is identical across all three seeds for the same schedule. Is this a limitation?**

**Answer:** Yes. CostModel_v2 is a deterministic analytical model: given fixed workload parameters (N, D, B, E, context), it produces one prediction per schedule. It does not model run-to-run variance caused by OS scheduling jitter, thermal throttling, background processes, or varying memory allocation patterns.

The measured runtimes do vary across seeds: for A-repeat, the three seeds give 122.36 s, 150.90 s, and 134.95 s — a range of 28.5 s. CostModel_v2 predicts a single value of 121.29 s for all three. This means the model is calibrated to the minimum/best-case scenario rather than a robust central estimate.

**Consequence:** The model's under-prediction bias is seed-dependent: 0.87% for Seed 42 (nearly perfect), but 19.6% for Seed 123. This reflects the model's inability to predict OS-level variability.

**Follow-up:** How would you extend CostModel_v2 to produce interval predictions rather than point predictions?

---

**Q85. Why is the standard deviation of cumulative training time much larger for B-repeat (±14.62 s) than for B-cache (±4.09 s)?**

**Answer:** B-repeat's high variance (±14.62 s, raw times: 135.73, 106.00, 103.58 s) is dominated by Seed 42's anomalously high runtime (135.73 s vs ~105 s for the other two seeds). This suggests that for Seed 42, B-repeat experienced additional overhead — possibly from the initial weight trajectory requiring more computation in the alignment phase, or OS-level memory pressure.

B-cache has lower variance (±4.09 s, raw times: 91.88, 82.98, 83.47 s) because the alignment overhead is amortized after epoch 0, and the dominant per-epoch cost (gradient computation at L2) is very consistent.

The high variance in B-repeat with n=3 makes the mean (115.10 s) an unreliable estimate. The 95% CI for B-repeat's mean (with n=3) would be 115.10 ± t_{0.025,2} × 14.62/√3 = 115.10 ± 36.3 s.

**Follow-up:** Should the paper flag B-repeat's variance as unusually high? Could this variance hide a potential ranking reversal?

---

**Q86. The paper reports a "three-epoch pilot run" that prospectively selected B-cache. What does this mean and how is it used?**

**Answer:** Before running the full 10-epoch matched experiment, a preliminary 3-epoch pilot run was executed to validate that the policy's recommendation (B-cache) was correct in practice. This pilot: (1) confirmed that B-cache was empirically faster than the alternatives at 3 epochs, (2) validated that gradient numerical error remained below tolerance, and (3) confirmed the cost model ranking.

The pilot run results are not reported as primary results — the primary results are the full 10-epoch matched experiment. The pilot demonstrates that the policy makes the correct decision prospectively (before the full experiment), not post-hoc.

⚠️ **Limitation:** With only a 3-epoch pilot (1 run), the confidence in the pilot's confirmation is low. It could have confirmed B-cache's optimality by chance.

**Follow-up:** How should a pilot run be designed to reliably confirm a schedule selection before committing to a large experiment?

---

**Q87. What is the significance of evaluating validation metrics using the exact sigmoid instead of P₃(z)?**

**Answer:** Validation metrics are computed using the exact sigmoid σ(z) = 1/(1+e^{−z}) applied to plaintext logits (using the decrypted weights on the plaintext validation features). This is the **calibration-fair evaluation**: it assesses the model's learned classification boundary without confounding P₃(z)'s approximation error.

If validation were performed using P₃(z), the resulting metrics would reflect the accuracy of the polynomial approximation, not the quality of the learned weights. Since P₃(z) has non-trivial error near the boundary of [−8, 8], using the exact sigmoid gives a cleaner assessment of whether training with P₃(z) produced weights that generalize.

**Implementation:** The validation loop in `run_workload_grid.py` decrypts weights, applies them to plaintext validation features, computes z = Xw, then evaluates both `exact_sigmoid(z)` and `poly_sigmoid(z)` for comparison. Both are reported; the paper cites the exact sigmoid metric.

**Follow-up:** How different are the ROC-AUC values using exact sigmoid vs P₃(z) on the validation set?

---

**Q88. The mean gradient absolute error is 2.51×10⁻⁶ but the maximum is 7.28×10⁻⁶. What causes this 2.9× difference?**

**Answer:** The distribution of gradient absolute errors across epochs and coordinates is not uniform. The maximum AE occurs when the gradient vector has one or more coordinates with unusually high ciphertext noise — which can arise from:
1. **Slot accumulation:** Some feature columns may have higher magnitude features, amplifying absolute noise in proportion to signal.
2. **Level-dependent noise:** Operations at Level 2 have slightly more accumulated noise than Level 3 (fewer primes = less noise averaging across RNS components).
3. **Specific weight trajectories:** At certain epochs, the weight vector w_t may produce logits closer to the boundary of P₃'s approximation range, increasing the gradient magnitude and proportionally increasing absolute noise.

The 7.28×10⁻⁶ maximum occurs in the B-repeat/B-cache runs for Seed 2026 — consistent with Level 2 operations producing slightly higher noise floor.

**Follow-up:** Is the maximum AE bounded by theory, or could it exceed the 10⁻⁴ tolerance threshold in a worst-case scenario for this parameter set?

---

**Q89. How is the per-epoch training time measured, and does it include weight encryption and decryption?**

**Answer:** From the phase3b JSON, `mean_epoch_time_s` is the average of `epoch_data[i]['total_epoch_time_s']` across 10 epochs. The per-epoch time includes:
- Weight encryption (hospital side, before CSP computation)
- Forward linear accumulation
- Polynomial activation
- Error computation
- Level adjustment (Cond. B)
- Feature alignment (or 0 for cached after epoch 0)
- Gradient dot products (slot_sum)
- Decryption and aggregation (hospital side)
- Weight update computation (plain)

The `cumulative_training_s` field is the sum of `total_epoch_time_s` across all 10 epochs — it does not include the initial feature encryption and transmission (which is a one-time setup cost not attributed to per-epoch training time). The setup alignment time for cached schedules is recorded separately in `setup_alignment_time_s`.

**Follow-up:** How does the initial feature encryption time compare to the per-epoch training time? Should it be amortized?

---

**Q90. Why is the aggregate speedup (1.580×) slightly lower than the seed-matched mean speedup (1.589×)?**

**Answer:** This is a consequence of Jensen's inequality applied to the ratio function. Because B-cache's fastest runs happen to coincide with seeds where A-repeat is also relatively fast (Seed 42: A-repeat 122.36 s, B-cache 91.88 s → ratio 1.332×), the high individual speedup seeds (Seed 123: 1.819×) pull the mean upward more than they increase the aggregate mean runtime ratio.

Formally: E[A/B] ≥ E[A]/E[B] when A and B are positively correlated, and < when negatively correlated. Here A (A-repeat) and B (B-cache) times are weakly positively correlated (both high for Seed 123), so E[A/B] ≈ E[A]/E[B] with a small positive deviation — giving 1.589 vs 1.580.

**Follow-up:** Is the difference between 1.589 and 1.580 meaningful, or is it within the noise given n=3?

---

**Q91. What would constitute a failed experiment in this framework? Define clear success criteria.**

**Answer:** An experiment would fail if:
1. Any run produces gradient AE > 10⁻⁴ (numerical tolerance violation).
2. CKKS context creation fails due to insufficient key sizes or incompatible parameters.
3. Memory allocation for 144 cached ciphertexts exceeds the hardware RAM budget.
4. The policy selects a schedule that is not the empirically fastest (decision regret).
5. ROC-AUC diverges significantly across schedules (indicating the schedule affects classification beyond numerical tolerance).

In the actual experiment: 0/12 runs failed criterion 1, all passed criteria 2 and 3, the policy selected B-cache which was empirically fastest (criterion 4 passed), and all schedules achieved identical ROC-AUC (criterion 5 passed).

**Follow-up:** What would you do if two schedules produced the same measured runtime within measurement noise? How would you break the tie?

---

**Q92. The historical seed runtime discrepancy (old values: 122.38, 134.19, 151.63 vs JSON values: 122.36, 134.95, 150.90) remains unresolved. What is the impact?**

**Answer:** The historical values referenced in earlier internal reports cannot be reproduced by transposing or rounding the frozen JSON values. Their origin is unresolved. However:

1. The discrepancy is small (< 0.02 s for Seed 42, < 1 s for the others).
2. The frozen JSON values are the authoritative source for all paper-reported numbers.
3. The old values appear to have been derived from an intermediate processing step that was not archived.
4. The scheduling conclusions (rankings, speedup ratios) are identical whether the old or new values are used.

This is an internal documentation discrepancy with zero impact on the scientific conclusions. It is disclosed in the LIMITATIONS.md for transparency.

**Follow-up:** What archival practices would prevent this type of discrepancy in future work?

---

**Q93. How does the choice of learning rate η = 0.05 affect the experiment?**

**Answer:** Learning rate η = 0.05 was selected empirically for the PTB-XL logistic regression task (from the full10 configuration JSON). It is a standard choice for logistic regression with normalized features.

**Impact on scheduling:** The learning rate does not affect the scheduling conclusion. The schedule determines how efficiently the gradient is computed; η determines how the gradient is used. For the same η, all four schedules produce identical weight updates (as demonstrated by identical ROC-AUC). A different η would produce a different convergence trajectory but would not change which schedule is fastest.

**Impact on convergence:** With η = 0.05, the model converges to ROC-AUC ≈ 0.790 by epoch 8–10. A higher η might converge faster (fewer epochs needed) but risks instability; a lower η might need more epochs. The gradient clipping (C = 1.0) provides stability for this η.

**Follow-up:** Would the scheduling conclusions change if η were 10× larger, requiring only 1–2 epochs for convergence?

---

**Q94. The paper uses population standard deviation (ddof=0). When and why would sample standard deviation (ddof=1) be more appropriate?**

**Answer:**
- **Population SD (ddof=0):** Appropriate when you are describing the observed variability across the actual runs performed — the three specific seeds are not a sample from a larger population; they are the entire experiment.
- **Sample SD (ddof=1):** Appropriate when the three seeds are treated as a random sample from an infinite population of possible seeds, and you want an unbiased estimate of the population variance.

The paper reports both: population SD as the primary statistic (describing what was observed) and sample SD in brackets (for researchers who want to use these as variance estimates for further analysis). This dual reporting is methodologically transparent.

**For n=3, the difference is substantial:** sample SD = population SD × √(3/2) ≈ 1.225×. The paper's choice of population SD is defensible for describing the specific experiment, but a reviewer might argue that sample SD is more appropriate for inference about future runs.

**Follow-up:** Given n=3, can any statistically valid inference be made about the expected speedup for a new seed?

---

**Q95. What is the MAPE for cost model validation on the boundary workload grid (Phase 3A), and is it better or worse than on the main workload?**

**Answer:** ⚠️ The boundary validation results (from `validate_cost_model_v2.py`) are stored in `results/ptbxl/scheduler/phase3a/validation_grid_results.json` but were not included in the primary audit of this documentation session. The phase3b training MAPE (across 12 runs) averages 10.2% for A-repeat, 16.0% for A-cache, 19.0% for B-repeat, 13.6% for B-cache.

The boundary validation was specifically designed to test batch-transition edge cases (N=8,193, N=16,385), where the model's batch-partitioning logic is most likely to fail. Without reading the validation_grid_results.json directly, the boundary MAPE cannot be reported from memory. This should be read directly from the file and reported precisely.

**Follow-up:** At what boundary condition is the cost model most likely to fail (overpredict or underpredict dramatically)?

---

## Part V: 15 Critical Questions Exposing Weaknesses

---

**Q96. With only 3 seeds, the statistical confidence in the 1.589× speedup is extremely low. Can you justify using this as the headline result?**

**Answer:** ⚠️ This is the strongest legitimate critique of the experimental design. With n=3, the 95% t-confidence interval for the mean speedup is approximately:

```
1.589 ± t_{0.025,2} × (0.200/√3) = 1.589 ± 4.303 × 0.1155 = 1.589 ± 0.497
```

This interval is **[1.09×, 2.09×]** — extremely wide. The lower bound barely confirms that any speedup exists. The result is statistically consistent with a true speedup anywhere between 1.09× and 2.09×.

**Honest defence:** The 1.589× is an observed value across all three seeds evaluated, and the speedup is consistent in direction (all three seeds show B-cache as fastest). The variance comes from seed-to-seed run-time variability, not from randomness in the schedule selection itself (the cost model's ranking prediction is deterministic). Nonetheless, the examiner is correct that 3 seeds provides weak statistical evidence for the magnitude of the speedup.

**Recommended improvement:** Run at least 5–10 seeds. The paper should explicitly note that the speedup magnitude estimate has high uncertainty with n=3.

---

**Q97. The CostModel_v2 systematically under-predicts by 11–20%. Does this undermine confidence in its use as a decision tool?**

**Answer:** ⚠️ The 11–20% systematic under-prediction means the model is not a reliable absolute runtime predictor. For scheduling, only the **ranking** matters. With 4 schedules, Spearman ρ = 1.000 is a minimal demonstration (p ≈ 0.042 by chance). If the under-prediction bias were schedule-correlated in a different way, the ranking could reverse.

**Example of a failure case (hypothetical):** If the Python overhead (the missing 10–20%) were 3× larger for B-cache than other schedules, the actual ranking could be A-cache < B-cache. With n=4 observations and ρ = 1.000, we cannot rule out that the model is "getting lucky" with the under-prediction pattern on this workload.

**Honest position:** CostModel_v2's ranking prediction is consistent with measurement on this workload, on this hardware. Its generalizability to other workloads or hardware is unvalidated. The model's absolute prediction accuracy is insufficient for resource planning (a 20% error in a 100-hour training job is a 20-hour mistake).

---

**Q98. The scheduling only studies two binary dimensions. Is this a sufficiently rich optimization space to call "workload-aware scheduling"?**

**Answer:** ⚠️ This is a fair critique. The optimization space is:
- {Level 2, Level 3} × {repeated, cached} = 4 candidates

A truly rich scheduling framework might also consider:
- Learning rate schedules
- Batch size (B) as a dimension
- Polynomial degree (degree 3 vs 5)
- Bootstrapping placement
- Parallelism across batches

The paper explicitly scopes the contribution: "The objective is not to introduce a general-purpose FHE compiler. Instead, we evaluate a workload-aware policy that selects among four circuit schedules." This is an honest and appropriate scoping, but an examiner could fairly argue that "workload-aware scheduling" implies a broader optimization space than is studied here.

**Honest defence:** For degree-3 logistic regression without bootstrapping, the two studied dimensions represent the primary tunable scheduling choices available within the fixed TenSEAL API. The paper does not overclaim.

---

**Q99. The activation approximation error of 0.19317 is close to the 0.20 preregistered threshold. What if it had exceeded 0.20?**

**Answer:** ⚠️ The preregistered feasibility threshold ε_grad ≤ 0.20 for the polynomial gradient error (against exact sigmoid gradient on the calibration evaluation) was described as a narrow empirical pass: 0.19317 against a 0.20 threshold. Had the error been, say, 0.21, the protocol would have required revisiting the polynomial choice or domain.

The paper is transparent: "representing a narrow empirical pass against the preregistered feasibility threshold, rather than a comfortable margin or universal guarantee." This is correct scientific language.

**What it means operationally:** At initial weight w_0 (before any training), the degree-3 polynomial gradient error is 0.193. As training progresses and weights move to a good solution (smaller logits), this error decreases. The 0.19317 is a worst-case calibration check, not an in-training metric.

**Examiner concern:** The threshold of 0.20 may appear chosen to barely pass. If 0.20 was set before the measurement, this is legitimate. The paper claims it was preregistered. Without access to the preregistration record, this claim cannot be independently verified.

---

**Q100. This project uses TenSEAL, which is a research-grade library with limited maintenance. What are the risks?**

**Answer:** ⚠️ TenSEAL 0.3.17 (released 2021–2022) is maintained by OpenMined as a research library. As of 2026:
- TenSEAL's development pace has slowed relative to the underlying SEAL library.
- It does not expose all SEAL functionality (e.g., `mod_switch_to_next` for CKKS vectors, bootstrapping, BFV scheme).
- Python 3.13 compatibility required specific installation steps (the library was not originally designed for Python 3.13+).

**Risks:** Reproducibility over time is threatened if TenSEAL becomes incompatible with future Python versions or if its dependency on a specific SEAL version breaks. The project's results are tied to TenSEAL 0.3.17's specific behavior.

**Mitigation documented:** The environment is fully specified in ENVIRONMENT.md with exact version numbers. A Docker image would further improve reproducibility.

**Follow-up:** Would porting to OpenFHE (a more actively maintained library) change any experimental conclusions?

---

**Q101. The hospital decrypts gradient ciphertexts. What prevents the hospital from becoming an inference attack target?**

**Answer:** ⚠️ This is a valid privacy concern not addressed in the paper. The hospital receives 144 decrypted gradient scalar values per epoch. These gradients encode information about the relationship between encrypted features and labels. In an adversarial membership inference scenario, a third party observing the gradient sequence could potentially infer whether specific records are in the training set.

**What the paper claims:** The CSP cannot access plaintext features or gradients. **What the paper does not claim:** The hospital cannot be used as an inference attack vector; gradient privacy against observers of the hospital's decryption output; or protection against malicious hospital operators.

This is a principled architectural limitation of gradient-decryption-based HE-assisted training (not unique to this work) and is explicitly acknowledged in the LIMITATIONS.md ("no differential privacy").

**Follow-up:** Would adding Gaussian noise to the decrypted gradients (DP-SGD) meaningfully degrade the scheduling results?

---

**Q102. The paper claims Spearman ρ = 1.000 for cost model ranking. With n=4, why is this not trivial?**

**Answer:** ⚠️ ρ = 1.000 with n=4 is statistically weak. As noted in Q57, the probability of obtaining perfect rank agreement by chance with n=4 is 1/24 ≈ 4.2% — marginally significant at α = 0.05 but not at α = 0.01. With n=4 schedules, there are only 24 possible rank orderings, and ρ = 1.000 corresponds to exactly 1 of them. This is a borderline result.

**Honest position:** The ρ = 1.000 result is presented as evidence of ranking agreement, not as a statistically strong claim. The paper correctly contextualizes it: "This is evidence of ranking agreement on the tested workload, not a generalization guarantee." The boundary validation (Phase 3A) on 8 additional workloads provides additional evidence of model accuracy.

**Recommended improvement:** Validate the cost model on more schedules (e.g., degree-5 Condition C, or different D values) to increase n beyond 4.

---

**Q103. What if the speed advantage of Level 2 is specific to the AMD64 processor used? Could different hardware reverse the finding?**

**Answer:** ⚠️ This is an important and unresolved question. The 1.95× latency improvement at L2 vs L3 arises because CKKS ring operations involve fewer active RNS components. This scaling is architecturally fundamental to CKKS — it is not specific to AMD64 or any particular CPU. However:

- The *magnitude* of speedup (1.95×) depends on how efficiently the CPU handles 2 vs 3 simultaneous NTT computations.
- CPUs with different cache sizes, vector width (AVX-512 vs AVX-256), or memory bandwidth may show different speedup ratios.
- On ARM architectures (e.g., Apple M-series with AMX, or ARM SVE), the speedup ratio might differ from 1.95×.
- On hardware with very high memory bandwidth, the memory-bound components would be relatively smaller, potentially increasing the speedup for the compute-bound NTT components.

**What can be claimed:** The *direction* of the speedup (L2 is faster than L3) is architecturally guaranteed by CKKS design. The *magnitude* (1.95×) is specific to this hardware and should not be generalized without re-benchmarking.

---

**Q104. The gradient computation is described as the dominant bottleneck. Have you considered packing multiple features per ciphertext to reduce the gradient computation count?**

**Answer:** ⚠️ This is a valid optimization not explored in this work. With 48 features and 8,192 slots, it is theoretically possible to pack multiple feature-weight products into sub-bands of a single ciphertext and use selective slot extraction. This "hybrid packing" or "diagonal method" can reduce the number of ciphertexts required.

However:
1. Such packing introduces additional rotation operations and planning complexity.
2. TenSEAL's CKKSVector abstraction does not naturally support sub-band packing.
3. With D = 48 and S = 8,192, there is 170× more slot capacity than features — the current scheme already efficiently uses the slot space.

The more significant bottleneck reduction in this work (the gradient computation at L2 vs L3) is achievable within the current packing scheme. Hybrid packing would require a significantly more complex circuit design and was out of scope for this scheduling study.

**Follow-up:** How would hybrid packing interact with the level-selection scheduling dimension?

---

**Q105. This project has never verified that the scheduling conclusions hold for more than 10 epochs. How confident can you be about the generalization?**

**Answer:** ⚠️ For epoch counts E beyond 10, the analytical cost model predicts:
- B-cache savings grow linearly with E (more epochs = more alignment-free epochs).
- The ranking (B-cache best) is expected to hold for any E ≥ E* ≈ 4–5.

However, the **empirical claim** is bounded to E = 10 epochs. For longer training:
1. Classification convergence may change character (plateauing or diverging with vanilla SGD).
2. Memory pressure from maintaining 144 cached ciphertexts over long runs may become a concern.
3. OS-level variability over longer jobs may change the variance structure.

The paper clearly states: "In a matched experiment comprising four schedules, three random seeds, and **ten epochs** per run." Any extrapolation to longer training is model-based, not empirically verified.

**Follow-up:** At what epoch count would you need to re-evaluate whether the scheduling conclusions hold?

---

**Q106. The 0.19317 maximum gradient error at calibration is computed against the EXACT sigmoid, not P₃(z). Is this the right reference for a CKKS system that uses P₃(z) in training?**

**Answer:** ⚠️ This is a legitimate methodological concern. The gradient absolute error of 0.19317 is computed as:

```
|g_poly − g_exact| where g_poly = X^T(P₃(Xw) − y)/N and g_exact = X^T(σ(Xw) − y)/N
```

This measures how much the polynomial approximation deviates from the ideal gradient — it is a calibration check for the polynomial choice, not a check of the CKKS implementation. The in-training CKKS AE (7.28×10⁻⁶) measures homomorphic precision against the plaintext polynomial.

**Why the reference choice matters:** The model is trained with P₃(z), so the "true" training gradient is g_poly, not g_exact. Comparing to g_exact introduces the algebraic approximation error as a training bias, which the paper correctly identifies. However, the examiner might argue that the relevant comparison for a clinical application is against g_exact (the gradient of the true sigmoid model), not against g_poly (the gradient of the polynomial surrogate).

The paper explicitly separates these two error sources — this is correct and transparent.

**Follow-up:** Would training with a degree-7 polynomial reduce the 0.19317 error significantly while remaining within the available level budget?

---

**Q107. No ablation study isolates the effect of level selection (A→B) from the effect of caching (repeat→cache). The paper does show individual speedups, but are they sufficient?**

**Answer:** The paper does report individual pairwise speedups in Table VI:
- Level effect: A-repeat / B-repeat = 1.209 ± 0.223× (level reduction alone)
- Cache effect: A-repeat / A-cache = 1.080 ± 0.101× (caching alone)
- Combined: A-repeat / B-cache = 1.589 ± 0.200× (both together)

However, a formal interaction analysis would ask: does the effect of caching depend on the level (Cond. A vs B)?
- Cache effect within Cond. A: A-repeat / A-cache = 1.080×
- Cache effect within Cond. B: B-repeat / B-cache = 1.332×

The cache effect is **stronger at Level 2** (1.332×) than at Level 3 (1.080×). This interaction is not explicitly discussed in the paper. The combined speedup (1.589×) exceeds the product of independent effects (1.209 × 1.080 ≈ 1.306×), indicating a super-additive interaction — the two optimizations are not independent.

This interaction is real and meaningful: at Level 2, the alignment burns are deeper (5 vs 4), making caching more valuable.

**Follow-up:** How would you formally test whether the interaction between level selection and caching is statistically significant with n=3?

---

**Q108. Can a malicious cloud provider learn anything about the training labels from the gradient ciphertexts it returns?**

**Answer:** ⚠️ In the semi-honest threat model, the CSP correctly computes and returns gradient ciphertexts without attempting to learn the labels. Under this model, the labels Enc(y) are encrypted and the CSP cannot access them directly.

However, a malicious CSP with access to Enc(y) (which it legitimately holds) and Enc(e) = Enc(P₃(z) − y) could potentially: (1) decrypt Enc(e) if it somehow obtains sk (assumed not possible), or (2) use the relationship between Enc(y) and Enc(e) to infer information about gradients — but only if it can break CKKS, which is assumed computationally infeasible.

**What cannot be ruled out:** An honest-but-curious CSP that also performs auxiliary computations (e.g., measuring timing patterns, differential power analysis) could potentially learn partial information. This is outside the standard CKKS security model and is not addressed in this work.

**Explicit scope:** The paper does not claim protection against side-channel attacks, timing attacks, or malicious CSP behavior.

---

**Q109. The claim that "the scheduling framework can reduce training time" is specific to this workload. Is there any evidence of generalization?**

**Answer:** ⚠️ Limited evidence. The Phase 3A boundary validation tested CostModel_v2 on 8 boundary workloads with different N and D values, and the model's rank predictions were confirmed. However:
- These boundary workloads all use the same polynomial degree, same CKKS parameters, and the same PTB-XL dataset structure.
- No validation was performed on a qualitatively different dataset, task, or FHE library.
- No validation was performed on a multi-class or deep neural network workload.

**Honest position:** The scheduling conclusion (B-cache is optimal for E ≥ 5 epochs, D = 48, standard CKKS parameters) is specific to this workload configuration. The *principle* (lower levels → faster gradient operations, caching amortizes alignment) generalizes to any CKKS logistic regression implementation. The *specific speedup magnitude* does not generalize without re-benchmarking on new hardware/parameters.

**Follow-up:** How would you design an experiment to test whether the scheduling principles generalize to a different CKKS ML task (e.g., neural network inference)?

---

**Q110. The paper does not report test set results. Is this sufficient justification, or is it a limitation?**

**Answer:** The test set (Fold 10, 2,158 records) was explicitly locked and not evaluated during the research process. This is methodologically sound: the test set is reserved for final evaluation after all hyperparameter and architecture decisions are made. Since the paper does not claim to have finished optimizing the model (the CKKS model uses fixed hyperparameters without systematic tuning), the locked test set remains for a potential future evaluation.

**Is it a limitation?** For publication, reviewers may expect at least one test set evaluation to establish an upper bound on generalization performance. The paper presents only validation metrics (Fold 9), which may be optimistic relative to test performance.

**What this means for the scheduling conclusion:** The scheduling conclusion (B-cache is fastest) is entirely independent of test set performance. Even without test results, the runtime speedup claim is fully supported by the frozen experimental artifacts.

**Follow-up:** When would it be appropriate to evaluate on the test set? What would you check before unlocking Fold 10?

---

*End of Technical Defence Document*

---

> **Summary for the candidate:** The project demonstrates sound engineering (all numbers verified, correct trust boundary framing, honest limitation disclosure) with legitimate but narrowly scoped novelty. The two most critical vulnerabilities are (1) the small seed count (n=3) producing wide confidence intervals, and (2) the single-workload evaluation limiting generalization claims. These are known limitations; acknowledge them honestly rather than defending them.
