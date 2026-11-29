# Presentation Deck: Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data

> **Purpose:** Presentation content and talking script designed for presenting to academic supervisors, professors, and review committees.
> **Format:** Slide-by-slide structure with bullet points, spoken explanation script, and explicit instructions on which figure/image to place on each slide.

---

## Slide 1: Title & Overview

- **Title:** Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data
- **Authors:** Shivam Mishra, Vikas Sharma
- **Affiliation:** Department of Computer Science and Engineering, NIT Uttarakhand, Srinagar, India
- **Context:** Minor Project / Research Defense

### Key Highlights
- **Problem:** Homomorphic Encryption (HE) enables computation on encrypted clinical records, but ciphertext operations (especially high-degree multiplications) suffer severe CPU latency overhead.
- **Contribution:** A workload-aware scheduling framework combining **modulus level selection** and **amortized feature-alignment caching** with an analytical cost model.
- **Key Result:** **$1.589\pm0.200\times$** seed-matched end-to-end cumulative training speedup while maintaining strict numerical precision (max gradient error $< 7.28\times 10^{-6}$) and baseline classification metrics (ROC-AUC: $0.7842\pm0.0041$).

> 🗣️ **What to say to the Professor:**
> *"Good morning, Professor. Today I will present our work on accelerating Homomorphic Encryption for clinical machine learning. Specifically, we study how workload-aware scheduling of CKKS ciphertext operations can cut training time by nearly 37% without sacrificing cryptographic security, numerical precision, or model diagnostic accuracy on 12-lead ECG data."*

---

## Slide 2: Motivation & Clinical Problem Statement

### 1. Healthcare Privacy & The Dilemma
- Clinical datasets such as 12-lead ECGs are sensitive, protected by regulations (HIPAA, GDPR).
- Hospitals cannot directly outsource raw biometric signals to third-party public Cloud Service Providers (CSPs) for training due to data leakage risks.

### 2. Homomorphic Encryption (HE) as a Solution
- The **CKKS scheme** allows arithmetic operations (additions, multiplications, rotations) directly over encrypted real-valued data.
- The cloud processes ciphertexts without ever decrypting or seeing the underlying patient records.

### 3. The Bottleneck: The "HE Tax"
- Ciphertext operations are orders of magnitude slower than plaintext operations.
- In encrypted logistic regression, computing batch gradients requires high-fanout dot products ($B \times D = 144$ multiplications per epoch in our setup).
- Furthermore, scale management requires constant rescaling and modulus switching, consuming significant computational time.

> 🗣️ **What to say to the Professor:**
> *"Machine learning on medical data requires strict confidentiality. Homomorphic encryption solves the trust problem because the cloud computes directly on encrypted ciphertexts. However, the 'HE tax' is massive—evaluating machine learning operations over ciphertexts is computationally expensive. Our goal is to minimize this computational burden by optimizing the operational schedule of the cryptographic circuit."*

---

## Slide 3: Background — CKKS Scheme & Encrypted Logistic Regression

### 1. CKKS Cryptographic Scheme (Cheon et al., 2017)
- Supports approximate arithmetic on fixed-point vectors.
- Uses **Residue Number System (RNS)** representation: a ciphertext at level $L$ has modulus $Q_L = \prod_{i=0}^L q_i$.
- **Key Principle:** Operations at lower RNS levels involve fewer primes and smaller polynomial rings, making them substantially faster!

### 2. Logistic Regression Circuit
- Linear predictor: $z = X \mathbf{w}$.
- Sigmoid activation is non-linear $\sigma(z) = \frac{1}{1 + e^{-z}}$, which cannot be computed directly in HE.
- We use a minimax polynomial approximation:
  $$P_3(z) = 0.5 + 0.15012z - 0.001593z^3$$
  approximating sigmoid over the interval $[-8, 8]$.
- Encrypted error: $e = P_3(z) - y$.
- Encrypted gradient: $g = X^T e$.

> 🗣️ **What to say to the Professor:**
> *"CKKS represents ciphertexts as polynomials across a chain of RNS prime moduli. As we multiply ciphertexts and rescale, the level drops. Crucially, operations at lower levels involve smaller polynomial degrees and fewer primes, so they execute significantly faster. Our second challenge is that the sigmoid activation is non-arithmetic, so we use a degree-3 minimax polynomial approximation $P_3(z)$, accurate on the $[-8, 8]$ range."*

---

## Slide 4: System Architecture & Trust Boundary

### 📷 IMAGE TO PASTE HERE:
> **File:** `architecture_general.png` (or `docs/ptbxl/final_research_freeze/architecture_clean_reference.png`)  
> **Placement:** Center or right-hand half of the slide.

```
+-----------------------------------------------------------------------------------+
|  [Left: Hospital Client (Trusted)]       |   [Right: Cloud Server CSP (Untrusted)]|
|  - Holds Secret Key (sk)                 |   - Holds Public/Eval Keys (pk, evk)   |
|  - Raw Patient ECG Data                  |   - Encrypted Features Enc(X), Enc(y)  |
|  - Encrypts Features & Initial Weights   |   - Evaluates Encrypted Forward Pass   |
|  - Decrypts Returned Gradients           |   - Evaluates Poly Activation P3(z)    |
|  - Plaintext SGD Updates & Clipping      |   - Computes Encrypted Gradients       |
+-----------------------------------------------------------------------------------+
```

### Architectural Breakdown
1. **Setup Phase:**
   - Hospital generates $\{pk, sk, evk\}$; keeps secret key $sk$ strictly confidential.
   - Hospital SIMD-packs 17,084 records ($B=3$ batches, $D=48$ features) $\rightarrow$ uploads 144 feature ciphertexts $\Enc(X)$ and 3 label ciphertexts $\Enc(y)$ to CSP once.
2. **Per-Epoch Training Loop:**
   - Hospital encrypts current weights $\Enc(\mathbf{w}_t)$ ($48$ ciphertexts uploaded).
   - CSP computes predictions, polynomial activation error, and 144 encrypted gradient dot products over ciphertexts.
   - CSP returns 144 encrypted gradient ciphertexts to hospital.
   - Hospital decrypts gradients with $sk$, performs $L_2$ regularization, global norm clipping, and plaintext SGD weight update.
3. **Explicit Clarification:**
   - This is **CKKS-assisted privacy-preserving training** with client-side optimizer update, eliminating expensive homomorphic division and complex ciphertext clipping.

> 🗣️ **What to say to the Professor:**
> *"Here is our hospital-cloud partitioning. All sensitive plaintext data and the secret key never leave the hospital. The cloud only ever sees ciphertexts and evaluation keys. In each epoch, the heavy lifting—the forward pass, polynomial activation, and gradient dot products—is executed entirely on encrypted data in the cloud. The hospital decrypts only the aggregated gradients to perform standard SGD updates and norm clipping in plaintext."*

---

## Slide 5: The Two Core Scheduling Decisions

### Problem: Where does the time go in the cloud?
During each epoch, the CSP performs two expensive sets of operations:
1. **Gradient Entry Level:**
   - The forward pass and polynomial error $e$ consume levels down to Level 2.
   - To compute $g = X^T e$, what level should the multiplication occur at?
   - **Condition A (Level 3):** Feature vectors are kept at Level 3; error is aligned up/kept at Level 3.
   - **Condition B (Level 2):** Feature vectors and error are both at Level 2.
2. **Feature Alignment Overhead:**
   - Features were encrypted at initial level (Level 7) and rescaled/switched to match the error level.
   - **Repeated Alignment (`repeat`):** Scale and modulus-align all 144 feature ciphertexts from scratch every single epoch!
   - **Cached Alignment (`cache`):** Align feature ciphertexts to the target level once during epoch 0, and cache them in CSP memory for all subsequent epochs.

### The 4 Candidate Schedules
| Schedule | Gradient Entry Level | Feature Alignment Strategy | Description |
|:---|:---:|:---:|:---|
| **A-repeat** | Level 3 | Repeated every epoch | Unoptimized baseline |
| **A-cache** | Level 3 | Cached once in memory | Isolated caching effect |
| **B-repeat** | Level 2 | Repeated every epoch | Isolated level-reduction effect |
| **B-cache** | **Level 2** | **Cached once in memory** | **Our proposed optimal schedule** |

> 🗣️ **What to say to the Professor:**
> *"We identified two major degrees of freedom in the cryptographic circuit. First: at what RNS modulus level do we perform the high-fanout gradient dot products? Level 3 or Level 2? Second: since patient features do not change across epochs, why re-align and re-modulus-switch 144 feature ciphertexts in every single epoch? By combining Level-2 execution with one-time feature alignment caching, we define four systematic candidate schedules to evaluate."*

---

## Slide 6: Profile-Guided Analytical Cost Model (`CostModel_v2`)

### Objective
Provide an automated, profile-guided scheduler that chooses the best schedule *before* launching an expensive multi-epoch training job.

### Model Formulation
- Total predicted execution time for schedule $s$ over $E$ epochs:
  $$T_{\text{total}}(s, E) = T_{\text{setup}}(s) + E \times T_{\text{epoch}}(s)$$
- Where each stage is broken down by micro-benchmarked primitive latencies:
  $$T_{\text{epoch}} = T_{\text{fwd}} + T_{\text{align}}(s) + T_{\text{grad}}(s) + T_{\text{comm}}$$
- Considers execution context latencies:
  - Persistent-process vs fresh-subprocess overheads.
  - ModSwitch, Rescale, Ct$\times$Ct, Ct$\times$Pt, and Slot-Sum rotations.
- Enforces constraints:
  - Training horizon $E \ge E_{\text{breakeven}}$ (amortizing cache setup).
  - Memory budget $M_{\text{alloc}} \le M_{\text{budget}}$ (checking RAM capacity for cached ciphertexts).

> 🗣️ **What to say to the Professor:**
> *"Rather than relying on ad-hoc trial and error, we developed an analytical cost model, CostModel_v2. It predicts the total runtime based on micro-benchmarked latencies of underlying operations like Ct×Ct multiplication, rescale, and rotations, accounting for memory budget and the planned epoch horizon."*

---

## Slide 7: Experimental Setup & Clinical Dataset

### 1. Dataset: PTB-XL ECG Database (v1.0.3)
- Comprehensive clinical dataset of 12-lead ECG recordings (10-second duration, 100 Hz).
- Cleaned cohort: 21,388 eligible records.
- 48 engineered morphological and statistical features extracted across all 12 leads.
- Official stratified splits maintained:
  - Folds 1–8: Training (17,084 records; 7,243 Normal / 9,841 Abnormal)
  - Fold 9: Validation (2,146 records; 914 Normal / 1,232 Abnormal)
  - Fold 10: Locked Test (2,158 records; 912 Normal / 1,246 Abnormal)
  - Strictly zero patient overlap between splits!

### 2. Cryptographic Parameters (TenSEAL / Microsoft SEAL)
- Polynomial modulus degree: $N = 8192$.
- Coefficient modulus bit sizes: `[60, 40, 40, 40, 40, 40, 40, 40, 60]` (8 scaling levels, 128-bit security according to HE standard).
- Initial scale: $\Delta = 2^{40}$.
- Batch size: 3 SIMD ciphertexts pack all 17,084 training instances.

> 🗣️ **What to say to the Professor:**
> *"We validated our pipeline on PTB-XL, the largest open-access clinical 12-lead ECG dataset. We used 48 features per patient and strictly respected the official 10-fold stratified split to prevent patient leakage. For encryption, we used 128-bit post-quantum security parameters with a ring dimension of 8192."*

---

## Slide 8: Micro-Benchmark: Latency vs Modulus Level

### 📷 IMAGE TO PASTE HERE:
> **File:** `fig4_latency_vs_level.png`  
> **Placement:** Full slide or large two-panel layout across the slide.

### Key Observations from Fig. 4
1. **Panel (a) — Ct$\times$Ct Latency Drops Monotonically:**
   - Multiplication + rescaling latency drops steadily from **$20.4\text{ ms}$ at Level 7** down to **$4.0\text{ ms}$ at Level 2**.
   - Lower levels evaluate over smaller polynomial moduli, drastically reducing ring arithmetic latency.
2. **Panel (b) — Isolated Gradient Dot Product:**
   - Level 3 (Condition A): **$43.7\text{ ms}$** per dot product.
   - Level 2 (Condition B): **$22.4\text{ ms}$** per dot product.
   - **Isolated Operation Acceleration: $\mathbf{1.95\times}$ faster!**
   - Consistent across persistent and fresh execution environments.

> 🗣️ **What to say to the Professor:**
> *"This figure directly illustrates the core mechanism of our acceleration. In Panel (a), we see that ciphertext multiplication latency drops monotonically as the RNS level drops. In Panel (b), evaluating the encrypted gradient dot product at Level 2 instead of Level 3 cuts the latency from 43.7 ms down to 22.4 ms—an isolated speedup of 1.95× for that specific operation."*

---

## Slide 9: Model Convergence & Numerical Fidelity

### 📷 IMAGE TO PASTE HERE:
> **File:** `fig1_convergence.png`  
> **Placement:** Full slide or large two-panel layout across the slide.

### Key Observations from Fig. 1 (Seed 42, 10 Epochs, Condition B)
1. **Panel (a) — Classification Metric Convergence:**
   - Validation ROC-AUC converges smoothly from **$0.616$ (epoch 1) $\rightarrow$ $0.7899$ (epoch 10)**.
   - Validation Accuracy converges from **$0.583$ (epoch 1) $\rightarrow$ $0.7022$ (epoch 10)**.
   - Performance matches standard double-precision plaintext logistic regression benchmarks.
2. **Panel (b) — Cryptographic Numerical Fidelity:**
   - We compared the decrypted homomorphic gradient vector coordinate-by-coordinate against a matched double-precision plaintext reference.
   - Maximum absolute error (AE) across all epochs remains bounded below **$7.28 \times 10^{-6}$**.
   - This is **over an order of magnitude below** our strict engineering tolerance limit of $1.0 \times 10^{-4}$.

> 🗣️ **What to say to the Professor:**
> *"A critical question any reviewer will ask: does computing at a lower modulus level corrupt the numerical accuracy? Fig. 1 answers definitively: No. In Panel (a), ROC-AUC and accuracy converge smoothly to 0.79 and 0.70. In Panel (b), the coordinate-wise difference between our homomorphic gradient and exact 64-bit float math is bounded under 7.28 × 10⁻⁶—safely below our 10⁻⁴ tolerance threshold."*

---

## Slide 10: End-to-End Runtime Speedup Results

### 📷 IMAGE TO PASTE HERE:
> **File:** `fig2_cumulative_time.png`  
> **Placement:** Left side of slide; summary table on the right side.

### Quantitative Experimental Results (10 Epochs, 3 Random Seeds)
| Schedule | Modulus Level | Alignment | Cumulative Runtime (s) | Mean Epoch (s) | Mean Gradient (s) | Matched Speedup |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **A-repeat** (Baseline) | Level 3 | Repeat | $136.07 \pm 11.68$ | $13.61 \pm 1.17$ | $7.07 \pm 0.61$ | $1.00\times$ (Ref) |
| **A-cache** | Level 3 | Cache | $126.29 \pm 6.08$ | $12.41 \pm 0.59$ | $7.58 \pm 0.40$ | $1.077 \pm 0.045\times$ |
| **B-repeat** | Level 2 | Repeat | $115.10 \pm 14.62$ | $11.51 \pm 1.46$ | $4.12 \pm 0.52$ | $1.182 \pm 0.024\times$ |
| **B-cache** (Proposed) | **Level 2** | **Cache** | **$86.11 \pm 4.09$** | **$8.37 \pm 0.39$** | **$3.85 \pm 0.20$** | **$\mathbf{1.589 \pm 0.200\times}$** |

### Key Takeaways
- Cumulative training time drops from **$136.07\text{ s} \rightarrow 86.11\text{ s}$**.
- Per-seed speedups: Seed 42 = **$1.33\times$**, Seed 123 = **$1.84\times$**, Seed 2026 = **$1.63\times$**.
- Average seed-matched speedup is **$1.589\times$** (a **36.7% reduction** in total training wall-clock time).
- Mean validation ROC-AUC across all schedules: **$0.7842 \pm 0.0041$**; accuracy: **$0.6990 \pm 0.0029$** (identical classification efficacy).

> 🗣️ **What to say to the Professor:**
> *"Here are the headline results from our 12 complete training runs across 3 seeds. Moving from the baseline A-repeat to B-cache cuts total training time from 136 seconds down to 86 seconds. This represents an average seed-matched speedup of 1.589×. Note that caching alone gives ~8% speedup and Level 2 alone gives ~18%, but their synergy in B-cache achieves nearly 59% speedup because cached Level-2 features avoid redundant alignment and accelerate all 144 gradient dot products."*

---

## Slide 11: Epoch Breakdown & Feature Caching Impact

### 📷 IMAGE TO PASTE HERE:
> **File:** `fig3_epoch_breakdown.png`  
> **Placement:** Center of slide.

### Stage-by-Stage Breakdown
1. **Forward Pass ($T_{\text{fwd}}$):** Identical across all schedules (~1.6 s per epoch) as the forward pass always runs from Level 7 down to Level 2.
2. **Feature Alignment ($T_{\text{align}}$):**
   - In `repeat` schedules, repeatedly consumes CPU cycles in every single epoch.
   - In `cache` schedules, drops to $0.0\text{ s}$ per epoch after epoch 0.
3. **Gradient Computation ($T_{\text{grad}}$):**
   - Level 3 gradient: $\approx 7.1 - 7.5\text{ s}$
   - Level 2 gradient: $\approx 3.8 - 4.1\text{ s}$
   - Drops by nearly half due to reduced polynomial ring operations.

> 🗣️ **What to say to the Professor:**
> *"When we break down the per-epoch execution time into stages (Fig. 3), the source of the speedup is crystal clear. The forward pass is invariant across schedules. However, B-cache eliminates the green alignment block entirely after epoch 0 and cuts the red gradient computation block in half."*

---

## Slide 12: Cost Model Accuracy & Policy Decision

### 📷 IMAGE TO PASTE HERE:
> **File:** `fig5_predicted_vs_measured.png` (and optionally mention `fig6_policy_horizon.png`)  
> **Placement:** Left side: `fig5_predicted_vs_measured.png`; Right side: bullet points.

### Cost Model Performance
- **Prediction vs Measurement:**
  - CostModel_v2 predicted runtime tracks actual measured runtime closely across all four schedules.
  - Correctly ranks all schedules: $T(\text{B-cache}) < T(\text{B-repeat}) < T(\text{A-cache}) < T(\text{A-repeat})$.
- **Policy Decision Matrix:**
  - If $E \ge 2$ epochs and RAM permits: Select **B-cache**.
  - If memory-constrained: Fall back to **B-repeat** (capturing the 1.18× level speedup without RAM caching).
  - Breakeven point for feature caching is reached within just 2 epochs.

> 🗣️ **What to say to the Professor:**
> *"Fig. 5 shows that our analytical CostModel_v2 accurately predicts real-world training latency. It reliably identified B-cache as optimal before training began. The policy logic is straightforward: since caching 144 ciphertexts takes negligible memory (<150 MB) and breaks even in just 2 epochs, B-cache is universally favored for multi-epoch training."*

---

## Slide 13: Scientific Rigor & Clarifications (Professor FAQs)

### Important Clarifications Anticipating Reviewer Questions
1. **Is this ciphertext-only optimizer training?**
   - **No.** It is **CKKS-assisted training**. Ciphertext gradients are decrypted at the hospital, where SGD updates and norm clipping are performed in plaintext. This avoids imprecise homomorphic division and clipping.
2. **Why is the activation error bounded?**
   - Polynomial $P_3(z)$ is accurate on $[-8, 8]$. With $L_2$ regularization and gradient clipping, **99.96% of training logits** empirically stayed within $[-8, 8]$ (only 7 logits out of 17,084 fell outside).
3. **Difference between 1.95× and 1.589× Speedups:**
   - **$1.95\times$** is the *isolated micro-benchmark speedup* for the gradient dot product operation alone.
   - **$1.589\times$** is the *end-to-end cumulative training speedup* (which includes forward pass, setup, decryption, and communication).
4. **Is PTB-XL evaluated on the official challenge endpoint?**
   - No, we formulate a project-specific binary screening task (Normal vs Abnormal) based on mapped diagnostic statements.

> 🗣️ **What to say to the Professor:**
> *"We maintain strict academic honesty in our paper: we clearly demarcate the trust boundary as CKKS-assisted, clarify that our 1.95× speedup is at the micro-operation level while cumulative speedup is 1.589×, and show that 99.96% of logits fall within the verified minimax approximation interval."*

---

## Slide 14: Conclusion & Contributions

### Summary of Accomplishments
1. **Pipeline Implementation:** Successfully built an end-to-end CKKS-assisted logistic regression pipeline on the 48-feature PTB-XL ECG dataset with 128-bit security.
2. **Workload-Aware Scheduling:** Demonstrated that choosing Level 2 for gradient entry and amortizing feature alignment yields a **$1.589\pm0.200\times$ cumulative speedup** (36.7% wall-clock reduction).
3. **Preserved Fidelity & Quality:** Maintained high gradient fidelity (max error $< 7.28\times 10^{-6}$) and baseline classification performance (ROC-AUC $0.7842$, Accuracy $0.6990$).
4. **Analytical Scheduler:** Validated a profile-guided cost model that accurately predicts schedule performance.

### Future Work
- Extending workload-aware scheduling to non-linear deep neural networks (e.g., 1D-CNNs for raw ECG waveforms).
- GPU-accelerated HE backends (e.g., OpenFHE / TenSEAL with CUDA).
- Fully encrypted optimizer updates using homomorphic gradient descent.

> 🗣️ **What to say to the Professor:**
> *"In conclusion, we have shown that workload-aware scheduling provides significant, measurable acceleration for homomorphic machine learning without changing cryptographic primitives or compromising model accuracy. Thank you, and I look forward to your questions."*

---

## Quick Reference: Image Placement Map

| Slide # | Slide Title | Image File | Location in Repository |
|:---|:---|:---|:---|
| **Slide 4** | System Architecture & Trust Boundary | `architecture_general.png` | `architecture_general.png` or `docs/ptbxl/final_research_freeze/architecture_general.png` |
| **Slide 8** | Micro-Benchmark: Latency vs Level | `fig4_latency_vs_level.png` | `fig4_latency_vs_level.png` |
| **Slide 9** | Model Convergence & Numerical Fidelity | `fig1_convergence.png` | `fig1_convergence.png` |
| **Slide 10** | End-to-End Runtime Speedup Results | `fig2_cumulative_time.png` | `fig2_cumulative_time.png` |
| **Slide 11** | Epoch Breakdown & Feature Caching | `fig3_epoch_breakdown.png` | `fig3_epoch_breakdown.png` |
| **Slide 12** | Cost Model Predicted vs Measured | `fig5_predicted_vs_measured.png` | `fig5_predicted_vs_measured.png` |

---
*Created for Shivam Mishra & Vikas Sharma | NIT Uttarakhand*
