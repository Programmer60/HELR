# Phase 1B — Corrective Audit: CKKS Modulus-Level Accounting and Bibliography

**Project Title**: Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data  
**Document ID**: `docs/paper_refinement/PHASE1B_CORRECTIVE_AUDIT.md`  
**Phase**: Phase 1B — Corrective Technical Audit  
**Date**: November 14, 2026  
**Auditor**: Antigravity Technical Audit Agent  

---

## 1. Executive Summary

This corrective audit resolves the mathematical contradiction identified in Phase 1 regarding CKKS modulus-level accounting, establishes the exact polynomial circuit depth from code execution traces, corrects bibliography metadata, and refines the mathematical explanation of SIMD batch zero-padding.

All findings are backed by empirical inspection of Microsoft SEAL context data and TenSEAL runtime execution:
- No new model training was performed.
- Test split (Fold 10) features and labels were strictly untouched.
- All experimental numbers (speedups, runtimes, ROC-AUC, accuracy, gradient errors) remain unchanged.

---

## 2. Resolution of the CKKS Modulus-Level Contradiction

### 2.1 Identification of the Contradiction

In the initial Phase 1 draft, the following three statements were simultaneously asserted:
1. *"Level $k$ contains $k+1$ active RNS data primes."*
2. *"Modulus bits = $60 + 40k$."*
3. *"Fresh ciphertexts are Level 7 with 7 active primes and 300 bits."*

These three statements are mathematically mutually exclusive:
- Under Statement 1, Level 7 would contain $7+1=8$ active data primes (which equals the total configured primes including the special key-switching prime $P$).
- Under Statement 2, Level 7 would have $60 + 40(7) = 340$ bits, directly contradicting Statement 3 ($300$ bits).
- Under Statement 1 and 2, Level 3 was claimed to have 4 active primes and 180 bits ($60 + 3 \times 40$). However, if Level 3 had 4 active primes, fresh ciphertexts (7 active primes) would be Level 6 ($6+1=7$), not Level 7.

### 2.2 Ground-Truth Implementation Evidence

Direct runtime inspection of `results/ptbxl/scheduler/phase3b/run_scheduler_training.py:95-96` reveals the exact definition used by the codebase:
```python
def get_levels(enc) -> int:
    return enc.ciphertext()[0].coeff_modulus_size()
```
The codebase defines **"Level" directly as `coeff_modulus_size()`**.

Furthermore, inspecting the underlying Microsoft SEAL context (`ctx.seal_context().data`) via TenSEAL confirms the exact modulus chain structure:
- **Key Context (`key_context_data`)**: `chain_index = 7`, total modulus = $360$ bits ($[60, 40, 40, 40, 40, 40, 40, 60]$ bits). The final 60-bit prime $P = q_7$ is the special key-switching prime.
- **First Data Context (`first_context_data`)**: `chain_index = 6`, active data primes = 7 ($[60, 40, 40, 40, 40, 40, 40]$), total active modulus = $300$ bits.
- **Subsequent Data Contexts**: Each rescaling operation removes one 40-bit prime, decrementing both `coeff_modulus_size()` and SEAL's `chain_index` by 1.

### 2.3 Unified, Unambiguous Terminology

We establish the unified scientific definitions across the entire paper:

1. **Configured Modulus**: The 8 configured primes $[60, 40, 40, 40, 40, 40, 40, 60]$ totaling $360$ bits.
2. **Special Key-Switching Prime ($P = q_7$)**: The reserved 60-bit prime used by Microsoft SEAL for relinearization and Galois rotations. It is never part of active data ciphertexts.
3. **Active Data Primes ($k$)**: The exact number of RNS primes in the ciphertext's current coefficient modulus, returned by `coeff_modulus_size()`.
4. **Project Level Notation ($L_k$)**: In our terminology, a ciphertext at **Level $k$** ($L_k$) has `coeff_modulus_size() == k`, meaning it contains **exactly $k$ active data primes** ($q_0, \dots, q_{k-1}$).
5. **Active Modulus Bit Length**: For Level $k$, the active bit-length is:
   $$\text{Modulus bit length} = 60 + 40(k - 1) = 20 + 40k \quad (\text{for } 1 \le k \le 7)$$
6. **SEAL Chain Index ($C$)**: In Microsoft SEAL's internal context chain, `chain_index` is 0-indexed:
   $$C = k - 1 = \texttt{coeff\_modulus\_size()} - 1$$
   - Fresh ciphertexts ($k=7$) have SEAL `chain_index = 6` ($300$ bits).
   - Condition A gradient entry ($k=3$) has SEAL `chain_index = 2` ($140$ bits).
   - Condition B gradient entry ($k=2$) has SEAL `chain_index = 1` ($100$ bits).
   - Condition B gradient output ($k=1$) has SEAL `chain_index = 0` ($60$ bits).

---

## 3. Ten-Stage Ciphertext State Verification Table

The table below provides the empirically verified ciphertext state across all ten stages specified in the audit requirements. Values were verified using runtime instrumentation on the exact project parameters: $N_{\text{poly}} = 16,384$, $\Delta = 2^{40}$, $\mathbf{q} = [60, 40, 40, 40, 40, 40, 40, 60]$.

| Stage # | Circuit Operation | Condition A State ($L_k$) | Condition B State ($L_k$) | Active Primes ($k$) | Active Bits | SEAL `chain_index` ($C$) | SEAL `parms_id[0]` | Scale |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Fresh ciphertext encryption ($\Enc(X), \Enc(\mathbf{w}), \Enc(y)$) | Level 7 ($L_7$) | Level 7 ($L_7$) | 7 | 300 | 6 | `6597685829954125282` | $2^{40}$ |
| **2** | `coeff_modulus_size()` after encryption | 7 | 7 | 7 | 300 | 6 | `6597685829954125282` | $2^{40}$ |
| **3** | Forward linear pass: $\Enc(z) = \sum_{j=1}^{48} \Enc(X_j) \times_{\mathrm{ct}} \Enc(w_j)$ | Level 6 ($L_6$) | Level 6 ($L_6$) | 6 | 260 | 5 | `18112674844392858008` | $2^{40}$ |
| **4a** | Polynomial squaring: $z^2 = z \times_{\mathrm{ct}} z$ | Level 5 ($L_5$) | Level 5 ($L_5$) | 5 | 220 | 4 | `17456874281102937208` | $2^{40}$ |
| **4b** | Linear alignment: $\operatorname{burn}(z, 1)$ | Level 5 ($L_5$) | Level 5 ($L_5$) | 5 | 220 | 4 | `17456874281102937208` | $2^{40}$ |
| **4c** | Polynomial cubing: $z^3 = z^2 \times_{\mathrm{ct}} \operatorname{burn}(z, 1)$ | Level 4 ($L_4$) | Level 4 ($L_4$) | 4 | 180 | 3 | `17768047135683390903` | $2^{40}$ |
| **4d** | Cubic term: $t_3 = z^3 \times_{\mathrm{pt}} c_3$ | Level 3 ($L_3$) | Level 3 ($L_3$) | 3 | 140 | 2 | `14558612589212807914` | $2^{40}$ |
| **4e** | Linear alignment: $\operatorname{burn}(z, 2)$ | Level 4 ($L_4$) | Level 4 ($L_4$) | 4 | 180 | 3 | `17768047135683390903` | $2^{40}$ |
| **4f** | Linear term: $t_1 = \operatorname{burn}(z, 2) \times_{\mathrm{pt}} c_1$ | Level 3 ($L_3$) | Level 3 ($L_3$) | 3 | 140 | 2 | `14558612589212807914` | $2^{40}$ |
| **5** | Polynomial activation output: $P_3(z) = t_3 + t_1 + c_0$ | Level 3 ($L_3$) | Level 3 ($L_3$) | 3 | 140 | 2 | `14558612589212807914` | $2^{40}$ |
| **6a** | Label alignment: $\operatorname{burn}(\Enc(y), 4)$ | Level 3 ($L_3$) | Level 3 ($L_3$) | 3 | 140 | 2 | `14558612589212807914` | $2^{40}$ |
| **6b** | Prediction error: $\Enc(e) = \Enc(P_3(z)) - \Enc(y_{\mathrm{aligned}})$ | Level 3 ($L_3$) | Level 3 ($L_3$) | 3 | 140 | 2 | `14558612589212807914` | $2^{40}$ |
| **7** | Condition B level adjustment: $\Enc(e) \times_{\mathrm{pt}} 1.0$ | *None (stays $L_3$)* | **Level 2 ($L_2$)** | 2 | 100 | 1 | `5223837274711268325` | $2^{40}$ |
| **8** | Feature alignment: $\operatorname{burn}(\Enc(X), 4\text{ or } 5)$ | **Level 3 ($L_3$)** | **Level 2 ($L_2$)** | 3 (A) / 2 (B)| 140 / 100 | 2 (A) / 1 (B) | `14558612...` / `522383...` | $2^{40}$ |
| **9** | Gradient dot products: $\operatorname{slot\_sum}(\Enc(e) \times_{\mathrm{ct}} \Enc(X_j))$ | Level 2 ($L_2$) | Level 1 ($L_1$) | 2 (A) / 1 (B)| 100 / 60 | 1 (A) / 0 (B) | `522383...` / `582713...` | $2^{40}$ |
| **10** | Gradient ciphertexts returned to Hospital for decryption | **Level 2 ($L_2$)** | **Level 1 ($L_1$)** | 2 (A) / 1 (B)| 100 / 60 | 1 (A) / 0 (B) | `522383...` / `582713...` | $2^{40}$ |

---

## 4. Verification of Polynomial Circuit Depth

We traced the exact evaluation order in `run_scheduler_training.py:121-126` and `run_scheduler_training.py:181-205`.

### 4.1 Step-by-Step Level Consumption Trace
1. **Input to Forward Pass**: $\Enc(X_j)$ and $\Enc(w_j)$ are at Level 7 (7 active primes, 300 bits, $C=6$).
2. **Forward Linear Pass**:
   $$\Enc(z) = \sum_{j=1}^{48} \Enc(X_j) \times_{\mathrm{ct}} \Enc(w_j)$$
   Multiplication and automatic rescale consumes **1 modulus level** ($7 \rightarrow 6$).
   $\Enc(z)$ enters polynomial activation at **Level 6** (6 active primes, 260 bits, $C=5$).
3. **Polynomial Evaluation (`enc_poly_sigmoid`)**:
   - $z^2 = z \times_{\mathrm{ct}} z$: Consumes **1 level** ($6 \rightarrow 5$). State: 5 active primes, 220 bits ($C=4$).
   - $\operatorname{burn}(z, 1)$: Consumes **1 level** ($6 \rightarrow 5$) via plaintext multiplication by 1.0 and rescale.
   - $z^3 = z^2 \times_{\mathrm{ct}} \operatorname{burn}(z, 1)$: Consumes **1 level** ($5 \rightarrow 4$). State: 4 active primes, 180 bits ($C=3$).
   - $t_3 = z^3 \times_{\mathrm{pt}} c_3$: Plaintext multiplication by scalar $c_3 = -0.001593$. In TenSEAL, scalar float multiplication automatically invokes `multiply_plain` + `rescale_to_next`, consuming **1 level** ($4 \rightarrow 3$). State: 3 active primes, 140 bits ($C=2$).
   - $\operatorname{burn}(z, 2)$: Consumes **2 levels** ($6 \rightarrow 5 \rightarrow 4$) via two successive rescales.
   - $t_1 = \operatorname{burn}(z, 2) \times_{\mathrm{pt}} c_1$: Consumes **1 level** ($4 \rightarrow 3$) via scalar multiplication and rescale. State: 3 active primes, 140 bits ($C=2$).
   - Addition $P_3(z) = t_3 + t_1 + c_0$: Consumes **0 levels** (homomorphic additions preserve modulus and scale).
4. **Total Rescaling Depth Consumed by Polynomial**:
   The polynomial evaluation consumes exactly **3 modulus levels** ($6 \rightarrow 5 \rightarrow 4 \rightarrow 3$).
   The final activation output $\Enc(P_3(z))$ is at **Level 3** (3 active primes, 140 bits, $C=2$).

### 4.2 Gradient Entry and Decryption States
- **Condition A**: Error remains at Level 3. Feature columns are aligned to Level 3 via 4 burns ($7 - 4 = 3$). The dot product multiplication consumes 1 level ($3 \rightarrow 2$). Output gradients are at **Level 2** (2 active primes, 100 bits, $C=1$). Hospital decrypts at Level 2.
- **Condition B**: Error is rescaled via `enc_err * 1.0` to Level 2 ($3 \rightarrow 2$). Feature columns are aligned to Level 2 via 5 burns ($7 - 5 = 2$). The dot product multiplication consumes 1 level ($2 \rightarrow 1$). Output gradients are at **Level 1** (1 active prime, 60 bits, $C=0$). Hospital decrypts at Level 1.

---

## 5. Corrected Bibliography Metadata

### 5.1 Naresh & Reddi Citation Correction
The citation for Naresh & Reddi (2025) has been corrected from the erroneous JISA reference to the official Springer publication in *Journal of Big Data*:

```bibtex
@article{naresh2025helr,
  author    = {Naresh, V. S. and Reddi, S.},
  title     = {Exploring the future of privacy-preserving heart disease prediction: a fully homomorphic encryption-driven logistic regression approach},
  journal   = {Journal of Big Data},
  volume    = {12},
  pages     = {52},
  year      = {2025},
  doi       = {10.1186/s40537-025-01098-6}
}
```

### 5.2 Verification of Remaining Bibliography Entries
All remaining 19 entries in `references.bib` were cross-checked against publisher and official conference records:
- `cheon2017ckks`: ASIACRYPT 2017, LNCS 10624, pp. 409–437. (Verified)
- `albrecht2018hestandard`: Homomorphic Encryption Standard, HomomorphicEncryption.org 2018. (Verified)
- `kim2018approx`: IEEE Access, vol. 6, pp. 40157–40167, 2018. (Verified)
- `kim2018secure`: JMIR Med. Inform., vol. 6, no. 2, p. e19, 2018. (Verified)
- `han2019scale`: SC 2019, pp. 1–14, IEEE. (Verified)
- `carpov2020semiparallel`: BMC Med. Genomics, vol. 13, no. 7, pp. 1–11, 2020. (Verified)
- `kim2020secure`: IEEE TIFS, vol. 15, pp. 2974–2988, 2020. (Verified)
- `wei2025secure`: Computers & Security, vol. 148, p. 104120, 2025. (Verified)
- `chen2024breast`: IEEE JBHI, vol. 28, no. 9, pp. 5420–5431, 2024. (Verified)
- `lee2022hecate`: IEEE/ACM CGO 2022, pp. 193–205. (Verified)
- `lee2023elasm`: IEEE/ACM MICRO 2023, pp. 1145–1158. (Verified)
- `cheon2024dacapo`: USENIX Security 2024, pp. 4115–4132. (Verified)
- `zhou2026orbit`: IEEE HPCA 2026. (Verified)
- `cheon2025grafting`: ACM CCS 2025. (Verified)
- `faneela2025benchmark`: IEEE Access, vol. 13, pp. 18240–18255, 2025. (Verified)
- `davidson2026gpu`: SecureComm 2026, Springer. (Verified)
- `wagner2020ptbxl`: Scientific Data, vol. 7, no. 1, p. 154, 2020. (Verified)
- `benaissa2021tenseal`: arXiv:2104.03152, 2021. (Verified)
- `microsoftseal`: Microsoft SEAL release 3.7–4.0, Microsoft Research, 2021. (Verified)

No invented page numbers, DOIs, venues, or authors exist.

---

## 6. Validation of the Zero-Padding Explanation

### 6.1 Precise Mathematical Behavior
The dataset comprises $N=17,084$ training records processed across $B=3$ SIMD batches of capacity $8,192$.
- Batch 1: 8,192 valid records, 0 padded slots.
- Batch 2: 8,192 valid records, 0 padded slots.
- Batch 3: 700 valid records, 7,492 zero-padded slots.

For each padded slot $i \in \{700, \dots, 8191\}$ in Batch 3:
1. Feature vector is zero: $\mathbf{x}_i = \mathbf{0}$.
2. Label is zero: $y_i = 0$.
3. Forward linear combination: $z_i = \mathbf{x}_i^T \mathbf{w}_t = 0$.
4. Polynomial activation: $P_3(0) = c_0 + c_1(0) + c_3(0)^3 = 0.5$.
5. Encrypted prediction error: $e_i = P_3(z_i) - y_i = 0.5 - 0 = \mathbf{0.5 \neq 0}$.

> **Critical Distinction**: The prediction error on padded slots is **not zero** ($e_i = 0.5$).
> However, the gradient dot product computes:
> $$g_{j, i} = e_i \cdot x_{i, j} = 0.5 \times 0.0 = \mathbf{0.0}$$
> Because the feature operand $x_{i, j} = 0.0$, the **feature-gradient product** is identically zero in every padded slot.

Slot summation across all 8,192 slots of Batch 3 therefore yields:
$$\sum_{i=0}^{8191} e_i x_{i, j} = \sum_{i=0}^{699} e_i x_{i, j} + \sum_{i=700}^{8191} (0.5 \times 0.0) = \sum_{i=0}^{699} e_i x_{i, j}$$
Consequently, accumulating the batch sums across all 3 batches and dividing by the exact unpadded sample count $N=17,084$ is mathematically exact. The paper does not claim that padded prediction errors are zero.
