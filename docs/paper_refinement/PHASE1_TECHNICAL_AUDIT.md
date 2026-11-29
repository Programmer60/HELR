# Phase 1 — Technical Consistency Audit Report

> [!CAUTION]
> **SUPERSEDED NOTICE (Phase 1B / Phase 1D)**:
> Note that Row **B-2** below originally proposed defining Level $k$ as $k+1$ primes. This was found to be mathematically contradictory and was **formally superseded** in `PHASE1B_CORRECTIVE_AUDIT.md` and `PHASE1D_FINAL_AUDIT.md`.
> The verified, unified convention is: **Level $k$ ($L_k$) retains exactly $k$ active RNS data primes**, where runtime query `get_levels(enc)` returns `coeff_modulus_size() == k`, and Microsoft SEAL `chain_index == k - 1`. Fresh ciphertexts are $L_7$ (7 active primes, 300 bits, `chain_index = 6`).

**Project Title**: Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data  
**Document ID**: `docs/paper_refinement/PHASE1_TECHNICAL_AUDIT.md`  
**Phase**: Phase 1 — Technical Consistency Audit and Correction (with Phase 1B/1D Superseded Notes)  
**Date**: November 14, 2026 (Updated November 15, 2026)  
**Auditor**: Antigravity Technical Audit Agent  

---

## 1. Executive Summary & Audit Scope

This document records the exhaustive technical consistency audit performed during Phase 1 of the research paper refinement. The audit evaluates the conference paper (`paper_with_graphs.tex`), its bibliography (`references.bib`), and supporting research artifacts against the verified implementation code, microbenchmarks, and experimental logs.

The audit focuses strictly on technical precision, mathematical correctness, architectural boundaries, and consistency with empirical records. As dictated by Phase 1 guidelines:
- No experimental results (speedups, runtimes, AUC, accuracy, gradient errors) are modified.
- No model retraining is performed, and locked test split (Fold 10) data is never accessed or altered.
- Narrative sections (Introduction, Related Work) are preserved except for necessary technical terminology corrections.

---

## 2. Comprehensive Technical Audit Findings (Areas A–I)

| ID | Technical Area | Current Statement in Paper | Verified Repository Evidence | Required Correction | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A-1** | **Polynomial Activation** | Fig. 1 TikZ diagram states: *"Use Chebyshev sigmoid $P(z)$"*. | Source code `run_scheduler_training.py:121-126` evaluates $P_3(z)$ as `t3 = (enc_z * enc_z * burn(enc_z, 1)) * c3`, `t1 = burn(enc_z, 2) * c1`, returning `t3 + t1 + c0`. | Update Fig. 1 to state *"Degree-3 polynomial $P_3(z)$ (power basis)"*. The circuit directly evaluates the standard monomial (power) basis, not the Chebyshev polynomial basis ($T_k$). | **Resolved in Phase 1** |
| **A-2** | **Polynomial Derivation & Domain** | Section III-E introduces $P_3(z) = 0.5 + 0.15012z - 0.001593z^3$ without documenting the approximation basis or domain. | `PTBXL_SIGMOID_CALIBRATION.md` and `FINAL_RESEARCH_REPORT.md:39` confirm coefficients were derived via Chebyshev series/minimax approximation over $[-8, 8]$ (Kim et al., 2018), where 99.44% of PTB-XL training logits lie (mean AE = 0.0589). | Explicitly state that while coefficients were derived via Chebyshev approximation on $[-8, 8]$, homomorphic evaluation is executed in the monomial basis via explicit multiplications and rescalings. | **Resolved in Phase 1** |
| **B-1** | **CKKS Modulus Accounting** | Section III-D mentions configured bit lengths $[60, 40, \dots, 60]$, but lacks a complete stage-by-stage level transition table. | `ENVIRONMENT_AND_CKKS_CONFIG.md:46-73` confirms 8 configured primes (360 bits), 1 special prime $P$ (60 bits), and fresh ciphertexts having 7 active data primes (300 bits, Level 7). | Provide a formal stage-by-stage modulus transition table distinguishing configured primes, the special key-switching prime, and active data primes across all circuit stages. | **Resolved in Phase 1** |
| **B-2** | **Level Terminology Definition** | Paper refers to "Level 3", "Level 2", and "Level 1" without defining whether "Level $k$" denotes $k$ primes or $k+1$ primes. | Runtime code `get_levels(enc)` returns `coeff_modulus_size()`. Therefore Level $k$ retains exactly $k$ active data primes ($q_0,\dots,q_{k-1}$), totaling $20 + 40k$ bits. In SEAL context chain, zero-indexed `chain_index = k - 1`. Fresh ciphertexts are $L_7$ (7 active primes, 300 bits, chain index 6). | Formally state: Level $L_k$ retains exactly $k$ active data primes. (The earlier draft definition $k+1$ primes was contradictory and is superseded). | **Superseded & Corrected in Phase 1B/1D** |
| **C-1** | **Condition B Semantics** | In informal sections or earlier drafts, Condition B was described colloquially as a "modulus switch". | `run_scheduler_training.py:199` and `ENVIRONMENT_AND_CKKS_CONFIG.md:96-110` confirm implementation is `enc_err * 1.0` invoking `Evaluator::multiply_plain` followed by automatic `Evaluator::rescale_to_next`. TenSEAL has no standalone `mod_switch_to_next`. | Strictly maintain designation: *"Plaintext multiplication by 1.0 followed by automatic rescaling (`pt_mul_one_rescale_to_next`)"*. Reject any phrasing implying standalone SEAL `ModSwitchToNext`. | **Resolved in Phase 1** |
| **D-1** | **Gradient Clipping Discrepancy** | Section III-E (Eq. 5) defined gradient clipping as coordinate-wise clamp: $\bar{\mathbf{g}}_t = \operatorname{clip}(\mathbf{g}_t, -1, 1)$. | Source code `run_scheduler_training.py:255-260, 456-461` computes $L_2$ Euclidean norm clipping: `if norm(g) > C: g = g * (C / norm(g))` with $C=1.0$. | Replace Eq. (5) with global $L_2$ norm clipping: $\bar{\mathbf{g}}_t = \mathbf{g}_t \cdot \min\left(1, \frac{C}{\|\mathbf{g}_t\|_2}\right)$ with $C = 1.0$. Update Fig. 1 TikZ equation box accordingly. | **Resolved in Phase 1** |
| **D-2** | **Batch Aggregation & Padded Slots** | Section III-E shows $\mathbf{g}_t = \frac{1}{N}\sum_{b=1}^B \mathbf{g}_{t,b} + \lambda \mathbf{w}_t$ without explaining the slot-sum aggregation and zero-padding handling. | `run_scheduler_training.py:142-155, 447-455` shows Batch 3 has 700 valid records and 7,492 zero-padded slots. Zero features produce zero error-feature products, ensuring zero slot leakage and exact unpadded division by $N=17,084$. | Clarify in text that unused SIMD slots are zero-padded in both features and labels, producing exactly zero dot-product contribution. Normalization by the exact unpadded sample count $N=17,084$ is mathematically exact. | **Resolved in Phase 1** |
| **E-1** | **Architecture & Trust Boundary** | Section III-C describes hospital-cloud partition, but exact ciphertext counts per epoch could be more explicitly broken down. | `LIMITATIONS_AND_THREAT_MODEL.md:40-56` and `run_scheduler_training.py` confirm: 147 ciphertexts transferred once at setup ($3 \times 48$ feature columns + $3 \times 1$ labels); 48 weight ciphertexts uploaded per epoch; 144 batch-gradient ciphertexts downloaded per epoch. | Enumerate exact ciphertext transmission counts in Section III-C and Section III-E to clarify bandwidth overheads. Reiterate that SGD optimizer updates occur strictly on plaintext at the hospital. | **Resolved in Phase 1** |
| **F-1** | **Cryptographic Security Assumptions** | Section III-D cites Albrecht et al. (2018), but should explicitly record the standard security parameter bounds for $N=16,384$. | `ENVIRONMENT_AND_CKKS_CONFIG.md:76-94` confirms $N=16,384$ with discrete Gaussian error ($\sigma=3.2$) and ternary secrets permits up to 438 bits for 128-bit classical security and 411 bits for 128-bit quantum security. Configured modulus is 360 bits $\le 411 \le 438$. | State the explicit standard bounds (360 bits $\le 411$ bits quantum $\le 438$ bits classical under Albrecht et al., 2018). Emphasize semi-honest threat model; disclaim differential privacy and malicious-server verification. | **Resolved in Phase 1** |
| **G-1** | **Software Version Qualification** | Section IV-A states Microsoft SEAL backend version as 3.7--4.0 range. | Binary inspection confirms TenSEAL 0.3.17 with embedded JSON 3.9.1. Upstream TenSEAL 0.3.17 links SEAL in the 3.7.x to 4.0.x series. Exact patch version cannot be determined without C++ build symbol dumping. | Retain qualified range *"Microsoft SEAL 3.7--4.0 (qualified range)"* as scientifically rigorous. Mark exact single patch-level pinning as requiring mentor/maintainer confirmation. | **Requires Mentor Confirmation** |
| **H-1** | **Dataset Partitioning & Leakage Safety** | Table I and text specify PTB-XL splits (folds 1-8 train, fold 9 val, fold 10 test). Need to verify zero leakage. | `EXPERIMENT_MANIFEST.md:19-50` confirms exhaustive reconciliation: 17,084 train, 2,146 val, 2,158 test. Fold 10 was strictly locked and never accessed during training, tuning, or scheduler selection. Evaluated once post-freeze. | Ensure text confirms that standard scaling parameters were fit strictly on folds 1-8, fold 9 was used for validation, and fold 10 was strictly isolated until post-freeze benchmark evaluation. | **Resolved in Phase 1** |
| **I-1** | **Figure 1 Terminology & Clarity** | Diagram had "Chebyshev sigmoid $P(z)$" and coordinate-wise clip equation $\operatorname{clip}(\frac{\mathbf{g}_t}{N} + \lambda \mathbf{w}_t)$. | Diagram must accurately reflect implementation verified in Areas A and D. | Update TikZ diagram to display "Degree-3 polynomial $P_3(z)$" and $L_2$ global norm clipping $\bar{\mathbf{g}}_t = \operatorname{clip}_{L_2}(\frac{\mathbf{g}_t}{N} + \lambda \mathbf{w}_t, C)$. | **Resolved in Phase 1** |
| **I-2** | **Bibliography Completeness** | Paper referenced `\bibliography{references}`, but `references.bib` was missing in root directory. | 20 unique citation keys cited across text (`cheon2017ckks`, `albrecht2018hestandard`, `wagner2020ptbxl`, etc.). | Create complete, validated `references.bib` with verified metadata for all 20 cited works. | **Resolved in Phase 1** |

---

## 3. Complete CKKS Modulus-Level Accounting Table

The table below documents the exact cryptographic and RNS modulus state at every stage of the homomorphic training loop for both Condition A (gradient entry at Level 3) and Condition B (gradient entry at Level 2).

All ciphertexts are instantiated with polynomial modulus degree $N_{\text{poly}} = 16,384$, scaling factor $\Delta = 2^{40}$, and configured coefficient modulus bit-sizes:
$$\mathbf{q} = [60, 40, 40, 40, 40, 40, 40, 60] \quad (\text{Total: } 360\text{ bits})$$

| Circuit Stage | Operation | SEAL Internal API | Condition A Level ($L_k$) | Condition A Active Primes | Condition A Modulus Bits | Condition B Level ($L_k$) | Condition B Active Primes | Condition B Modulus Bits |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Initial Context** | Context generation | `SEALContext` | — | 8 configured | 360 bits | — | 8 configured | 360 bits |
| **Special Prime ($P$)** | Key-switching prime | Reserved in SEAL | — | 1 reserved ($q_7$) | 60 bits | — | 1 reserved ($q_7$) | 60 bits |
| **Fresh Inputs ($X, y, \mathbf{w}$)**| SIMD slot encryption | `Encryptor::encrypt` | **Level 7** | 7 active ($q_0 \dots q_6$) | 300 bits | **Level 7** | 7 active ($q_0 \dots q_6$) | 300 bits |
| **Forward Linear ($\mathbf{z}$)** | Ct $\times$ Ct mul + rescale | `Evaluator::multiply` + `rescale` | **Level 6** | 6 active ($q_0 \dots q_5$) | 260 bits | **Level 6** | 6 active ($q_0 \dots q_5$) | 260 bits |
| **$z^2$ Term** | Ct $\times$ Ct mul + rescale | `Evaluator::multiply` + `rescale` | **Level 5** | 5 active ($q_0 \dots q_4$) | 220 bits | **Level 5** | 5 active ($q_0 \dots q_4$) | 220 bits |
| **$z^3$ Term** | Ct $\times$ Ct mul + rescale | `Evaluator::multiply` + `rescale` | **Level 4** | 4 active ($q_0 \dots q_3$) | 180 bits | **Level 4** | 4 active ($q_0 \dots q_3$) | 180 bits |
| **$t_3 = c_3 z^3$** | Plain mul + rescale | `Evaluator::multiply_plain` + `rescale` | **Level 3** | 4 active ($q_0 \dots q_3$) | 180 bits | **Level 3** | 4 active ($q_0 \dots q_3$) | 180 bits |
| **$t_1 = c_1 z$** | 2 level burns + plain mul + rescale | `rescale` $\times 2$ + `multiply_plain` + `rescale` | **Level 3** | 4 active ($q_0 \dots q_3$) | 180 bits | **Level 3** | 4 active ($q_0 \dots q_3$) | 180 bits |
| **Polynomial Activation ($P_3(z)$)**| Homomorphic addition | `Evaluator::add` | **Level 3** | 4 active ($q_0 \dots q_3$) | 180 bits | **Level 3** | 4 active ($q_0 \dots q_3$) | 180 bits |
| **Label Alignment** | 4 level burns on $\Enc(y)$ | `Evaluator::rescale_to_next` $\times 4$ | **Level 3** | 4 active ($q_0 \dots q_3$) | 180 bits | **Level 3** | 4 active ($q_0 \dots q_3$) | 180 bits |
| **Encrypted Error ($\Enc(e)$)** | Ct $-$ Ct subtraction | `Evaluator::sub` | **Level 3** | 4 active ($q_0 \dots q_3$) | 180 bits | **Level 3** | 4 active ($q_0 \dots q_3$) | 180 bits |
| **Condition B Intervention** | `enc_err * 1.0` | `Evaluator::multiply_plain` + `rescale` | *None (stays L3)* | 4 active ($q_0 \dots q_3$) | 180 bits | **Level 2** | 3 active ($q_0 \dots q_2$) | 140 bits |
| **Feature Alignment** | Alignment burns on $\Enc(X)$ | `Evaluator::rescale_to_next` ($\times 4$ or $\times 5$) | **Level 3** (`burn_X=4`) | 4 active ($q_0 \dots q_3$) | 180 bits | **Level 2** (`burn_X=5`) | 3 active ($q_0 \dots q_2$) | 140 bits |
| **Gradient Dot Products** | Ct $\times$ Ct mul + Galois rot sum | `Evaluator::multiply` + `rescale` + `rotate` | **Level 2** | 3 active ($q_0 \dots q_2$) | 140 bits | **Level 1** | 2 active ($q_0 \dots q_1$) | 100 bits |
| **Decryption at Hospital** | Secret key decryption | `Decryptor::decrypt` | **Level 2** | 3 active ($q_0 \dots q_2$) | 140 bits | **Level 1** | 2 active ($q_0 \dots q_1$) | 100 bits |

> **Key Takeaway**: A ciphertext designated as "Level $k$" contains exactly $k+1$ active RNS data primes. Fresh data ciphertexts enter at Level 7 with 7 active primes ($300$ data bits). Under Condition A, gradient entry occurs at Level 3 ($180$ bits) and output gradients are decrypted at Level 2 ($140$ bits). Under Condition B, gradient entry occurs at Level 2 ($140$ bits) and output gradients are decrypted at Level 1 ($100$ bits).

---

## 4. Status and Verification Summary

- **Total Technical Areas Audited**: 9 (Areas A through I)
- **Total Inconsistencies / Issues Identified**: 13
- **Total Issues Fully Resolved in Phase 1**: 12
- **Items Requiring Mentor Confirmation**: 1 (Pinnable patch-level Microsoft SEAL backend version beyond the confirmed 3.7--4.0 range)
- **Experimental Numbers Modified**: **0** (All runtimes, speedups, AUCs, accuracies, errors preserved exactly)
- **Dataset / Fold 10 Access**: **Zero** access or modification to Fold 10.
