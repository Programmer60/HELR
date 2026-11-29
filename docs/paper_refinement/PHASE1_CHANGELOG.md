# Phase 1, 1B, 1C, 1D, 1D.1, 1D.2 & 1D.3 — Master Paper Refinement Changelog

**Project**: Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data  
**Document ID**: `docs/paper_refinement/PHASE1_CHANGELOG.md`  
**Phase**: Phase 1 Refinement Suite (Phase 1 through Phase 1D.3 Final Refinement)  
**Date**: November 17, 2026  
**Primary Files Maintained**:
- `paper_with_graphs.tex` (Project root, `docs/ptbxl/final_research_freeze/paper_with_graphs.tex`, and `paper_final.tex`)
- `main.tex` (Identical synchronized Overleaf root document)
- `paper_final.tex` (Synchronized manuscript copy)
- `references.bib` (Project root & `docs/ptbxl/final_research_freeze/references.bib`)
- `overleaf_project.zip` (Complete Overleaf submission bundle)
- `docs/paper_refinement/PHASE1D3_FINAL_AUDIT.md` (Final audit report)

---

## 1. Summary of Changes

This changelog records the complete, chronological history of technical audits, corrections, and refinements performed on the manuscript. It tracks mathematical formulations, circuit modulus accounting, bibliographic metadata, empirical calibration distinctions, runtime ground truth, and stability mechanics.

**Experimental Freeze Notice**:
- **Zero experimental numbers, runtimes, speedups, or validation metrics were changed.**
- **No models were retrained, no new benchmarks or scheduler evaluations were run, and Fold 10 was strictly untouched.**
- **All numerical claims and timings are checked directly against the frozen raw JSON `results/ptbxl/scheduler/phase3b/phase3b_training_results.json`.**

---

## 2. Phase 1 & Phase 1B Itemized Changelog

### Change 1: Architecture Figure (Fig. 1) — Equations & Terminology
- **File**: `paper_with_graphs.tex`
- **Location**: Section III-C, Figure 1 (`\begin{tikzpicture}`)
- **Original Content**:
  - Left Box 03: `\mathbf w_{t+1}=\mathbf w_t-\eta\,\clipg\!\left(\frac{\mathbf g_t}{N}+\lambda\mathbf w_t\right)`
  - Right Box 02: *"Use Chebyshev sigmoid $P(z)$"*
- **Corrected Content**:
  - Left Box 03: `\mathbf w_{t+1}=\mathbf w_t-\eta\,\bar{\mathbf g}_t,\ \bar{\mathbf g}_t=\operatorname{clip}_{L_2}\!\left(\mathbf g_t,\,C\right)`
  - Right Box 02: *"Degree-3 polynomial $P_3(z)$"*
- **Rationale**:
  - `run_scheduler_training.py:255-260, 456-461` performs global $L_2$ Euclidean norm clipping with threshold $C=1.0$, not coordinate-wise clamping.
  - `run_scheduler_training.py:121-126` evaluates $P_3(z)$ in the monomial basis via explicit multiplications and rescalings, not via Chebyshev recurrence.

---

### Change 2: Section III-C — Communication Protocol Breakdown
- **File**: `paper_with_graphs.tex`
- **Location**: Section III-C (Hospital--Cloud Architecture and Trust Boundary)
- **Change**: Explicitly documented transmission volumes:
  - Setup: $147$ ciphertexts transferred once ($3 \times 48 = 144$ feature columns $\Enc(X)$ plus $3 \times 1 = 3$ labels $\Enc(y)$) along with public evaluation keys $\{pk, evk\}$.
  - Per-Epoch: $48$ weight ciphertexts $\Enc(\mathbf{w}_t)$ uploaded; $B \times D = 3 \times 48 = 144$ batch-gradient ciphertexts downloaded.
  - Re-stated that plaintext optimizer updates and patient data remain strictly confined to the hospital.

---

### Change 3: Section III-D — Resolution of CKKS Modulus Contradiction & Table III
- **File**: `paper_with_graphs.tex`
- **Location**: Section III-D (CKKS Configuration and SIMD Batching)
- **Contradiction Resolved**:
  - *Previous Draft Contradiction*: Claimed "Level $k$ has $k+1$ active data primes", "Modulus bits = $60 + 40k$", and "Fresh ciphertexts are Level 7 with 7 active primes and 300 bits". These three assertions were mutually contradictory.
- **Corrected Definition & Derivation**:
  - Code inspection of `run_scheduler_training.py:95-96` (`get_levels(enc)`) confirms that the project's Level notation is literally `coeff_modulus_size()`.
  - Therefore, **Level $k$ ($L_k$) retains exactly $k$ active RNS data primes** ($q_0, \dots, q_{k-1}$).
  - Active modulus bit-length: $\sum_{i=0}^{k-1} \log q_i = 60 + 40(k - 1) = 20 + 40k$ bits.
  - In Microsoft SEAL's internal context chain, zero-indexed $\texttt{chain\_index} = k - 1$.
- **Corrected Table~\ref{tab:levels}**: Modulus accounting standardized across all stages ($L_7 \to 7$ primes / $300$b down to $L_1 \to 1$ prime / $60$b).

---

### Change 4: Section III-E — Polynomial Activation Evaluation & Condition B Semantics
- **File**: `paper_with_graphs.tex`
- **Location**: Section III-E (Encrypted Logistic-Regression Circuit)
- **Change**:
  - Documented that $P_3(z)$ coefficients were derived from a Chebyshev series on $[-8, 8]$ covering 99.44% of training logits (mean AE = $0.0589$), but evaluated in the homomorphic circuit strictly in the monomial (power) basis: $z^2 = z \cdot z$ ($L_6 \rightarrow L_5$), $z^3 = z^2 \cdot \operatorname{burn}(z,1)$ ($L_5 \rightarrow L_4$), $t_3 = z^3 \cdot c_3$ ($L_4 \rightarrow L_3$), $t_1 = \operatorname{burn}(z,2) \cdot c_1$ ($L_4 \rightarrow L_3$), and summation with $c_0 = 0.5$ ($L_3$).
  - Corrected activation output state to **Level 3 (3 active primes, 140 bits, SEAL `chain_index = 2`)**.
  - Documented Condition B level adjustment as `pt_mul_one_rescale_to_next` (`enc_err * 1.0`), moving the error from Level 3 to Level 2 (2 active primes, 100 bits, SEAL `chain_index = 1`).

---

### Change 5: Section III-E — Gradient Equations & Exact SIMD Zero-Padding Explanation
- **File**: `paper_with_graphs.tex`
- **Location**: Section III-E, Equations (6)–(9)
- **Change**:
  - Replaced coordinate-wise clamp with global $L_2$ norm clipping:
    $$\bar{\mathbf{g}}_t = \mathbf{g}_t \cdot \min\!\left(1, \frac{C}{\|\mathbf{g}_t\|_2}\right) \quad (C = 1.0)$$
  - **Refined Zero-Padding Explanation**: Explicitly clarified that on padded slots in Batch 3, the linear logit is $z_i = 0$ and the polynomial activation evaluates to $P_3(0) = 0.5$. While the intermediate prediction error is non-zero ($e_i = 0.5 - 0 = 0.5$), the homomorphic dot product multiplies this error by zero feature values ($e_i \cdot x_{i,j} = 0.5 \times 0.0 = 0.0$). Thus, **padded feature-gradient products are identically zero**, and division by the exact sample count $N=17,084$ is exact without slot bleeding.

---

### Change 6: Section IV-A — Environment Version Qualifications
- **File**: `paper_with_graphs.tex`
- **Location**: Section IV-A (Experimental Setup)
- **Change**: Qualified Microsoft SEAL as *"version 3.7--4.0 (qualified range)"*. Note: Further refined in Change 27.

---

### Change 7: Bibliography Corrections (`references.bib`)
- **File**: `references.bib` (and sync targets)
- **Naresh & Reddi (2025) Correction**:
  - Corrected erroneous JISA attribution to official Springer publication in *Journal of Big Data*:
    - **Authors**: Naresh, V. S., and Reddi, S.
    - **Title**: *"Exploring the future of privacy-preserving heart disease prediction: a fully homomorphic encryption-driven logistic regression approach"*
    - **Journal**: *Journal of Big Data*, Volume 12, Article 52, 2025.
    - **DOI**: `10.1186/s40537-025-01098-6`.

---

## 3. Phase 1C Corrections

### Change 8: Table III Header & Column Formatting (`paper_with_graphs.tex`)
- **File**: `paper_with_graphs.tex` (and sync targets)
- **Location**: Section III-D, Table III (`\begin{table}[!t]`, `\label{tab:levels}`)
- **Changes**:
  - Replaced ambiguous header `"Level (C)"` with `"Project Level (SEAL chain index)"`.
  - Wrapped table in `\resizebox{\columnwidth}{!}{...}` with two-line header cells (`\begin{tabular}{@{}c@{}}Project Level\\(SEAL chain index)\end{tabular}`).
  - Preserved audited modulus-level values ($L_7(6) \to 7$ primes / $300$b down to $L_1(0) \to 1$ prime / $60$b).
  - Eliminates potential overfull `\hbox` warnings in IEEE column layout.

---

### Change 9: Privacy Trust Boundary Clarification (`paper_with_graphs.tex`)
- **File**: `paper_with_graphs.tex` (and sync targets)
- **Locations**: Abstract, Section III-C, and Figure 1 TikZ diagram
- **Changes**:
  - Disambiguated data transfer boundaries: plaintext patient records and the secret key $sk$ remain strictly confined to the trusted Hospital, while encrypted feature/label ciphertexts $\Enc(X), \Enc(y)$ and public/evaluation keys are transmitted to the untrusted CSP.
  - Figure 1 TikZ text updated to reflect that the CSP receives ciphertexts and holds no plaintext data or secret key, while the hospital retains plaintext records, decrypts gradients, and optimizes model parameters locally.

---

### Change 10: Figure & Table Prose Cross-References (`paper_with_graphs.tex`)
- **File**: `paper_with_graphs.tex` (and sync targets)
- **Locations**: Section III-A, Section III-C, Section III-F
- **Changes**:
  - Added explicit cross-reference to `Table~\ref{tab:splits}` in Section III-A.
  - Added explicit cross-reference to `Fig.~\ref{fig:ckks_hospital_cloud}` in Section III-C.
  - Added explicit cross-reference to `Table~\ref{tab:schedules}` in Section III-F.
  - Verified that all 5 figures and 6 tables have active, unbroken references in the text.

---

### Change 11: Bibliography Entry Refinements (`references.bib`)
- **File**: `references.bib` (and sync targets)
- **Changes**:
  - `faneela2025benchmark`: Updated to authentic authors and preprint identifier: S. Faneela, G. Ahmad, S. Jan, W. J. Buchanan, arXiv:2503.11216. **[SUPERSEDED — DO NOT USE; see Change 21 for official complete author list from arXiv:2503.11216]**
  - `wei2025secure`: Appended qualification note: `note = {Provisional/forthcoming journal article; under review}`.
  - `davidson2026gpu`: Appended qualification note: `note = {Advance conference preprint; pending final proceedings indexation}`. **[SUPERSEDED — DO NOT USE; entry removed in Change 14 as unverified]**
  - Preserved verified Naresh & Reddi *Journal of Big Data* citation with DOI `10.1186/s40537-025-01098-6`.

---

### Change 12: Overleaf Project Packaging (`overleaf_project.zip`)
- **Archive File**: `overleaf_project.zip`
- **Initial Size**: 360 KB archive. **[SUPERSEDED — DO NOT USE; see Change 29 for final archive size and SHA-256]**
- **Contents**: `main.tex`, `paper_with_graphs.tex`, `references.bib`, and all 4 original experiment figures (`fig1_convergence.png`, `fig2_cumulative_time.png`, `fig4_latency_vs_level.png`, `fig5_predicted_vs_measured.png`).

---

## 4. Phase 1D Corrections

### Change 13: Polynomial Calibration & Sigmoid Evidence Reconciliation
- **File**: `paper_with_graphs.tex` (and sync targets: `paper_final.tex`, `main.tex`)
- **Location**: Section III-E, lines 300–302
- **Changes**:
  - Transparently reported that the initial 99.44% logit interval and 0.0589 MAE were evaluated on the with-intercept baseline model ($b=0.5846$), while in the zero-mean no-intercept CKKS convention, $[-8, 8]$ encloses 99.57% of baseline-weight logits (mean AE 0.0667) and 99.96% of trained CKKS model logits (mean AE 0.0302, with only 10 out-of-$[0,1]$ predictions).
  - Explicitly clarified that homomorphic numerical arithmetic fidelity ($\le 7.28 \times 10^{-6}$) does not eliminate the algebraic approximation error of $P_3(z)$ relative to exact $\sigma(z)$.

---

### Change 14: Full Bibliography Overhaul Against Official Publisher Records
- **File**: `references.bib` (and sync targets)
- **Changes**:
  - `han2019scale`: Corrected to AAAI-19, Vol. 33, No. 01, pp. 9466–9473. **[SUPERSEDED — DO NOT USE; incorrect page range; see Change 17 for official pages 9466–9471]**
  - `carpov2020semiparallel`: Corrected authors to S. Carpov, N. Gama, M. Georgieva, J. R. Troncoso-Pastoriza, *BMC Med. Genomics*, 13(Suppl 7):88, 2020, DOI `10.1186/s12920-020-0723-0`.
  - `chen2024breast`: Corrected journal to *The Computer Journal*, 67(8):2667–2676, 2024, DOI `10.1093/comjnl/bxae035`.
  - `kim2020secure`: Corrected to M. Kim, J. Lee, L. Ohno-Machado, X. Jiang, *IEEE TIFS*, 15:695–710, 2020, DOI `10.1109/TIFS.2019.2926444`.
  - `wei2025secure`: Corrected to S. Wei et al., *International Journal of Information and Computer Security*, 28(4):424–444, 2025, DOI `10.1504/IJICS.2025.150024`.
  - `kim2018approx`: Corrected to Cryptology ePrint Archive Report 2018/402. **[SUPERSEDED — DO NOT USE; incorrect ePrint report number; see Change 17 for official Report 2018/254]**
  - `lee2023elasm`: Corrected venue to USENIX Security '23, pp. 5897–5914. **[SUPERSEDED — DO NOT USE; incorrect page range; see Change 17 for official pages 4697–4714]**
  - `cheon2024dacapo`: Corrected authors and venue to USENIX Security '24, pp. 4115–4132. **[SUPERSEDED — DO NOT USE; incorrect page range; see Change 21 for official proceedings pages 6993–7010]**
  - `zhou2026orbit`: Corrected venue to USENIX Security '26 (forthcoming). **[SUPERSEDED — DO NOT USE; see Change 21 for published pages 61–80]**
  - `cheon2025grafting`: Corrected metadata and DOI `10.1145/3719027.3765083` (ACM CCS 2025). **[SUPERSEDED — DO NOT USE; incomplete author list; see Change 21 for official 7-author list and pages 1098–1112]**
  - `davidson2026gpu`: Removed from bibliography as unverified; Section II text adjusted.

---

### Change 15: Superseded Notices on Modulus Accounting
- **Files**: `docs/paper_refinement/PHASE1_TECHNICAL_AUDIT.md`, `docs/ptbxl/final_research_freeze/FINAL_RESEARCH_REPORT.md`
- **Changes**:
  - Embedded formal superseded banners resolving early draft contradictions.
  - Reinforced project-wide convention: **Level $k$ ($L_k$) retains exactly $k$ active RNS data primes**, where runtime `get_levels(enc)` returns `coeff_modulus_size() == k`, and Microsoft SEAL `chain_index == k - 1`.

---

### Change 16: Final Package Rebuild & SHA-256 Verification
- **Archive**: `overleaf_project.zip` (360,792 bytes, SHA-256: `46404a7ea05ad67fe3ba7e28a6dbc15ab25b73c07db3aa7cd0b1f458d22ee534`). **[SUPERSEDED — DO NOT USE; see Change 29 for final archive size and SHA-256]**
- **Audit Report**: Created `docs/paper_refinement/PHASE1D_FINAL_AUDIT.md`.
- **Test Status**: All 34 pytest unit tests pass cleanly.
- **Scientific Verdict**: **PASS — Ready for Mentor Review**.

---

## 5. Phase 1D.1 Targeted Corrections and Evidence Closure

### Change 17: Official Publisher Page Numbers and Entry Corrections (`references.bib`)
- **File**: `references.bib` (and synchronized to `docs/ptbxl/final_research_freeze/references.bib`, `brain/references.bib`)
- **Modifications**:
  - `han2019scale`: Corrected page numbers to **`9466--9471`** (AAAI-19 Vol. 33, No. 01, pp. 9466–9471).
  - `lee2022hecate`: Corrected page numbers to **`193--204`** (IEEE/ACM CGO 2022, pp. 193–204).
  - `lee2023elasm`: Corrected page numbers to **`4697--4714`** (32nd USENIX Security Symposium 2023, pp. 4697–4714).
  - `kim2018approx`: Corrected official title to *"Logistic Regression Model Training based on the Approximate Homomorphic Encryption"* and report number to **Report 2018/254** on Cryptology ePrint Archive (`https://eprint.iacr.org/2018/254`).
  - Audited and constructed a full 19-entry official verification table across all references in `docs/paper_refinement/PHASE1D_FINAL_AUDIT.md`.
  - Citation parity confirmed: 19 cited in LaTeX, 19 defined in BibTeX, 0 undefined citations.

---

### Change 18: Historical A-repeat Timing Discrepancy Identified and Superseded
- **Files**: `docs/paper_refinement/PHASE1D_FINAL_AUDIT.md`, `paper_with_graphs.tex`
- **Analysis**:
  - Historical values ($122.38\text{ s}$, $134.19\text{ s}$, $151.63\text{ s}$) from commit `1f71d25` in `docs/ptbxl/SCHEDULER_PHASE3B_TRAINER_INTEGRATION.md` (Table 4.2) were compared with the frozen raw JSON results ($122.3596\text{ s}$, $150.8984\text{ s}$, $134.9462\text{ s}$).
  - Discrepancies of $-0.7562\text{ s}$ and $+0.7316\text{ s}$ cannot be obtained by simple transposition and rounding.
  - **Resolution**: The historical per-seed runtime values were found to disagree with the frozen raw JSON results and were superseded. Their exact computational origin remains unresolved. **[SUPERSEDED — DO NOT USE; see Change 31 for the corrected provenance statement.]** ~~All active tables and manuscripts are derived directly and strictly from `results/ptbxl/scheduler/phase3b/phase3b_training_results.json`.~~ The frozen raw JSON is the designated single source of truth for Phase 3B runtime results. Active manuscript runtime values were checked and verified against this artifact. Automatic generation of manuscript tables is not claimed because no single committed generation script has been identified.

---

### Change 19: Mathematical Clarification of Gradient Approximation Error ($\text{Max AE} = 0.19317$)
- **Files**: `paper_with_graphs.tex`, `main.tex`, `paper_final.tex`, `docs/paper_refinement/PHASE1D_FINAL_AUDIT.md`
- **Modifications**:
  - Integrated explicit mathematical clarification into Section III-E (line 301):
    $\mathbf{g}_{\mathrm{exact}} = \frac{1}{N}\mathbf{X}^T(\sigma(\mathbf{X}\mathbf{w})-\mathbf{y})$,
    with coordinate-wise maximum absolute error $\|\mathbf{g}_{\mathrm{poly}} - \mathbf{g}_{\mathrm{exact}}\|_\infty = 0.19317$ (mean coordinate error $0.03439$, $\ell_2$ error $0.32047$).
  - Clarified that evaluation uses exact transcendental sigmoid $\sigma(z)$, normalizes by unpadded $N = 17,084$ before comparison, and is evaluated prior to client-side gradient clipping ($\tau = 1.0$). $L_2$ regularization cancels identically.
  - Linked directly to the preregistered feasibility threshold $\varepsilon_{\mathrm{grad}} \le 0.20$ from `PTBXL_SIGMOID_CALIBRATION.md` Section 8. Note: Further refined in Change 26.

---

### Change 20: Overleaf Archive Rebuild, Verification, and Evidence Closure
- **Files**: `overleaf_project.zip`, `docs/paper_refinement/PHASE1D_FINAL_AUDIT.md`
- **Actions**:
  - Rebuilt `overleaf_project.zip` (362,810 bytes). **[SUPERSEDED — DO NOT USE; see Change 29 for final archive size and SHA-256]**
  - Programmatically verified clean archive extraction and byte matching.
  - Ran pytest suite: all 34 unit tests pass (`test_cost_model_v2.py` and `test_phase3b_scheduler.py`).
  - Formally declared Phase 1D.1 verdict: **PASS**.

---

## 6. Phase 1D.2 Final Bibliography and Scientific Claim Correction

### Change 21: Full Authorship and Publication Detail Corrections (`references.bib`)
- **Files**: `references.bib`, `docs/ptbxl/final_research_freeze/references.bib`, `docs/paper_refinement/PHASE1D_FINAL_AUDIT.md`
- **Modifications**:
  - `cheon2025grafting`: Corrected author list to all seven official authors: **Jung Hee Cheon, Hyeongmin Choe, Minsik Kang, Jaehyung Kim, Seonghak Kim, Johannes Mono, and Taeyeong Noh**, venue to ACM CCS 2025, pages to **`1098--1112`**, and DOI `10.1145/3719027.3765083`.
  - `faneela2025benchmark`: Corrected author list to official arXiv:2503.11216 record: **Faneela, Jawad Ahmad, Baraq Ghaleb, Sana Ullah Jan, and William J. Buchanan**.
  - `zhou2026orbit`: Replaced "Forthcoming" with published USENIX Security '26 proceedings pages **`61--80`**.
  - `lee2022hecate`: Corrected author list to official CGO 2022 authors: **Yongwoo Lee, Seonyeong Heo, Seonyoung Cheon, Shinnung Jeong, Changsu Kim, Eunkyung Kim, Dongyoon Lee, and Hanjun Kim**, publisher to IEEE/ACM, pages to **`193--204`**, and DOI `10.1109/CGO53902.2022.9741265`.
  - `cheon2024dacapo`: Corrected pages to official USENIX Security '24 proceedings pages **`6993--7010`**.
  - `benaissa2021tenseal`: Corrected author list to official arXiv:2104.03152 record: **Ayoub Benaissa, Bilal Retiat, Bogdan Cebere, and Alaa Eddine Belfedhal**.
  - Parity: 19 references defined, 19 cited in LaTeX, 0 undefined citations.

---

### Change 22: Correction of Clipping and Logit Guarantee Claims
- **Files**: `paper_with_graphs.tex`, `main.tex`, `paper_final.tex`, `docs/paper_refinement/PHASE1D_FINAL_AUDIT.md`
- **Modifications**:
  - Eliminated unsupported statements claiming that $L_2$ regularization and gradient clipping "mathematically guarantee" or "bound" logits within $[-8, 8]$.
  - Replaced with precise empirical statement: $L_2$ regularization ($\lambda = 0.01$) and gradient clipping ($\tau = 1.0$) were employed as training-stability mechanisms. Gradient clipping constrains the gradient vector norm at each step, not the logit or weight norm directly.
  - Emphasized empirical observation: for the observed trained CKKS model, 99.96% of training logits fell within $[-8, 8]$ (exactly 7 of 17,084 training logits remained outside). No universal bound on all logits is claimed.

---

### Change 23: Preservation and Separation of Approximation Limitations
- **Files**: `paper_with_graphs.tex`, `main.tex`, `paper_final.tex`, `docs/paper_refinement/PHASE1D_FINAL_AUDIT.md`
- **Modifications**:
  - Maintained strict three-way separation:
    1. CKKS homomorphic arithmetic precision: ciphertext-arithmetic drift bounded below $7.28 \times 10^{-6}$ against matched double-precision plaintext polynomial.
    2. Sigmoid polynomial approximation error: maximum absolute error of $30.6293$ across all 17,084 training logits, associated with extreme logits where $P_3(z)$ diverges rapidly. $P_3(z)$ is explicitly documented as neither globally bounded nor accurate outside $[-8, 8]$.
    3. Model classification performance: validation ROC-AUC $0.7842 \pm 0.0050$ and accuracy $0.6990 \pm 0.0029$.

---

### Change 24: Historical Runtime Reconciliation Language Across All Schedules
- **Files**: `docs/paper_refinement/PHASE1D_FINAL_AUDIT.md`
- **Modifications**:
  - Compared historical markdown table (`docs/ptbxl/SCHEDULER_PHASE3B_TRAINER_INTEGRATION.md`, Section 4.2 in commit `1f71d25`) with frozen single source of truth `phase3b_training_results.json`.
  - Documented specific non-rounding discrepancies across schedules (A-repeat Seed 42: $+0.020\text{ s}$; A-repeat Seed 123/2026 transposition with $-0.756\text{ s}$ and $+0.732\text{ s}$; A-cache Seed 123: $-0.218\text{ s}$; B-repeat Seed 123: $-0.231\text{ s}$; B-repeat Seed 2026: $+0.225\text{ s}$).
  - Standardized reconciliation statement: *"The historical per-seed runtime values were found to disagree with the frozen raw JSON results and were superseded. Their exact computational origin remains unresolved."*
  - Re-affirmed provenance wording: **[SUPERSEDED — DO NOT USE; see Change 31 for the corrected provenance statement.]** ~~Re-affirmed that all active tables and manuscripts are derived directly and strictly from `phase3b_training_results.json`.~~ The frozen raw JSON is the designated single source of truth for Phase 3B runtime results. Active manuscript runtime values were checked and verified against this artifact. Automatic generation of manuscript tables is not claimed because no single committed generation script has been identified.

---

### Change 25: Transparent Qualification of LaTeX Compilation Status
- **Files**: `overleaf_project.zip`, `docs/paper_refinement/PHASE1D_FINAL_AUDIT.md`
- **Actions**:
  - Rebuilt `overleaf_project.zip` (362,072 bytes, SHA-256: `622bc6c5493e9dc5f7325d0c177b32ca91871b49d34e0b74bda1674989efd194`). **[SUPERSEDED — DO NOT USE; see Change 29 for final archive size and SHA-256]**
  - Formally stated: *"Structural LaTeX audit completed; actual compilation remains to be performed on Overleaf or an environment with TeX Live."*

---

## 7. Phase 1D.3 Final Manuscript Refinement and Consistency Audit

### Change 26: Precision Refinements to Activation Approximation Error and Narrow Empirical Pass
- **Files**: `paper_with_graphs.tex`, `main.tex`, `paper_final.tex`, `docs/paper_refinement/PHASE1D3_FINAL_AUDIT.md`
- **Modifications**:
  - Standardized terminology across Section III-E: substituted **activation approximation error** for "probability approximation error" and "probability error" throughout, acknowledging that polynomial outputs may fall outside $[0, 1]$.
  - Retained reported values: mean activation approximation error $0.0302$, maximum activation approximation error $30.6293$, seven training logits outside $[-8, 8]$, ten polynomial outputs outside $[0, 1]$.
  - Formulated gradient approximation error ($0.19317$ vs $0.20$ threshold) explicitly as a **narrow empirical pass** under specific evaluation conditions, removing any implication of a comfortable margin or universal guarantee.
  - Retained strict separation of CKKS arithmetic noise ($< 7.28 \times 10^{-6}$ vs matched plaintext polynomial) from the algebraic approximation error of $P_3(z)$ relative to $\sigma(z)$.

---

### Change 27: Precision Refinements to Regularization, Clipping, and Logit Coverage Language
- **Files**: `paper_with_graphs.tex`, `main.tex`, `paper_final.tex`, `docs/paper_refinement/PHASE1D3_FINAL_AUDIT.md`
- **Modifications**:
  - Section III-E (lines 317–328): Explicitly clarified in prose that the hospital first adds $L_2$ weight regularization ($\lambda = 0.01$) to the unregularized gradient $\mathbf{g}_{\mathrm{unreg},t}$ before norm clipping is applied to $\mathbf{g}_t$.
  - Explicitly stated that global $L_2$ gradient clipping bounds the gradient-vector norm ($\|\bar{\mathbf{g}}_t\|_2 \le C$, $C=1.0$), not parameter norms or individual logits directly.
  - Eliminated the term "optimizer update vector" when referring to $\bar{\mathbf{g}}_t$; identified $\bar{\mathbf{g}}_t$ as the clipped regularized gradient vector and $-\eta\bar{\mathbf{g}}_t$ as the weight update vector applied to $\mathbf{w}_t$.
  - Section III-E (line 301): Clarified that the observed empirical logit coverage (99.96% in $[-8, 8]$ with seven outside) does not establish a universal bound or generalize automatically to validation, test, future training iterations, or other datasets.
  - Section IV-A (line 374): Qualified Microsoft SEAL versioning: *"records the underlying Microsoft SEAL engine within the qualified version range 3.7--4.0; the exact underlying patch-level version is not independently exposed by the TenSEAL 0.3.17 binary and remains a documented environment qualification limitation."*
  - Section IV-D (lines 451–453): Removed any unsupported causal claim that outlier logits do not influence the convergence trajectory; described validation ROC-AUC ($0.7842$) and accuracy ($0.6990$) strictly as empirical predictive performance on the benchmark task, not proof of clinical utility or clinical deployment readiness.

---

### Change 28: Historical Discrepancy Language Standardization
- **Files**: `docs/paper_refinement/PHASE1_CHANGELOG.md`, `docs/paper_refinement/PHASE1D3_FINAL_AUDIT.md`
- **Modifications**:
  - Adopted required exact wording for historical runtime discrepancies:
    > *"The historical per-seed runtime values were found to disagree with the frozen raw JSON results and were superseded. Their exact computational origin remains unresolved."*
  - Avoided speculative causal attributions (e.g., definitively attributing to timing jitter).
  - Explicitly affirmed `results/ptbxl/scheduler/phase3b/phase3b_training_results.json` as the designated single source of truth.

---

### Change 29: Final Packaging, Checksum Verification, and Compilation Status
- **Files**: `overleaf_project.zip`, `docs/paper_refinement/PHASE1D3_FINAL_AUDIT.md`
- **Actions**:
  - Rebuilt final `overleaf_project.zip` (**362,564 bytes**, SHA-256: `a5aaa79fec890ba44bb4c95012e6a703c834ce1a3ba793c85e110256c5245264`) containing all 7 verified source and figure files:
    - `main.tex` (48,547 bytes, SHA-256: `c6141cd4dadec5f98d252e176b2cc425f743dc6742876ac1d80322274f32912a`)
    - `paper_with_graphs.tex` (48,547 bytes, SHA-256: `c6141cd4dadec5f98d252e176b2cc425f743dc6742876ac1d80322274f32912a`)
    - `references.bib` (8,194 bytes, SHA-256: `032ef545c0c47e5d975b084c6ee8cd6ac3d0cc2883a5014a4e1a3278f67377bb`)
    - `fig1_convergence.png` (96,046 bytes, SHA-256: `fc18e5f2fd32e754ad8de523a0c4640bd4f60aa6a853b196a19e3157844595e7`)
    - `fig2_cumulative_time.png` (67,384 bytes, SHA-256: `6a0819ad88a49b2356a5bb56a3d881616bb43e0056d732333839ed3c8bd58829`)
    - `fig4_latency_vs_level.png` (117,933 bytes, SHA-256: `a78408d22742719efc73fa36d8a1c8fc8ede4e2ccac4e9b62f14af0fb16ac7e4`)
    - `fig5_predicted_vs_measured.png` (77,450 bytes, SHA-256: `1e5f2e21cf7cafad9384bff89388f5a75944c347ed845e483275ef73b471a24f`)
  - Programmatically tested archive extraction: 100% byte fidelity verified.
  - Ran pytest suite: **34/34 unit tests passed** in 0.19s (`tests/test_cost_model_v2.py` and `tests/test_phase3b_scheduler.py`).
  - Transparently disclosed compilation status: *"Structural LaTeX audit completed; actual compilation remains to be performed on Overleaf or an environment with TeX Live."*
  - Final verdict: **PASS — Manuscript Refinement Complete; Final Compilation and Submission Verification Pending.**

---

## 8. Phase 1D.4 Final Audit Consistency Corrections

### Change 30: Raw JSON Integrity and Verification Procedure Documentation
- **Files**: `docs/paper_refinement/PHASE1D3_FINAL_AUDIT.md`, `docs/paper_refinement/PHASE1_CHANGELOG.md`
- **Correction**:
  - Investigated the reported discrepancy between Phase 1D.2 (`212,504` bytes) and Phase 1D.3 (`3,115` bytes) for `results/ptbxl/scheduler/phase3b/phase3b_training_results.json`.
  - Inspected existing file metadata on disk: actual file size is **220,995 bytes** (`220,995` bytes on disk, 5,294 lines, CRLF formatting in workspace; git blob size: `215,702` bytes with LF).
  - Computed SHA-256: `a4e4952a67ad1bc5bdda6c2d11c2039d5a0b826bdaa0a23dfc71b0c33810ba49` (matches all historical records).
  - Confirmed the file has not been modified since git commit `1f71d25` (timestamp: `2026-10-31 22:55:43`).
  - Corrected the inaccurate size listings in all audit tables; documented that both `212,504` and `3,115` were audit documentation transcription errors, not file corruption.
  - Formally recorded the exact PowerShell verification command:
    `Get-Item results\ptbxl\scheduler\phase3b\phase3b_training_results.json | Format-List Length, FullName, LastWriteTime; Get-FileHash results\ptbxl\scheduler\phase3b\phase3b_training_results.json -Algorithm SHA256`

---

### Change 31: Runtime Provenance Wording Refinement
- **Files**: `docs/paper_refinement/PHASE1D3_FINAL_AUDIT.md`, `docs/paper_refinement/PHASE1_CHANGELOG.md`
- **Modifications**:
  - Removed unsupported assertions claiming that active manuscript tables are "automatically generated directly from raw JSON".
  - Clarified that `results/ptbxl/scheduler/phase3b/phase3b_training_results.json` is the designated single source of truth, and reported runtime values in the active manuscript were checked and verified directly against it.
  - Automatic script generation is not claimed because there is no single committed generation script in the repository.
  - Re-affirmed standardized reconciliation language:
    > *"The historical per-seed runtime values were found to disagree with the frozen raw JSON results and were superseded. Their exact computational origin remains unresolved."*

---

### Change 32: Overleaf Package Architecture and Root Document Specification
- **Files**: `overleaf_project.zip`, `docs/paper_refinement/PHASE1D3_FINAL_AUDIT.md`
- **Clarifications**:
  - Clarified that `main.tex` is the designated Overleaf root document.
  - Documented that `paper_final.tex` is intentionally excluded from `overleaf_project.zip` to prevent multi-root document ambiguity in Overleaf's compiler auto-detection, as `paper_final.tex`, `paper_with_graphs.tex`, and `main.tex` are byte-identical copies.
  - Verified that all compilation dependencies for `main.tex` (`references.bib` and the 4 PNG figures: `fig1_convergence.png`, `fig2_cumulative_time.png`, `fig4_latency_vs_level.png`, `fig5_predicted_vs_measured.png`, along with `paper_with_graphs.tex`) are fully present in the archive.

---

### Change 33: Equation Consistency Verification Across Manuscript, Architecture Figure, and Training Implementation
- **Files**: `paper_with_graphs.tex`, `main.tex`, `paper_final.tex`, `docs/paper_refinement/PHASE1D3_FINAL_AUDIT.md`
- **Verification**:
  - Conducted a comprehensive consistency audit comparing the regularization, clipping, and update equations across:
    1. Manuscript prose (Sections III-C, III-E)
    2. Equations (3)–(6) in Section III-E:
       $\mathbf{g}_t = \mathbf{g}_{\mathrm{unreg},t} + \lambda\mathbf{w}_t$
       $\bar{\mathbf{g}}_t = \mathbf{g}_t \cdot \min(1, \frac{C}{\|\mathbf{g}_t\|_2}) = \operatorname{clip}_{L_2}(\mathbf{g}_t, C)$
       $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta\bar{\mathbf{g}}_t$
    3. TikZ Architecture Figure (Fig. 1 Box 03): $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta\bar{\mathbf{g}}_t,\ \bar{\mathbf{g}}_t = \operatorname{clip}_{L_2}(\mathbf{g}_t, C)$
    4. Reference implementation in `results/ptbxl/scheduler/phase3b/run_scheduler_training.py:253-262, 453-465`.
  - Confirmed that all representations strictly adhere to the sequence:
    $L_2$ regularization added to unregularized gradient before clipping $\to$ Global $L_2$ clipping applied to regularized gradient $\to$ Plaintext SGD weight update.
  - Confirmed zero changes to implementation behavior or experimental results.

---

### Change 34: Final Verdict Formulation Standardization
- **Files**: `docs/paper_refinement/PHASE1D3_FINAL_AUDIT.md`, `docs/paper_refinement/PHASE1_CHANGELOG.md`
- **Standardization**:
  - Standardized the final audit verdict to:
    **"PASS — Manuscript Refinement Complete; Final Compilation and Submission Verification Pending."**
  - Preserved the transparent compilation disclosure:
    > *"Structural LaTeX audit completed; actual compilation remains to be performed on Overleaf or an environment with TeX Live."*
