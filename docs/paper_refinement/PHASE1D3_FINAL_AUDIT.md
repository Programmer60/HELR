# Phase 1D.3 / 1D.4 — Final Manuscript Refinement and Consistency Audit Report

**Project Title**: Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data  
**Document ID**: `docs/paper_refinement/PHASE1D3_FINAL_AUDIT.md`  
**Phase**: Phase 1D.3 / 1D.4 — Final Manuscript Refinement and Consistency Audit  
**Date**: November 17, 2026  
**Auditor**: Antigravity Technical & Scientific Audit Agent  
**Final Verdict**: **PASS — Manuscript Refinement Complete; Final Compilation and Submission Verification Pending.**

---

## 1. Executive Summary and Audit Scope

This audit report formally completes and closes the manuscript-only refinement and consistency audit for the research paper: *"Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data"*.

In Phase 1D.3 and Phase 1D.4, targeted refinements were executed across the LaTeX manuscript (`paper_with_graphs.tex`, `main.tex`, and `paper_final.tex`), the bibliography (`references.bib`), the project changelog (`PHASE1_CHANGELOG.md`), and the audit records. All mathematical formulations, algorithmic descriptions, artifact checksums, package structures, and environmental qualifications have been verified against original repository files and raw experimental data.

---

## 2. Experimental Freeze Compliance Confirmation

In strict compliance with project directives:
1. **Zero Retraining or New Benchmarks**: No training runs, benchmarks, micro-benchmarks, or scheduler evaluations were rerun or altered.
2. **Zero Code or Hyperparameter Modifications**: No source code, training scripts, model weights, hyperparameters, or experimental configurations were changed.
3. **Zero Access to Fold 10 Data**: Fold 10 data, features, labels, and artifacts remained strictly unread, uninspected, and unmodified.
4. **Preservation of Numerical Results**: All verified experimental numbers, runtimes, speedups, memory footprints, and classification metrics were preserved verbatim.
5. **No Speculative or Fabricated Artifacts**: Every statement, file size, hash, and verification step is grounded directly in verified local artifacts.

---

## 3. Targeted Audit Consistency Corrections (Phase 1D.4)

### 3.1 Raw JSON Integrity and Verification Procedure
- **Target File**: `results/ptbxl/scheduler/phase3b/phase3b_training_results.json`
- **Actual File Size on Disk**: **220,995 bytes** (`220,995` bytes on disk, 5,294 lines, CRLF formatting in workspace; git blob size: `215,702` bytes with LF).
- **SHA-256 Checksum**: `a4e4952a67ad1bc5bdda6c2d11c2039d5a0b826bdaa0a23dfc71b0c33810ba49`
- **Git Commit Provenance**: Commit `1f71d257191cfa2f59b50e5cbf3a0d845e7a12b7` (Sun Nov 1 12:58:47 2026 +0530; file timestamp: 2026-10-31 22:55:43). The file has remained completely unmodified.
- **Discrepancy Resolution**:
  - Phase 1D.2 erroneously reported `212,504` bytes.
  - Phase 1D.3 erroneously transcribed `3,115` bytes into the manifest table.
  - In both instances, the reported SHA-256 hash was identical and verified (`a4e4952a67ad1bc5bdda6c2d11c2039d5a0b826bdaa0a23dfc71b0c33810ba49`).
  - Both erroneous size values were transcription errors in audit documentation; the actual underlying JSON file was never modified or corrupted.
- **Verification Procedure**:
  Verified directly in PowerShell using:
  ```powershell
  Get-Item results\ptbxl\scheduler\phase3b\phase3b_training_results.json | Format-List Length, FullName, LastWriteTime
  Get-FileHash results\ptbxl\scheduler\phase3b\phase3b_training_results.json -Algorithm SHA256
  ```

### 3.2 Runtime Provenance and Discrepancy Attribution
- **Single Source of Truth**: `results/ptbxl/scheduler/phase3b/phase3b_training_results.json` is the designated single source of truth for all Phase 3B runtime evaluations and scheduler metrics.
- **Verification vs. Automatic Generation**: Unsupported claims that manuscript tables are "automatically generated directly from raw JSON" have been removed. The active manuscript contains statically formatted LaTeX tables whose values were checked and verified directly against the frozen JSON source of truth. Automatic script generation is not claimed because there is no single committed generation script in the repository.
- **Standardized Historical Reconciliation Language**:
  > *"The historical per-seed runtime values were found to disagree with the frozen raw JSON results and were superseded. Their exact computational origin remains unresolved."*
  Historical obsolete markdown tables (e.g., in `docs/ptbxl/SCHEDULER_PHASE3B_TRAINER_INTEGRATION.md`) are explicitly superseded and must not be used for citation or reproduction.

### 3.3 Overleaf Package Contents and Root Document Architecture
- **Root Document Designation**: `main.tex` is the designated root document configured for Overleaf compilation.
- **Intentional Exclusion of `paper_final.tex`**:
  - `paper_final.tex`, `paper_with_graphs.tex`, and `main.tex` are byte-identical copies of the exact same manuscript source (`48,547` bytes, SHA-256: `c6141cd4dadec5f98d252e176b2cc425f743dc6742876ac1d80322274f32912a`).
  - `paper_final.tex` is intentionally excluded from `overleaf_project.zip` to prevent multi-root document ambiguity in Overleaf's compiler auto-detection and avoid redundant duplicate source files.
- **Dependency Completeness Verification**:
  All files required to compile `main.tex` are verified present in `overleaf_project.zip`:
  1. `main.tex` (designated root document)
  2. `references.bib` (19 verified references, called via `\bibliography{references}`)
  3. `fig1_convergence.png` (called on line 381)
  4. `fig2_cumulative_time.png` (called on line 391)
  5. `fig4_latency_vs_level.png` (called on line 420)
  6. `fig5_predicted_vs_measured.png` (called on line 458)
  7. `paper_with_graphs.tex` (retained as working draft reference matching local repository naming)
- **Archive Verification**: `overleaf_project.zip` (**362,564 bytes**, SHA-256: `a5aaa79fec890ba44bb4c95012e6a703c834ce1a3ba793c85e110256c5245264`). Extraction verified with 100% byte fidelity across all bundled files.

### 3.4 Equation and Architectural Consistency Verification
A line-by-line comparison between the manuscript equations, the TikZ architecture figure, and the training code implementation confirms full mathematical and procedural consistency:
1. **Unregularized Gradient Decryption and Normalization**:
   The hospital decrypts batch gradients with $sk$ and normalizes by the exact unpadded sample count $N=17,084$:
   $$\mathbf{g}_{\mathrm{unreg},t} = \frac{1}{N}\sum_{b=1}^{B}\mathbf{g}_{t,b} \quad \text{(Eq. 3, Section III-E)}$$
   - Code: `results/ptbxl/scheduler/phase3b/run_scheduler_training.py:253, 453` (`g_unreg = unreg_sum / N_train`).
2. **$L_2$ Weight Regularization Added Before Clipping**:
   The hospital adds client-side $L_2$ weight regularization ($\lambda = 0.01$) to the unregularized gradient before clipping:
   $$\mathbf{g}_t = \mathbf{g}_{\mathrm{unreg},t} + \lambda\mathbf{w}_t \quad \text{(Eq. 4, Section III-E)}$$
   - Code: `run_scheduler_training.py:254, 454` (`g_ckks = g_unreg + l2 * w`).
3. **Global $L_2$ Euclidean Norm Gradient Clipping**:
   Global $L_2$ clipping with threshold $C=1.0$ is applied to the regularized gradient vector $\mathbf{g}_t$:
   $$\bar{\mathbf{g}}_t = \mathbf{g}_t \cdot \min\!\left(1, \frac{C}{\|\mathbf{g}_t\|_2}\right) = \operatorname{clip}_{L_2}(\mathbf{g}_t, C) \quad \text{(Eq. 5, Section III-E)}$$
   - Code: `run_scheduler_training.py:256-260, 456-461` (`if g_norm_raw > grad_clip: g_ckks_clipped = g_ckks * (grad_clip / g_norm_raw)`).
   - Figure 1 (TikZ Box 03, lines 174–176): $\mathbf{w}_{t+1}=\mathbf{w}_t-\eta\,\bar{\mathbf{g}}_t,\ \bar{\mathbf{g}}_t=\operatorname{clip}_{L_2}(\mathbf{g}_t,\,C)$.
4. **Plaintext SGD Parameter Update**:
   The hospital updates model weights via plaintext SGD with learning rate $\eta = 0.05$:
   $$\mathbf{w}_{t+1} = \mathbf{w}_t - \eta\bar{\mathbf{g}}_t \quad \text{(Eq. 6, Section III-E)}$$
   - Code: `run_scheduler_training.py:261-262, 463-465` (`w_update = lr * g_ckks_clipped; w = w - w_update`).
   - Nomenclature: $\bar{\mathbf{g}}_t$ is the clipped regularized gradient vector, and $-\eta\bar{\mathbf{g}}_t$ is the weight update vector applied to $\mathbf{w}_t$.
   - Figure 1 (TikZ Box 03): $\mathbf{w}_{t+1}=\mathbf{w}_t-\eta\,\bar{\mathbf{g}}_t$.

All mathematical representations across manuscript text, equations, and architecture figures are verified completely consistent with the reference Python implementation. Zero modifications to implementation behavior or experimental results were made.

---

## 4. Scientific Claims and Terminology Corrections

| Domain | Superseded / Inaccurate Formulation | Corrected Scientific Formulation | Manuscript Location |
| :--- | :--- | :--- | :--- |
| **Sigmoid Approximation** | "Probability approximation error" / "probability error" | **"Activation approximation error"**, explicitly noting that $P_3(z)$ can fall outside $[0, 1]$ for extreme logits. | Section III-E (line 301+) |
| **Gradient Error Feasibility** | Described as comfortably within feasibility threshold. | Formulated as a **"narrow empirical pass"** ($0.19317$ vs $0.20$ threshold; margin: $0.00683$), emphasizing conditional validity. | Section III-E (line 301+) |
| **Gradient Clipping Effect** | Claimed clipping mathematically guarantees logits remain within $[-8, 8]$. | Clipping constrains gradient vector norm ($\|\bar{\mathbf{g}}_t\|_2 \le C$), not parameter norms or logits directly; logit coverage is an **empirical observation**. | Section III-E (lines 317–328) |
| **Update Vector Nomenclature** | Referred to $\bar{\mathbf{g}}_t$ as the "optimizer update vector". | $\bar{\mathbf{g}}_t$ is the **clipped regularized gradient vector**; the weight update vector applied to $\mathbf{w}_t$ is $-\eta\bar{\mathbf{g}}_t$. | Section III-E (lines 317–328) |
| **Convergence Trajectory** | Claimed validation metrics prove outlier logits do not corrupt convergence. | Removed causal claim; framed validation metrics strictly as **empirical predictive performance** on the benchmark task. | Section IV-D (lines 451–453) |
| **SEAL Version Qualification** | Claimed exact patch version 3.7.0 without independent verification. | Qualified as falling within the **qualified version range 3.7--4.0**; exact patch level is unexposed by TenSEAL binary. | Section IV-A (line 374) |

---

## 5. Bibliography Verification Status

All 19 references in `references.bib` have been verified against publisher records, IEEE Xplore, ACM Digital Library, USENIX proceedings, and arXiv metadata:
- Total references: 19
- Verified entries: 19 (100%)
- Full author lists, exact conference/journal titles, proceedings page ranges, and DOIs verified.
- Key corrections verified:
  - `cheon2025grafting`: 7 authors (Cheon, Choe, Kang, Jaehyung Kim, Seonghak Kim, Mono, Noh), CCS 2025, pp. 1098–1112, DOI: 10.1145/3719027.3765083.
  - `faneela2025benchmark`: 5 authors (Faneela, Jawad Ahmad, Baraq Ghaleb, Sana Ullah Jan, William J. Buchanan), arXiv:2503.11216.
  - `zhou2026orbit`: USENIX Security '26, pp. 61–80.
  - `lee2022hecate`: 8 authors (Y. Lee, S. Heo, S. Cheon, S. Jeong, C. Kim, E. Kim, D. Lee, H. Kim), CGO 2022, pp. 193–204, DOI: 10.1109/CGO53902.2022.9741265.
  - `cheon2024dacapo`: USENIX Security '24, pp. 6993–7010.
  - `benaissa2021tenseal`: 4 authors (Benaissa, Retiat, Cebere, Belfedhal), arXiv:2104.03152.

---

## 6. Documented Environmental and Technical Limitations

1. **Underlying Microsoft SEAL Version**: The TenSEAL 0.3.17 binary wraps Microsoft SEAL within the version range 3.7–4.0; the exact underlying patch-level version is not independently exposed by the Python C-extension and remains a documented environment qualification limitation.
2. **Local LaTeX Compiler Absence**: The host environment lacks a local TeX Live or pdflatex installation; final visual rendering must be verified in Overleaf.
3. **Historical Pilot Runtime Discrepancies**: The exact computational origin of the historical pilot per-seed numbers ($122.38$, $134.19$, $151.63$) in obsolete markdown reports remains unresolved; all active documents rely exclusively on `phase3b_training_results.json`.

---

## 7. Compilation Status and Deliverables Verification

### LaTeX Compilation Disclosure
> **"Structural LaTeX audit completed; actual compilation remains to be performed on Overleaf or an environment with TeX Live."**

A complete structural audit was conducted:
- Document class, packages, and syntax verified.
- Cross-references (`\ref`, `\eqref`, `\cite`) verified against label and citation definitions.
- All 4 referenced figures (`fig1_convergence.png`, `fig2_cumulative_time.png`, `fig4_latency_vs_level.png`, `fig5_predicted_vs_measured.png`) confirmed present in root and archive.
- Table formatting and mathematical environments checked for proper closure.
- Pytest suite verified: **34/34 unit tests passed** in 0.17s (`tests/test_cost_model_v2.py` and `tests/test_phase3b_scheduler.py`).

---

## 8. Definitive SHA-256 Checksum Manifest

| File Path | File Size (Bytes) | SHA-256 Checksum | Verification Status |
| :--- | :-: | :--- | :-: |
| `main.tex` | 48,547 | `c6141cd4dadec5f98d252e176b2cc425f743dc6742876ac1d80322274f32912a` | Overleaf Root Document |
| `paper_with_graphs.tex` | 48,547 | `c6141cd4dadec5f98d252e176b2cc425f743dc6742876ac1d80322274f32912a` | Working Draft Reference |
| `paper_final.tex` | 48,547 | `c6141cd4dadec5f98d252e176b2cc425f743dc6742876ac1d80322274f32912a` | Synchronized Duplicate |
| `references.bib` | 8,194 | `032ef545c0c47e5d975b084c6ee8cd6ac3d0cc2883a5014a4e1a3278f67377bb` | 19 Verified References |
| `overleaf_project.zip` | 362,564 | `a5aaa79fec890ba44bb4c95012e6a703c834ce1a3ba793c85e110256c5245264` | Verified Bundle (7 files) |
| `docs/paper_refinement/PHASE1_CHANGELOG.md` | 32,758 | `b70faa879272ba3c73d280fbacc403fa694f87c118062d1985d978e4764977e6` | Complete Changelog |
| `results/ptbxl/scheduler/phase3b/phase3b_training_results.json` | 220,995 | `a4e4952a67ad1bc5bdda6c2d11c2039d5a0b826bdaa0a23dfc71b0c33810ba49` | Single Source of Truth |
| `fig1_convergence.png` | 96,046 | `fc18e5f2fd32e754ad8de523a0c4640bd4f60aa6a853b196a19e3157844595e7` | Original Asset |
| `fig2_cumulative_time.png` | 67,384 | `6a0819ad88a49b2356a5bb56a3d881616bb43e0056d732333839ed3c8bd58829` | Original Asset |
| `fig4_latency_vs_level.png` | 117,933 | `a78408d22742719efc73fa36d8a1c8fc8ede4e2ccac4e9b62f14af0fb16ac7e4` | Original Asset |
| `fig5_predicted_vs_measured.png` | 77,450 | `1e5f2e21cf7cafad9384bff89388f5a75944c347ed845e483275ef73b471a24f` | Original Asset |

---

## 9. Final Acceptance Verdict

All acceptance criteria for Phase 1D.3 and Phase 1D.4 have been satisfied:
- [x] Experimental freeze strictly observed: zero changes to experimental results, weights, or code.
- [x] Fold 10 completely unaccessed.
- [x] Inaccurate JSON size corrected to 220,995 bytes with explicit verification procedure documented.
- [x] Runtime provenance wording refined: unsupported automatic script generation claims removed; frozen JSON affirmed as checked source of truth.
- [x] Overleaf package contents clarified: `main.tex` established as root; intentional exclusion of duplicate `paper_final.tex` explained; dependency completeness verified.
- [x] Equation consistency verified across manuscript, TikZ figure, and reference training code.
- [x] Structural compilation completed; transparent compilation disclosure preserved.
- [x] Unit test suite passed (34/34 tests).

**Final Verdict**: **PASS — Manuscript Refinement Complete; Final Compilation and Submission Verification Pending.**
