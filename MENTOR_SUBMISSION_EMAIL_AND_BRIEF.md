# Mentor Submission Package: Cover Letter & 1-Page Executive Brief

**Student:** NIT Uttarakhand Minor Project Research Team  
**Supervisor / Mentor:** Project Evaluation Committee / Faculty Advisor  
**Project:** Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data  
**Deliverable Attached:** `CKKS_Scheduling_Mentor_Package.zip` (1.33 MB, SHA-256: `aa75b3fa...`)

---

## 1. Formal Submission Email to Mentor

**Subject:** Submission of Minor Project Deliverables & Novel Scheduling Algorithm Package — [Your Name / Roll No.]

Dear Professor [Advisor's Last Name],

I hope this email finds you well.

I am pleased to submit the complete submission package for our Minor Project research titled **"Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data."**

As requested, rather than providing the entire heavy repository (which contains gigabytes of raw ECG signals and virtual environments), I have prepared a curated, lightweight submission archive focused specifically on our **code, mathematical formulation, and algorithmic novelty**:

📎 **Attached Archive:** `CKKS_Scheduling_Mentor_Package.zip` (~1.3 MB)

### Summary of What is Inside:
1. **`MENTOR_GUIDE.md`**: An executive walkthrough written specifically for you, detailing how our algorithms map directly to the source code and how to verify our results in seconds.
2. **`MINOR_PROJECT_REPORT.docx`**: The complete 7-chapter departmental project report following the required format (Introduction, Tools & Frameworks, Literature Survey, Implementation, Applications, Conclusion, References).
3. **Core Algorithmic Novelty (`src/scheduler/`)**:
   - `workload_policy.py`: **Algorithm 1**, implementing our dynamic workload scheduling policy that selects the optimal schedule $S^*$ subject to hardware memory constraints and multi-epoch horizons.
   - `cost_model_v2.py`: **Algorithm 2**, our analytical, component-decomposed execution cost model predicting per-batch and multi-epoch execution times within **3.01% Mean Absolute Percentage Error (MAPE)** using RNS modulus-chain level latencies.
4. **Execution & Benchmarking Pipeline (`benchmarks/run_workload_grid.py`)**:
   - Implements our 4-quadrant execution grid: Condition A ($L_3$ gradient entry) vs. Condition B ($L_2$ gradient entry) across repeated vs. cached feature alignment.
5. **Instant Unit Verification Suite (`tests/`)**:
   - 48 unit and integration tests confirming all cryptographic level transitions, memory budget rejection logic, and policy breakeven decisions. You can verify everything in **0.2 seconds** via:
     ```bash
     pytest tests/test_cost_model_v2.py tests/test_phase3b_scheduler.py -v
     ```
6. **Frozen Experimental Results (`results/ptbxl/scheduler/phase3b/`)**:
   - Complete JSON/CSV ground-truth logs across 12 multi-seed training runs.
7. **Publication Figures (`figures/`)**:
   - 300 DPI figures illustrating architecture, training loss/AUC convergence, cumulative runtimes, and cost-model prediction fidelity.

### Key Research Findings:
- **1.304× end-to-end wall-clock training speedup** (212.91 s vs. 277.58 s for 10 epochs, saving 64.67 s per run, $p = 0.0003$).
- **Zero numerical loss:** Gradient Max Absolute Error $\le 1.76 \times 10^{-6}$ (MSE $\approx 1.57 \times 10^{-14}$), achieving identical clinical classification performance (ROC-AUC = 0.7708, Macro F1 = 0.6974).
- **Zero security degradation:** Fully compliant with the 128-bit post-quantum Homomorphic Encryption Standard ($N=16,384$, 430-bit total modulus).

Please let me know if you would like me to walk through any specific module during our upcoming review or presentation.

Thank you very much for your continuous guidance and mentorship.

Sincerely,  
[Your Name]  
Department of Computer Science & Engineering  
National Institute of Technology Uttarakhand  

---

## 2. One-Page Executive Technical Brief (Quick Reference)

```
========================================================================================
                          PROJECT ONE-PAGE EXECUTIVE SUMMARY
========================================================================================
Title:     Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic
           Regression on PTB-XL ECG Data
Dataset:   PTB-XL 12-Lead Diagnostic ECG (N = 17,084 train, D = 48 morphological features)
Crypto:    CKKS Homomorphic Encryption (N = 16,384, coeff_mod = [60, 40*7, 60], 128-bit PQ)
----------------------------------------------------------------------------------------

1. THE PROBLEM:
   Homomorphic Encryption (CKKS) allows training machine learning models directly on
   encrypted clinical data without exposing patient records. However, conventional
   implementations execute rigid, static circuits where:
   - High-dimensional feature-error multiplications (X^T * err) occur at high modulus
     levels (Level 3), incurring heavy NTT polynomial multiplication overhead.
   - Feature ciphertexts are repeatedly rescaled and re-aligned on every batch of every
     epoch, wasting hundreds of seconds in redundant cryptographic transforms.

2. OUR NOVEL SOLUTION:
   We design a workload-aware runtime scheduler operating over a 4-quadrant space:
   +-----------------------+-----------------------------------+-----------------------+
   | Schedule              | Gradient Entry Level              | Feature Alignment     |
   +-----------------------+-----------------------------------+-----------------------+
   | A-repeat (Baseline)   | Level 3 (burn_X = 4)              | Repeated every batch  |
   | A-cache               | Level 3 (burn_X = 4)              | Precomputed Epoch 1   |
   | B-repeat              | Level 2 (burn_X = 5, err * 1.0)   | Repeated every batch  |
   | B-cache (Novel Best)  | Level 2 (burn_X = 5, err * 1.0)   | Precomputed Epoch 1   |
   +-----------------------+-----------------------------------+-----------------------+

3. KEY INNOVATIONS:
   A. Condition B Circuit Scheduling: Intentionally steps down the encrypted error to
      Level 2 before entering gradient multiplication. Since Level 2 ct-ct multiply takes
      2.95 ms vs. 3.86 ms at Level 3, dot-product arithmetic is accelerated by 23.6%.
   B. Precomputed Feature Alignment Caching: Patient features are static across epochs.
      By caching rescaled ciphertexts Enc(X_cached) in RAM (~150.8 MB), feature alignment
      overhead is reduced to 0.00 s in Epochs 2-10 (amortized O(1) alignment cost).
   C. Analytical Cost Model (CostModel_v2): Predicts execution time within 3.01% MAPE
      by decomposing operations across RNS levels (Rescale L7: 6.81 ms vs L3: 4.88 ms).
   D. Dynamic Workload Policy: Evaluates memory budgets and multi-epoch horizons,
      identifying that caching achieves breakeven at Epoch >= 2.

4. EMPIRICAL RESULTS (10-Epoch Training on PTB-XL, 3 Seeds):
   -------------------------------------------------------------------------------------
   Metric                     Baseline (A-repeat)   Proposed (B-cache)    Improvement
   -------------------------------------------------------------------------------------
   Cumulative Training Time   277.58 s +/- 2.14 s   212.91 s +/- 0.65 s   1.304x (23.3% faster)
   Time Saved per 10 Epochs   --                    64.67 s               p = 0.0003 (t-test)
   Epochs 2-10 Time / Epoch   27.76 s               20.76 s               25.2% faster
   Gradient MSE vs Plaintext  1.57e-14              1.57e-14              Exact equivalence
   Max Absolute Grad Error    1.76e-06              1.76e-06              <= 1e-4 safety limit
   Validation ROC-AUC         0.7708                0.7708                Exact match
   Macro F1 Score             0.6974                0.6974                Exact match
   Post-Quantum Security      128-bit               128-bit               Fully preserved
   -------------------------------------------------------------------------------------

5. VERIFICATION:
   Code location: src/scheduler/workload_policy.py and cost_model_v2.py
   Instant test command: pytest tests/test_cost_model_v2.py tests/test_phase3b_scheduler.py -v
   Execution time: 0.20 seconds (all 34 tests pass).
========================================================================================
```
