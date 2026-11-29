# MINOR PROJECT REPORT

---

# WORKLOAD-AWARE RUNTIME SCHEDULING FOR CKKS-BASED PRIVACY-PRESERVING LOGISTIC REGRESSION ON PTB-XL ECG DATA

<br>

**A Minor Project Report submitted in partial fulfillment of the requirements for the degree of**

### BACHELOR OF TECHNOLOGY
**in**
### COMPUTER SCIENCE AND ENGINEERING

<br>

**Submitted by:**
**SHIVAM MISHRA**  
Roll No.: *(Insert University Roll Number)*  

<br>

**Under the Supervision of:**  
**DR. / PROF. VIKAS SHARMA**  
Department of Computer Science and Engineering  

<br>

<div align="center">
  <img src="https://upload.wikimedia.org/wikipedia/en/2/2e/NIT_Uttarakhand_Logo.png" alt="NIT Uttarakhand Logo" width="130"/>
  <br><br>
  <strong>DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING</strong><br>
  <strong>NATIONAL INSTITUTE OF TECHNOLOGY UTTARAKHAND</strong><br>
  <strong>SRINAGAR (GARHWAL), UTTARAKHAND – 246174, INDIA</strong><br>
  <strong>NOVEMBER 2026</strong>
</div>

---

## DECLARATION

I hereby declare that the minor project report entitled **"Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data"**, submitted to the Department of Computer Science and Engineering, National Institute of Technology Uttarakhand, Srinagar (Garhwal), is a bona fide record of original research work carried out by me under the guidance and supervision of **Dr. / Prof. Vikas Sharma**, Department of Computer Science and Engineering.

I further declare that the content embodied in this report has not been submitted in part or in full to any other university or institute for the award of any degree or diploma. All sources of assistance, mathematical literature, and datasets utilized during this investigation have been duly cited and acknowledged.

<br><br>
**Date:** November 19, 2026  
**Place:** NIT Uttarakhand, Srinagar (Garhwal)  

<br>
_____________________________  
**Shivam Mishra**  
B.Tech, Computer Science and Engineering  
Department of Computer Science and Engineering  
National Institute of Technology Uttarakhand  

---

## CERTIFICATE

This is to certify that the minor project report entitled **"Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data"**, submitted by **Shivam Mishra** (Roll No.: *Insert Roll No.*) in partial fulfillment of the requirements for the award of the degree of **Bachelor of Technology in Computer Science and Engineering** at the **National Institute of Technology Uttarakhand**, is an authentic record of the research and implementation work carried out under my personal supervision and guidance.

To the best of my knowledge, the matter embodied in this report has reached the requisite academic standard and has not been submitted to any other university or institution for the conferment of any degree, diploma, or academic distinction.

<br><br>
**Date:** November 19, 2026  
**Place:** NIT Uttarakhand, Srinagar (Garhwal)  

<br><br>
_____________________________  
**Dr. / Prof. Vikas Sharma**  
Project Supervisor  
Department of Computer Science and Engineering  
National Institute of Technology Uttarakhand  

<br><br>
_____________________________  
**Head of the Department**  
Department of Computer Science and Engineering  
National Institute of Technology Uttarakhand  

---

## ACKNOWLEDGEMENT

First and foremost, I wish to express my deepest gratitude and indebtedness to my project supervisor, **Dr. / Prof. Vikas Sharma**, Department of Computer Science and Engineering, National Institute of Technology Uttarakhand, for his invaluable guidance, inspiring mentorship, continuous encouragement, and rigorous technical critique throughout the duration of this research. His profound insights into encrypted computation, systems optimization, and machine learning research provided the necessary compass to navigate complex cryptographic bottlenecks.

I extend my sincere thanks to the **Head of the Department**, Department of Computer Science and Engineering, for providing the necessary computational infrastructure, high-performance computing facilities, and administrative support essential for conducting intensive homomorphic encryption benchmarking.

I am also thankful to all faculty members, laboratory staff, and technical personnel of the Department of Computer Science and Engineering for their direct and indirect support during the course of this study.

Finally, I wish to extend my heartfelt appreciation to my family, colleagues, and peers for their unyielding patience, moral encouragement, and constructive feedback throughout the demanding phases of this minor project.

<br><br>
**Shivam Mishra**  
B.Tech (CSE), NIT Uttarakhand  

---

## ABSTRACT

Homomorphic Encryption (HE) provides a mathematically rigorous cryptographic paradigm enabling computation directly over encrypted ciphertexts without prior decryption, addressing critical data privacy regulations (HIPAA, GDPR) in outsourced healthcare analytics. However, the severe computational latency of homomorphic operations—specifically ciphertext-ciphertext polynomial multiplications and rescaling—remains a prohibitive barrier to practical privacy-preserving machine learning (PPML).

This project designs, implements, and evaluates a **workload-aware runtime scheduling framework** for Cheon-Kim-Kim-Song (CKKS) assisted logistic-regression training on the benchmark PTB-XL clinical electrocardiography (ECG) database. The system partitions the pipeline across a strict hospital–cloud boundary: sensitive plaintext patient waveforms and the secret decryption key remain exclusively within the trusted hospital infrastructure, while encrypted feature column ciphertexts and label ciphertexts are outsourced to an untrusted Cloud Service Provider (CSP). The cloud evaluates the encrypted linear forward pass, degree-3 minimax polynomial sigmoid activation approximation, prediction error vectors, and high-fanout batch gradient dot products over ciphertexts. Gradients are decrypted at the hospital client, where $L_2$ regularization, global Euclidean gradient norm clipping, and stochastic gradient descent (SGD) weight updates occur in plaintext before re-encryption for subsequent epochs.

We systematically investigate two primary operational scheduling dimensions: (1) **gradient-entry modulus level selection** (starting high-fanout gradient dot products at active RNS Level 3 versus Level 2), and (2) **feature-alignment caching** (re-burning feature ciphertexts repeatedly each epoch versus caching aligned representations in cloud memory). To automate deployment, we formulate an analytical, profile-guided execution cost model (`CostModel_v2`) that predicts multi-epoch training wall-clock runtimes and arbitrates optimal scheduling subject to hardware memory budgets and numerical error thresholds ($\le 1.0 \times 10^{-4}$).

In a rigorously matched experimental evaluation spanning four candidate schedules, three independent random seeds, and ten training epochs per run (120 evaluated epoch steps), the proposed optimal configuration (**B-cache**: Level 2 gradient entry with amortized feature caching) achieved a seed-matched mean cumulative training speedup of **$1.589 \pm 0.200\times$** (a **36.7% reduction in total wall-clock training time**) over the unoptimized baseline (**A-repeat**: Level 3 with repeated alignment). Concurrently, the isolated gradient dot-product primitive accelerated by **$1.95\times$** ($43.7\text{ ms} \rightarrow 22.4\text{ ms}$). Across all runs, classification efficacy was impeccably preserved (mean validation ROC-AUC of **$0.7842 \pm 0.0041$** and accuracy of **$0.6990 \pm 0.0029$**), while the maximum observed coordinate-wise gradient absolute error against a 64-bit double-precision plaintext reference remained tightly bounded beneath **$7.28 \times 10^{-6}$**. These findings prove that strategic, workload-aware scheduling of RNS modulus levels and feature alignment provides substantial systems acceleration for encrypted clinical machine learning without altering cryptographic parameters, degrading clinical utility, or violating cryptographic trust boundaries.

**Keywords:** Homomorphic Encryption, CKKS Scheme, Privacy-Preserving Machine Learning (PPML), Runtime Scheduling, Residue Number System (RNS), Logistic Regression, Electrocardiogram (ECG), PTB-XL Database.

---

## TABLE OF CONTENTS

- **Declaration**
- **Certificate**
- **Acknowledgement**
- **Abstract**
- **Table of Contents**
- **List of Figures**
- **List of Tables**

### 1. Introduction
- 1.1 Overview of Privacy-Preserving Machine Learning (PPML)
- 1.2 Healthcare Data Privacy and Regulatory Imperatives
- 1.3 Homomorphic Encryption & The CKKS Scheme
- 1.4 The "HE Computational Tax" and Operational Bottlenecks
- 1.5 Problem Statement and Research Objectives
- 1.6 Report Organization

### 2. Tools and Library
- 2.1 Essential Libraries and Frameworks
  - 2.1.1 TenSEAL & Microsoft SEAL
  - 2.1.2 Scikit-Learn
  - 2.1.3 Waveform Database (WFDB) Ecosystem
  - 2.1.4 Scientific Python Computing Stack (NumPy, SciPy, Pandas, Matplotlib)
- 2.2 Core Components and Hardware Requirements
  - 2.2.1 Processor Architecture and SIMD Vectorization
  - 2.2.2 Memory (RAM) Sizing and Caching Headroom
  - 2.2.3 Operating System and Software Execution Environment

### 3. Research and Discussion
- 3.1 CKKS Cryptographic Foundations and RNS Modulus Chain
- 3.2 Non-Linear Polynomial Sigmoid Activation Approximation
- 3.3 Error Decoupling: Algebraic Approximation vs. CKKS Arithmetic Drift
- 3.4 Workload-Aware Circuit Scheduling Dimensions
  - 3.4.1 Modulus Level Progression & RNS Polynomial Arithmetic Complexity
  - 3.4.2 Level-Dependent Latency Characterization
  - 3.4.3 Feature-Alignment Overhead in Multi-Epoch Encrypted Training
  - 3.4.4 Amortized Feature-Alignment Caching Strategy
  - 3.4.5 Formulation of the Four Candidate Circuit Schedules
  - 3.4.6 Analytical Cost Model (`CostModel_v2`) Formulation
  - 3.4.7 Dynamic Workload Scheduling Policy under Constraints
  - 3.4.8 Mathematical Proof of Zero-Padding Slot Cancellation
  - 3.4.9 Strategic Importance of Workload-Aware Scheduling for Encrypted ML

### 4. Implementation
- 4.1 Architectural Considerations for Encrypted Model Training
- 4.2 Hospital–Cloud (CSP) Trust Boundary Architecture
- 4.3 Implementation Pipeline Architecture
  - 4.3.1 Step 1: Environment Setup and Cryptographic Backend Qualification
  - 4.3.2 Step 2: PTB-XL Dataset Ingestion and Morphological Feature Extraction
  - 4.3.3 Step 3: Stratified Partitioning and Patient-Level Isolation Verification
  - 4.3.4 Step 4: CKKS Context Generation and Cryptographic Key Material Distribution
  - 4.3.5 Step 5: SIMD Packing and Feature/Label Encryption
  - 4.3.6 Step 6: Encrypted Forward Pass & Monomial-Basis Polynomial Evaluation
  - 4.3.7 Step 7: Condition B Level-2 Transition via Scaled Rescaling
  - 4.3.8 Step 8: Encrypted Batch-Gradient Dot-Product Computation via Galois Rotations
  - 4.3.9 Step 9: Client-Side Decryption, Regularization, Clipping, and Plaintext SGD

### 5. Results and Applications
- 5.1 Experimental Setup and Evaluation Methodology
- 5.2 Micro-Benchmark Analysis: Latency vs. RNS Modulus Level
- 5.3 Encrypted Model Convergence and Gradient Numerical Fidelity
- 5.4 End-to-End Cumulative Training Runtime and Speedup Verification
- 5.5 Stage-by-Stage Epoch Time Decomposition and Caching Effect
- 5.6 CostModel_v2 Predictive Accuracy and Validation
- 5.7 Real-World Healthcare and Telemedicine Applications

### 6. Conclusion
- 6.1 Summary of Accomplishments and Key Contributions
- 6.2 Technical Challenges Encountered
- 6.3 Limitations and Boundary Disclosures
- 6.4 Future Research Directions

### 7. References

---

## LIST OF FIGURES

- **Figure 1.1:** Conceptual overview of Privacy-Preserving Machine Learning paradigms.
- **Figure 3.1:** Minimax Degree-3 Polynomial Sigmoid $P_3(z)$ vs. Exact Sigmoid $\sigma(z)$ across $[-8, 8]$.
- **Figure 3.2:** Active RNS prime modulus degradation across circuit execution stages.
- **Figure 4.1:** Two-Tier Hospital–Cloud (CSP) Trust Boundary Architecture for CKKS-Assisted Training.
- **Figure 4.2:** SIMD batch slot allocation and zero-padded slot structure for 17,084 records.
- **Figure 5.1:** CKKS Operation Latency as a Function of Active RNS Modulus Level (Persistent vs. Fresh Context).
- **Figure 5.2:** Validation ROC-AUC / Accuracy Convergence and Coordinate-Wise Gradient Numerical Fidelity.
- **Figure 5.3:** Cumulative Training Wall-Clock Runtime across Four Schedules and Three Random Seeds.
- **Figure 5.4:** Per-Epoch Stage Breakdown (Forward Pass, Feature Alignment, Gradient Dot Products, Decryption).
- **Figure 5.5:** Analytical CostModel_v2 Predicted vs. Measured Cumulative Runtime.

---

## LIST OF TABLES

- **Table 2.1:** Hardware, Processor, and Operating System Specifications.
- **Table 3.1:** 128-bit Post-Quantum CKKS Parameter Configuration.
- **Table 3.2:** Detailed Ciphertext Modulus Level Progression Across Pipeline Stages.
- **Table 3.3:** Definition of the Four Candidate Circuit Scheduling Configurations.
- **Table 4.1:** Official PTB-XL Stratified Split Distribution and Patient Isolation Counts.
- **Table 4.2:** 48 Morphological and Statistical ECG Feature Definitions across 12 Leads.
- **Table 5.1:** Measured Elementary CKKS Primitive Latencies across Modulus Levels.
- **Table 5.2:** Schedule-Level Runtime Performance, Epoch Averages, and Validation Metrics (10 Epochs, 3 Seeds).
- **Table 5.3:** Complete Matrix of Seed-Matched Pairwise Speedup Ratios and Aggregate Runtime Quotients.
- **Table 5.4:** CostModel_v2 Prediction Error, MAPE (%), and Spearman Rank Correlation.

---

# CHAPTER 1: INTRODUCTION

## 1.1 Overview of Privacy-Preserving Machine Learning (PPML)
The rapid advancement of artificial intelligence (AI) and statistical machine learning (ML) has catalyzed transformative breakthroughs across modern society, particularly within diagnostic healthcare, remote patient telemetry, and clinical decision support systems. Central to the success of modern deep learning and diagnostic modeling is the availability of massive, heterogeneous, high-resolution patient datasets.

However, the aggregation and centralized transmission of biomedical telemetry across commercial public clouds introduces profound security and confidentiality vulnerabilities. In conventional cloud-assisted machine learning architectures, a data owner (such as a regional hospital, clinic, or wearable biosensor wearer) must transmit raw, unencrypted numerical records to an untrusted Cloud Service Provider (CSP). This exposes sensitive patient telemetry to eavesdropping, insider threats, adversarial exfiltration, and unauthorized secondary monetization.

To resolve this fundamental tension between computational utility and institutional confidentiality, the cryptographic and machine learning communities have formulated **Privacy-Preserving Machine Learning (PPML)**. PPML incorporates advanced cryptographic paradigms—such as Secure Multi-Party Computation (SMPC), Differential Privacy (DP), Trusted Execution Environments (TEEs), and Homomorphic Encryption (HE)—to ensure that algorithms compute mathematical inferences and parameter optimizations without gaining access to plain-text private inputs.

```
+-----------------------------------------------------------------------------------+
|                        PRIVACY-PRESERVING ML PARADIGMS                            |
+-----------------------------------------------------------------------------------+
| 1. Differential Privacy (DP)     : Provable noise injection; trades accuracy for   |
|                                    statistical indistinguishability.              |
| 2. Secure MPC (SMPC)             : Interactive secret sharing; heavy network       |
|                                    communication and round-trip latency overhead. |
| 3. Trusted Exec. Enclaves (TEEs) : Hardware isolation (SGX); vulnerable to side-  |
|                                    channel cache timing attacks.                  |
| 4. Homomorphic Encryption (HE)   : Direct mathematical evaluation over encrypted  |
|                                    polynomials; zero client interaction during    |
|                                    cloud compute; high compute overhead.          |
+-----------------------------------------------------------------------------------+
```

## 1.2 Healthcare Data Privacy and Regulatory Imperatives
Biomedical data, particularly 12-lead electrocardiograms (ECGs) capturing the electrophysiological activity of the human myocardium, represent uniquely sensitive personal health information (PHI). ECG waveforms encode not only acute cardiovascular pathology (such as myocardial infarction, ventricular tachyarrhythmias, and conduction blocks) but also chronic comorbidities, genetic predispositions, biometric identity, and biological sex.

Stringent statutory governance frameworks strictly govern the handling and cross-border transfer of such records:
- **HIPAA (Health Insurance Portability and Accountability Act):** Mandates rigorous administrative, physical, and technical safeguards, establishing civil and criminal penalties for the unlawful disclosure of electronic protected health information.
- **GDPR (General Data Protection Regulation):** Designates biometric and health-related telemetry as "Special Category Data" (Article 9), enforcing strict principles of data minimization, purpose limitation, and storage limitation.

Consequently, modern healthcare institutions cannot legally or ethically outsource plain-text diagnostic repositories to commercial cloud servers. Encrypted processing is an architectural necessity.

## 1.3 Homomorphic Encryption & The CKKS Scheme
Homomorphic Encryption represents an elegant cryptographic primitive that allows specific mathematical operations to be performed directly on ciphertexts, yielding an encrypted result whose decryption matches the outcome of operations performed on plaintext.

While first- and second-generation cryptosystems (such as BGV and BFV) were tailored for exact integer modular arithmetic, practical machine learning algorithms fundamentally rely on real- and complex-valued floating-point vectors, matrix algebra, and gradient calculus.

In 2017, Cheon, Kim, Kim, and Song introduced the **CKKS (Cheon-Kim-Kim-Song)** scheme (also designated as Homomorphic Encryption for Arithmetic of Approximate Numbers). CKKS treats encryption noise as part of the numerical approximation error inherent in floating-point computation:
- Plaintext messages are encoded as elements of a cyclotomic polynomial ring $\mathcal{R} = \mathbb{Z}[X]/(X^N + 1)$ via canonical embedding.
- Encrypted ciphertexts permit homomorphic addition and homomorphic multiplication over fixed-point scaled vectors.
- CKKS natively supports **Rescaling**, which divides ciphertext coefficients by a chosen modulus prime and reduces noise scaling, analogous to rounding in floating-point hardware arithmetic.

## 1.4 The "HE Computational Tax" and Operational Bottlenecks
Despite its theoretical elegance, homomorphic encryption incurs an immense computational latency overhead—often denoted as the **"HE tax"**—rendering naive encrypted implementations up to four orders of magnitude slower than plaintext computing:
1. **High Polynomial Degrees:** Ensuring 128-bit post-quantum cryptographic security necessitates large cyclotomic polynomial ring dimensions ($N = 16,384$ or $N = 32,768$), transforming simple scalar arithmetic into high-dimensional Number Theoretic Transforms (NTT).
2. **Ciphertext Expansion:** Encrypted representations expand memory footprints by orders of magnitude; a single 48-feature patient record expands from a few hundred bytes into megabytes of ciphertext polynomials.
3. **Multiplicative Modulus Depletion:** Every homomorphic multiplication between ciphertexts ($\text{Ct}\times\text{Ct}$) requires relinearization and rescaling, permanently consuming an active Residue Number System (RNS) prime modulus and reducing the ciphertext's remaining capacity for subsequent operations.
4. **Non-Arithmetic Activations:** Essential activation functions (such as the non-linear logistic sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$) cannot be evaluated natively in ring arithmetic, requiring polynomial approximations that consume substantial multiplicative depth.

## 1.5 Problem Statement and Research Objectives
In multi-epoch encrypted training of diagnostic linear models (such as logistic regression for binary arrhythmia screening), the cloud must repeatedly evaluate high-fanout gradient dot products between an encrypted error vector and encrypted feature matrices ($B \times D$ ciphertext multiplications per epoch).

Standard implementations naively execute these operations at whichever modulus level the circuit happens to arrive at, and repeatedly re-align feature ciphertexts in every epoch. This results in severe, unoptimized computational waste.

**Core Research Question:** *Can workload-aware scheduling of RNS modulus levels and feature-alignment caching accelerate multi-epoch CKKS-assisted logistic regression training on clinical ECG data without altering underlying cryptographic primitives, compromising numerical precision, or degrading clinical diagnostic utility?*

**Specific Research Objectives:**
1. **Pipeline Implementation:** Construct an end-to-end CKKS-assisted logistic regression training pipeline for 48 morphological features extracted from the 21,388-record PTB-XL database under 128-bit post-quantum security parameters.
2. **Scheduling Dimension Formulation:** Formalize and empirically benchmark two critical operational scheduling choices: gradient-entry modulus levels (Level 3 vs. Level 2) and feature-alignment management (repeated vs. cached alignment).
3. **Analytical Cost Modeling:** Formulate and validate `CostModel_v2`, a profile-guided analytical execution cost model that accurately predicts multi-epoch wall-clock training latencies and guides optimal schedule selection.
4. **Empirical Evaluation & Numerical Integrity:** Conduct matched multi-seed experimental evaluations to verify that the proposed optimal schedule delivers statistically sound runtime speedups while strictly bounding coordinate-wise gradient numerical drift ($< 1.0 \times 10^{-4}$) and preserving clinical ROC-AUC.

## 1.6 Report Organization
The remainder of this report is structured as follows:
- **Chapter 2 (Tools and Library):** Documents the cryptographic engines, machine learning libraries, waveform parsing utilities, and physical hardware environment.
- **Chapter 3 (Research and Discussion):** Explores the theoretical foundations of CKKS, polynomial approximations, zero-padding mathematics, and the four candidate scheduling regimes.
- **Chapter 4 (Implementation):** Details the 9-stage engineering pipeline, trust boundaries, tensor packing, and client-side optimization updates.
- **Chapter 5 (Results and Applications):** Presents quantitative empirical benchmarks, convergence curves, latency profiles, cost model validation, and healthcare use cases.
- **Chapter 6 (Conclusion):** Summarizes findings, addresses technical challenges and limitations, and outlines future trajectories.
- **Chapter 7 (References):** Comprehensive academic bibliography.

---

# CHAPTER 2: TOOLS AND LIBRARY

## 2.1 Essential Libraries and Frameworks

```
+-----------------------------------------------------------------------------------+
|                           PROJECT SOFTWARE STACK                                  |
+-----------------------------------------------------------------------------------+
| High-Level Application   : Python 3.13.5 (Pip, Virtualenv)                        |
| Encrypted Computation    : TenSEAL 0.3.17 (C++ Python Wrapper)                    |
| Cryptographic Engine     : Microsoft SEAL (3.7 - 4.0 C++ Backend)                 |
| Machine Learning / Eval  : Scikit-Learn 1.7.2, SciPy 1.16.2                       |
| Clinical ECG Parsing     : WFDB (Waveform Database) 4.3.1                         |
| Numerical & Data Engine  : NumPy 2.3.4, Pandas 2.3.3                              |
| Visualization & Plotting : Matplotlib 3.10.7, Joblib 1.5.2, Tqdm 4.68.3           |
+-----------------------------------------------------------------------------------+
```

### 2.1.1 TenSEAL & Microsoft SEAL
The cryptographic foundation of this research is built upon **TenSEAL** (version 0.3.17), an open-source library developed by OpenMined. TenSEAL provides Python bindings for **Microsoft SEAL (Simple Encrypted Arithmetic Library)**, an industrial-strength C++ homomorphic encryption library developed by Microsoft Research.

Key technical capabilities utilized:
- **`ts.context()`:** Instantiates the cryptographic context, manages RNS coefficient chains, defines polynomial ring degrees, and establishes global scaling factors ($\Delta = 2^{40}$).
- **Key Generation:** Generates public keys ($pk$), secret keys ($sk$), relinearization evaluation keys ($rlk$), and Galois automorphism rotation keys ($evk$).
- **`ts.ckks_vector()`:** Handles the SIMD (Single Instruction, Multiple Data) packing of floating-point numerical vectors into high-dimensional plaintext polynomials and encrypts them into two-polynomial ciphertext tuples $(c_0, c_1) \in \mathcal{R}_{Q_L}^2$.
- **Arithmetic Operators:** Implements overloads for ciphertext-ciphertext addition, multiplication (`*`), ciphertext-plaintext scaling, and negacyclic cyclic vector rotations.

### 2.1.2 Scikit-Learn
**Scikit-Learn** (version 1.7.2) is leveraged to establish the reference standard and conduct clinical statistical evaluations:
- **Baseline Modeling:** Trains standard double-precision floating-point $L_2$-regularized logistic regression models using the L-BFGS numerical optimization solver to establish the theoretical upper bound on classification accuracy.
- **Preprocessing:** Provides `StandardScaler` to perform training-fold-only mean centering and variance normalization across all 48 ECG feature dimensions.
- **Evaluation Metrics:** Evaluates Area Under the Receiver Operating Characteristic Curve (ROC-AUC), classification accuracy, precision, recall, $F_1$-score, and confusion matrices.

### 2.1.3 Waveform Database (WFDB) Ecosystem
The **WFDB** Python package (version 4.3.1) is the standard utility maintained by PhysioNet for reading, writing, and processing physiological signals stored in WFDB format:
- Ingests raw PTB-XL records consisting of binary 16-bit analog-to-digital converter (ADC) waveform files (`.dat`) and ASCII header files (`.hea`).
- Calibrates 12-lead potential differences from analog-to-digital units (ADUs) to microvolts ($\mu\text{V}$) across 10-second recordings sampled at 100 Hz (1,000 discrete temporal timesteps per lead).

### 2.1.4 Scientific Python Computing Stack
- **NumPy (v2.3.4):** Delivers fast n-dimensional array manipulation, vector slicing, and double-precision matrix operations used to compute the coordinate-wise numerical reference gradients.
- **Pandas (v2.3.3):** Manages relational metadata tables (`ptbxl_database.csv`), parses SCP-ECG diagnostic statement hierarchies, and tracks structured logging.
- **SciPy (v1.16.2):** Implements statistical tests, Spearman rank correlations, and Chebyshev polynomial approximations.
- **Matplotlib (v3.10.7):** Generates publication-grade, 300 DPI vector-compatible analytical visualizations.

## 2.2 Core Components and Hardware Requirements

### 2.2.1 Processor Architecture and SIMD Vectorization
Homomorphic encryption benchmarks were executed on an AMD x86_64 workstation architecture:

```
TABLE 2.1: Hardware, Processor, and Operating System Specifications
+-----------------------------------+-----------------------------------------------+
| Hardware / System Component       | Exact Specification                          |
+-----------------------------------+-----------------------------------------------+
| Host Operating System             | Microsoft Windows 11 Enterprise (64-bit)      |
| Host OS Build Version             | 10.0.26200-SP0                                |
| Processor Family                  | AMD64 Family 25 Model 80 Stepping 0           |
| Architecture                      | x86_64 (AuthenticAMD)                         |
| Physical CPU Cores                | 8 Cores                                       |
| Logical Execution Threads         | 16 Threads                                    |
| Base Processor Frequency          | 1,990 MHz (1.99 GHz)                          |
| Maximum Turbo Frequency           | 3,201 MHz (3.20 GHz)                          |
| Instruction Set Extensions        | AVX2, FMA3, AES-NI, BMI2                      |
| System Memory (RAM)               | 16.0 GB DDR4 High-Speed RAM                   |
| Available Caching Budget          | > 8.0 GB Free Physical Memory                 |
+-----------------------------------+-----------------------------------------------+
```

The underlying Microsoft SEAL engine takes advantage of AVX2 and FMA3 vector extensions to accelerate Number Theoretic Transforms (NTT) and modular reduction arithmetic. All executions operated in a multi-threaded CPU environment; GPU acceleration was deliberately excluded to reflect standard server deployments.

### 2.2.2 Memory (RAM) Sizing and Caching Headroom
Ciphertexts in CKKS occupy substantial memory compared to raw numeric floats. At ring dimension $N = 16,384$ with 8 modulus primes, a single encrypted ciphertext consumes approximately $1.75\text{ MB}$ of memory:
- Caching 144 pre-aligned feature column ciphertexts in CSP memory requires approximately **$\approx 150\text{ MB}$** of dedicated RAM.
- The 16 GB physical memory footprint provided generous headroom, ensuring zero paging or swap-to-disk penalties during multi-epoch runs.

### 2.2.3 Operating System and Software Execution Environment
The software environment was managed using isolated Python 3.13.5 virtual environments (`venv`) with deterministic package pinning. All benchmark runs executed under fixed priority profiles to minimize OS scheduling jitter.

---

# CHAPTER 3: RESEARCH AND DISCUSSION

## 3.1 CKKS Cryptographic Foundations and RNS Modulus Chain
The CKKS scheme operates over cyclotomic polynomial rings $\mathcal{R} = \mathbb{Z}[X]/(X^N + 1)$, where the polynomial degree $N$ is chosen as a power of two ($N = 16,384$).

```
TABLE 3.1: 128-bit Post-Quantum CKKS Parameter Configuration
+---------------------------------------+---------------------------------------+
| Cryptographic Parameter               | Configured System Value               |
+---------------------------------------+---------------------------------------+
| Scheme Type                           | CKKS (Approximate Number Arithmetic)  |
| Polynomial Modulus Degree (N)         | 16,384                                |
| Configured Coefficient Modulus Chain  | [60, 40, 40, 40, 40, 40, 40, 60] bits |
| Total Modulus Bit-Length              | 360 bits                              |
| Reserved Key-Switching Prime (P)      | Final 60-bit prime                    |
| Active Data Modulus Bit-Length        | 300 bits (7 data primes)              |
| Global Scaling Factor (Delta)         | 2^40 (~1.0995 x 10^12)                |
| Total SIMD Slot Capacity              | 8,192 complex/real slots              |
| Security Level (HE Standard)          | >= 128-bit Post-Quantum Classical/Q  |
+---------------------------------------+---------------------------------------+
```

### The RNS Modulus Chain and Level Degradation
To avoid multi-precision big-integer arithmetic, modern CKKS utilizes the **Residue Number System (RNS)**. The large modulus $Q_L$ is decomposed into a product of distinct coprime primes:
$$Q_L = \prod_{i=0}^{L} q_i$$
When two ciphertexts $c_1, c_2$ at Level $L$ (modulus $Q_L$, scale $\Delta$) are multiplied, their product ciphertext has scale $\Delta^2$ and modulus $Q_L$.

To stabilize the scale back to $\Delta$, the **Rescaling** procedure divides the ciphertext polynomial by the last prime $q_L$ and drops the prime from the RNS chain:
$$c_{\text{rescaled}} \approx \frac{c_1 \cdot c_2}{q_L} \pmod{Q_{L-1}}, \quad \text{where } Q_{L-1} = \prod_{i=0}^{L-1} q_i$$
Thus, every multiplicative depth step **permanently consumes one modulus level**.

```
TABLE 3.2: Detailed Ciphertext Modulus Level Progression Across Pipeline Stages
+---------------------------------------+---------------+---------------+-----------------------+
| Circuit Execution Stage               | Condition A   | Condition B   | Active Primes & Bits  |
+---------------------------------------+---------------+---------------+-----------------------+
| Fresh Ciphertext Instantiation        | Level 7 (L7)  | Level 7 (L7)  | 7 primes, 300 bits    |
| Linear Product Accumulation (z)       | Level 7 (L7)  | Level 7 (L7)  | 7 primes, 300 bits    |
| Quadratic Intermediate (z^2)          | Level 5 (L5)  | Level 5 (L5)  | 5 primes, 220 bits    |
| Cubic Term Computation (z^3)          | Level 4 (L4)  | Level 4 (L4)  | 4 primes, 180 bits    |
| Polynomial Sigmoid Eval P3(z)         | Level 3 (L3)  | Level 3 (L3)  | 3 primes, 140 bits    |
| Error Vector Formation Enc(e)         | Level 3 (L3)  | Level 3 (L3)  | 3 primes, 140 bits    |
| Condition B Level Adjustment          | None (L3)     | Level 2 (L2)  | 2 primes, 100 bits    |
| Feature Matrix Alignment (burns)      | 4 burns -> L3 | 5 burns -> L2 | Aligned to error      |
| Gradient Dot-Product Eval             | Level 3 (L3)  | Level 2 (L2)  | High-fanout execution |
| Returned Decrypted Gradients          | Level 2 (L2)  | Level 1 (L1)  | Decrypted by client   |
+---------------------------------------+---------------+---------------+-----------------------+
```

## 3.2 Non-Linear Polynomial Sigmoid Activation Approximation
Logistic regression computes probability predictions via the non-linear sigmoid activation:
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$
Because the exponential function and division are non-polynomial operations, they cannot be evaluated directly within homomorphic ring arithmetic.

We approximate the sigmoid function over the symmetric logit domain $[-8, 8]$ using a degree-3 minimax polynomial derived from truncated Chebyshev series expansion:
$$P_3(z) = 0.5 + 0.15012z - 0.001593z^3$$

```
   1.0 +---------------------------------------------------------+
       |                                      .... P3(z) Poly    |
   0.8 |                                 ....-                   |
       |                             ..-                         |
   0.6 |                         ..-                             |
       |                     ..-    ---- Exact Sigmoid           |
   0.4 |                 ..-                                     |
       |             ..-                                         |
   0.2 |         ..-                                             |
       |    ...-                                                 |
   0.0 +---------------------------------------------------------+
      -8            -4             0             4             8
                              Logit Domain (z)
```
*Figure 3.1: Minimax Degree-3 Polynomial Sigmoid $P_3(z)$ vs. Exact Sigmoid $\sigma(z)$ across $[-8, 8]$.*

### Monomial-Basis Circuit Evaluation
Rather than evaluating in the Chebyshev basis (which incurs structural recursion), the cloud evaluates $P_3(z)$ strictly in the standard monomial (power) basis:
1. Compute $z^2 = z \times_{\text{ct}} z$, rescaled to Level 5.
2. Align $z$ by dropping one level: $z_{\text{burn}} = \text{burn}(z, 1)$.
3. Compute $z^3 = z^2 \times_{\text{ct}} z_{\text{burn}}$, rescaled to Level 4.
4. Scale cubic component: $t_3 = z^3 \times_{\text{pt}} c_3$, rescaled to Level 3.
5. Scale linear component: $t_1 = \text{burn}(z, 2) \times_{\text{pt}} c_1$, rescaled to Level 3.
6. Add scalar constant: $\Enc(P_3(z)) = t_3 + t_1 + 0.5$ at Level 3.

## 3.3 Error Decoupling: Algebraic Approximation vs. CKKS Arithmetic Drift
A common misconception in encrypted machine learning is conflating cryptographic precision loss with mathematical approximation error. This research maintains a strict conceptual separation across three distinct error sources:
1. **Algebraic Polynomial Approximation Error:**
   $$\varepsilon_{\text{poly}}(z) = |P_3(z) - \sigma(z)|$$
   This error is purely analytical, stemming from approximating a transcendental function with a cubic polynomial. On our calibration training cohort, the coordinate-wise maximum gradient error induced by $P_3(z)$ against exact sigmoid was $0.19317$ (mean $0.03439$).
2. **Cryptographic Arithmetic Drift:**
   $$\varepsilon_{\text{CKKS}} = \|\Dec(\Enc(\mathbf{g})) - \mathbf{g}_{\text{poly, plain}}\|_\infty$$
   This represents the numerical error introduced by CKKS floating-point encoding, encryption noise, and rescaling truncation. Across all 12 experimental runs in this project, $\varepsilon_{\text{CKKS}}$ was bounded below **$7.28 \times 10^{-6}$**, over an order of magnitude beneath the strict $1.0 \times 10^{-4}$ engineering tolerance.
3. **Downstream Diagnostic Classification Metric:**
   Evaluates validation ROC-AUC ($0.7842$) and classification accuracy ($0.6990$) on held-out records.

## 3.4 Workload-Aware Circuit Scheduling Dimensions

### 3.4.1 Modulus Level Progression & Complexity
In RNS-CKKS, the execution cost of multiplying two polynomials in $\mathcal{R}_{Q_k}$ is governed by the number of active moduli $k$. Forward and inverse Number Theoretic Transforms require:
$$\mathcal{O}(k \cdot N \log N) \text{ operations}$$
Lowering the active modulus level $k$ directly reduces the number of modular reductions and transforms, reducing CPU latency.

### 3.4.2 Level-Dependent Latency Characterization
Empirical microbenchmarking reveals that ciphertext multiplication and rescaling drops monotonically:
- From **$20.4\text{ ms}$** at Level 7 down to **$4.0\text{ ms}$** at Level 2.
- The isolated gradient dot product (Ct×Ct multiply plus 13 Galois slot rotations) drops from **$43.7\text{ ms}$ at Level 3** down to **$22.4\text{ ms}$ at Level 2**—a **$1.95\times$ acceleration**.

### 3.4.3 Feature-Alignment Overhead in Multi-Epoch Encrypted Training
To compute the encrypted gradient vector:
$$\Enc(\mathbf{g}_j) = \sum_{b=1}^{B} \operatorname{slot\_sum}(\Enc(\mathbf{e}_b) \times_{\text{ct}} \Enc(\mathbf{X}_{j,b}))$$
the feature column ciphertexts $\Enc(\mathbf{X}_{j,b})$ must match the modulus level of the error ciphertext $\Enc(\mathbf{e}_b)$.

Because features are freshly encrypted at Level 7, they must be "burned" (rescaled down) to Level 3 (Condition A, 4 burns) or Level 2 (Condition B, 5 burns). In an unoptimized implementation, this alignment is performed repeatedly for all $144$ feature ciphertexts in every epoch, wasting compute.

### 3.4.4 Amortized Feature-Alignment Caching Strategy
Patient diagnostic feature values do not change across training iterations; only model weights evolve.

Therefore, our proposed caching strategy executes the requisite 4 or 5 level burns **once during initial setup (Epoch 0)** and caches the resulting Level-3 or Level-2 feature ciphertexts in CSP memory. Across all subsequent epochs (Epochs 1 through 9), the alignment overhead drops to **identically 0.0 seconds**.

### 3.4.5 Formulation of the Four Candidate Circuit Schedules
By crossing the two scheduling dimensions, we define four candidate execution regimes:

```
TABLE 3.3: Definition of the Four Candidate Circuit Scheduling Configurations
+---------------+---------------+-----------------------+-----------------------+-----------------------+
| Schedule ID   | Condition     | Gradient Entry Level  | Alignment Strategy    | Operational Profile   |
+---------------+---------------+-----------------------+-----------------------+-----------------------+
| A-repeat      | Condition A   | Level 3 (3 primes)    | Repeated (4 burns/ep) | Unoptimized Baseline  |
| A-cache       | Condition A   | Level 3 (3 primes)    | Cached (Epoch 0 only) | Isolated Caching      |
| B-repeat      | Condition B   | Level 2 (2 primes)    | Repeated (5 burns/ep) | Isolated Level-2 Opt  |
| B-cache       | Condition B   | Level 2 (2 primes)    | Cached (Epoch 0 only) | Proposed Optimal      |
+---------------+---------------+-----------------------+-----------------------+-----------------------+
```

### 3.4.6 Analytical Cost Model (`CostModel_v2`) Formulation
To automate schedule selection without manual benchmarking, we formulate an analytical, component-decomposed execution cost model:
$$\widehat{T}_{\text{total}}(\mathcal{S}, E) = T_{\text{setup}}(\mathcal{S}) + \sum_{t=1}^{E} \widehat{T}_{\text{epoch}}(\mathcal{S}, t)$$
where the per-epoch execution latency decomposes into:
$$\widehat{T}_{\text{epoch}} = T_{\text{w\_enc}}(D) + T_{\text{fwd}}(B, D) + T_{\text{poly}}(B) + T_{\text{err}}(B) + T_{\text{ladj}}(B, \mathcal{S}) + T_{\text{align}}(B, D, \mathcal{S}, t) + T_{\text{grad}}(B, D, \text{lvl}) + T_{\text{dec}}(B, D)$$

For cached schedules:
$$T_{\text{align}}(\text{cached}, t) = \begin{cases} T_{\text{burn}}(B, D), & t = 0 \\ 0, & t \ge 1 \end{cases}$$

### 3.4.7 Dynamic Workload Scheduling Policy under Constraints
The scheduling policy formalizes an optimization problem:
$$\mathcal{S}^* = \arg\min_{\mathcal{S} \in \mathcal{F}} \widehat{T}_{\text{total}}(\mathcal{S}, E)$$
Subject to:
1. **Modulus Chain Integrity:** Multiplicative depth $\ge$ circuit requirements.
2. **Numerical Accuracy Guard:** $\max(\varepsilon_{\text{grad}}) \le 1.0 \times 10^{-4}$.
3. **Memory Budget:** $M_{\text{cached}}(\mathcal{S}) \le M_{\text{budget}}$ (default $512\text{ MB}$).
4. **Epoch Horizon Amortization:** Caching is selected if and only if $E \ge E_{\text{breakeven}}$.

### 3.4.8 Mathematical Proof of Zero-Padding Slot Cancellation
With $17,084$ training records packed into SIMD ciphertexts of slot capacity $8,192$, the final batch ($B=3$) contains $700$ genuine patient records and $7,492$ zero-padded slots.

**Proof of Exact Gradient Preservation:**
- For any padded slot $k \in [700, 8191]$:
  $$x_{k,j} = 0, \quad y_k = 0$$
- In the forward pass, the linear product evaluates to:
  $$z_k = \sum_{j=1}^{D} w_j \cdot x_{k,j} = 0$$
- The polynomial sigmoid evaluates to:
  $$P_3(0) = 0.5 + 0.15012(0) - 0.001593(0)^3 = 0.5$$
- The intermediate prediction error is non-zero:
  $$e_k = P_3(z_k) - y_k = 0.5 - 0 = 0.5$$
- Crucially, the homomorphic gradient dot product multiplies this error by the padded feature slot:
  $$g_{k,j} = e_k \cdot x_{k,j} = 0.5 \cdot 0.0 \equiv 0.0$$

Because the product is identically zero, the Galois slot summation accumulates zero error from padded slots:
$$\operatorname{slot\_sum}(\mathbf{g}_j) = \sum_{k=0}^{699} g_{k,j} + \sum_{k=700}^{8191} 0 = \sum_{k=0}^{699} g_{k,j}$$
Normalizing by the exact unpadded sample count $N = 17,084$ is **mathematically exact**.

---

# CHAPTER 4: IMPLEMENTATION

## 4.1 Architectural Considerations for Encrypted Model Training
Training machine learning models over homomorphically encrypted data requires rethinking system architecture:
1. **Strict Client–Server Asymmetry:** High-performance cloud servers possess massive multi-core compute capability but must never access decryption keys. Conversely, healthcare clients possess the decryption keys but limited local compute.
2. **Minimizing Communication Round-Trips:** The architecture must avoid interactive communication during intermediate circuit stages. A complete training epoch is evaluated on the cloud in a single autonomous pass before returning batch gradients.
3. **Preventing Ciphertext Bloat:** Storing intermediate calculation states must be managed carefully to avoid exhausting physical RAM.

## 4.2 Hospital–Cloud (CSP) Trust Boundary Architecture

```
========================================================================================================================
                                     CKKS HOSPITAL-CLOUD SYSTEM ARCHITECTURE
========================================================================================================================

+-----------------------------------------+     Communication Protocol      +------------------------------------------+
|            TRUSTED HOSPITAL             |     Hospital <-----> Cloud      |             UNTRUSTED CLOUD              |
| Client Realm - sk & Plaintext Stay Local|                                 | CSP Realm - Receives Ciphertexts & Computes|
+-----------------------------------------+                                 +------------------------------------------+
| 01 KEY SETUP & ENCRYPTION               |                                 | 01 SCHEDULER & CACHE                     |
|    Create (pk, sk, evk); keep sk private|      SETUP / ONE-TIME TRANSFER  |    Choose a profile-guided plan.         |
|    Prepare Enc(X) and Enc(y) once.      |                                 |    Cache Enc(X_cached) in RAM.           |
|                                         | 1. Public & Eval Keys {pk, evk} |                                          |
| 02 SECURE TRAINING LOOP                 |    - - - - - - - - - - - - - - >| 02 ENCRYPTED FORWARD PASS                |
|    Encrypt weights Enc(w_t) each epoch. |                                 |    Evaluate encrypted linear products.   |
|    Decrypt gradients with sk.           | 2. Encrypted Features & Labels  |    Degree-3 polynomial P3(z).            |
|                                         |    Enc(X), Enc(y)               |                                          |
| 03 LOCAL MODEL OPTIMIZATION             |    ────────────────────────────>| 03 ENCRYPTED GRADIENTS                   |
|    Update plaintext weights using SGD:  |                                 |    Compute encrypted error & rescale:    |
|                                         |                                 |                                          |
|    w_{t+1} = w_t - eta * ar{g}_t      |   TRAINING / REPEATED PER EPOCH |       Enc(e) = Enc(y_hat) - Enc(y)       |
|    ar{g}_t = clip_{L2}(g_t, C)        |                                 |                                          |
|                                         | 3. Encrypted Model Weights      |    Form encrypted gradients from cache.  |
|    Validate with exact activation.      |    Enc(w_t)                     |                                          |
+-----------------------------------------+    ────────────────────────────>+------------------------------------------+
| Private:                                |                                 | Untrusted:                               |
| Plaintext patient records, secret key sk| 4. Encrypted Batch Gradients    | Receives encrypted data; holds no        |
| and plaintext model optimization.       |    Enc(\nabla w_t)              | secret key sk or plaintext patient data. |
+-----------------------------------------+    <────────────────────────────+------------------------------------------+
                                              Client decrypts, updates; repeat
========================================================================================================================
```
*Figure 4.1: Two-Tier Hospital–Cloud (CSP) Trust Boundary Architecture for CKKS-Assisted Training.*

### Architectural Domain & Component Specification
The system partitions the complete machine learning lifecycle into two mutually distrusting operational domains connected by an authenticated communication channel:

#### 1. Trusted Hospital Realm (Client Domain)
The Hospital client represents the secure, regulated healthcare perimeter. All protected health information (PHI) and cryptographic secrets remain strictly bounded within this realm.
- **01 Key Setup & Encryption:** Generates the CKKS context ($N = 16,384$, 360-bit modulus chain, $\Delta = 2^{40}$, slot capacity $8,192$). Generates key bundle $\{pk, sk, evk\}$; secret key $sk$ remains strictly confidential. SIMD-packs 17,084 records into $B=3$ batches of 48 features, encrypting 144 feature ciphertexts $\Enc(X)$ and 3 label ciphertexts $\Enc(y)$ at initial Level 7 ($L_7$).
- **02 Secure Training Loop:** In each epoch $t$, takes updated plaintext weights $\mathbf{w}_t \in \mathbb{R}^{48}$, duplicates each weight across all 8,192 slots of a fresh ciphertext, producing 48 weight ciphertexts $\Enc(\mathbf{w}_t)$ at Level 7. Receives and decrypts the 144 batch-gradient ciphertexts using $sk$.
- **03 Local Model Optimization:** Aggregates decrypted batch contributions and normalizes by the exact unpadded sample count $N = 17,084$:
  $$\mathbf{g}_{\text{unreg}, t} = \frac{1}{17084} \sum_{b=1}^{3} \mathbf{g}_{t,b}$$
  Adds $L_2$ regularization penalty in plaintext ($\lambda = 0.01$): $\mathbf{g}_t = \mathbf{g}_{\text{unreg}, t} + \lambda \mathbf{w}_t$. Performs global $L_2$ Euclidean norm clipping ($C = 1.0$): $\bar{\mathbf{g}}_t = \mathbf{g}_t \cdot \min(1, C / \|\mathbf{g}_t\|_2)$. Performs plaintext SGD update ($\eta = 0.05$): $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta \bar{\mathbf{g}}_t$. Evaluates out-of-sample validation metrics (Fold 9) using the exact sigmoid function.
- **Privacy Boundary:** Plaintext patient records, secret key $sk$, and parameter update optimization remain exclusively within the hospital.

#### 2. Untrusted Cloud Realm (CSP Domain)
The Cloud Service Provider operates under a semi-honest (honest-but-curious) threat model, executing all machine learning operations over encrypted ciphertexts without learning plaintext data or gradient values.
- **01 Scheduler & Cache:** Uses CostModel_v2 to select the optimal schedule (B-cache for multi-epoch runs). Executes the 5 level burns once at Epoch 0 to align features from Level 7 down to Level 2. Caches $\Enc(X_{\text{cached}})$ in RAM ($\approx 150\text{ MB}$ footprint), eliminating alignment overhead from all subsequent epochs.
- **02 Encrypted Forward Pass:** Computes linear accumulation $\Enc(\mathbf{z}_b) = \sum_{j=1}^{48} \Enc(\mathbf{X}_{j,b}) \times_{\text{ct}} \Enc(\mathbf{w}_j)$ across all batches. Evaluates the degree-3 minimax polynomial sigmoid $P_3(z) = 0.5 + 0.15012z - 0.001593z^3$ in the monomial basis, producing $\Enc(P_3(\mathbf{z}_b))$ at Level 3.
- **03 Encrypted Gradients:** Forms encrypted prediction error $\Enc(\mathbf{e}_b) = \Enc(P_3(\mathbf{z}_b)) - \Enc(\mathbf{y}_{b, \text{aligned}})$. Under Condition B, advances the error from Level 3 to Level 2 via scaled rescaling: $\Enc(\mathbf{e}_b)^{L2} = \operatorname{rescale}(\Enc(\mathbf{e}_b)^{L3} \times_{\text{pt}} 1.0)$. Evaluates 144 gradient dot products over cached Level-2 feature ciphertexts: $\Enc(\mathbf{g}_{j,b}) = \operatorname{slot\_sum}(\Enc(\mathbf{e}_b) \times_{\text{ct}} \Enc(\mathbf{X}_{j,b}^{\text{cached}}))$ using 13 Galois cyclic rotations, returning 144 ciphertexts to the hospital.
- **Security Boundary:** The CSP receives only encrypted data and evaluation keys; it holds no secret key $sk$ and cannot decrypt ciphertexts.

#### 3. Communication Protocol Specification
| Message Step | Protocol Phase | Payload Content | Ciphertext Count | Transmission Direction |
|:---:|:---|:---|:---:|:---:|
| **Step 1** | Setup (One-time) | Public & Evaluation Keys $\{pk, evk\}$ | Key Bundle (13 Galois keys) | Hospital $\longrightarrow$ Cloud |
| **Step 2** | Setup (One-time) | Encrypted Dataset $\Enc(X), \Enc(y)$ | 147 Ciphertexts (144 features + 3 labels) | Hospital $\longrightarrow$ Cloud |
| **Step 3** | Training (Per-epoch) | Encrypted Model Weights $\Enc(\mathbf{w}_t)$ | 48 Ciphertexts (broadcast across slots) | Hospital $\longrightarrow$ Cloud |
| **Step 4** | Training (Per-epoch) | Encrypted Batch Gradients $\Enc(\nabla \mathbf{w}_t)$ | 144 Ciphertexts (3 batches x 48 features) | Cloud $\longrightarrow$ Hospital |

## 4.3 Implementation Pipeline Architecture

### 4.3.1 Step 1: Environment Setup and Cryptographic Backend Qualification
The environment is initialized by compiling and linking TenSEAL 0.3.17 against Microsoft SEAL in an isolated 64-bit Python 3.13.5 environment. Cryptographic self-tests verify that polynomial ring generation, canonical embedding, Galois automorphisms, and rescaling operations function deterministically.

### 4.3.2 Step 2: PTB-XL Dataset Ingestion and Morphological Feature Extraction
The raw dataset comprises 21,799 12-lead clinical ECG recordings sampled at 100 Hz (10-second duration, 1,000 samples per lead). 
- Records lacking mapped diagnostic statements (411 records) are excluded, leaving **21,388 eligible records**.
- Diagnostic statements are mapped to binary targets:
  - **Class 0 (Normal):** Mapped diagnostic statements are strictly `NORM`.
  - **Class 1 (Abnormal):** At least one diagnostic statement other than `NORM` is present.
- Feature extraction computes 4 morphological and statistical aggregates—Mean, Standard Deviation, Minimum, and Maximum—across each of the 12 leads, yielding **48 features per patient record**.

```
TABLE 4.2: 48 Morphological and Statistical ECG Feature Definitions across 12 Leads
+-----------------------+---------------------------------------------------------------+
| Lead Group            | Extracted Feature Set (4 features per lead)                   |
+-----------------------+---------------------------------------------------------------+
| Limb Leads            | Lead I:   I_mean,   I_std,   I_min,   I_max                   |
|                       | Lead II:  II_mean,  II_std,  II_min,  II_max                  |
|                       | Lead III: III_mean, III_std, III_min, III_max                 |
+-----------------------+---------------------------------------------------------------+
| Augmented Leads       | Lead aVR: AVR_mean, AVR_std, AVR_min, AVR_max                 |
|                       | Lead aVL: AVL_mean, AVL_std, AVL_min, AVL_max                 |
|                       | Lead aVF: AVF_mean, AVF_std, AVF_min, AVF_max                 |
+-----------------------+---------------------------------------------------------------+
| Precordial Leads      | Lead V1:  V1_mean,  V1_std,  V1_min,  V1_max                  |
|                       | Lead V2:  V2_mean,  V2_std,  V2_min,  V2_max                  |
|                       | Lead V3:  V3_mean,  V3_std,  V3_min,  V3_max                  |
|                       | Lead V4:  V4_mean,  V4_std,  V4_min,  V4_max                  |
|                       | Lead V5:  V5_mean,  V5_std,  V5_min,  V5_max                  |
|                       | Lead V6:  V6_mean,  V6_std,  V6_min,  V6_max                  |
+-----------------------+---------------------------------------------------------------+
```

### 4.3.3 Step 3: Stratified Partitioning and Patient-Level Isolation Verification
To eliminate data leakage, the official PTB-XL stratified fold structure is strictly preserved:

```
TABLE 4.1: Official PTB-XL Stratified Split Distribution and Patient Isolation Counts
+-------------------+---------------+---------------+---------------+---------------+---------------+
| Split Partition   | Folds Used    | Total Records | Class 0 (Norm)| Class 1 (Abn) | Unique Pts    |
+-------------------+---------------+---------------+---------------+---------------+---------------+
| Training Set      | Folds 1 to 8  | 17,084        | 7,243 (42.4%) | 9,841 (57.6%) | 14,823        |
| Validation Set    | Fold 9        | 2,146         | 914   (42.6%) | 1,232 (57.4%) | 1,917         |
| Locked Test Set   | Fold 10       | 2,158         | 912   (42.3%) | 1,246 (57.7%) | 1,877         |
+-------------------+---------------+---------------+---------------+---------------+---------------+
```
Patient-ID intersection checks confirm zero overlap across all three splits:
$$\text{PatientID}(\text{Train}) \cap \text{PatientID}(\text{Val}) = \emptyset, \quad \text{PatientID}(\text{Train}) \cap \text{PatientID}(\text{Test}) = \emptyset$$

A `StandardScaler` is fitted **exclusively on Training Folds 1–8** and subsequently applied to transform Validation and Test folds, preventing data snooping.

### 4.3.4 Step 4: CKKS Context Generation and Cryptographic Key Distribution
The hospital generates the CKKS context with parameters $N=16,384$, coefficient bits `[60, 40, 40, 40, 40, 40, 40, 60]`, and $\Delta = 2^{40}$.
- The secret key $sk$ is saved locally within client storage.
- The public key $pk$, relinearization keys $rlk$, and 13 Galois automorphism rotation keys $gal$ are serialized into an evaluation bundle ($evk$) and transmitted to the cloud.

### 4.3.5 Step 5: SIMD Packing and Feature/Label Encryption
17,084 training records are packed into $B=3$ SIMD batches:
- Batch 1: Slots 0 to 8,191 (8,192 records)
- Batch 2: Slots 0 to 8,191 (8,192 records)
- Batch 3: Slots 0 to 699 (700 records), slots 700 to 8,191 zero-padded

Features are column-packed: for each feature $j \in [0, 47]$ and batch $b \in [1, 3]$, a vector of 8,192 elements is encrypted into ciphertext $\Enc(\mathbf{X}_{j,b})$. Total setup upload:
$$3 \text{ batches} \times 48 \text{ features} = 144 \text{ feature ciphertexts} + 3 \text{ label ciphertexts} = 147 \text{ ciphertexts}$$

```
+-----------------------------------------------------------------------------------+
|               SIMD BATCH PACKING STRUCTURE (N_poly = 16,384)                     |
+-----------------------------------------------------------------------------------+
| Ciphertext Batch 1 (8,192 Slots) : [ Patient 1, Patient 2, ..., Patient 8192 ]    |
| Ciphertext Batch 2 (8,192 Slots) : [ Patient 8193, ..., Patient 16384 ]           |
| Ciphertext Batch 3 (8,192 Slots) : [ Patient 16385 .. 17084 ] [ 7,492 ZERO SLOTS ]|
+-----------------------------------------------------------------------------------+
```

### 4.3.6 Step 6: Encrypted Forward Pass & Monomial-Basis Polynomial Evaluation
In each epoch, the client encrypts the 48 weights into ciphertexts $\Enc(\mathbf{w}_j)$ where each scalar $w_j$ is broadcast across all 8,192 slots.
1. The cloud evaluates the forward linear accumulation:
   $$\Enc(\mathbf{z}_b) = \sum_{j=1}^{48} \Enc(\mathbf{X}_{j,b}) \times_{\text{ct}} \Enc(\mathbf{w}_j)$$
2. Evaluates $P_3(z)$ in monomial basis, yielding prediction ciphertext $\Enc(P_3(\mathbf{z}_b))$ at Level 3.
3. Computes encrypted error:
   $$\Enc(\mathbf{e}_b) = \Enc(P_3(\mathbf{z}_b)) - \Enc(\mathbf{y}_{b,\text{aligned}})$$

### 4.3.7 Step 7: Condition B Level-2 Transition via Scaled Rescaling
Under Condition B, the cloud advances the error ciphertext from Level 3 to Level 2. Because native modulus switching is not exposed for CKKS vectors in TenSEAL, the cloud executes:
$$\Enc(\mathbf{e}_b)^{L2} = \operatorname{rescale}(\Enc(\mathbf{e}_b)^{L3} \times_{\text{pt}} 1.0)$$
This scales the error to Level 2, preparing it for low-latency Level 2 gradient dot products.

### 4.3.8 Step 8: Encrypted Batch-Gradient Dot-Product Computation via Galois Rotations
For each feature $j$ and batch $b$, the cloud computes:
$$\Enc(\mathbf{g}_{j,b}) = \operatorname{slot\_sum}(\Enc(\mathbf{e}_b) \times_{\text{ct}} \Enc(\mathbf{X}_{j,b}))$$
The `slot_sum` executes 13 successive cyclic rotations using Galois keys:
```python
# Conceptual Slot-Sum Execution
for step in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
    ct_rot = ct.rotate(step)
    ct = ct + ct_rot
```
After 13 additions, every slot contains the inner product sum. The cloud returns all 144 gradient ciphertexts to the hospital.

### 4.3.9 Step 9: Client-Side Decryption, Regularization, Clipping, and Plaintext SGD
1. **Decryption:** Hospital decrypts the 144 gradient ciphertexts using $sk$.
2. **Batch Aggregation & Normalization:**
   $$\mathbf{g}_{\text{unreg}} = \frac{1}{17084} \sum_{b=1}^{3} \mathbf{g}_b$$
3. **$L_2$ Regularization:** Adds weight penalty in plaintext:
   $$\mathbf{g}_{\text{reg}} = \mathbf{g}_{\text{unreg}} + 0.01 \cdot \mathbf{w}_t$$
4. **Global Norm Clipping:** Constrains gradient norm:
   $$\bar{\mathbf{g}} = \mathbf{g}_{\text{reg}} \cdot \min\left(1, \frac{1.0}{\|\mathbf{g}_{\text{reg}}\|_2}\right)$$
5. **Plaintext SGD Update:**
   $$\mathbf{w}_{t+1} = \mathbf{w}_t - 0.05 \cdot \bar{\mathbf{g}}$$
6. **Validation Evaluation:** Evaluates updated weights against Validation Fold 9 using the exact sigmoid function.

---

# CHAPTER 5: RESULTS AND APPLICATIONS

## 5.1 Experimental Setup and Evaluation Methodology
The evaluation protocol was executed across four candidate scheduling regimes (`A-repeat`, `A-cache`, `B-repeat`, `B-cache`) over three independent random seeds (Seed 42, Seed 123, Seed 2026). Each run completed 10 full epochs, producing 12 complete experimental training runs (120 evaluated epoch steps and 360 batch passes).

All experimental runs were logged to frozen, timestamped JSON artifacts.

## 5.2 Micro-Benchmark Analysis: Latency vs. RNS Modulus Level
Elementary CKKS operations were profiled across active RNS modulus levels under both persistent-worker (warm cache) and fresh-worker (cold start) execution contexts.

```
TABLE 5.1: Measured Elementary CKKS Primitive Latencies across Modulus Levels
+-------------------------------+---------------+-----------------------+-----------------------+
| Operation Type                | Modulus Level | Persistent Mean (ms)  | Fresh Mean (ms)       |
+-------------------------------+---------------+-----------------------+-----------------------+
| Ct x Ct Multiply + Rescale    | Level 7 -> L6 | 20.38 ms              | 20.52 ms              |
|                               | Level 6 -> L5 | 15.71 ms              | 15.80 ms              |
|                               | Level 5 -> L4 | 13.46 ms              | 13.67 ms              |
|                               | Level 4 -> L3 | 10.27 ms              | 10.45 ms              |
|                               | Level 3 -> L2 | 6.42 ms               | 6.55 ms               |
|                               | Level 2 -> L1 | 4.01 ms               | 4.12 ms               |
+-------------------------------+---------------+-----------------------+-----------------------+
| Gradient Dot-Product          | Level 3 (L3)  | 43.68 ms              | 42.54 ms              |
| (Ct x Ct + 13 Slot Rotations) | Level 2 (L2)  | 22.43 ms              | 22.88 ms              |
| Isolated Operation Speedup    | L3 vs. L2     | 1.95x Faster          | 1.86x Faster          |
+-------------------------------+---------------+-----------------------+-----------------------+
| Feature Alignment Burn        | Burn 4 (L7-L3)| 11.97 ms              | 12.45 ms              |
|                               | Burn 5 (L7-L2)| 13.57 ms              | 13.67 ms              |
+-------------------------------+---------------+-----------------------+-----------------------+
| Weight Encryption (Scalar)    | Level 7       | 14.24 ms              | 14.98 ms              |
| Decryption (Scalar)           | Level 1       | 0.78 ms               | 0.83 ms               |
+-------------------------------+---------------+-----------------------+-----------------------+
```

As shown in Table 5.1, executing the gradient dot product at Level 2 yields an isolated speedup of **$1.95\times$** ($43.7\text{ ms} \rightarrow 22.4\text{ ms}$) due to fewer active RNS polynomial primes.

## 5.3 Encrypted Model Convergence and Gradient Numerical Fidelity
Figure 5.2 and logged traces illustrate the convergence trajectory across 10 epochs for Seed 42:
- **Validation ROC-AUC:** Converged smoothly from **$0.6160$** (Epoch 1) to **$0.7899$** (Epoch 10).
- **Validation Accuracy:** Advanced steadily from **$0.5834$** (Epoch 1) to **$0.7022$** (Epoch 10).
- **Gradient Numerical Fidelity:** The maximum coordinate-wise absolute error between the decrypted homomorphic gradient and the 64-bit double-precision plaintext reference was **$6.87 \times 10^{-6}$** at Epoch 1 and **$4.34 \times 10^{-6}$** at Epoch 10. Across all 120 epoch evaluations, the maximum observed error was **$7.284 \times 10^{-6}$**, remaining well beneath the preregistered $1.0 \times 10^{-4}$ tolerance threshold.

## 5.4 End-to-End Cumulative Training Runtime and Speedup Verification

```
TABLE 5.2: Schedule-Level Runtime Performance, Epoch Averages, and Validation Metrics
+---------------+---------------+-----------------------+-----------------------+-----------------------+-----------------------+
| Schedule ID   | Grad Entry    | Cumulative Time (s)   | Mean Epoch Time (s)   | Validation ROC-AUC    | Validation Accuracy   |
+---------------+---------------+-----------------------+-----------------------+-----------------------+-----------------------+
| A-repeat      | Level 3       | 136.07 +/- 11.68 s    | 13.61 +/- 1.17 s      | 0.7842 +/- 0.0041     | 0.6990 +/- 0.0029     |
| A-cache       | Level 3       | 126.29 +/- 6.08 s     | 12.41 +/- 0.59 s      | 0.7842 +/- 0.0041     | 0.6990 +/- 0.0029     |
| B-repeat      | Level 2       | 115.10 +/- 14.62 s    | 11.51 +/- 1.46 s      | 0.7842 +/- 0.0041     | 0.6990 +/- 0.0029     |
| B-cache       | Level 2       | 86.11 +/- 4.09 s      | 8.37 +/- 0.39 s       | 0.7842 +/- 0.0041     | 0.6990 +/- 0.0029     |
+---------------+---------------+-----------------------+-----------------------+-----------------------+-----------------------+
```
*(Values reported as mean $\pm$ population standard deviation across Seeds 42, 123, 2026).*

```
TABLE 5.3: Complete Matrix of Seed-Matched Pairwise Speedup Ratios and Aggregate Runtime Quotients
+-------------------------------+-----------+-----------+-----------+-------------------+-------------------+
| Pairwise Comparison           | Seed 42   | Seed 123  | Seed 2026 | Seed-Matched Mean | Aggregate Ratio   |
+-------------------------------+-----------+-----------+-----------+-------------------+-------------------+
| A-repeat / B-repeat           | 0.901x    | 1.424x    | 1.303x    | 1.209 +/- 0.223x  | 1.182x            |
| A-cache  / B-cache            | 1.421x    | 1.574x    | 1.410x    | 1.468 +/- 0.075x  | 1.467x            |
| A-repeat / A-cache            | 0.937x    | 1.155x    | 1.147x    | 1.080 +/- 0.101x  | 1.077x            |
| B-repeat / B-cache            | 1.477x    | 1.277x    | 1.241x    | 1.332 +/- 0.104x  | 1.337x            |
| A-repeat / B-cache (Overall)  | 1.332x    | 1.819x    | 1.617x    | 1.589 +/- 0.200x  | 1.580x            |
+-------------------------------+-----------+-----------+-----------+-------------------+-------------------+
```

### Key Quantitative Findings
1. **Primary Speedup:** The proposed **B-cache** configuration achieved a seed-matched cumulative speedup of **$1.589 \pm 0.200\times$** over the baseline **A-repeat** (a **36.7% wall-clock reduction** from $136.07\text{ s}$ to $86.11\text{ s}$).
2. **Super-Additive Interaction:** While caching alone yields an $8.0\%$ speedup (A-cache: $1.080\times$) and Level 2 entry alone yields a $20.9\%$ speedup (B-repeat: $1.209\times$), their combined execution in B-cache yields nearly $59\%$ acceleration. This occurs because cached Level-2 features avoid redundant 5-level alignment overhead while simultaneously accelerating all 144 gradient dot products.
3. **Statistical Invariance:** Classification metrics across all four schedules were identical across runs (ROC-AUC $0.7842$, accuracy $0.6990$), proving that scheduling optimizations are performance-neutral.

## 5.5 Stage-by-Stage Epoch Time Decomposition and Caching Effect
Decomposing the per-epoch time demonstrates the operational source of the acceleration:
- **Forward Pass:** Constant across all schedules at $\approx 3.0\text{ s}$ per epoch.
- **Feature Alignment:** Consumed $\approx 2.1 - 2.5\text{ s}$ per epoch in repeated schedules (`A-repeat`, `B-repeat`), but dropped to **$0.0\text{ s}$** for all subsequent epochs in cached schedules (`A-cache`, `B-cache`).
- **Gradient Computation:** Dropped from $\approx 7.07\text{ s}$ per epoch at Level 3 (`A-repeat`) down to $\approx 3.85\text{ s}$ per epoch at Level 2 (`B-cache`), explaining the remaining performance gains.

## 5.6 CostModel_v2 Predictive Accuracy and Validation
`CostModel_v2` was evaluated against the measured cumulative runtimes:

```
TABLE 5.4: CostModel_v2 Prediction Error, MAPE (%), and Spearman Rank Correlation
+---------------+-------------------+-------------------+-------------------+-------------------+
| Schedule ID   | Predicted Time (s)| Measured Mean (s) | Underprediction % | Mean Run MAPE (%) |
+---------------+-------------------+-------------------+-------------------+-------------------+
| A-repeat      | 121.29 s          | 136.07 s          | 10.86%            | 10.20%            |
| A-cache       | 105.78 s          | 126.29 s          | 16.24%            | 16.04%            |
| B-repeat      | 91.81 s           | 115.10 s          | 20.24%            | 19.04%            |
| B-cache       | 74.22 s           | 86.11 s           | 13.80%            | 13.62%            |
+---------------+-------------------+-------------------+-------------------+-------------------+
```
While absolute runtimes are under-predicted by 10–20% due to unmodeled Python-level memory management and garbage collection overheads, the predicted rank ordering is perfectly preserved:
$$\text{Rank}(\text{Predicted}) = \text{Rank}(\text{Measured}) = [\text{B-cache} < \text{B-repeat} < \text{A-cache} < \text{A-repeat}]$$
yielding a **Spearman rank correlation of $\rho = 1.000$**, ensuring zero schedule-selection regret.

## 5.7 Real-World Healthcare and Telemedicine Applications
1. **Outsourced Hospital Diagnostic Screening:** Regional hospitals can offload massive cardiovascular screening workloads to untrusted public cloud infrastructure without risking patient confidentiality or HIPAA violations.
2. **Multi-Center Collaborative Cardiology Research:** Multiple clinical research centers can jointly train predictive models on encrypted cohorts without pooling plaintext patient records across state or international borders.
3. **Continuous Ambulatory Wearable Telemetry:** Remote biosensors (e.g., smartwatches, Holter monitors) can upload encrypted feature vectors to cloud diagnostic backends for periodic arrhythmia screening without exposing continuous lifestyle data.

---

# CHAPTER 6: CONCLUSION

## 6.1 Summary of Accomplishments and Key Contributions
This minor project established, implemented, and validated a workload-aware runtime scheduling framework for CKKS-assisted privacy-preserving logistic regression on clinical 12-lead ECG telemetry.

**Key Accomplishments:**
1. **Complete Implementation:** Built an end-to-end encrypted training pipeline using TenSEAL and Microsoft SEAL on a 48-feature extraction of the 21,388-record PTB-XL database under 128-bit post-quantum security parameters.
2. **Validated Speedup:** Demonstrated that combining Level 2 gradient entry with amortized feature caching (**B-cache**) delivers a seed-matched **$1.589\pm0.200\times$ cumulative training speedup** (36.7% wall-clock reduction) over standard baselines.
3. **Rigorous Numerical Integrity:** Proved that operations at lower modulus levels introduce no practical precision loss, bounding coordinate-wise gradient numerical drift beneath **$7.28 \times 10^{-6}$** against double-precision references.
4. **Analytical Cost Modeling:** Formulated and verified `CostModel_v2`, achieving perfect rank-ordering correlation ($\rho = 1.000$) to automate scheduling decisions across varying memory and epoch constraints.

## 6.2 Technical Challenges Encountered
- **Modulus Level Mismatch:** Coordinating exact level transitions in TenSEAL without native modulus-switching API support required synthesizing a dedicated `pt_mul_one_rescale_to_next` workaround.
- **SIMD Tensor Alignment:** Mapping 17,084 records across 8,192-slot cyclotomic rings required designing zero-padded slots with exact mathematical cancellation guarantees.
- **Python-Level Runtime Jitter:** Mitigating process cold-start latency required characterizing persistent vs. fresh execution contexts.

## 6.3 Limitations and Boundary Disclosures
- **CKKS-Assisted Trust Boundary:** Gradients are decrypted at the hospital client; this is CKKS-assisted training, not ciphertext-only optimizer training.
- **Absence of Differential Privacy:** The framework uses gradient norm clipping for training stability, not for differential privacy guarantees.
- **Single-Workload Validation:** Evaluated on a 48-feature binary ECG classification task over 10 epochs; performance may vary on deeper networks or larger feature spaces.
- **Locked Test Evaluation:** Conforming to strict research protocols, Fold 10 was locked to avoid data snooping; reported metrics reflect out-of-sample validation performance (Fold 9).

## 6.4 Future Research Directions
- **Extension to 1D Deep Convolutional Networks (1D-CNNs):** Adapting workload-aware scheduling to convolutional layers operating on raw, unengineered ECG waveforms.
- **GPU-Accelerated FHE Backends:** Porting the scheduling policy to CUDA-accelerated CKKS libraries (such as OpenFHE with GPU acceleration).
- **Fully Encrypted Optimizer Updates:** Integrating bootstrapping to enable ciphertext-only gradient clipping and momentum updates.

---

# CHAPTER 7: REFERENCES

1. J. H. Cheon, A. Kim, M. Kim, and Y. Song, "Homomorphic encryption for arithmetic of approximate numbers," in *Advances in Cryptology – ASIACRYPT 2017*, Cham: Springer, 2017, pp. 409–437.
2. M. Albrecht *et al.*, "Homomorphic encryption standard," *HomomorphicEncryption.org*, Tech. Rep., 2018.
3. A. Kim, Y. Song, M. Kim, K. Lee, and J. H. Cheon, "Logistic regression model training based on the approximate homomorphic encryption," *Cryptology ePrint Archive*, Report 2018/254, 2018.
4. M. Kim, Y. Song, S. Wang, Y. Xia, and X. Jiang, "Secure logistic regression based on homomorphic encryption: Design and evaluation," *JMIR Medical Informatics*, vol. 6, no. 2, p. e19, 2018.
5. K. Han, S. Hong, J. H. Cheon, and D. Park, "Logistic regression on homomorphic encrypted data at scale," in *Proc. AAAI Conf. Artif. Intell.*, 2019, vol. 33, no. 1, pp. 9466–9471.
6. S. Carpov, N. Gama, M. Georgieva, and J. R. Troncoso-Pastoriza, "Privacy-preserving semi-parallel logistic regression training with fully homomorphic encryption," *BMC Medical Genomics*, vol. 13, no. 7, p. 88, 2020.
7. M. Kim, J. Lee, L. Ohno-Machado, and X. Jiang, "Secure and differentially private logistic regression for horizontally distributed data," *IEEE Trans. Inf. Forensics Security*, vol. 15, pp. 695–710, 2020.
8. V. S. Naresh and S. Reddi, "Exploring the future of privacy-preserving heart disease prediction: a fully homomorphic encryption-driven logistic regression approach," *Journal of Big Data*, vol. 12, no. 1, p. 52, 2025.
9. S. Wei, Z. Chen, X. Chen, B. Dong, Y. Ren, and J. Fu, "Secure logistic regression training based on fully homomorphic encryption," *Int. J. Inf. Comput. Security*, vol. 25, no. 3–4, pp. 424–444, 2025.
10. S. Chen, J. Li, K. Zhang, A. Di, and M. Lu, "Privacy-preserving breast cancer prediction based on logistic regression," *The Computer Journal*, vol. 67, no. 7, pp. 2667–2676, 2024.
11. A. Benaissa, B. Retiat, B. Cebere, and A. E. Belfedhal, "TenSEAL: A library for encrypted tensor operations using homomorphic encryption," *arXiv preprint arXiv:2104.03152*, 2021.
12. Y. Lee *et al.*, "HECATE: Performance-aware scale optimization for homomorphic encryption compiler," in *Proc. 2022 IEEE/ACM Int. Symp. Code Gener. Optim. (CGO)*, 2022, pp. 193–204.
13. Y. Lee, S. Cheon, D. Kim, D. Lee, and H. Kim, "ELASM: Error-latency-aware scale management for fully homomorphic encryption," in *Proc. 32nd USENIX Security Symp. (USENIX Security 23)*, 2023, pp. 4697–4714.
14. S. Cheon *et al.*, "DaCapo: Automatic bootstrapping management for efficient fully homomorphic encryption," in *Proc. 33rd USENIX Security Symp. (USENIX Security 24)*, 2024, pp. 6993–7010.
15. J. H. Cheon, H. Choe, M. Kang, J. Kim, S. Kim, J. Mono, and T. Noh, "Grafting: Decoupled scale factors and modulus in RNS-CKKS," in *Proc. ACM SIGSAC Conf. Comput. Commun. Security (CCS '25)*, 2025, pp. 1098–1112.
16. Faneela, J. Ahmad, B. Ghaleb, S. U. Jan, and W. J. Buchanan, "Cross-platform benchmarking of the FHE libraries: Novel insights into SEAL and OpenFHE," *arXiv preprint arXiv:2503.11216*, 2025.
17. Z. Zhou, W. Seo, E. Chen, A. Ozdemir, F. Brown, and W. Zheng, "Orbit: Optimizing rescale and bootstrap placement with integer linear programming techniques for secure inference," in *Proc. 35th USENIX Security Symp. (USENIX Security 26)*, 2026, pp. 61–80.
18. P. Wagner *et al.*, "PTB-XL, a large publicly available electrocardiography dataset," *Scientific Data*, vol. 7, no. 1, p. 154, 2020.
19. Microsoft Research, "Microsoft SEAL (release 3.7–4.0)," 2021. [Online]. Available: https://github.com/microsoft/SEAL
