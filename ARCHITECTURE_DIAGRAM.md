# System Architecture & Cryptographic Trust Boundary

**Title:** Hospital–Cloud Architecture for CKKS-Assisted Privacy-Preserving Logistic Regression  
**Project:** Workload-Aware Runtime Scheduling for CKKS-Based Privacy-Preserving Logistic Regression on PTB-XL ECG Data  
**Authors:** Shivam Mishra, Vikas Sharma (NIT Uttarakhand)  

---

## 1. Visual Architecture Diagram (High-Fidelity Schematic)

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
|    w_{t+1} = w_t - eta * \bar{g}_t      |   TRAINING / REPEATED PER EPOCH |       Enc(e) = Enc(y_hat) - Enc(y)       |
|    \bar{g}_t = clip_{L2}(g_t, C)        |                                 |                                          |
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

---

## 2. Interactive Mermaid Architecture Flowchart

```mermaid
flowchart LR
    subgraph Hospital["🏥 TRUSTED HOSPITAL (Client Realm)"]
        direction TB
        subgraph H1["01 KEY SETUP & ENCRYPTION"]
            H1_text["• Generate (pk, sk, evk)<br/>• Retain sk strictly private<br/>• Encrypt Enc(X) and Enc(y) once"]
        end
        subgraph H2["02 SECURE TRAINING LOOP"]
            H2_text["• Broadcast-encrypt Enc(w_t)<br/>• Decrypt Enc(∇w_t) with sk"]
        end
        subgraph H3["03 LOCAL MODEL OPTIMIZATION"]
            H3_text["• Aggregate & normalize by N=17,084<br/>• Add L2 penalty: g_t = g_unreg + λ·w_t<br/>• Global L2 clip: ḡ_t = clip_L2(g_t, C)<br/>• Plaintext SGD: w_t+1 = w_t - η·ḡ_t<br/>• Validation via exact sigmoid σ(z)"]
        end
        H_priv["🔒 PRIVATE BOUNDARY<br/>Plaintext ECG records, sk, and optimizer stay local"]
        H1 --> H2 --> H3 --> H_priv
    end

    subgraph Comm["📡 COMMUNICATION PROTOCOL"]
        direction TB
        subgraph SetupPhase["SETUP / ONE-TIME TRANSFER"]
            M1["1. Public & Eval Keys {pk, evk}"]
            M2["2. Encrypted Features & Labels Enc(X), Enc(y)"]
        end
        subgraph LoopPhase["TRAINING / REPEATED EACH EPOCH"]
            M3["3. Encrypted Weights Enc(w_t)"]
            M4["4. Encrypted Gradients Enc(∇w_t)"]
        end
        SetupPhase ~~~ LoopPhase
    end

    subgraph Cloud["☁️ UNTRUSTED CLOUD (CSP Realm)"]
        direction TB
        subgraph C1["01 SCHEDULER & CACHE"]
            C1_text["• CostModel_v2 selects schedule (B-cache)<br/>• Pre-burn features once at Epoch 0<br/>• Cache Enc(X_cached) in RAM (~150 MB)"]
        end
        subgraph C2["02 ENCRYPTED FORWARD PASS"]
            C2_text["• Linear accumulation: Enc(z) = Σ Enc(X_j) ⊗ Enc(w_j)<br/>• Minimax cubic poly: P3(z) = 0.5 + 0.15012z - 0.001593z³<br/>• Evaluated strictly in monomial basis"]
        end
        subgraph C3["03 ENCRYPTED GRADIENTS"]
            C3_text["• Error formation: Enc(e) = Enc(ŷ) - Enc(y)<br/>• Condition B: Rescale error from L3 → L2<br/>• 144 gradient dot products using cache:<br/>  Enc(g_j,b) = slot_sum(Enc(e_b) ⊗ Enc(X_j,b))"]
        end
        C_untrust["⚠️ UNTRUSTED BOUNDARY<br/>Zero access to plaintext data or secret key sk"]
        C1 --> C2 --> C3 --> C_untrust
    end

    %% Communication Links
    H1 -.->|"1. {pk, evk}"| M1 -.-> C1
    H1 -->|"2. 147 Ciphertexts"| M2 --> C1
    H2 -->|"3. 48 Weight Ciphertexts"| M3 --> C2
    C3 -->|"4. 144 Gradient Ciphertexts"| M4 --> H2

    %% Styling
    classDef clientBox fill:#eff4f8,stroke:#234e75,stroke-width:1.5px,color:#202b36;
    classDef serverBox fill:#faf4ed,stroke:#99602d,stroke-width:1.5px,color:#202b36;
    classDef commBox fill:#ffffff,stroke:#c7d0d8,stroke-width:1px,stroke-dasharray: 4 4,color:#202b36;
    classDef stepNode fill:#ffffff,stroke:#257b71,stroke-width:1.2px,color:#202b36;
    classDef returnNode fill:#ffffff,stroke:#a7443d,stroke-width:1.2px,color:#202b36;

    class Hospital,H1,H2,H3 clientBox;
    class Cloud,C1,C2,C3 serverBox;
    class Comm commBox;
    class M1,M2,M3 stepNode;
    class M4 returnNode;
```

---

## 3. Protocol Sequence Diagram (Temporal Execution Flow)

```mermaid
sequenceDiagram
    autonumber
    participant H as 🏥 Trusted Hospital (Client)
    participant C as ☁️ Untrusted Cloud (CSP)

    Note over H,C: PHASE 1: SETUP & ONE-TIME INITIALIZATION
    H->>H: Generate CKKS keys: (pk, sk, evk) [N=16,384, coeff_mod=360b]
    H->>H: Pack 17,084 records into B=3 SIMD batches (48 features)
    H->>H: Encrypt features Enc(X) [144 CTs] & labels Enc(y) [3 CTs]
    H-->>C: 1. Send Public & Evaluation Keys {pk, evk} (Galois + Relinearization)
    H->>C: 2. Transmit Encrypted Features & Labels Enc(X), Enc(y) [147 CTs]
    Note over C: Profile-guided plan selected: B-cache<br/>Pre-burn features to Level 2 (5 burns) & Cache in RAM (~150 MB)

    Note over H,C: PHASE 2: PER-EPOCH SECURE TRAINING LOOP (Epochs t = 1 to 10)
    loop Each Training Epoch t
        H->>H: Broadcast-encrypt 48 scalar weights into Enc(w_t) [48 CTs]
        H->>C: 3. Upload Encrypted Model Weights Enc(w_t)
        activate C
        Note over C: Forward Pass: Linear Accumulation Enc(z)<br/>Poly Sigmoid: Enc(P3(z)) at Level 3<br/>Error Formation: Enc(e) = Enc(P3(z)) - Enc(y)<br/>Condition B: pt_mul_one_rescale_to_next (L3 → L2)<br/>144 Dot Products via Galois slot_sum over cached Enc(X)
        C->>H: 4. Return 144 Encrypted Gradient Contributions Enc(∇w_t)
        deactivate C
        activate H
        H->>H: Decrypt 144 gradient ciphertexts using secret key sk
        H->>H: Aggregate across 3 batches & divide by exact N = 17,084
        H->>H: Add L2 regularization penalty: g_t = g_unreg + 0.01 · w_t
        H->>H: Global L2 Euclidean norm clipping: ḡ_t = clip_L2(g_t, 1.0)
        H->>H: Plaintext SGD weight update: w_{t+1} = w_t - 0.05 · ḡ_t
        H->>H: Out-of-sample validation evaluation (Fold 9) via exact σ(z)
        deactivate H
    end
    Note over H: Training Converged: Validation ROC-AUC = 0.7899, Accuracy = 0.7022
```

---

## 4. Architectural Domain & Component Specification

### 4.1 Trusted Hospital Realm (Client Domain)
The Hospital client represents the secure, regulated healthcare perimeter. All protected health information (PHI) and cryptographic secrets remain strictly bounded within this realm.

* **Key Responsibility:** Key generation, raw data preprocessing, initial dataset encryption, gradient decryption, and model optimization.
* **01 KEY SETUP & ENCRYPTION:**
  * Generates the CKKS cryptographic context: cyclotomic degree $N = 16,384$, coefficient modulus chain of 360 bits (`[60, 40, 40, 40, 40, 40, 40, 60]`), scaling factor $\Delta = 2^{40}$, and SIMD slot capacity of $8,192$.
  * Generates secret key $sk$, public key $pk$, relinearization keys $rlk$, and 13 Galois automorphism rotation keys $gal$.
  * The secret key $sk$ **never leaves the hospital**.
  * SIMD-packs 17,084 training records across $B=3$ batches of 48 morphological ECG features. Encrypts $3 \times 48 = 144$ feature column ciphertexts $\Enc(X)$ and $3 \times 1 = 3$ label ciphertexts $\Enc(y)$ at initial Level 7 ($L_7$).
* **02 SECURE TRAINING LOOP:**
  * In each epoch $t$, takes the updated plaintext weight vector $\mathbf{w}_t \in \mathbb{R}^{48}$, duplicates each scalar weight across all 8,192 slots of a fresh ciphertext, and produces 48 weight ciphertexts $\Enc(\mathbf{w}_t)$ at Level 7.
  * Receives and decrypts the 144 batch-gradient ciphertexts returned by the cloud using secret key $sk$.
* **03 LOCAL MODEL OPTIMIZATION:**
  * Aggregates decrypted batch contributions and normalizes by the exact unpadded sample count $N = 17,084$:
    $$\mathbf{g}_{\text{unreg}, t} = \frac{1}{17084} \sum_{b=1}^{3} \mathbf{g}_{t,b}$$
  * Adds $L_2$ weight regularization penalty in plaintext ($\lambda = 0.01$):
    $$\mathbf{g}_t = \mathbf{g}_{\text{unreg}, t} + \lambda \mathbf{w}_t$$
  * Performs global $L_2$ Euclidean norm clipping with threshold $C = 1.0$:
    $$\bar{\mathbf{g}}_t = \mathbf{g}_t \cdot \min\left(1, \frac{C}{\|\mathbf{g}_t\|_2}\right)$$
  * Updates model parameters via plaintext Stochastic Gradient Descent (learning rate $\eta = 0.05$):
    $$\mathbf{w}_{t+1} = \mathbf{w}_t - \eta \bar{\mathbf{g}}_t$$
  * Evaluates validation set convergence (Fold 9) using the exact sigmoid activation $\sigma(z) = \frac{1}{1 + e^{-z}}$.

---

### 4.2 Untrusted Cloud Realm (CSP Domain)
The Cloud Service Provider (CSP) possesses massive multi-core compute capability but operates under an **honest-but-curious (semi-honest)** adversarial model. It executes all linear and polynomial machine learning operations directly over ciphertexts.

* **Key Responsibility:** Workload scheduling, feature caching, encrypted forward pass evaluation, polynomial activation, error computation, level management, and batch gradient dot products.
* **01 SCHEDULER & CACHE:**
  * Uses the analytical execution cost model (`CostModel_v2`) to choose the optimal operational plan before training. For $E \ge 5$ epochs, the policy designates **B-cache**.
  * Executes the required 5 level burns on the 144 feature ciphertexts once at Epoch 0, aligning them from Level 7 down to Level 2.
  * Caches the resulting $\Enc(X_{\text{cached}})$ in cloud RAM ($\approx 150\text{ MB}$ memory footprint), eliminating alignment overhead from all subsequent training epochs.
* **02 ENCRYPTED FORWARD PASS:**
  * Computes the linear accumulation for each batch $b$:
    $$\Enc(\mathbf{z}_b) = \sum_{j=1}^{48} \Enc(\mathbf{X}_{j,b}) \times_{\text{ct}} \Enc(\mathbf{w}_j)$$
  * Evaluates the degree-3 minimax Chebyshev polynomial sigmoid approximation in the monomial basis:
    $$P_3(z) = 0.5 + 0.15012z - 0.001593z^3$$
    producing $\Enc(P_3(\mathbf{z}_b))$ at Level 3 (3 active RNS primes, 140 bits).
* **03 ENCRYPTED GRADIENTS:**
  * Forms the encrypted prediction error vector:
    $$\Enc(\mathbf{e}_b) = \Enc(P_3(\mathbf{z}_b)) - \Enc(\mathbf{y}_{b, \text{aligned}})$$
  * Under Condition B, advances the error from Level 3 to Level 2 using scaled rescaling:
    $$\Enc(\mathbf{e}_b)^{L2} = \operatorname{rescale}(\Enc(\mathbf{e}_b)^{L3} \times_{\text{pt}} 1.0)$$
  * Computes $3 \times 48 = 144$ gradient dot products over cached Level-2 feature ciphertexts:
    $$\Enc(\mathbf{g}_{j,b}) = \operatorname{slot\_sum}\left(\Enc(\mathbf{e}_b) \times_{\text{ct}} \Enc(\mathbf{X}_{j,b}^{\text{cached}})\right)$$
    using 13 successive Galois automorphism cyclic rotations.
  * Returns the resulting 144 gradient ciphertexts to the hospital client.

---

### 4.3 Communication Protocol Specification

| Message Step | Protocol Phase | Payload | Ciphertext Count | Direction | Mathematical Content |
|:---:|:---|:---|:---:|:---:|:---|
| **Step 1** | Setup (One-time) | Public & Evaluation Keys | Key Bundle | Hospital $\longrightarrow$ Cloud | $\{pk, rlk, gal\}$ (13 Galois keys) |
| **Step 2** | Setup (One-time) | Encrypted Dataset | 147 Ciphertexts | Hospital $\longrightarrow$ Cloud | $144 \times \Enc(X_{j,b}), 3 \times \Enc(y_b)$ |
| **Step 3** | Training (Per-epoch) | Encrypted Model Weights | 48 Ciphertexts | Hospital $\longrightarrow$ Cloud | $\Enc(\mathbf{w}_t)$ broadcast across slots |
| **Step 4** | Training (Per-epoch) | Encrypted Batch Gradients | 144 Ciphertexts | Cloud $\longrightarrow$ Hospital | $\Enc(\mathbf{g}_{j,b}) = \operatorname{slot\_sum}(\Enc(e) \times_{\text{ct}} \Enc(X))$ |

---

## 5. Security, Trust, and Privacy Guarantees

```
+----------------------------------------------------------------------------------------------------+
|                                    FORMAL PRIVACY GUARANTEES                                       |
+----------------------------------------------------------------------------------------------------+
| 1. Cryptographic Security     : RLWE hardness assumption; 128-bit post-quantum security per       |
|                                 the Homomorphic Encryption Standard (N=16,384, 360-bit modulus).  |
| 2. Zero Server Plaintext      : The CSP holds only ciphertexts and evaluation keys; the secret key |
|                                 sk never leaves the hospital client perimeter.                     |
| 3. Client-Side Optimizer      : Gradient norm clipping, regularization, and parameter updates are  |
|                                 computed in plaintext after client decryption, eliminating slow,   |
|                                 inaccurate homomorphic division and ciphertext comparisons.        |
| 4. Explicit Boundary Disclosures:                                                                  |
|    - This is CKKS-assisted privacy-preserving training, not ciphertext-only optimizer training.   |
|    - The implementation does not provide differential privacy (no Gaussian noise added).          |
|    - The threat model is semi-honest (honest-but-curious CSP).                                    |
+----------------------------------------------------------------------------------------------------+
```
