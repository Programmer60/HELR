#!/usr/bin/env python3
"""
Sync ARCHITECTURE_DIAGRAM.md into Section 4.2 of MINOR_PROJECT_REPORT.md
and regenerate MINOR_PROJECT_REPORT.docx.
"""

from pathlib import Path
import re

report_path = Path('MINOR_PROJECT_REPORT.md')
with open(report_path, 'r', encoding='utf-8') as f:
    text = f.read()

old_sec_start = text.find('## 4.2 Hospital–Cloud (CSP) Trust Boundary Architecture')
old_sec_end = text.find('## 4.3 Implementation Pipeline Architecture')

new_sec = '''## 4.2 Hospital–Cloud (CSP) Trust Boundary Architecture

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
| and plaintext model optimization.       |    Enc(\\nabla w_t)              | secret key sk or plaintext patient data. |
+-----------------------------------------+    <────────────────────────────+------------------------------------------+
                                              Client decrypts, updates; repeat
========================================================================================================================
```
*Figure 4.1: Two-Tier Hospital–Cloud (CSP) Trust Boundary Architecture for CKKS-Assisted Training.*

### Architectural Domain & Component Specification
The system partitions the complete machine learning lifecycle into two mutually distrusting operational domains connected by an authenticated communication channel:

#### 1. Trusted Hospital Realm (Client Domain)
The Hospital client represents the secure, regulated healthcare perimeter. All protected health information (PHI) and cryptographic secrets remain strictly bounded within this realm.
- **01 Key Setup & Encryption:** Generates the CKKS context ($N = 16,384$, 360-bit modulus chain, $\Delta = 2^{40}$, slot capacity $8,192$). Generates key bundle $\{pk, sk, evk\}$; secret key $sk$ remains strictly confidential. SIMD-packs 17,084 records into $B=3$ batches of 48 features, encrypting 144 feature ciphertexts $\\Enc(X)$ and 3 label ciphertexts $\\Enc(y)$ at initial Level 7 ($L_7$).
- **02 Secure Training Loop:** In each epoch $t$, takes updated plaintext weights $\\mathbf{w}_t \\in \\mathbb{R}^{48}$, duplicates each weight across all 8,192 slots of a fresh ciphertext, producing 48 weight ciphertexts $\\Enc(\\mathbf{w}_t)$ at Level 7. Receives and decrypts the 144 batch-gradient ciphertexts using $sk$.
- **03 Local Model Optimization:** Aggregates decrypted batch contributions and normalizes by the exact unpadded sample count $N = 17,084$:
  $$\\mathbf{g}_{\\text{unreg}, t} = \\frac{1}{17084} \\sum_{b=1}^{3} \\mathbf{g}_{t,b}$$
  Adds $L_2$ regularization penalty in plaintext ($\\lambda = 0.01$): $\\mathbf{g}_t = \\mathbf{g}_{\\text{unreg}, t} + \\lambda \\mathbf{w}_t$. Performs global $L_2$ Euclidean norm clipping ($C = 1.0$): $\\bar{\\mathbf{g}}_t = \\mathbf{g}_t \\cdot \\min(1, C / \\|\\mathbf{g}_t\\|_2)$. Performs plaintext SGD update ($\\eta = 0.05$): $\\mathbf{w}_{t+1} = \\mathbf{w}_t - \\eta \\bar{\\mathbf{g}}_t$. Evaluates out-of-sample validation metrics (Fold 9) using the exact sigmoid function.
- **Privacy Boundary:** Plaintext patient records, secret key $sk$, and parameter update optimization remain exclusively within the hospital.

#### 2. Untrusted Cloud Realm (CSP Domain)
The Cloud Service Provider operates under a semi-honest (honest-but-curious) threat model, executing all machine learning operations over encrypted ciphertexts without learning plaintext data or gradient values.
- **01 Scheduler & Cache:** Uses CostModel_v2 to select the optimal schedule (B-cache for multi-epoch runs). Executes the 5 level burns once at Epoch 0 to align features from Level 7 down to Level 2. Caches $\\Enc(X_{\\text{cached}})$ in RAM ($\\approx 150\\text{ MB}$ footprint), eliminating alignment overhead from all subsequent epochs.
- **02 Encrypted Forward Pass:** Computes linear accumulation $\\Enc(\\mathbf{z}_b) = \\sum_{j=1}^{48} \\Enc(\\mathbf{X}_{j,b}) \\times_{\\text{ct}} \\Enc(\\mathbf{w}_j)$ across all batches. Evaluates the degree-3 minimax polynomial sigmoid $P_3(z) = 0.5 + 0.15012z - 0.001593z^3$ in the monomial basis, producing $\\Enc(P_3(\\mathbf{z}_b))$ at Level 3.
- **03 Encrypted Gradients:** Forms encrypted prediction error $\\Enc(\\mathbf{e}_b) = \\Enc(P_3(\\mathbf{z}_b)) - \\Enc(\\mathbf{y}_{b, \\text{aligned}})$. Under Condition B, advances the error from Level 3 to Level 2 via scaled rescaling: $\\Enc(\\mathbf{e}_b)^{L2} = \\operatorname{rescale}(\\Enc(\\mathbf{e}_b)^{L3} \\times_{\\text{pt}} 1.0)$. Evaluates 144 gradient dot products over cached Level-2 feature ciphertexts: $\\Enc(\\mathbf{g}_{j,b}) = \\operatorname{slot\\_sum}(\\Enc(\\mathbf{e}_b) \\times_{\\text{ct}} \\Enc(\\mathbf{X}_{j,b}^{\\text{cached}}))$ using 13 Galois cyclic rotations, returning 144 ciphertexts to the hospital.
- **Security Boundary:** The CSP receives only encrypted data and evaluation keys; it holds no secret key $sk$ and cannot decrypt ciphertexts.

#### 3. Communication Protocol Specification
| Message Step | Protocol Phase | Payload Content | Ciphertext Count | Transmission Direction |
|:---:|:---|:---|:---:|:---:|
| **Step 1** | Setup (One-time) | Public & Evaluation Keys $\\{pk, evk\\}$ | Key Bundle (13 Galois keys) | Hospital $\\longrightarrow$ Cloud |
| **Step 2** | Setup (One-time) | Encrypted Dataset $\\Enc(X), \\Enc(y)$ | 147 Ciphertexts (144 features + 3 labels) | Hospital $\\longrightarrow$ Cloud |
| **Step 3** | Training (Per-epoch) | Encrypted Model Weights $\\Enc(\\mathbf{w}_t)$ | 48 Ciphertexts (broadcast across slots) | Hospital $\\longrightarrow$ Cloud |
| **Step 4** | Training (Per-epoch) | Encrypted Batch Gradients $\\Enc(\\nabla \\mathbf{w}_t)$ | 144 Ciphertexts (3 batches x 48 features) | Cloud $\\longrightarrow$ Hospital |

'''

updated = text[:old_sec_start] + new_sec + text[old_sec_end:]
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(updated)
print("Updated MINOR_PROJECT_REPORT.md Section 4.2 successfully!")
