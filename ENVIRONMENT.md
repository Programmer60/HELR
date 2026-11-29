# Environment Setup

This document describes the software environment used for all experiments in this project. Version numbers are from the actual execution environment; do not substitute without re-running the benchmarks.

---

## Verified Runtime Environment

| Component | Version |
|:---|:---|
| Python | 3.13.5 |
| TenSEAL | 0.3.17 |
| Microsoft SEAL (backend, via TenSEAL) | Bundled with TenSEAL 0.3.17 |
| NumPy | 2.3.4 |
| SciPy | 1.16.2 |
| scikit-learn | 1.7.2 |
| pandas | 2.3.3 |
| matplotlib | 3.10.7 |
| wfdb | 4.3.1 |
| joblib | 1.5.2 |
| tqdm | 4.68.3 |

**Operating System:** Windows 11 (10.0.26200)  
**Architecture:** AMD64, 64-bit  
**CPU:** AMD64 Family 25 Model 80 Stepping 0 (AuthenticAMD)  
**Logical CPUs:** 16 (8 physical cores)  
**Max CPU Frequency:** 3,201 MHz

> The above hardware profile is from the machine that produced the frozen experimental results. Runtimes on different hardware will differ. See [LIMITATIONS.md](LIMITATIONS.md) for details.

---

## CKKS Backend Qualification

TenSEAL 0.3.17 bundles Microsoft SEAL internally and exposes a Python API for CKKS operations. The CKKS parameter set used in this project was verified against the [HomomorphicEncryption.org Standard](https://homomorphicencryption.org/standard/) for 128-bit post-quantum security:

| CKKS Parameter | Value |
|:---|:---|
| Polynomial modulus degree | N = 16,384 |
| Coefficient modulus chain | [60, 40, 40, 40, 40, 40, 40, 60] bits |
| Total modulus bits | 360 bits |
| Scaling factor | Δ = 2⁴⁰ |
| SIMD slot capacity | 8,192 |
| Starting ciphertext level | L₇ (7 active data primes) |

The final 60-bit prime in the chain is reserved by Microsoft SEAL for key switching (relinearization and Galois rotations) and is not counted among the active data primes of a fresh ciphertext.

**Security note:** Achieving 128-bit post-quantum security under the Ring Learning with Errors (RLWE) hardness assumption requires N ≥ 16,384 for a 360-bit total modulus under uniform ternary secrets and discrete Gaussian noise, per the HE Standard. This project uses exactly N = 16,384.

---

## Installation

### 1. Create and activate a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
```

### 2. Install dependencies

No `requirements.txt` was committed to the repository. Install the exact versions used:

```bash
pip install tenseal==0.3.17
pip install numpy==2.3.4
pip install scipy==1.16.2
pip install scikit-learn==1.7.2
pip install pandas==2.3.3
pip install matplotlib==3.10.7
pip install wfdb==4.3.1
pip install joblib==1.5.2
pip install tqdm==4.68.3
```

> **TenSEAL installation note:** TenSEAL requires a C++ build environment. On Windows, this means Visual Studio Build Tools must be installed before `pip install tenseal`. On Linux, `gcc` and `cmake` are required. TenSEAL 0.3.17 is confirmed to install from PyPI on Python 3.13.5 on Windows 11 AMD64.

### 3. Verify TenSEAL installation

```python
import tenseal as ts
ctx = ts.context(ts.SCHEME_TYPE.CKKS, 16384, coeff_mod_bit_sizes=[60,40,40,40,40,40,40,60])
ctx.global_scale = 2**40
ctx.generate_galois_keys()
print("TenSEAL OK — CKKS context created successfully")
```

---

## System Requirements

| Resource | Minimum | Recommended |
|:---|:---:|:---:|
| RAM | 8 GB | 16 GB |
| CPU cores | 4 | 8+ |
| Disk (data + results) | 5 GB | 10 GB |
| GPU | Not used | Not used |

> **GPU note:** Neither TenSEAL nor Microsoft SEAL uses GPU acceleration in this project. All encrypted computations run on CPU. GPU-accelerated CKKS backends (e.g., cuFHE, Chimera) are not part of this implementation.

> **RAM note:** Caching 144 aligned feature ciphertexts (3 batches × 48 features) for the `cached` alignment strategy requires approximately 150 MB of RAM. The 16 GB RAM on the benchmark machine provides comfortable headroom.

---

## Offline Tests (No TenSEAL Required)

The policy and cost model unit tests do not require a TenSEAL context and can be run offline:

```bash
cd MinorProject
python -m pytest tests/test_cost_model_v2.py tests/test_phase3b_scheduler.py -v
```

The microbenchmarks and training grid (`benchmarks/run_workload_grid.py`) require TenSEAL and a valid CKKS context.
