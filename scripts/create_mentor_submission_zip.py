#!/usr/bin/env python3
"""
Create Curated Mentor Submission Package for CKKS Scheduling Research
=====================================================================
Packages ONLY the core code, algorithms, unit tests, benchmarks, frozen empirical
results, figures, and academic reports for the mentor/reviewer.

Strictly excludes:
- Raw PTB-XL datasets, records100, .dat, .hea binaries
- Virtual environments (venv), caches (__pycache__, .pytest_cache)
- Legacy MIMIC-III exploratory scripts and datasets
- Fold 10 test artifacts (strictly preserved)
"""

import hashlib
import os
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ZIP_OUT_PATH = PROJECT_ROOT / "CKKS_Scheduling_Mentor_Package.zip"
BASE_DIR_IN_ZIP = "CKKS_Scheduling_Mentor_Package"

# Mapping: (source_relative_path, archive_relative_path)
FILES_TO_PACK = [
    # Top-level Documentation & Reports
    ("MENTOR_GUIDE.md", f"{BASE_DIR_IN_ZIP}/MENTOR_GUIDE.md"),
    ("README.md", f"{BASE_DIR_IN_ZIP}/README.md"),
    ("MINOR_PROJECT_REPORT.docx", f"{BASE_DIR_IN_ZIP}/MINOR_PROJECT_REPORT.docx"),
    ("MINOR_PROJECT_REPORT.md", f"{BASE_DIR_IN_ZIP}/MINOR_PROJECT_REPORT.md"),
    ("ARCHITECTURE_DIAGRAM.md", f"{BASE_DIR_IN_ZIP}/ARCHITECTURE_DIAGRAM.md"),
    ("EXPERIMENTS.md", f"{BASE_DIR_IN_ZIP}/EXPERIMENTS.md"),
    ("ENVIRONMENT.md", f"{BASE_DIR_IN_ZIP}/ENVIRONMENT.md"),
    ("REPRODUCIBILITY.md", f"{BASE_DIR_IN_ZIP}/REPRODUCIBILITY.md"),
    ("LIMITATIONS.md", f"{BASE_DIR_IN_ZIP}/LIMITATIONS.md"),
    ("TECHNICAL_DEFENCE.md", f"{BASE_DIR_IN_ZIP}/TECHNICAL_DEFENCE.md"),

    # Manuscript / LaTeX source
    ("main.tex", f"{BASE_DIR_IN_ZIP}/manuscript/main.tex"),
    ("references.bib", f"{BASE_DIR_IN_ZIP}/manuscript/references.bib"),

    # High-Resolution Publication Figures
    ("architecture_general.png", f"{BASE_DIR_IN_ZIP}/figures/architecture_general.png"),
    ("fig1_convergence.png", f"{BASE_DIR_IN_ZIP}/figures/fig1_convergence.png"),
    ("fig2_cumulative_time.png", f"{BASE_DIR_IN_ZIP}/figures/fig2_cumulative_time.png"),
    ("fig3_epoch_breakdown.png", f"{BASE_DIR_IN_ZIP}/figures/fig3_epoch_breakdown.png"),
    ("fig4_latency_vs_level.png", f"{BASE_DIR_IN_ZIP}/figures/fig4_latency_vs_level.png"),
    ("fig5_predicted_vs_measured.png", f"{BASE_DIR_IN_ZIP}/figures/fig5_predicted_vs_measured.png"),
    ("fig6_policy_horizon.png", f"{BASE_DIR_IN_ZIP}/figures/fig6_policy_horizon.png"),

    # Core Novelty Source: Scheduling Algorithms & Analytical Cost Model
    ("src/__init__.py", f"{BASE_DIR_IN_ZIP}/src/__init__.py"),
    ("src/scheduler/__init__.py", f"{BASE_DIR_IN_ZIP}/src/scheduler/__init__.py"),
    ("src/scheduler/cost_model_v2.py", f"{BASE_DIR_IN_ZIP}/src/scheduler/cost_model_v2.py"),
    ("src/scheduler/workload_policy.py", f"{BASE_DIR_IN_ZIP}/src/scheduler/workload_policy.py"),
    ("src/scheduler/cost_model.py", f"{BASE_DIR_IN_ZIP}/src/scheduler/cost_model.py"),

    # Benchmarking & Micro-profiling Pipeline
    ("benchmarks/run_workload_grid.py", f"{BASE_DIR_IN_ZIP}/benchmarks/run_workload_grid.py"),
    ("benchmarks/profile_level_latencies.py", f"{BASE_DIR_IN_ZIP}/benchmarks/profile_level_latencies.py"),
    ("benchmarks/profile_execution_contexts.py", f"{BASE_DIR_IN_ZIP}/benchmarks/profile_execution_contexts.py"),
    ("benchmarks/validate_cost_model_v2.py", f"{BASE_DIR_IN_ZIP}/benchmarks/validate_cost_model_v2.py"),

    # Unit & Integration Verification Suite (All 48 tests)
    ("tests/__init__.py", f"{BASE_DIR_IN_ZIP}/tests/__init__.py"),
    ("tests/test_cost_model_v2.py", f"{BASE_DIR_IN_ZIP}/tests/test_cost_model_v2.py"),
    ("tests/test_phase3b_scheduler.py", f"{BASE_DIR_IN_ZIP}/tests/test_phase3b_scheduler.py"),
    ("tests/test_cost_model.py", f"{BASE_DIR_IN_ZIP}/tests/test_cost_model.py"),
    ("tests/test_phase2_scheduler.py", f"{BASE_DIR_IN_ZIP}/tests/test_phase2_scheduler.py"),

    # Preprocessing & Baseline Validation Scripts
    ("preprocess_ptbxl.py", f"{BASE_DIR_IN_ZIP}/preprocessing/preprocess_ptbxl.py"),
    ("validate_ptbxl_preprocessing.py", f"{BASE_DIR_IN_ZIP}/preprocessing/validate_ptbxl_preprocessing.py"),
    ("baseline_ptbxl.py", f"{BASE_DIR_IN_ZIP}/preprocessing/baseline_ptbxl.py"),

    # Frozen Experimental Ground Truth & Results Artifacts
    ("results/ptbxl/scheduler/phase3b/run_scheduler_training.py", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase3b/run_scheduler_training.py"),
    ("results/ptbxl/scheduler/phase3b/phase3b_training_results.json", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase3b/phase3b_training_results.json"),
    ("results/ptbxl/scheduler/phase3b/phase3b_training_results.csv", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase3b/phase3b_training_results.csv"),
    ("results/ptbxl/scheduler/phase3b/phase3b_timing_breakdown.csv", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase3b/phase3b_timing_breakdown.csv"),
    ("results/ptbxl/scheduler/phase3b/phase3b_scheduler_decisions.json", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase3b/phase3b_scheduler_decisions.json"),
    ("results/ptbxl/scheduler/phase3b/phase3b_analysis_summary.json", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase3b/phase3b_analysis_summary.json"),
    ("results/ptbxl/scheduler/phase3b/analyze_phase3b_results.py", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase3b/analyze_phase3b_results.py"),
    ("results/ptbxl/scheduler/phase3b/verify_phase3b_statistics.py", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase3b/verify_phase3b_statistics.py"),
    ("results/ptbxl/scheduler/phase3a/execution_context_latencies.json", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase3a/execution_context_latencies.json"),
    ("results/ptbxl/scheduler/phase3a/execution_context_latencies.csv", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase3a/execution_context_latencies.csv"),
    ("results/ptbxl/scheduler/phase3a/validation_grid_results.json", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase3a/validation_grid_results.json"),
    ("results/ptbxl/encrypted_training_full10/ptbxl_full10_results.json", f"{BASE_DIR_IN_ZIP}/results/ptbxl/encrypted_training_full10/ptbxl_full10_results.json"),
    ("results/ptbxl/scheduler/phase2/workload_grid_results.json", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase2/workload_grid_results.json"),
    ("results/ptbxl/scheduler/phase2/workload_grid_results.csv", f"{BASE_DIR_IN_ZIP}/results/ptbxl/scheduler/phase2/workload_grid_results.csv"),
]

def create_zip():
    print(f"Creating curated mentor package at: {ZIP_OUT_PATH}")
    missing = []
    for src_rel, _ in FILES_TO_PACK:
        src_path = PROJECT_ROOT / src_rel
        if not src_path.exists():
            missing.append(src_rel)
    
    if missing:
        raise FileNotFoundError(f"Missing required files: {missing}")

    total_uncompressed = 0
    with zipfile.ZipFile(ZIP_OUT_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src_rel, arc_path in FILES_TO_PACK:
            src_path = PROJECT_ROOT / src_rel
            zf.write(src_path, arc_path)
            total_uncompressed += src_path.stat().st_size
            print(f"  + Added: {arc_path} ({src_path.stat().st_size:,} bytes)")

    zip_size = ZIP_OUT_PATH.stat().st_size

    # Compute SHA-256
    hasher = hashlib.sha256()
    with open(ZIP_OUT_PATH, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    sha256 = hasher.hexdigest()

    print("\nPackage Summary:")
    print(f"  Total files packed: {len(FILES_TO_PACK)}")
    print(f"  Uncompressed size:  {total_uncompressed:,} bytes ({total_uncompressed / (1024*1024):.2f} MB)")
    print(f"  Compressed ZIP size: {zip_size:,} bytes ({zip_size / (1024*1024):.2f} MB)")
    print(f"  Compression ratio:  {(1.0 - zip_size / total_uncompressed) * 100:.1f}% reduction")
    print(f"  SHA-256 Checksum:   {sha256}")
    print(f"  Output path:        {ZIP_OUT_PATH}")

if __name__ == "__main__":
    create_zip()
