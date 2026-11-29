"""Rebuild overleaf_project.zip with updated LaTeX and regenerated figures."""
import zipfile, pathlib, hashlib, os

files = [
    'main.tex',
    'paper_with_graphs.tex',
    'references.bib',
    'fig1_convergence.png',
    'fig2_cumulative_time.png',
    'fig4_latency_vs_level.png',
    'fig5_predicted_vs_measured.png',
]

out = 'overleaf_project.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in files:
        zf.write(f, pathlib.Path(f).name)
        print(f"  Added: {f} ({os.path.getsize(f):,} bytes)")

# Verify archive contents
print(f"\nArchive: {out} ({os.path.getsize(out):,} bytes)")
with zipfile.ZipFile(out) as zf:
    for info in zf.infolist():
        print(f"  {info.filename:40s}  {info.file_size:>10,} bytes")

# SHA-256 manifest
print("\n--- SHA-256 Manifest ---")
all_files = files + [out]
for f in all_files:
    h = hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
    print(f"  {h}  {f}")
