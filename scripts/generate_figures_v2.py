"""
generate_figures_v2.py — Improved publication-quality figures for IEEE two-column paper.

Changes from v1:
  - All font sizes increased for IEEE single/double-column readability.
  - Fig 1 & Fig 4 (two-panel): exported at double-column width (7.1 in) @ 300 DPI.
  - Fig 2 & Fig 5 (single-panel): exported at single-column width (3.5 in) @ 300 DPI.
  - Tick labels, axis labels, legends, annotations all enlarged.
  - Titles kept minimal (panel sub-titles only; suptitle used for multi-panel).
  - Aspect ratios preserved; no data or values changed.

Run from repo root:
    python scripts/generate_figures_v2.py
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# Output alongside the LaTeX source for Overleaf
OUT = Path('.')
OUT.mkdir(exist_ok=True)

# ── consistent schedule colour palette ──────────────────────────────────────
SCHED_COLORS = {
    'A-repeat': '#4878CF',
    'A-cache':  '#6ACC65',
    'B-repeat': '#D65F5F',
    'B-cache':  '#B47CC7',
}
SEEDS = [42, 123, 2026]
schedules = ['A-repeat', 'A-cache', 'B-repeat', 'B-cache']

# ── IEEE column widths ───────────────────────────────────────────────────────
# Single column  ~ 3.5 in ; Double column ~ 7.1 in
COL1 = 3.5   # single-column figure width
COL2 = 7.1   # double-column (figure*) figure width
DPI  = 300

# ── font sizes ───────────────────────────────────────────────────────────────
TITLE_FS  = 9    # panel sub-title
LABEL_FS  = 9    # axis labels
TICK_FS   = 8    # tick labels
LEGEND_FS = 8    # legend text
ANNOT_FS  = 8    # in-plot annotations / bar labels
SMALL_FS  = 7.5  # secondary annotations

# Apply global defaults
plt.rcParams.update({
    'font.size':        TICK_FS,
    'axes.titlesize':   TITLE_FS,
    'axes.labelsize':   LABEL_FS,
    'xtick.labelsize':  TICK_FS,
    'ytick.labelsize':  TICK_FS,
    'legend.fontsize':  LEGEND_FS,
    'axes.linewidth':   0.8,
    'grid.linewidth':   0.5,
    'lines.linewidth':  1.8,
    'lines.markersize': 5.5,
})

# ── load data ────────────────────────────────────────────────────────────────
with open('results/ptbxl/encrypted_training_full10/ptbxl_full10_results.json') as f:
    full = json.load(f)
recs = full['epoch_records']

with open('results/ptbxl/scheduler/phase3b/phase3b_training_results.json') as f:
    p3b = json.load(f)

with open('results/ptbxl/scheduler/phase3a/execution_context_latencies.json') as f:
    ctx = json.load(f)

# helper: build latency look-up table
def build_lut(ops):
    lut = {}
    for op in ops:
        s = op.get('stats') or op.get('pooled_stats', {})
        ms = s.get('mean_ms') if s else None
        if ms is not None:
            lut[(op['operation'], op.get('start_level'))] = ms
    return lut

pers_lut  = build_lut(ctx['persistent_worker']['operations'])
fresh_lut = build_lut(ctx['fresh_worker']['operations'])


# =============================================================================
# Fig 1 – Training Convergence & Gradient Numerical Fidelity  [figure*]
# Two side-by-side panels → exported at double-column width
# =============================================================================
epochs_x = [r['epoch']               for r in recs]
auc_y    = [r['val_roc_auc_exact']   for r in recs]
acc_y    = [r['val_accuracy_exact']  for r in recs]
grad_ae  = [r['grad_max_ae_vs_pt']   for r in recs]

fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.0))
fig.subplots_adjust(wspace=0.38)

# --- panel (a): validation metrics ---
ax = axes[0]
ax.plot(epochs_x, auc_y, 'o-',  color='#2176AE', label='Validation ROC-AUC')
ax.plot(epochs_x, acc_y, 's--', color='#E07A5F', label='Validation Accuracy')
ax.axhline(0.7899, color='#2176AE', linestyle=':', linewidth=1.0, alpha=0.55)
ax.axhline(0.7022, color='#E07A5F', linestyle=':', linewidth=1.0, alpha=0.55)
ax.set_xlim(0.5, 10.5)
ax.set_ylim(0.38, 0.88)
ax.set_xticks(epochs_x)
ax.set_xlabel('Epoch')
ax.set_ylabel('Score')
ax.set_title('(a) Validation Metrics vs Epoch')
ax.legend(loc='lower right', framealpha=0.85)
ax.grid(True, alpha=0.3)
ax.annotate('0.7899', xy=(10, 0.7899),
            xytext=(7.5, 0.835),
            fontsize=SMALL_FS, color='#2176AE',
            arrowprops=dict(arrowstyle='->', color='#2176AE', lw=1.1))
ax.annotate('0.7022', xy=(10, 0.7022),
            xytext=(7.5, 0.665),
            fontsize=SMALL_FS, color='#E07A5F',
            arrowprops=dict(arrowstyle='->', color='#E07A5F', lw=1.1))

# --- panel (b): gradient numerical fidelity ---
ax2 = axes[1]
ax2.semilogy(epochs_x, grad_ae, 'D-', color='#3D9970')
ax2.axhline(1e-4, color='red', linestyle='--', linewidth=1.3,
            label=r'Tolerance ($1\!\times\!10^{-4}$)')
ax2.set_xlim(0.5, 10.5)
ax2.set_xticks(epochs_x)
ax2.set_xlabel('Epoch')
ax2.set_ylabel(r'Max Gradient AE vs Plaintext')
ax2.set_title('(b) Gradient Numerical Fidelity')
ax2.legend(loc='upper right', framealpha=0.85)
ax2.grid(True, alpha=0.3, which='both')

fig.savefig(str(OUT / 'fig1_convergence.png'), dpi=DPI, bbox_inches='tight')
plt.close()
print("Saved fig1_convergence.png")


# =============================================================================
# Fig 2 – Cumulative Training Time per Schedule per Seed  [figure, single-col]
# =============================================================================
cum_times = {s: [] for s in schedules}
for run in p3b:
    cum_times[run['schedule_id']].append(run['cumulative_training_s'])

x     = np.arange(len(SEEDS))
width = 0.19

fig, ax = plt.subplots(figsize=(COL1, 3.5))
for i, sched in enumerate(schedules):
    vals = cum_times[sched]
    bars = ax.bar(x + (i - 1.5) * width, vals, width,
                  label=sched, color=SCHED_COLORS[sched],
                  edgecolor='white', linewidth=0.6)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f'{val:.0f}s',
                ha='center', va='bottom',
                fontsize=ANNOT_FS - 1, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels([f'Seed {s}' for s in SEEDS])
ax.set_ylabel('Cumulative Training Time (s)')
ax.legend(loc='upper right', framealpha=0.85, ncol=2,
          fontsize=LEGEND_FS - 0.5)
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 190)

# speedup annotation
mid = x[1]
ax.annotate('', xy=(mid + 1.5 * width, 95),
            xytext=(mid - 1.5 * width, 95),
            arrowprops=dict(arrowstyle='<->', color='black', lw=1.4))
ax.text(mid, 97, '1.58×\nspeedup',
        ha='center', va='bottom', fontsize=SMALL_FS, color='black')

plt.tight_layout()
fig.savefig(str(OUT / 'fig2_cumulative_time.png'), dpi=DPI, bbox_inches='tight')
plt.close()
print("Saved fig2_cumulative_time.png")


# =============================================================================
# Fig 4 – CKKS Operation Latency vs RNS Modulus Level  [figure*]
# Two side-by-side panels → exported at double-column width
# =============================================================================
levels_ct = [7, 6, 5, 4, 3, 2]
pers_ct   = [pers_lut.get(('ct_ct_mul_rescale', l)) for l in levels_ct]
fresh_ct  = [fresh_lut.get(('ct_ct_mul_rescale', l)) for l in levels_ct]

levels_gd = [3, 2]
pers_gd   = [pers_lut.get(('gradient_dot_product', l)) for l in levels_gd]
fresh_gd  = [fresh_lut.get(('gradient_dot_product', l)) for l in levels_gd]

fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.0))
fig.subplots_adjust(wspace=0.38)

# --- panel (a): Ct×Ct multiply + rescale ---
ax = axes[0]
ax.plot(levels_ct, pers_ct,  'o-',  color='#2176AE', label='Persistent process')
ax.plot(levels_ct, fresh_ct, 's--', color='#E07A5F', label='Fresh subprocess')
ax.set_xlabel('Starting RNS Level')
ax.set_ylabel('Mean Latency (ms)')
ax.set_title('(a) Ct\u00d7Ct Multiply + Rescale')
ax.set_xticks(levels_ct)
ax.invert_xaxis()
ax.legend(framealpha=0.85)
ax.grid(True, alpha=0.3)
for l, pv, fv in zip(levels_ct, pers_ct, fresh_ct):
    if pv is not None:
        ax.annotate(f'{pv:.1f}', (l, pv),
                    textcoords='offset points', xytext=(4, 4),
                    fontsize=SMALL_FS)

# --- panel (b): Gradient dot product ---
ax2 = axes[1]
bar_w = 0.32
x2 = np.array([0, 1])
b1 = ax2.bar(x2 - bar_w / 2, pers_gd,  bar_w,
             color='#2176AE', label='Persistent', edgecolor='white')
b2 = ax2.bar(x2 + bar_w / 2, fresh_gd, bar_w,
             color='#E07A5F', label='Fresh',      edgecolor='white')

for bar, v in list(zip(b1, pers_gd)) + list(zip(b2, fresh_gd)):
    ax2.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.5,
             f'{v:.1f}ms',
             ha='center', va='bottom',
             fontsize=ANNOT_FS, fontweight='bold')

ax2.set_xticks(x2)
ax2.set_xticklabels(['Gradient at L3\n(Condition A)',
                     'Gradient at L2\n(Condition B)'])
ax2.set_ylabel('Mean Latency (ms)')
ax2.set_title('(b) Gradient Dot Product\n(Ct\u00d7Ct + Slot Sum)')
ax2.legend(framealpha=0.85)
ax2.grid(axis='y', alpha=0.3)

speedup = pers_gd[0] / pers_gd[1]
ax2.annotate(f'{speedup:.2f}\u00d7 faster\nat Level 2',
             xy=(0.80, (pers_gd[0] + pers_gd[1]) / 2),
             fontsize=ANNOT_FS, color='#3D9970', fontweight='bold',
             xytext=(1.52, 33),
             arrowprops=dict(arrowstyle='->', color='#3D9970', lw=1.2))

fig.savefig(str(OUT / 'fig4_latency_vs_level.png'), dpi=DPI, bbox_inches='tight')
plt.close()
print("Saved fig4_latency_vs_level.png")


# =============================================================================
# Fig 5 – CostModel_v2 Predicted vs Measured  [figure, single-col]
# =============================================================================
pred  = {'A-repeat': 121.29, 'A-cache': 105.78, 'B-repeat': 91.81,  'B-cache': 74.22}
meas  = {'A-repeat': 136.07, 'A-cache': 126.29, 'B-repeat': 115.10, 'B-cache': 86.11}
mapes = {'A-repeat': 10.20,  'A-cache': 16.04,  'B-repeat': 19.04,  'B-cache': 13.62}

x = np.arange(len(schedules))
w = 0.36

fig, ax = plt.subplots(figsize=(COL1, 3.5))
b1 = ax.bar(x - w / 2, [pred[s] for s in schedules], w,
            label=r'CostModel\_v2 Predicted', color='#6ACC65',
            edgecolor='white', linewidth=0.6)
b2 = ax.bar(x + w / 2, [meas[s] for s in schedules], w,
            label='Measured Mean (3 seeds)', color='#4878CF',
            edgecolor='white', linewidth=0.6)

all_vals = [pred[s] for s in schedules] + [meas[s] for s in schedules]
for bar, v in zip(list(b1) + list(b2), all_vals):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f'{v:.0f}s',
            ha='center', va='bottom',
            fontsize=ANNOT_FS - 0.5, fontweight='bold')

for i, sched in enumerate(schedules):
    ax.text(i, max(pred[sched], meas[sched]) + 9,
            f'{mapes[sched]:.1f}%',
            ha='center', va='bottom',
            fontsize=SMALL_FS, color='#C0392B', fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(schedules, rotation=0)
ax.set_ylabel('Cumulative Training Time (s)')
ax.legend(fontsize=LEGEND_FS - 0.5, framealpha=0.85)
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 185)

# MAPE label
ax.text(0.98, 0.97, 'MAPE labels in red',
        transform=ax.transAxes, ha='right', va='top',
        fontsize=SMALL_FS - 0.5, color='#C0392B', style='italic')

plt.tight_layout()
fig.savefig(str(OUT / 'fig5_predicted_vs_measured.png'), dpi=DPI, bbox_inches='tight')
plt.close()
print("Saved fig5_predicted_vs_measured.png")

print(f"\nAll figures saved to: {OUT.resolve()}")
print(f"DPI: {DPI} | Fig1,4 width: {COL2} in (double-col) | Fig2,5 width: {COL1} in (single-col)")
