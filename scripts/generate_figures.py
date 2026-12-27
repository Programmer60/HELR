"""
generate_all_figures_d10.py
Single source of truth for all empirical figures (Figs. 1-6) matching D10 standards:
- Zero embedded figure-level titles (only concise (a)/(b) subpanel tags when multi-panel)
- Consistent Okabe-Ito colorblind-safe palette + one fixed color/hatch/linestyle/marker per plan
- Unified physical IEEE font sizes across all plots
- Explicit units on all axes
Outputs to both artifact directory and workspace root.
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from src.scheduler.workload_policy import WorkloadSchedulerPolicy

COL1 = 3.5    # IEEE single-column width (inches)
COL2 = 7.1    # IEEE double-column width (inches)
COLM = 5.82   # 0.82 * \textwidth (inches) matching fig3 LaTeX width
DPI = 300
EDGE = "#1F2937"

# Unified IEEE font sizes across every figure
FONT_PANEL = 9.0
FONT_LABEL = 8.5
FONT_TICK = 7.5
FONT_LEGEND = 7.0
FONT_ANNOT = 6.8

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": FONT_TICK,
    "axes.titlesize": FONT_PANEL,
    "axes.labelsize": FONT_LABEL,
    "xtick.labelsize": FONT_TICK,
    "ytick.labelsize": FONT_TICK,
    "legend.fontsize": FONT_LEGEND,
    "axes.linewidth": 0.8,
    "axes.edgecolor": EDGE,
    "xtick.color": EDGE,
    "ytick.color": EDGE,
    "grid.linewidth": 0.5,
    "grid.color": "#D1D5DB",
    "lines.linewidth": 1.7,
    "lines.markersize": 5.0,
    "hatch.linewidth": 0.7,
})

# One colorblind-safe Okabe-Ito/Tol encoding per plan across ALL figures
PLAN_STYLE = {
    "A-repeat": {"color": "#0072B2", "fill": "#A6CEE3", "hatch": "",    "ls": "--", "marker": "o"},
    "A-cache":  {"color": "#009E73", "fill": "#A7E0CE", "hatch": "///", "ls": "-.", "marker": "s"},
    "B-repeat": {"color": "#D55E00", "fill": "#F7C5A8", "hatch": "...", "ls": ":",  "marker": "^"},
    "B-cache":  {"color": "#AA4499", "fill": "#E2BFE0", "hatch": "xxx", "ls": "-",  "marker": "D"},
}
SCHEDULES = ["A-repeat", "A-cache", "B-repeat", "B-cache"]
SEEDS = [42, 123, 2026]

# Context / auxiliary Okabe-Ito colors
C_PERS = "#0072B2"   # Blue
C_FRESH = "#D55E00"  # Vermilion
C_TOL = "#E69F00"    # Amber/Gold


def ci95(vals):
    a = np.asarray(vals, dtype=float)
    m = float(np.mean(a))
    if len(a) < 2:
        return m, m, m, 0.0
    sd = float(np.std(a, ddof=1))
    hw = float(stats.t.ppf(0.975, df=len(a) - 1) * sd / math.sqrt(len(a)))
    return m, m - hw, m + hw, hw


def save_both(fig, filename):
    fig.savefig(str(FIG_DIR / filename), dpi=DPI, bbox_inches="tight")


def build_lut(ops):
    lut = {}
    for op in ops:
        s = op.get("stats") or op.get("pooled_stats", {})
        ms = s.get("mean_ms") if s else None
        if ms is not None:
            lut[(op["operation"], op.get("start_level"))] = ms
    return lut


# Load frozen results
with open(ROOT / "results/ptbxl/scheduler/phase3b/phase3b_training_results.json", encoding="utf-8") as f:
    p3b = json.load(f)
with open(ROOT / "results/ptbxl/scheduler/phase3b/pilot_result.json", encoding="utf-8") as f:
    pilot = json.load(f)
with open(ROOT / "results/ptbxl/scheduler/phase3a/execution_context_latencies.json", encoding="utf-8") as f:
    ctx = json.load(f)
with open(ROOT / "results/ptbxl/scheduler/phase3a/validation_grid_results.json", encoding="utf-8") as f:
    vj = json.load(f)
df_v = pd.read_csv(ROOT / "results/ptbxl/scheduler/phase3a/validation_grid_results.csv")

pers_lut = build_lut(ctx["persistent_worker"]["operations"])
fresh_lut = build_lut(ctx["fresh_worker"]["operations"])

# =============================================================================
# Fig 1 - Validation Convergence & Gradient Numerical Fidelity (Seed 42, B-cache)
# =============================================================================
bcache_42 = next(r for r in p3b if r["schedule_id"] == "B-cache" and r["seed"] == 42)
recs = bcache_42["epochs_data"]
epochs_x = [r["epoch"] for r in recs]
auc_y = [r["val_roc_auc_exact"] for r in recs]
acc_y = [r["val_accuracy_exact"] for r in recs]
grad_ae = [r["grad_max_ae_vs_pt"] for r in recs]

fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.80))
fig.subplots_adjust(wspace=0.33)

ax = axes[0]
ax.plot(epochs_x, auc_y, "o-", color="#0072B2", label="Validation ROC-AUC")
ax.plot(epochs_x, acc_y, "s--", color="#D55E00", label="Validation Accuracy")
ax.axhline(auc_y[-1], color="#0072B2", linestyle=":", linewidth=0.9, alpha=0.6)
ax.axhline(acc_y[-1], color="#D55E00", linestyle=":", linewidth=0.9, alpha=0.6)
ax.set_xlim(0.5, 10.6)
ax.set_ylim(0.50, 0.86)
ax.set_xticks(epochs_x)
ax.set_xlabel("Training Epoch (epoch index)")
ax.set_ylabel("Fold-9 Score (unitless, [0, 1])")
ax.set_title("(a)", loc="left", fontweight="bold")
ax.legend(loc="lower right", framealpha=0.95, edgecolor="#D1D5DB")
ax.grid(True, alpha=0.6)
ax.annotate(f"{auc_y[-1]:.4f}", xy=(10, auc_y[-1]), xytext=(7.2, 0.825),
            fontsize=FONT_ANNOT, color="#0072B2", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0))
ax.annotate(f"{acc_y[-1]:.4f}", xy=(10, acc_y[-1]), xytext=(7.2, 0.640),
            fontsize=FONT_ANNOT, color="#D55E00", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.0))

ax2 = axes[1]
ax2.semilogy(epochs_x, grad_ae, "D-", color="#009E73", label="Measured Max AE (B-cache)")
ax2.axhline(1e-4, color="#AA4499", linestyle="--", linewidth=1.3,
            label="Error Tolerance ($1\\times 10^{-4}$)")
ax2.set_xlim(0.5, 10.6)
ax2.set_ylim(2.5e-6, 1.8e-4)
ax2.set_xticks(epochs_x)
ax2.set_xlabel("Training Epoch (epoch index)")
ax2.set_ylabel("Max Abs. Gradient Error ($\\ell_\\infty$, unitless)")
ax2.set_title("(b)", loc="left", fontweight="bold")
ax2.legend(loc="center right", framealpha=0.95, edgecolor="#D1D5DB")
ax2.grid(True, alpha=0.5, which="both")
ax2.annotate(f"{grad_ae[0]:.2e}", xy=(1, grad_ae[0]), xytext=(1.35, 1.25e-5),
             fontsize=FONT_ANNOT, color="#009E73", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#009E73", lw=0.9))
ax2.annotate(f"{grad_ae[-1]:.2e}", xy=(10, grad_ae[-1]), xytext=(7.6, 9.5e-6),
             fontsize=FONT_ANNOT, color="#009E73", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#009E73", lw=0.9))

save_both(fig, "fig1_convergence_v3.png")
plt.close(fig)

# =============================================================================
# Fig 2 - Cumulative Training Time per Schedule per Seed (Single-Col)
# =============================================================================
cum_map = {(r["schedule_id"], r["seed"]): r["cumulative_training_s"] for r in p3b}
ratios = [cum_map[("A-repeat", s)] / cum_map[("B-cache", s)] for s in SEEDS]
sp_m, sp_lo, sp_hi, _ = ci95(ratios)

x = np.arange(len(SEEDS))
width = 0.20
fig, ax = plt.subplots(figsize=(COL1, 3.30))
for i, sched in enumerate(SCHEDULES):
    vals = [cum_map[(sched, s)] for s in SEEDS]
    st = PLAN_STYLE[sched]
    bars = ax.bar(
        x + (i - 1.5) * width, vals, width,
        label=sched, color=st["fill"], hatch=st["hatch"],
        edgecolor=st["color"], linewidth=1.0,
    )
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.2,
            f"{val:.0f}", ha="center", va="bottom",
            fontsize=FONT_ANNOT, fontweight="bold", color=EDGE,
        )

ax.set_xticks(x)
ax.set_xticklabels([f"Seed {s}" for s in SEEDS])
ax.set_xlabel("Matched Random Seed (identifier)")
ax.set_ylabel("Cumulative Training Time (s)")
ax.legend(
    loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4,
    framealpha=0.95, edgecolor="#D1D5DB", fontsize=FONT_LEGEND - 0.3,
    columnspacing=0.65, handletextpad=0.35,
)
ax.grid(axis="y", alpha=0.6)
ax.set_ylim(0, 188)
ax.text(
    0.50, 0.96,
    f"B-cache vs. A-repeat: {sp_m:.2f}x (95% CI [{sp_lo:.2f}, {sp_hi:.2f}])",
    transform=ax.transAxes, ha="center", va="top",
    fontsize=FONT_ANNOT - 0.2, color=EDGE, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#F9FAFB", edgecolor="#9CA3AF", lw=0.7),
)
plt.tight_layout()
save_both(fig, "fig2_cumulative_time_v3.png")
plt.close(fig)

# =============================================================================
# Fig 3 - Stage-by-Stage Mean Epoch Breakdown (0.82 * \textwidth)
# =============================================================================
stage_keys = [
    ("forward_linear_s",   "Forward Linear", "#A6CEE3", ""),
    ("poly_eval_s",        "Poly Eval",      "#FDE0A2", ""),
    ("error_comp_s",       "Error Comp",     "#F7C5A8", ""),
    ("level_adjustment_s", "Level Adj",      "#D4E6F1", ""),
    ("feature_alignment_s","Feature Align",  "#A7E0CE", "///"),
    ("gradient_comp_s",    "Gradient Dot",   "#F5B7B1", "..."),
    ("decryption_agg_s",   "Decryption/GD",  "#D2B4DE", ""),
    ("weight_enc_s",       "Weight Enc",     "#E5E7EB", "xxx"),
]

stage_means = {sid: {} for sid in SCHEDULES}
epoch_means = {}
for sid in SCHEDULES:
    runs = [r for r in p3b if r["schedule_id"] == sid]
    m_ep, _, _, _ = ci95([r["mean_epoch_time_s"] for r in runs])
    epoch_means[sid] = m_ep
    for k, *_ in stage_keys:
        stage_means[sid][k] = float(np.mean([ep[k] for r in runs for ep in r["epochs_data"]]))

fig, ax = plt.subplots(figsize=(COLM, 3.05))
x = np.arange(len(SCHEDULES))
bw = 0.50
bottoms = np.zeros(len(SCHEDULES))
for k, label, col, hatch in stage_keys:
    vals = np.array([stage_means[s][k] for s in SCHEDULES])
    bars = ax.bar(
        x, vals, bw, bottom=bottoms, label=label,
        color=col, hatch=hatch, edgecolor=EDGE, linewidth=0.65,
    )
    for idx, (b, v) in enumerate(zip(bars, vals)):
        if v >= 0.75:
            ax.text(
                b.get_x() + b.get_width() / 2, bottoms[idx] + v / 2,
                f"{v:.2f} s", ha="center", va="center",
                fontsize=FONT_ANNOT, fontweight="bold", color=EDGE,
            )
    bottoms += vals

for idx, sid in enumerate(SCHEDULES):
    ax.text(
        idx, bottoms[idx] + 0.35, f"{epoch_means[sid]:.2f} s",
        ha="center", va="bottom", fontsize=FONT_TICK, fontweight="bold",
        color=PLAN_STYLE[sid]["color"],
    )

ax.set_xticks(x)
ax.set_xticklabels(SCHEDULES)
ax.set_xlabel("Execution Schedule (plan identifier)")
ax.set_ylabel("Mean Epoch Duration (s)")
ax.set_ylim(0, 15.8)
ax.grid(axis="y", alpha=0.6)
ax.legend(
    loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4,
    framealpha=0.95, edgecolor="#D1D5DB", fontsize=FONT_LEGEND - 0.3,
    columnspacing=0.9, handletextpad=0.4,
)
plt.tight_layout()
save_both(fig, "fig3_epoch_breakdown_v3.png")
plt.close(fig)

# =============================================================================
# Fig 4 - Operation Latency vs Active RNS Modulus Level (Double-Col)
# =============================================================================
levels_ct = [7, 6, 5, 4, 3, 2]
pers_ct = [pers_lut.get(("ct_ct_mul_rescale", l)) for l in levels_ct]
fresh_ct = [fresh_lut.get(("ct_ct_mul_rescale", l)) for l in levels_ct]

levels_gd = [3, 2]
pers_gd = [pers_lut.get(("gradient_dot_product", l)) for l in levels_gd]
fresh_gd = [fresh_lut.get(("gradient_dot_product", l)) for l in levels_gd]

fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.80))
fig.subplots_adjust(wspace=0.30)

ax = axes[0]
ax.plot(levels_ct, pers_ct, "o-", color=C_PERS, label="Persistent process")
ax.plot(levels_ct, fresh_ct, "s--", color=C_FRESH, label="Fresh subprocess")
ax.set_xlabel("Starting Modulus Level $L_k$ (active primes $k$)")
ax.set_ylabel("Mean Operation Latency (ms)")
ax.set_title("(a)", loc="left", fontweight="bold")
ax.set_xticks(levels_ct)
ax.invert_xaxis()
ax.set_ylim(0.5, 27)
ax.legend(loc="upper right", framealpha=0.95, edgecolor="#D1D5DB")
ax.grid(True, alpha=0.6)
for l, pv in zip(levels_ct, pers_ct):
    ofs = (7, 5) if l == 4 else (-7, -11)
    ax.annotate(f"{pv:.1f}", (l, pv), textcoords="offset points", xytext=ofs,
                fontsize=FONT_ANNOT, color=C_PERS, fontweight="bold")

ax2 = axes[1]
bar_w = 0.32
x2 = np.array([0, 1])
b1 = ax2.bar(x2 - bar_w / 2 - 0.03, pers_gd, bar_w,
             color="#A6CEE3", hatch="", label="Persistent process",
             edgecolor=C_PERS, linewidth=1.0)
b2 = ax2.bar(x2 + bar_w / 2 + 0.03, fresh_gd, bar_w,
             color="#F7C5A8", hatch="///", label="Fresh subprocess",
             edgecolor=C_FRESH, linewidth=1.0)

for bar, v in list(zip(b1, pers_gd)) + list(zip(b2, fresh_gd)):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.9,
             f"{v:.1f}", ha="center", va="bottom",
             fontsize=FONT_ANNOT, fontweight="bold", color=EDGE)

ax2.set_xticks(x2)
ax2.set_xticklabels(["Level $L_3$\n(Cond. A, 3 primes)", "Level $L_2$\n(Cond. B, 2 primes)"])
ax2.set_xlabel("Gradient Entry Level (active primes)")
ax2.set_ylabel("Mean Operation Latency (ms)")
ax2.set_xlim(-0.55, 1.65)
ax2.set_ylim(0, 52)
ax2.set_title("(b)", loc="left", fontweight="bold")
ax2.legend(loc="upper right", framealpha=0.95, edgecolor="#D1D5DB")
ax2.grid(axis="y", alpha=0.6)

speedup = pers_gd[0] / pers_gd[1]
ax2.annotate(
    f"{speedup:.2f}x faster\n(persistent)",
    xy=(0.81, pers_gd[1] + 4.0), xytext=(0.74, 34),
    ha="center", fontsize=FONT_ANNOT, color=C_PERS, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#F9FAFB", edgecolor="#9CA3AF", lw=0.7),
    arrowprops=dict(arrowstyle="->", color=C_PERS, lw=1.1),
)

save_both(fig, "fig4_latency_vs_level_v3.png")
plt.close(fig)

# =============================================================================
# Fig 5 - Predicted vs Measured Scatter Plot (Single-Col)
# =============================================================================
pts_b = []
for w in vj["workloads"]:
    wid = w["workload_id"]
    for vname, vd in w["variants"].items():
        cond, strat = vname.split("-")
        col = "ten_ep_repeated_s" if strat == "repeat" else "ten_ep_cached_s"
        vals = df_v[(df_v["workload_id"] == wid) & (df_v["condition"] == cond)][col].values
        m, _, _, hw = ci95(vals)
        pts_b.append((cond, strat, vd["predicted_10ep_s"], m, hw))

pts_p = []
for sid in SCHEDULES:
    sub = [r for r in p3b if r["schedule_id"] == sid]
    pred = sub[0]["predicted_total_training_s"]
    m, _, _, hw = ci95([r["cumulative_training_s"] for r in sub])
    pts_p.append((sid, pred, m, hw))

all_pred = np.array([p[2] for p in pts_b] + [p[1] for p in pts_p])
all_meas = np.array([p[3] for p in pts_b] + [p[2] for p in pts_p])
rho_all, _ = spearmanr(all_pred, all_meas)
r2_all = 1.0 - np.sum((all_meas - all_pred) ** 2) / np.sum((all_meas - np.mean(all_meas)) ** 2)
mape_all = float(np.mean(np.abs(all_meas - all_pred) / all_meas * 100.0))

fig, ax = plt.subplots(figsize=(COL1, 3.65))
lim_max = 178.0
ax.plot([0, lim_max], [0, lim_max], "--", color=EDGE, lw=1.2, label="Ideal $y = x$")

# Boundary grid plotted softly with open faces by Condition (A, B, C)
b_styles = {
    "A": ("o", "#0072B2", "Boundary Cond. A"),
    "B": ("^", "#D55E00", "Boundary Cond. B"),
    "C": ("s", "#E69F00", "Boundary Cond. C"),
}
for cond in ["A", "B", "C"]:
    sub = [p for p in pts_b if p[0] == cond]
    mk, col, lbl = b_styles[cond]
    ax.errorbar(
        [p[2] for p in sub], [p[3] for p in sub], yerr=[p[4] for p in sub],
        fmt=mk, color=col, markerfacecolor="white", ecolor=col, elinewidth=0.75,
        capsize=1.8, markersize=3.8, alpha=0.80, label=lbl, zorder=3,
    )

# PTB-XL 4 schedules plotted in exact fixed PLAN_STYLE colors & markers
offsets = {"A-repeat": (5, 7), "A-cache": (-48, 22), "B-repeat": (-48, 8), "B-cache": (-42, 16)}
for sid, px0, py0, pe0 in pts_p:
    st = PLAN_STYLE[sid]
    ax.errorbar(
        [px0], [py0], yerr=[pe0], fmt=st["marker"], color=st["color"], ecolor=st["color"],
        elinewidth=1.3, capsize=3.0, markersize=5.6, markeredgecolor=EDGE,
        markeredgewidth=0.7, label=f"PTB-XL: {sid}", zorder=5,
    )
    ox, oy = offsets[sid]
    ax.annotate(
        sid, (px0, py0), xytext=(ox, oy), textcoords="offset points",
        fontsize=FONT_ANNOT - 0.3, fontweight="bold", color=st["color"],
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=st["color"], alpha=0.95, lw=0.6),
        arrowprops=dict(arrowstyle="-", color=st["color"], lw=0.7), zorder=6,
    )

ax.set_xlim(0, lim_max)
ax.set_ylim(0, lim_max)
ax.set_xlabel("Cost-Model Predicted Time (s)")
ax.set_ylabel("Measured Time (s, mean and 95% CI)")
ax.grid(True, alpha=0.55)
ax.legend(
    loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
    framealpha=0.95, edgecolor="#D1D5DB", fontsize=FONT_LEGEND - 0.6,
    columnspacing=0.8, handletextpad=0.35,
)
ax.text(
    0.97, 0.04,
    f"52 plans (48 boundary + 4 PTB-XL)\n"
    f"Spearman $\\rho = {rho_all:.3f}$, $R^2 = {r2_all:.2f}$\n"
    f"Mean MAPE = {mape_all:.1f}% (under-pred.)",
    transform=ax.transAxes, ha="right", va="bottom",
    fontsize=FONT_ANNOT - 0.3, color=EDGE,
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#F9FAFB", edgecolor="#9CA3AF", lw=0.7),
)
plt.tight_layout()
save_both(fig, "fig5_predicted_vs_measured_v3.png")
plt.close(fig)

# =============================================================================
# Fig 6 - Planner Decision Map & Horizon Curves (Double-Col)
# =============================================================================
pol = WorkloadSchedulerPolicy()
E_vals = np.arange(1, 11)

fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.90))
fig.subplots_adjust(wspace=0.30)

ax = axes[0]
st_br = PLAN_STYLE["B-repeat"]
st_bc = PLAN_STYLE["B-cache"]
ax.axvspan(0.5, 1.5, facecolor=st_br["fill"], alpha=0.72, hatch=st_br["hatch"], edgecolor="#C97A4B", lw=0)
ax.fill_between([1.5, 10.5], 0, 72.0, facecolor=st_br["fill"], alpha=0.72, hatch=st_br["hatch"], edgecolor="#C97A4B", lw=0)
ax.fill_between([1.5, 10.5], 72.0, 220.0, facecolor=st_bc["fill"], alpha=0.55, hatch="///", edgecolor="#B583B0", lw=0)
ax.plot([1.5, 1.5], [72.0, 220.0], "-", color=EDGE, lw=1.2)
ax.plot([1.5, 10.5], [72.0, 72.0], "-", color=EDGE, lw=1.2)

ax.text(1.0, 155, "B-repeat\n($E=1$)", ha="center", va="center",
        fontsize=5.8, fontweight="bold", color="#7A3400",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=st_br["color"], alpha=0.95, lw=0.6))
ax.text(6.0, 36, "B-repeat ($M_{\\mathrm{budget}} < 72$ MB)", ha="center", va="center",
        fontsize=FONT_ANNOT, fontweight="bold", color="#7A3400",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=st_br["color"], alpha=0.95, lw=0.6))
ax.text(6.0, 148, "B-cache ($E \\geq 2$, $M_{\\mathrm{budget}} \\geq 72$ MB)", ha="center", va="center",
        fontsize=FONT_ANNOT, fontweight="bold", color="#681D5B",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=st_bc["color"], alpha=0.95, lw=0.6))
ax.text(5.8, 206, "Tested: $E=3, 10$ at $M_{\\mathrm{budget}}=2{,}048$ MB ($\\uparrow$)",
        ha="center", va="center", fontsize=FONT_ANNOT - 0.7, fontweight="bold", color=EDGE,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F9FAFB", edgecolor="#9CA3AF", alpha=0.95, lw=0.6))

ax.set_xlim(0.5, 10.5)
ax.set_ylim(0, 220)
ax.set_xticks(E_vals)
ax.set_xlabel("Training Horizon $E$ (epochs)")
ax.set_ylabel("Memory Budget $M_{\\mathrm{budget}}$ (MB)")
ax.set_title("(a)", loc="left", fontweight="bold")

ax2 = axes[1]
horizons = np.arange(1, 11)
curves = {s: [] for s in SCHEDULES}
for ep in horizons:
    _, cands = pol.select_plan(N=17084, D=48, epochs=int(ep), memory_budget_mb=2048.0)
    for c in cands:
        curves[c.schedule_id].append(c.predicted_total_training_s)

for sid in SCHEDULES:
    st = PLAN_STYLE[sid]
    ax2.plot(horizons, curves[sid], linestyle=st["ls"], color=st["color"], lw=1.7,
             label=f"{sid} (pred.)")

for sid in ["A-repeat", "B-cache"]:
    st = PLAN_STYLE[sid]
    sub = [r["cumulative_training_s"] for r in p3b if r["schedule_id"] == sid]
    m, _, _, hw = ci95(sub)
    lbl = "A-repeat (meas. 10-ep)" if sid == "A-repeat" else "B-cache (meas. pilot & 10-ep)"
    ax2.errorbar([10], [m], yerr=[hw], fmt=st["marker"], color=st["color"], ecolor=st["color"],
                 capsize=3, markersize=5.2, markeredgecolor=EDGE, markeredgewidth=0.6, label=lbl)
ax2.scatter([3], [pilot["cumulative_training_s"]], s=44, marker=PLAN_STYLE["B-cache"]["marker"],
            color=PLAN_STYLE["B-cache"]["color"], edgecolor=EDGE, lw=0.6, zorder=6)

ax2.axvline(2, color="#6B7280", linestyle=":", lw=1.0)
ax2.text(2.18, 76, "Caching pays off\n($E \\geq 2$)", fontsize=FONT_ANNOT - 0.3, color=EDGE,
         bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#D1D5DB", alpha=0.94, lw=0.5))
ax2.set_xlim(0.7, 10.6)
ax2.set_ylim(0, 175)
ax2.set_xticks(horizons)
ax2.set_xlabel("Training Horizon $E$ (epochs)")
ax2.set_ylabel("Cumulative Training Time (s)")
ax2.set_title("(b)", loc="left", fontweight="bold")
ax2.legend(loc="upper left", fontsize=FONT_LEGEND - 0.6, framealpha=0.95, edgecolor="#D1D5DB")
ax2.grid(True, alpha=0.55)

save_both(fig, "fig6_decision_map_v3.png")
plt.close(fig)

print("All D10 empirical figures (Figs. 1-6) generated successfully.")
