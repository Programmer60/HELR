"""Generate publication-grade vector PDF for the system architecture diagram."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(7.1, 3.45))
ax.set_xlim(0, 100)
ax.set_ylim(0, 50)
ax.axis("off")

# Okabe-Ito colorblind-safe accents with crisp neutral frames
C_CLIENT_BG = "#F3F8FC"
C_CLIENT_BD = "#0072B2"
C_CLOUD_BG = "#FBF7F4"
C_CLOUD_BD = "#D55E00"
C_PHASE_BG = "#F9FAFB"
C_PHASE_BD = "#6B7280"
C_BOX_BG = "#FFFFFF"
C_TEXT = "#111827"
C_MUTED = "#374151"


def rbox(x, y, w, h, fc, ec, lw=1.0, ls="-", r=1.4, z=1):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(patch)
    return patch


# Outer trust domains (slightly wider for clean title margin)
rbox(1.0, 1.5, 32.4, 47.0, C_CLIENT_BG, C_CLIENT_BD, lw=1.4, r=2.0, z=1)
ax.text(17.2, 46.1, "Trusted Hospital (Client)", ha="center", va="center",
        fontsize=8.5, fontweight="bold", color=C_TEXT, zorder=3)

rbox(66.6, 1.5, 32.4, 47.0, C_CLOUD_BG, C_CLOUD_BD, lw=1.4, r=2.0, z=1)
ax.text(82.8, 46.1, "Untrusted Cloud (Semi-Honest)", ha="center", va="center",
        fontsize=8.5, fontweight="bold", color=C_TEXT, zorder=3)

# Client modules
client_mods = [
    (32.5, "1. Key Setup & Encryption",
     "Generate ($pk, sk, evk$)\nPack $\\mathrm{Enc}(X),\\ \\mathrm{Enc}(y)$"),
    (19.5, "2. Secure Training Loop",
     "Send $\\mathrm{Enc}(\\mathbf{w}_t)$\nDecrypt $\\mathrm{Dec}(\\nabla\\mathbf{w}_t)$ locally"),
    (6.5,  "3. Local Model Optimization",
     "$\\mathbf{w}_{t+1} = \\mathbf{w}_t - \\eta\\,\\mathrm{clip}(\\mathbf{g}_t)$\nFull-batch GD + Fold-9 val."),
]
for y0, title, body in client_mods:
    rbox(2.6, y0, 29.2, 10.8, C_BOX_BG, "#4B5563", lw=0.9, r=1.1, z=2)
    ax.text(3.8, y0 + 8.6, title, ha="left", va="center",
            fontsize=7.7, fontweight="bold", color=C_TEXT, zorder=3)
    ax.text(17.2, y0 + 3.9, body, ha="center", va="center",
            fontsize=6.9, color=C_MUTED, linespacing=1.35, zorder=3)

# Client footer pill
rbox(2.6, 2.6, 29.2, 2.7, "#E6F2FA", C_CLIENT_BD, lw=0.8, r=0.7, z=2)
ax.text(17.2, 3.95, "Private: ECG records, $sk$, updates", ha="center", va="center",
        fontsize=6.8, fontweight="bold", color="#004C78", zorder=3)

# Server modules
cloud_mods = [
    (32.5, "1. Planner & Cache",
     "Select schedule via cost model\nCache aligned $\\mathrm{Enc}(X)$ in RAM"),
    (19.5, "2. Encrypted Forward Pass",
     "$\\mathrm{Enc}(z)=\\sum_j \\mathrm{Enc}(X_j)\\otimes\\mathrm{Enc}(w_{t,j})$\nEvaluate $P_3(z)$"),
    (6.5,  "3. Encrypted Gradients",
     "$\\mathrm{Enc}(e)=\\mathrm{Enc}(\\hat{y})-\\mathrm{Enc}(y)$\nAdjust level; $\\mathrm{slot\\_sum}(\\mathrm{Enc}(e)\\otimes\\mathrm{Enc}(X))$"),
]
for y0, title, body in cloud_mods:
    rbox(68.2, y0, 29.2, 10.8, C_BOX_BG, "#4B5563", lw=0.9, r=1.1, z=2)
    ax.text(69.4, y0 + 8.6, title, ha="left", va="center",
            fontsize=7.7, fontweight="bold", color=C_TEXT, zorder=3)
    ax.text(82.8, y0 + 3.9, body, ha="center", va="center",
            fontsize=6.9, color=C_MUTED, linespacing=1.35, zorder=3)

# Server footer pill (fixed typo: "plaint text" -> "plaintext")
rbox(68.2, 2.6, 29.2, 2.7, "#FCEEE6", C_CLOUD_BD, lw=0.8, r=0.7, z=2)
ax.text(82.8, 3.95, "No $sk$, no plaintext", ha="center", va="center",
        fontsize=6.8, fontweight="bold", color="#8F3F00", zorder=3)

# Center communication channel boxes
rbox(36.2, 26.8, 27.6, 18.8, C_PHASE_BG, C_PHASE_BD, lw=0.9, ls="--", r=1.5, z=1)
ax.text(50.0, 43.6, "Setup (One-Time)", ha="center", va="center",
        fontsize=8.0, fontweight="bold", color=C_TEXT, zorder=3)

rbox(36.2, 5.8, 27.6, 19.2, C_PHASE_BG, C_PHASE_BD, lw=0.9, ls="--", r=1.5, z=1)
ax.text(50.0, 23.0, "Training (Per Epoch)", ha="center", va="center",
        fontsize=8.0, fontweight="bold", color=C_TEXT, zorder=3)


def draw_flow(x1, x2, y, label, dashed=False, color="#1F2937"):
    ls = (0, (4, 3)) if dashed else "-"
    arr = FancyArrowPatch(
        (x1, y), (x2, y),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        linestyle=ls, linewidth=1.25, color=color, zorder=4,
    )
    ax.add_patch(arr)
    ax.text(50.0, y + 1.35, label, ha="center", va="bottom",
            fontsize=7.1, fontweight="bold", color=C_TEXT,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=5)


# Exact Flow 1..4 matching main_final.tex Sec. III-A
draw_flow(33.4, 66.6, 38.2, "Flow 1: $\\{pk,\\ evk\\}$", dashed=True, color=C_CLIENT_BD)
draw_flow(33.4, 66.6, 30.2, "Flow 2: $\\{\\mathrm{Enc}(X),\\ \\mathrm{Enc}(y)\\}$", dashed=True, color=C_CLIENT_BD)
draw_flow(33.4, 66.6, 17.5, "Flow 3: $\\mathrm{Enc}(\\mathbf{w}_t)$", dashed=False, color=C_TEXT)
draw_flow(66.6, 33.4, 9.6,  "Flow 4: $\\mathrm{Enc}(\\nabla\\mathbf{w}_t)$", dashed=False, color=C_CLOUD_BD)

plt.tight_layout(pad=0.15)
fig.savefig(str(FIG_DIR / "fig_architecture.pdf"), bbox_inches="tight")
fig.savefig(str(FIG_DIR / "fig_architecture.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Generated paper/figures/fig_architecture.{pdf,png} successfully.")
