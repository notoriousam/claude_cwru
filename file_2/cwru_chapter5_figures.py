# cwru_chapter5_figures.py
"""
Generates publication-quality figures for Chapter 5 (CWRU Results):
  Figure 5.1 — Stage 2 normalised confusion matrix
  Figure 5.2 — Cascade (4-class) normalised confusion matrix
  Figure 5.3 — Stage 2 per-class precision / recall / F1 bar chart

All figures use the exact inference results from cwru_inference_v15.py.
Output: PNG files at 300 dpi, suitable for Word/LaTeX insertion.

Usage:
    python cwru_chapter5_figures.py

Output files saved to the same directory as this script.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Global font settings — slightly increased for better thesis readability
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})

# ---------------------------------------------------------------------------
# Hardcoded results from cwru_inference_v15.py output
# (paste updated values here if you re-run inference)
# ---------------------------------------------------------------------------

# Stage 2 confusion matrix  (rows = true, cols = predicted)
# Classes: IR=0, OR=1, Ball=2
CM_S2 = np.array([
    [620,  22,   0],   # true IR
    [ 66, 1616, 214],  # true OR
    [  1,  38,  604],  # true Ball
])

# Cascade confusion matrix (4-class)
# Classes: Normal=0, IR=1, OR=2, Ball=3
CM_CASCADE = np.array([
    [816,   0,   0,   0],   # true Normal
    [  0, 620,  22,   0],   # true IR
    [  0,  66, 1616, 214],  # true OR
    [  0,   1,  38,  604],  # true Ball
])

# Stage 2 per-class metrics (from classification report)
CLASSES_S2 = ["IR", "OR", "Ball"]
PRECISION = [0.90, 0.96, 0.74]
RECALL    = [0.97, 0.85, 0.94]
F1        = [0.93, 0.90, 0.83]

OUT_DIR = Path(__file__).parent

# ---------------------------------------------------------------------------
# Colour palette — Bristol blue / warm grey scheme, accessible
# ---------------------------------------------------------------------------
BRISTOL_BLUE  = "#003087"
ACCENT_TEAL   = "#006272"
ACCENT_ORANGE = "#E8490F"
LIGHT_GREY    = "#F5F5F5"

# Custom colormap: white → Bristol blue
cmap_blue = LinearSegmentedColormap.from_list(
    "bristol_blue", ["#FFFFFF", "#C8D8F0", BRISTOL_BLUE]
)


def plot_cm(cm: np.ndarray, class_names: list[str],
            title: str, filename: str,
            figsize=(6, 5)):
    """Plot a normalised (row-percentage) confusion matrix."""
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
    n = len(class_names)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_norm, cmap=cmap_blue, vmin=0, vmax=100)

    # Colourbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row percentage (%)", fontsize=11)
    cbar.ax.tick_params(labelsize=10)

    # Tick labels
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, fontsize=12, fontweight="bold")
    ax.set_yticklabels(class_names, fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted class", fontsize=12, labelpad=8)
    ax.set_ylabel("True class", fontsize=12, labelpad=8)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)

    # Cell annotations
    for i in range(n):
        for j in range(n):
            pct = cm_norm[i, j]
            raw = cm[i, j]
            colour = "white" if pct > 55 else "black"
            ax.text(
                j, i, f"{pct:.1f}%\n({raw:,})",
                ha="center", va="center",
                fontsize=11, color=colour, fontweight="bold"
            )

    fig.tight_layout()
    outpath = OUT_DIR / filename
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")


def plot_precision_recall(classes, precision, recall, f1, filename):
    """Grouped bar chart: precision / recall / F1 per class."""
    x = np.arange(len(classes))
    width = 0.25
    colors = [BRISTOL_BLUE, ACCENT_TEAL, ACCENT_ORANGE]
    labels = ["Precision", "Recall", "F1-score"]
    data = [precision, recall, f1]

    fig, ax = plt.subplots(figsize=(6, 4.2))

    for i, (vals, label, color) in enumerate(zip(data, labels, colors)):
        bars = ax.bar(
            x + (i - 1) * width, vals, width,
            label=label, color=color, edgecolor="white",
            linewidth=0.5, alpha=0.92
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{val:.2f}",
                ha="center", va="bottom",
                fontsize=10, color="black"
            )

    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=13, fontweight="bold")
    ax.set_xlabel("Fault class", fontsize=12, labelpad=6)
    ax.set_ylabel("Score", fontsize=12, labelpad=6)
    ax.set_title(
        "Stage 2 Per-Class Precision, Recall and F1-Score\n"
        "(True Fault-Size Holdout Validation)",
        fontsize=13, fontweight="bold", pad=8
    )
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.legend(fontsize=11, loc="lower right", framealpha=0.9)
    ax.axhline(y=0.90, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.text(2.55, 0.905, "0.90", fontsize=10, color="grey", va="bottom")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)

    fig.tight_layout()
    outpath = OUT_DIR / filename
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")


# ---------------------------------------------------------------------------
# Generate figures
# ---------------------------------------------------------------------------

# Figure 5.1 — Stage 2 confusion matrix
plot_cm(
    CM_S2,
    class_names=["IR", "OR", "Ball"],
    title="Figure 5.1  Stage 2 Normalised Confusion Matrix\n"
          "(IR / OR / Ball — True Fault-Size Holdout, n = 3,181)",
    filename="fig5_1_stage2_cm.png",
    figsize=(5.8, 5.0),
)

# Figure 5.2 — Cascade confusion matrix
plot_cm(
    CM_CASCADE,
    class_names=["Normal", "IR", "OR", "Ball"],
    title="Figure 5.2  Cascade Normalised Confusion Matrix\n"
          "(Normal / IR / OR / Ball — True Fault-Size Holdout, n = 3,997)",
    filename="fig5_2_cascade_cm.png",
    figsize=(6.8, 5.8),
)

# Figure 5.3 — Per-class precision/recall/F1
plot_precision_recall(
    CLASSES_S2, PRECISION, RECALL, F1,
    filename="fig5_3_stage2_metrics.png",
)

print("\nAll Chapter 5 figures generated successfully.")