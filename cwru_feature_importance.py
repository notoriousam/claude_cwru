"""
cwru_feature_importance.py
──────────────────────────
Permutation feature importance for the CWRU two-stage MLP cascade.

Loads:
  stage1_model.pth  / stage1_scaler.npz  / stage1_X_val.npy / stage1_y_val.npy
  stage2_model.pth  / stage2_scaler.npz  / stage2_X_val.npy / stage2_y_val.npy

All expected in MODEL_DIR (edit below).

Outputs (saved to the same directory as this script):
  cwru_feature_importance.png   — top-20 features, both stages, side by side
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pathlib import Path

# ── CONFIG — edit this path ───────────────────────────────────────────────────
MODEL_DIR = Path(r"S:\IOT\Report_Code\Claude_CWRU\models_TRUE_faultsize_v15")
OUT_PATH  = Path(__file__).parent / "cwru_feature_importance.png"
N_REPEATS = 10   # permutation repeats (higher = more stable, slower)
TOP_N     = 20   # features to show per stage
# ─────────────────────────────────────────────────────────────────────────────

NAVY  = "#1F3864"
BLUE  = "#2E75B6"
RED   = "#c0392b"
GREEN = "#1a7a3e"

# ── Feature names (42 per channel × 2 channels = 84) ─────────────────────────
_PER_CH = [
    "crest_factor", "shape_factor", "impulse_factor", "clearance_factor",
    "kurtosis", "skewness", "zcr",
    "band_0_250Hz", "band_250_1kHz", "band_1_3kHz", "band_3_6kHz",
    "spec_centroid", "spec_spread", "spec_skewness", "spec_kurtosis",
    "spec_entropy", "peak_freq", "mean_freq",
    "env_BPFI_1x", "env_BPFI_2x", "env_BPFO_1x", "env_BPFO_2x",
    "env_BSF_1x",  "env_BSF_2x",  "env_FTF_1x",  "env_FTF_2x",
    "ratio_IR", "ratio_OR", "ratio_Ball", "log_env_total",
    "harm_IR", "harm_OR", "harm_Ball", "logr_IR_OR",
    "BPFO_sideband", "BSF_sideband", "sb_OR_vs_Ball", "sb_logr_OR_Ball",
    "env_BPFO_3x", "env_BPFO_4x",
    "BPFI_sideband", "logr_BPFI_BPFO_sb",
]
FEAT_NAMES = [f"DE_{n}" for n in _PER_CH] + [f"FE_{n}" for n in _PER_CH]

# ── Model definitions (must match cwru_true_faultsize_split_v5.py) ─────────────
class Stage1Net(nn.Module):
    def __init__(self, input_dim=84):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 2),
        )
    def forward(self, x): return self.net(x)

class Stage2Net(nn.Module):
    def __init__(self, input_dim=84):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(128, 64),  nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 3),
        )
    def forward(self, x): return self.net(x)

# ── Helpers ───────────────────────────────────────────────────────────────────
def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
        preds  = logits.argmax(dim=1).numpy()
    return float((preds == y).mean())

def permutation_importance(model, X, y, n_repeats=N_REPEATS, rng_seed=42):
    """Returns mean and std importance per feature (drop in accuracy)."""
    rng      = np.random.default_rng(rng_seed)
    baseline = accuracy(model, X, y)
    n_feat   = X.shape[1]
    drops    = np.zeros((n_feat, n_repeats))
    for f in range(n_feat):
        for r in range(n_repeats):
            X_perm     = X.copy()
            X_perm[:, f] = rng.permutation(X_perm[:, f])
            drops[f, r] = baseline - accuracy(model, X_perm, y)
    return drops.mean(axis=1), drops.std(axis=1)

def load_model_and_data(stage):
    """Load model, scaled validation data, and labels for the given stage (1 or 2)."""
    prefix = f"stage{stage}"
    # model
    ModelCls = Stage1Net if stage == 1 else Stage2Net
    model = ModelCls()
    state = torch.load(MODEL_DIR / f"{prefix}_model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    # data (already scaled by training script before saving)
    X = np.load(MODEL_DIR / f"{prefix}_X_val.npy").astype(np.float32)
    y = np.load(MODEL_DIR / f"{prefix}_y_val.npy").astype(np.int64)
    return model, X, y

def plot_importance(ax, mean_imp, std_imp, feat_names, top_n, title, stage_color):
    top_idx  = np.argsort(mean_imp)[::-1][:top_n]
    top_mean = mean_imp[top_idx]
    top_std  = std_imp[top_idx]
    top_names = [feat_names[i] for i in top_idx]

    # Colour bars by feature group
    group_colors = {
        "crest": "#2E75B6", "shape": "#2E75B6", "impulse": "#2E75B6",
        "clearance": "#2E75B6", "kurtosis": "#2E75B6", "skewness": "#2E75B6", "zcr": "#2E75B6",
        "band": "#1a7a3e",
        "spec": "#6a0dad",
        "env_BPFI": "#c0392b", "env_BPFO": "#e67e22", "env_BSF": "#d4a017",
        "env_FTF": "#f39c12",
        "ratio": "#c0392b", "harm": "#e74c3c", "logr": "#c0392b",
        "BPFO_sideband": "#e67e22", "BSF_sideband": "#d4a017",
        "sb_": "#e67e22", "BPFI_sideband": "#c0392b",
        "log_env": "#888888",
    }
    bar_colors = []
    for n in top_names:
        # strip channel prefix (DE_/FE_)
        stripped = n[3:] if n[:3] in ("DE_", "FE_") else n
        col = "#aaaaaa"
        for key, c in group_colors.items():
            if stripped.startswith(key):
                col = c; break
        bar_colors.append(col)

    y_pos = np.arange(top_n)[::-1]
    bars = ax.barh(y_pos, top_mean, xerr=top_std, color=bar_colors,
                   edgecolor="white", linewidth=0.4, capsize=2,
                   error_kw={"elinewidth": 0.8, "ecolor": "#555555"})
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=7.5, fontfamily="DejaVu Sans")
    ax.set_xlabel("Mean accuracy drop (permutation)", fontsize=8.5)
    ax.set_title(title, fontsize=10, fontweight="bold", color=NAVY, pad=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.axvline(0, color="#cccccc", linewidth=0.7, linestyle="--")
    ax.set_xlim(left=min(0, top_mean.min() - top_std.max() * 0.2))

    # Legend patches
    from matplotlib.patches import Patch
    legend_els = [
        Patch(color="#2E75B6", label="Time-domain"),
        Patch(color="#1a7a3e", label="Spectral bands"),
        Patch(color="#6a0dad", label="Spectral shape"),
        Patch(color="#c0392b", label="Env. BPFI / IR"),
        Patch(color="#e67e22", label="Env. BPFO / OR"),
        Patch(color="#d4a017", label="Env. BSF / Ball"),
        Patch(color="#888888", label="Log env. total"),
    ]
    ax.legend(handles=legend_els, fontsize=6.5, loc="lower right", framealpha=0.85)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("Loading Stage 1 ...")
    m1, X1, y1 = load_model_and_data(1)
    print(f"  Val set: {X1.shape[0]} samples, baseline acc = {accuracy(m1,X1,y1):.4f}")
    print(f"  Computing permutation importance ({N_REPEATS} repeats × {X1.shape[1]} features) ...")
    mean1, std1 = permutation_importance(m1, X1, y1)

    print("Loading Stage 2 ...")
    m2, X2, y2 = load_model_and_data(2)
    print(f"  Val set: {X2.shape[0]} samples, baseline acc = {accuracy(m2,X2,y2):.4f}")
    print(f"  Computing permutation importance ...")
    mean2, std2 = permutation_importance(m2, X2, y2)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))
    fig.patch.set_facecolor("white")

    plot_importance(ax1, mean1, std1, FEAT_NAMES, TOP_N,
                    f"Stage 1 — Fault Detection  (top {TOP_N})", NAVY)
    plot_importance(ax2, mean2, std2, FEAT_NAMES, TOP_N,
                    f"Stage 2 — Fault Classification  (top {TOP_N})", BLUE)

    fig.suptitle("CWRU Feature Importance (Permutation, MLP Cascade — True Fault-Size Holdout Val Set)",
                 fontsize=11, fontweight="bold", color=NAVY, y=1.01)
    plt.tight_layout(pad=1.5)
    plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"\n✅  Saved: {OUT_PATH}")

if __name__ == "__main__":
    main()