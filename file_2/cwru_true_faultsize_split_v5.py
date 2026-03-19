# cwru_true_faultsize_split_v5.py
"""
CWRU 2-Stage Classifier — TRUE FAULT-SIZE HOLDOUT — v5
================================================================================

Diagnosis of v4b:
  val_loss explodes immediately (epoch 1 is always best). This confirms the
  features still contain fault-SIZE signal — the model memorises size-specific
  patterns in training and cannot generalise.

  Key observation: even with ratio/envelope features, absolute envelope powers
  (feats 18-24, 28) and some spectral features still scale with fault severity.

v5 strategy — TWO main changes:

1. AMPLITUDE AUGMENTATION during training (new)
   During each training batch, randomly scale each window's raw features by a
   factor drawn from Uniform(0.5, 2.0) — simulating different fault severities.
   This forces the network to ignore absolute amplitude and learn shape/ratio
   patterns only. Applied only to training, not val.

2. DIAGNOSTIC BASELINE — sklearn RandomForest alongside NN
   We add a RandomForest baseline (which is less prone to catastrophic
   overfitting) to benchmark whether the feature set itself is informative.
   If RF also fails, the features are the problem.
   If RF succeeds where NN fails, training strategy is the problem.

Feature set: same 60 as v4b (ratio + RPM-adaptive envelope spectrum).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
from scipy import stats
from scipy.signal import hilbert

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report


# =============================================================================
# PATHS & CONFIG
# =============================================================================

DATASET_PATH = Path(r"S:/IOT/CWRU_Bearing_NumPy-main/CWRU_Bearing_NumPy-main/Data")
OUTPUT_DIR   = Path(r"S:/IOT/Claude_CWRU/models_TRUE_faultsize_v15")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNELS               = ["DE", "FE"]
NUM_FEATURES_PER_SENSOR = 42
NUM_FEATURES           = NUM_FEATURES_PER_SENSOR * len(CHANNELS)  # 84

CLASS_NAMES_STAGE1 = ["Normal", "Fault"]
CLASS_NAMES_STAGE2 = ["IR", "OR", "Ball"]

FS_12K, FS_48K, TARGET_FS = 12000, 48000, 12000
# Window 8192 → freq resolution 1.46 Hz/bin → DELTA=8Hz covers ~5 bins
# Previously 2048 → 5.86 Hz/bin → DELTA=5Hz covered <1 bin (envelope peaks missed!)
WINDOW_SIZE, HOP_SIZE     = 8192, 2048

SEED   = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VAL_FRAC_PER_TYPE = 1 / 3

# ---- Stage 1 ----------------------------------------------------------------
STAGE1_EPOCHS   = 200
STAGE1_LR       = 1e-3
STAGE1_PATIENCE = 40

# ---- Stage 2 ----------------------------------------------------------------
STAGE2_EPOCHS       = 600
STAGE2_LR           = 1e-3
STAGE2_PATIENCE     = 300
STAGE2_WEIGHT_DECAY = 1e-4

BATCH_SIZE          = 128    # smaller batch → noisier gradients → better generalisation
GRAD_CLIP_NORM      = 5.0
SCHEDULER_PATIENCE  = 30
SCHEDULER_MONITOR   = "loss"

# Amplitude augmentation — wider range to cover very small and very large faults
AMP_AUG             = True
AUG_SCALE_LO        = 0.1    # wide range — extreme scales force amplitude-invariance
AUG_SCALE_HI        = 10.0

MULTI_SEED_RUNS     = 3
SEEDS_STAGE2        = [42, 123, 999]

# ---------------------------------------------------------------------------
# CWRU bearing geometry (DE bearing: SKF 6205-2RS JEM)
# Shaft speed varies per RPM folder — computed per file at runtime
# ---------------------------------------------------------------------------
N_BALLS    = 9
BALL_DIA   = 0.3126   # inches
PITCH_DIA  = 1.537    # inches
_BD_PD     = BALL_DIA / PITCH_DIA   # ~0.2034

# Actual measured shaft speeds for each nominal RPM folder (CWRU documentation)
RPM_TO_SHAFT_HZ = {
    1730: 1730 / 60,   # 28.833 Hz
    1750: 1750 / 60,   # 29.167 Hz
    1772: 1772 / 60,   # 29.533 Hz
    1797: 1797 / 60,   # 29.950 Hz
}
DEFAULT_SHAFT_HZ = 1797 / 60   # fallback

def bearing_freqs(shaft_hz: float) -> tuple[float, float, float, float]:
    """Return (BPFI, BPFO, BSF, FTF) for a given shaft frequency."""
    bpfi = (N_BALLS / 2) * shaft_hz * (1 + _BD_PD)
    bpfo = (N_BALLS / 2) * shaft_hz * (1 - _BD_PD)
    bsf  = (PITCH_DIA / (2 * BALL_DIA)) * shaft_hz * (1 - _BD_PD ** 2)
    ftf  = (shaft_hz / 2) * (1 - _BD_PD)
    return bpfi, bpfo, bsf, ftf

# Pre-compute for each RPM so we can log them at startup
_FREQ_TABLE = {rpm: bearing_freqs(hz) for rpm, hz in RPM_TO_SHAFT_HZ.items()}

DELTA_HZ = 8.0   # ±8 Hz → ~5 bins at 8192-window (1.46 Hz/bin resolution)


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# FEATURE EXTRACTION — v4 (ratio / normalised / envelope-spectrum)
# =============================================================================

def _band_power(freqs, power, f_lo, f_hi):
    mask = (freqs >= f_lo) & (freqs < f_hi)
    return float(np.sum(power[mask])) if mask.any() else 0.0

def _envelope_band_power(env_freqs, env_power, f_center, delta):
    return _band_power(env_freqs, env_power, f_center - delta, f_center + delta)

def extract_features_34(x: np.ndarray, fs: int = 12000,
                        shaft_hz: float = DEFAULT_SHAFT_HZ) -> np.ndarray:
    x    = np.asarray(x, dtype=np.float64).flatten()
    N    = len(x)
    nyq  = fs / 2.0
    feats = np.zeros(NUM_FEATURES_PER_SENSOR, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # TIME-DOMAIN RATIO FEATURES (0-6)                                   #
    # ------------------------------------------------------------------ #
    rms      = float(np.sqrt(np.mean(x ** 2)))
    peak     = float(np.max(np.abs(x)))
    mean_abs = float(np.mean(np.abs(x)))
    mean_sqrt = float(np.mean(np.sqrt(np.abs(x))))

    feats[0] = peak / rms if rms > 1e-12 else 0.0           # crest factor
    feats[1] = rms / mean_abs if mean_abs > 1e-12 else 0.0  # shape factor
    feats[2] = peak / mean_abs if mean_abs > 1e-12 else 0.0 # impulse factor
    feats[3] = (peak / (mean_sqrt ** 2)
                if mean_sqrt > 1e-12 else 0.0)              # clearance factor
    feats[4] = float(stats.kurtosis(x))                     # kurtosis
    feats[5] = float(stats.skew(x))                         # skewness
    feats[6] = (float(np.sum(np.diff(np.sign(x)) != 0) / N)
                if N > 1 else 0.0)                          # zero crossing rate

    # ------------------------------------------------------------------ #
    # BAND RATIO FEATURES (7-10)                                         #
    # ------------------------------------------------------------------ #
    if N > 1:
        freqs_fft = np.fft.rfftfreq(N, 1.0 / fs)
        fft_mag   = np.abs(np.fft.rfft(x))
        power_fft = fft_mag ** 2
        total_pwr = float(np.sum(power_fft)) + 1e-30

        feats[7]  = _band_power(freqs_fft, power_fft,    0,  250) / total_pwr
        feats[8]  = _band_power(freqs_fft, power_fft,  250, 1000) / total_pwr
        feats[9]  = _band_power(freqs_fft, power_fft, 1000, 3000) / total_pwr
        feats[10] = _band_power(freqs_fft, power_fft, 3000, 6000) / total_pwr
        feats[29] = (_band_power(freqs_fft, power_fft, 3000, 6000) /
                     (_band_power(freqs_fft, power_fft, 0, 3000) + 1e-30))  # high-freq ratio

    # ------------------------------------------------------------------ #
    # SPECTRAL SHAPE FEATURES — NORMALISED (11-17)                       #
    # ------------------------------------------------------------------ #
    if N > 1:
        denom         = float(np.sum(fft_mag) + 1e-12)
        fft_norm      = fft_mag / denom
        sc  = float(np.sum(freqs_fft * fft_norm))
        ss  = float(np.sqrt(np.sum(((freqs_fft - sc) ** 2) * fft_norm)))
        ssk = float(np.sum(((freqs_fft - sc) ** 3) * fft_norm) / (ss ** 3 + 1e-12))
        sk  = float(np.sum(((freqs_fft - sc) ** 4) * fft_norm) / (ss ** 4 + 1e-12))
        max_entropy   = float(np.log2(len(freqs_fft) + 1e-12))
        se  = float(-np.sum(fft_norm * np.log2(fft_norm + 1e-12))) / (max_entropy + 1e-12)
        pf  = float(freqs_fft[int(np.argmax(fft_mag))]) / nyq
        mf  = float(np.sum(freqs_fft * fft_mag) / (np.sum(fft_mag) + 1e-12)) / nyq

        feats[11] = sc / nyq   # normalised spectral centroid
        feats[12] = ss / nyq   # normalised spectral spread
        feats[13] = ssk        # spectral skewness
        feats[14] = sk         # spectral kurtosis
        feats[15] = se         # normalised spectral entropy
        feats[16] = pf         # normalised peak freq
        feats[17] = mf         # normalised mean freq

    # ------------------------------------------------------------------ #
    # ENVELOPE SPECTRUM FEATURES (18-28)                                 #
    # Hilbert envelope → FFT → power at bearing characteristic freqs     #
    # These are the most fault-TYPE-specific features                    #
    # Frequencies computed from actual shaft speed of this file's RPM   #
    # ------------------------------------------------------------------ #
    if N > 1:
        bpfi, bpfo, bsf, ftf = bearing_freqs(shaft_hz)

        analytic   = hilbert(x)
        envelope   = np.abs(analytic)
        env_zero   = envelope - np.mean(envelope)   # remove DC

        env_freqs  = np.fft.rfftfreq(N, 1.0 / fs)
        env_fft    = np.abs(np.fft.rfft(env_zero))
        env_power  = env_fft ** 2
        env_total  = float(np.sum(env_power)) + 1e-30

    # ------------------------------------------------------------------ #
    # ENVELOPE SPECTRUM FEATURES (18-33)                                 #
    # KEY CHANGE v9: env_power is NORMALISED by total envelope power     #
    # so every band feature is a ratio (invariant to fault severity)     #
    # ------------------------------------------------------------------ #
    if N > 1:
        bpfi, bpfo, bsf, ftf = bearing_freqs(shaft_hz)

        analytic  = hilbert(x)
        envelope  = np.abs(analytic)
        env_zero  = envelope - np.mean(envelope)   # remove DC

        env_freqs = np.fft.rfftfreq(N, 1.0 / fs)
        env_fft   = np.abs(np.fft.rfft(env_zero))
        env_power = env_fft ** 2
        env_total = float(np.sum(env_power)) + 1e-30

        # *** Normalise so each band is fraction of total envelope power ***
        env_power_norm = env_power / env_total

        bpfi_1x = _envelope_band_power(env_freqs, env_power_norm, bpfi,     DELTA_HZ)
        bpfi_2x = _envelope_band_power(env_freqs, env_power_norm, 2 * bpfi, DELTA_HZ)
        bpfo_1x = _envelope_band_power(env_freqs, env_power_norm, bpfo,     DELTA_HZ)
        bpfo_2x = _envelope_band_power(env_freqs, env_power_norm, 2 * bpfo, DELTA_HZ)
        bsf_1x  = _envelope_band_power(env_freqs, env_power_norm, bsf,      DELTA_HZ)
        bsf_2x  = _envelope_band_power(env_freqs, env_power_norm, 2 * bsf,  DELTA_HZ)
        ftf_1x  = _envelope_band_power(env_freqs, env_power_norm, ftf,      DELTA_HZ)
        ftf_2x  = _envelope_band_power(env_freqs, env_power_norm, 2 * ftf,  DELTA_HZ)

        feats[18] = float(bpfi_1x)
        feats[19] = float(bpfi_2x)
        feats[20] = float(bpfo_1x)
        feats[21] = float(bpfo_2x)
        feats[22] = float(bsf_1x)
        feats[23] = float(bsf_2x)
        feats[24] = float(ftf_1x)
        feats[25] = float(ftf_2x)

        # Dominant fault type ratios (already size-invariant since env_power_norm)
        denom_ratio = bpfi_1x + bpfo_1x + bsf_1x + 1e-30
        feats[26] = float(bpfi_1x / denom_ratio)  # IR dominance
        feats[27] = float(bpfo_1x / denom_ratio)  # OR dominance
        feats[28] = float(bsf_1x  / denom_ratio)  # Ball dominance

        feats[29] = float(np.log1p(env_total))     # log total env power (only size-dependent feat)

        # Harmonic sum ratios
        bpfi_sum = bpfi_1x + bpfi_2x + 1e-30
        bpfo_sum = bpfo_1x + bpfo_2x + 1e-30
        bsf_sum  = bsf_1x  + bsf_2x  + 1e-30
        total_h  = bpfi_sum + bpfo_sum + bsf_sum

        feats[30] = float(bpfi_sum / total_h)
        feats[31] = float(bpfo_sum / total_h)
        feats[32] = float(bsf_sum  / total_h)
        feats[33] = float(np.log1p(bpfi_sum) - np.log1p(bpfo_sum))

        # ---- OR vs Ball sideband discriminators (feats 34-37) ----
        # OR fault: BPFO modulated by shaft speed → sidebands at BPFO ± shaft_hz
        # Ball fault: BSF modulated by FTF → sidebands at BSF ± FTF
        # These sidebands have non-overlapping frequency regions → key discriminator
        bpfo_sb_lo = _envelope_band_power(env_freqs, env_power_norm, bpfo - shaft_hz, DELTA_HZ)
        bpfo_sb_hi = _envelope_band_power(env_freqs, env_power_norm, bpfo + shaft_hz, DELTA_HZ)
        bsf_sb_lo  = _envelope_band_power(env_freqs, env_power_norm, bsf  - ftf,      DELTA_HZ)
        bsf_sb_hi  = _envelope_band_power(env_freqs, env_power_norm, bsf  + ftf,      DELTA_HZ)

        bpfo_sb = bpfo_sb_lo + bpfo_sb_hi + 1e-30
        bsf_sb  = bsf_sb_lo  + bsf_sb_hi  + 1e-30

        feats[34] = float(bpfo_sb)
        feats[35] = float(bsf_sb)
        feats[36] = float(bpfo_sb / (bpfo_sb + bsf_sb))
        feats[37] = float(np.log1p(bpfo_sb) - np.log1p(bsf_sb))

        # ---- Higher BPFO harmonics (feats 38-39) ----
        # OR_007 has a weak 1x BPFO — but 3x and 4x harmonics are often stronger
        bpfo_3x = _envelope_band_power(env_freqs, env_power_norm, 3 * bpfo, DELTA_HZ)
        bpfo_4x = _envelope_band_power(env_freqs, env_power_norm, 4 * bpfo, DELTA_HZ)
        feats[38] = float(bpfo_3x)
        feats[39] = float(bpfo_4x)

        # ---- BPFI sidebands (feats 40-41) ----
        # IR fault: BPFI modulated by shaft speed → sidebands at BPFI ± shaft_hz
        bpfi_sb_lo = _envelope_band_power(env_freqs, env_power_norm, bpfi - shaft_hz, DELTA_HZ)
        bpfi_sb_hi = _envelope_band_power(env_freqs, env_power_norm, bpfi + shaft_hz, DELTA_HZ)
        bpfi_sb = bpfi_sb_lo + bpfi_sb_hi + 1e-30
        feats[40] = float(bpfi_sb)
        feats[41] = float(np.log1p(bpfi_sb) - np.log1p(bpfo_sb))  # IR vs OR sideband

    # Replace any non-finite
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats.astype(np.float32)


# =============================================================================
# DATASET UTILS  (unchanged from v2/v3)
# =============================================================================

def infer_fs_from_name(fname: str) -> int:
    return FS_48K if "48" in fname.upper() else FS_12K

RE_IR    = re.compile(r"_IR_(\d+)_",     re.IGNORECASE)
RE_B     = re.compile(r"_B_(\d+)_",      re.IGNORECASE)
RE_OR_AT = re.compile(r"_OR@\d+_(\d+)_", re.IGNORECASE)
RE_OR    = re.compile(r"_OR_(\d+)_",     re.IGNORECASE)

def get_fault_label(filename: str) -> str | None:
    u = filename.upper()
    if "NORMAL" in u: return "Normal"
    if RE_IR.search(u): return "IR"
    if RE_B.search(u) or "BALL" in u: return "Ball"
    if RE_OR_AT.search(u) or RE_OR.search(u) or "OR@" in u: return "OR"
    return None

def get_bearing_id_by_fault_size(filename: str) -> tuple[str, str, float]:
    """Returns (fault_size_id, rpm_str, shaft_hz)."""
    fname = filename.upper().replace(".NPZ", "")
    rpm_int = 1797
    for r in [1730, 1750, 1772, 1797]:
        if fname.startswith(str(r)):
            rpm_int = r; break
    shaft_hz = RPM_TO_SHAFT_HZ.get(rpm_int, DEFAULT_SHAFT_HZ)
    rpm_str  = f"RPM{rpm_int}"
    if "NORMAL" in fname: return "Normal", rpm_str, shaft_hz
    if RE_IR.search(fname):   fault_type = "IR"
    elif RE_B.search(fname) or "BALL" in fname: fault_type = "Ball"
    elif RE_OR_AT.search(fname) or RE_OR.search(fname) or "OR@" in fname: fault_type = "OR"
    else: return "Unknown", rpm_str, shaft_hz
    fault_size = "000"
    if fault_type == "IR":
        m = RE_IR.search(fname)
        if m: fault_size = m.group(1).zfill(3)
    elif fault_type == "Ball":
        m = RE_B.search(fname)
        if m: fault_size = m.group(1).zfill(3)
    elif fault_type == "OR":
        m = RE_OR_AT.search(fname)
        if m: fault_size = m.group(1).zfill(3)
        else:
            m2 = RE_OR.search(fname)
            if m2: fault_size = m2.group(1).zfill(3)
    return f"{fault_type}_{fault_size}", rpm_str, shaft_hz

def y1_from_fault(ft: str) -> int: return 0 if ft == "Normal" else 1
def y2_from_fault(ft: str) -> int: return {"IR": 0, "OR": 1, "Ball": 2}.get(ft, -1)

def downsample_signal(x: np.ndarray, src_fs: int, target_fs: int) -> np.ndarray:
    if src_fs == target_fs: return x
    return x[::max(int(round(src_fs / target_fs)), 1)]

def _npz_to_1d(arr) -> np.ndarray | None:
    if arr is None: return None
    if isinstance(arr, np.ndarray):
        x = np.asarray(arr.item() if arr.ndim == 0 else arr[0]).flatten() \
            if arr.dtype == object else arr.reshape(-1)
        return x.astype(np.float32)
    return np.asarray(arr).reshape(-1).astype(np.float32)

def load_npz_channel(npz_path: Path, channel: str):
    try:
        data = np.load(npz_path, allow_pickle=True)
        if channel not in data.files: return None, None
        x = _npz_to_1d(data[channel])
        if x is None or x.size == 0: return None, None
        return x, infer_fs_from_name(npz_path.name)
    except Exception: return None, None

def segment_signal(x, window_size, hop):
    wins, start = [], 0
    while start + window_size <= len(x):
        wins.append(x[start:start + window_size]); start += hop
    return wins


def load_dataset_by_fault_size(dataset_path: Path):
    print("=" * 80)
    print(" LOADING CWRU — v6 (8192-pt windows, 68 features, tight envelope bands)")
    print("=" * 80)
    print("  Bearing frequencies per RPM folder:")
    for rpm, (bpfi, bpfo, bsf, ftf) in _FREQ_TABLE.items():
        print(f"    {rpm} RPM → BPFI={bpfi:.2f}  BPFO={bpfo:.2f}  BSF={bsf:.2f}  FTF={ftf:.2f} Hz")
    t0 = time.time()
    npz_files = sorted(dataset_path.rglob("*.npz"))
    fault_size_data = defaultdict(list)
    skipped = Counter()

    for f in npz_files:
        ft = get_fault_label(f.name)
        if ft is None: skipped["no_label"] += 1; continue
        fault_size_id, rpm, shaft_hz = get_bearing_id_by_fault_size(f.name)
        if fault_size_id == "Unknown": skipped["unknown_id"] += 1; continue
        sigs, ok = [], True
        for ch in CHANNELS:
            x, fs = load_npz_channel(f, ch)
            if x is None or fs is None:
                ok = False; skipped[f"missing_{ch}"] += 1; break
            x = downsample_signal(x, fs, TARGET_FS)
            if len(x) < WINDOW_SIZE:
                ok = False; skipped["too_short"] += 1; break
            sigs.append(x)
        if not ok or len(sigs) != 2: continue
        minlen = min(len(sigs[0]), len(sigs[1]))
        sigs   = [s[:minlen] for s in sigs]
        wins   = [segment_signal(s, WINDOW_SIZE, HOP_SIZE) for s in sigs]
        nwin   = min(len(wins[0]), len(wins[1]))
        if nwin <= 0: skipped["no_windows"] += 1; continue
        for i in range(nwin):
            fde   = extract_features_34(wins[0][i], TARGET_FS, shaft_hz)
            ffe   = extract_features_34(wins[1][i], TARGET_FS, shaft_hz)
            fused = np.concatenate([fde, ffe]).astype(np.float32)
            if np.any(~np.isfinite(fused)):
                skipped["non_finite"] += 1; continue
            if fused.shape[0] != NUM_FEATURES:
                skipped["bad_shape"] += 1; continue
            fault_size_data[fault_size_id].append((
                fused, y1_from_fault(ft), y2_from_fault(ft), ft, rpm, f.name,
            ))

    elapsed = time.time() - t0
    print(f"\n✅ Loaded in {elapsed:.1f}s")
    print(f"📉 Skipped summary: {dict(skipped)}")
    print(f"\n📊 Fault Size Configurations: {len(fault_size_data)}")
    normal_configs = []
    fault_configs  = defaultdict(list)
    for config_id, data in sorted(fault_size_data.items()):
        if not data: continue
        ft = data[0][3]
        print(f"  {config_id:20s}: {len(data):6d} windows ({ft})")
        if ft == "Normal": normal_configs.append(config_id)
        else: fault_configs[ft].append(config_id)
    print(f"\n  Normal configs: {len(normal_configs)}")
    for ft in ["IR", "OR", "Ball"]:
        print(f"  {ft:4s} configs:  {len(fault_configs[ft])}")
    return fault_size_data, normal_configs, fault_configs


# =============================================================================
# SPLIT (unchanged)
# =============================================================================

def true_faultsize_split(fault_size_data, normal_configs, fault_configs, seed=42):
    rng = np.random.default_rng(seed)
    print("\n" + "=" * 80)
    print(" TRUE BEARING-WISE SPLIT (By Fault Size)")
    print("=" * 80)
    train_normal = list(normal_configs)
    val_normal   = list(normal_configs)
    train_fault, val_fault = [], []
    for ft in ["IR", "OR", "Ball"]:
        configs = list(fault_configs[ft])
        n = len(configs)
        if n <= 1:
            print(f"⚠️  Only {n} {ft} config(s) → both train + val")
            train_fault.extend(configs); val_fault.extend(configs); continue
        n_val = min(max(1, int(round(n * VAL_FRAC_PER_TYPE))), n - 1)
        perm  = rng.permutation(n)
        val_fault.extend([configs[i]   for i in perm[:n_val]])
        train_fault.extend([configs[i] for i in perm[n_val:]])
    train_configs = train_normal + train_fault
    val_configs   = sorted(set(val_normal + val_fault))
    print(f"\nTrain configs ({len(train_configs)}): {train_configs}")
    print(f"Val configs   ({len(val_configs)}): {val_configs}")

    X_train, y1_train, y2_train, cfg_train = [], [], [], []
    X_val,   y1_val,   y2_val,   cfg_val   = [], [], [], []
    for config in train_configs:
        for feat, y1, y2, ft, rpm, src in fault_size_data[config]:
            X_train.append(feat); y1_train.append(y1); y2_train.append(y2); cfg_train.append(config)
    for config in val_configs:
        for feat, y1, y2, ft, rpm, src in fault_size_data[config]:
            X_val.append(feat); y1_val.append(y1); y2_val.append(y2); cfg_val.append(config)

    X_train   = np.asarray(X_train,   dtype=np.float32)
    X_val     = np.asarray(X_val,     dtype=np.float32)
    y1_train  = np.asarray(y1_train,  dtype=np.int64)
    y1_val    = np.asarray(y1_val,    dtype=np.int64)
    y2_train  = np.asarray(y2_train,  dtype=np.int64)
    y2_val    = np.asarray(y2_val,    dtype=np.int64)
    cfg_train = np.asarray(cfg_train, dtype=object)
    cfg_val   = np.asarray(cfg_val,   dtype=object)

    print("\nStage 1 val composition:")
    print(f"  Normal: {int(np.sum(y1_val == 0))}")
    print(f"  Fault : {int(np.sum(y1_val == 1))}")
    print("\nStage 2 val composition (faults only):")
    vf = (y1_val == 1)
    for i, name in enumerate(CLASS_NAMES_STAGE2):
        print(f"  {name:4s}: {int(np.sum(y2_val[vf] == i))}")

    split_info = {
        "split_type": "TRUE_faultsize_holdout_v15",
        "train_configs": train_configs, "val_configs": val_configs,
        "val_frac_per_type": VAL_FRAC_PER_TYPE, "seed": seed,
        "counts": {
            "train_total": int(len(X_train)), "val_total": int(len(X_val)),
            "train_stage1": {"Normal": int(np.sum(y1_train == 0)), "Fault": int(np.sum(y1_train == 1))},
            "val_stage1":   {"Normal": int(np.sum(y1_val   == 0)), "Fault": int(np.sum(y1_val   == 1))},
        },
    }
    return X_train, X_val, y1_train, y1_val, y2_train, y2_val, cfg_train, cfg_val, split_info


# =============================================================================
# MODELS
# =============================================================================

class Stage1Net(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32),        nn.ReLU(),
            nn.Linear(32, 2),
        )
    def forward(self, x): return self.net(x)


class Stage2NetV4(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.30),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.25),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.15),

            nn.Linear(64, 3),
        )
    def forward(self, x): return self.net(x)


# =============================================================================
# TRAINING (unchanged)
# =============================================================================

def _eval_acc_and_loss(model, X, y, criterion):
    model.eval()
    with torch.no_grad():
        logits = model(X)
        loss   = float(criterion(logits, y).item())
        pred   = torch.argmax(logits, dim=1)
        acc    = float((pred == y).float().mean().item())
    return acc, loss, pred.detach().cpu().numpy()


def train_model(model, Xtr, ytr, Xva, yva, *,
                epochs, lr, batch_size=256, class_weights=None,
                patience=30, weight_decay=1e-5, amp_aug=False):
    model   = model.to(DEVICE)
    Xtr_t   = torch.from_numpy(Xtr).float().to(DEVICE)
    ytr_t   = torch.from_numpy(ytr).long().to(DEVICE)
    Xva_t   = torch.from_numpy(Xva).float().to(DEVICE)
    yva_t   = torch.from_numpy(yva).long().to(DEVICE)

    if class_weights is not None:
        cw        = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)
        criterion = nn.CrossEntropyLoss(weight=cw)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # CosineAnnealingLR: smooth LR decay — avoids the oscillation caused by
    # ReduceLROnPlateau's sudden halving steps on small validation sets
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.005)

    best_acc, best_loss = -1.0, float("inf")
    best_state, best_pred = None, None
    no_improve = 0
    n       = Xtr_t.shape[0]
    idx_all = torch.arange(n, device=DEVICE)

    for ep in range(1, epochs + 1):
        model.train()
        perm        = idx_all[torch.randperm(n, device=DEVICE)]
        total_loss  = 0.0
        num_batches = 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad(set_to_none=True)
            xb = Xtr_t[idx]
            # Amplitude augmentation: random per-sample scale factor
            # Only touches features that encode absolute amplitude;
            # ratio features (crest, shape, etc.) are unaffected because
            # scaling x uniformly scales numerator and denominator equally.
            # Envelope absolute powers (feats 18-24, 28) ARE scaled, forcing
            # the network to rely on envelope ratios (feats 25-27) instead.
            if amp_aug:
                scales = (torch.rand(xb.shape[0], 1, device=DEVICE)
                          * (AUG_SCALE_HI - AUG_SCALE_LO) + AUG_SCALE_LO)
                xb = xb * scales
            logits = model(xb)
            loss   = criterion(logits, ytr_t[idx])
            loss.backward()
            if GRAD_CLIP_NORM is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            total_loss  += float(loss.item())
            num_batches += 1

        avg_train_loss = total_loss / max(1, num_batches)
        val_acc, val_loss, val_pred = _eval_acc_and_loss(model, Xva_t, yva_t, criterion)

        scheduler.step()

        if ep == 1 or ep % 20 == 0:
            print(f"  Epoch {ep:3d}/{epochs} | train_loss={avg_train_loss:.4f} | "
                  f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

        improved = (val_acc > best_acc + 1e-6) or \
                   (abs(val_acc - best_acc) <= 1e-6 and val_loss < best_loss - 1e-6)
        if improved:
            best_acc = val_acc; best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_pred = val_pred.copy(); no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stop at epoch {ep} (best_acc={best_acc:.4f}, best_loss={best_loss:.4f})")
                break

    if best_state is not None:  model.load_state_dict(best_state)
    if best_pred is None:
        _, _, best_pred = _eval_acc_and_loss(model, Xva_t, yva_t, criterion)
    return model, best_acc, best_loss, best_pred


# =============================================================================
# REPORTING
# =============================================================================

def print_pred_distribution(pred, class_names, title):
    print(f"\n[Pred distribution] {title}")
    for k, name in enumerate(class_names):
        print(f"  {name:>6s}: {int(np.sum(pred == k))}")

def run_rf_baseline(Xtr, ytr, Xva, yva, class_names, label):
    print(f"\n[RF Baseline] {label}")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=4,
        class_weight="balanced", n_jobs=-1, random_state=SEED
    )
    rf.fit(Xtr, ytr)
    pred = rf.predict(Xva)
    acc  = float((pred == yva).mean())
    print(f"  RF val accuracy: {acc*100:.2f}%")
    print(classification_report(yva, pred, target_names=class_names, zero_division=0))

    # Top 15 feature importances — tells us which features generalise
    feat_names_per_ch = [
        "crest_factor","shape_factor","impulse_factor","clearance_factor",
        "kurtosis","skewness","zcr","b1_ratio","b2_ratio","b3_ratio","b4_ratio",
        "sc_norm","ss_norm","spec_skew","spec_kurt","spec_entropy","peak_freq","mean_freq",
        "env_bpfi_1x","env_bpfi_2x","env_bpfo_1x","env_bpfo_2x","env_bsf_1x","env_bsf_2x",
        "env_ftf_1x","env_ftf_2x",
        "ratio_IR","ratio_OR","ratio_Ball","log_env_total",
        "harm_IR","harm_OR","harm_Ball","logr_IR_OR",
        "bpfo_sideband","bsf_sideband","sb_OR_vs_Ball","sb_logr_OR_Ball",
        "env_bpfo_3x","env_bpfo_4x","bpfi_sideband","logr_bpfi_bpfo_sb",
    ]
    feat_names = [f"{ch}_{n}" for ch in ["DE","FE"]
                  for n in feat_names_per_ch[:NUM_FEATURES_PER_SENSOR]]
    imp     = rf.feature_importances_
    top_idx = np.argsort(imp)[::-1][:15]
    print("\n  Top 15 feature importances:")
    for rank, idx in enumerate(top_idx):
        fname = feat_names[idx] if idx < len(feat_names) else f"feat_{idx}"
        print(f"    {rank+1:2d}. {fname:32s} {imp[idx]:.4f}")
    return rf, acc, pred


def per_config_accuracy(cfg, y_true, y_pred, title, top_k=20):
    accs = []
    for c in np.unique(cfg):
        m = (cfg == c)
        if m.sum() == 0: continue
        accs.append((c, m.sum(), float((y_true[m] == y_pred[m]).mean())))
    accs.sort(key=lambda t: t[2])
    print(f"\n[Per-config accuracy] {title} (worst {min(top_k, len(accs))})")
    for c, n, a in accs[:top_k]:
        print(f"  {c:10s} | n={int(n):5d} | acc={a:.3f}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    seed_all(SEED)
    print("\n" + "=" * 80)
    print("  TRUE FAULT-SIZE HOLDOUT — v15  (WIDE AUG 0.1-10× + 600 EPOCHS + MULTI-SEED)")
    print("=" * 80)
    print(f"DEVICE={DEVICE} | SEED={SEED}")

    fault_size_data, normal_configs, fault_configs = load_dataset_by_fault_size(DATASET_PATH)

    X_train, X_val, y1_train, y1_val, y2_train, y2_val, cfg_train, cfg_val, split_info = \
        true_faultsize_split(fault_size_data, normal_configs, fault_configs, seed=SEED)

    if len(X_train) == 0 or len(X_val) == 0:
        print("\n❌ No data after loading/splitting."); return

    # =========================================================================
    # STAGE 1
    # =========================================================================
    print("\n" + "=" * 80)
    print(" STAGE 1: Normal vs Fault")
    print("=" * 80)
    print(f"Train: {len(X_train)} | Val: {len(X_val)}")

    scaler1  = StandardScaler()
    Xtr1     = scaler1.fit_transform(X_train).astype(np.float32)
    Xva1     = scaler1.transform(X_val).astype(np.float32)

    m1 = Stage1Net(NUM_FEATURES)
    m1, acc1, loss1, pred1 = train_model(
        m1, Xtr1, y1_train, Xva1, y1_val,
        epochs=STAGE1_EPOCHS, lr=STAGE1_LR, batch_size=BATCH_SIZE,
        class_weights=None, patience=STAGE1_PATIENCE, weight_decay=1e-5
    )

    print("\nStage 1 Results:")
    print(confusion_matrix(y1_val, pred1, labels=[0, 1]))
    print(classification_report(y1_val, pred1, target_names=CLASS_NAMES_STAGE1,
                                labels=[0, 1], zero_division=0))
    print_pred_distribution(pred1, CLASS_NAMES_STAGE1, "Stage 1 (val)")
    per_config_accuracy(cfg_val, y1_val, pred1, "Stage 1 (val)")

    torch.save(m1.state_dict(), OUTPUT_DIR / "stage1_model.pth")
    np.savez(OUTPUT_DIR / "stage1_scaler.npz",
             mean=scaler1.mean_.astype(np.float32),
             std=scaler1.scale_.astype(np.float32))

    # =========================================================================
    # STAGE 2
    # =========================================================================
    print("\n" + "=" * 80)
    print(" STAGE 2: IR vs OR vs Ball — v4")
    print("=" * 80)

    tr_fault = (y1_train == 1); va_fault = (y1_val == 1)
    Xtr2    = X_train[tr_fault]; ytr2    = y2_train[tr_fault]; cfg_tr2 = cfg_train[tr_fault]
    Xva2    = X_val[va_fault];   yva2    = y2_val[va_fault];   cfg_va2 = cfg_val[va_fault]

    print(f"Train faults: {len(Xtr2)} | Val faults: {len(Xva2)}")
    print("\n[DEBUG] Stage 2 label counts:")
    for k, name in enumerate(CLASS_NAMES_STAGE2):
        print(f"  Train {name}: {int(np.sum(ytr2 == k))}")
    for k, name in enumerate(CLASS_NAMES_STAGE2):
        print(f"  Val   {name}: {int(np.sum(yva2 == k))}")

    cw_values = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=ytr2)
    print(f"\n[v5] Class weights: IR={cw_values[0]:.3f}  OR={cw_values[1]:.3f}  Ball={cw_values[2]:.3f}")

    scaler2  = StandardScaler()
    Xtr2s    = scaler2.fit_transform(Xtr2).astype(np.float32)
    Xva2s    = scaler2.transform(Xva2).astype(np.float32)

    # ---- RF Baseline --------------------------------------------------------
    print("\n" + "-" * 60)
    print(" RF BASELINE (Stage 2) — does the feature set generalise at all?")
    print("-" * 60)
    rf2, rf_acc2, rf_pred2 = run_rf_baseline(
        Xtr2s, ytr2, Xva2s, yva2, CLASS_NAMES_STAGE2, "Stage 2 val"
    )
    per_config_accuracy(cfg_va2, yva2, rf_pred2, "RF Stage 2 (val)")

    # ---- NN Training — multi-seed for robustness estimate ----------------
    print("\n" + "-" * 60)
    print(f" NN TRAINING (Stage 2) | AMP_AUG={AMP_AUG} | {MULTI_SEED_RUNS} seeds")
    print("-" * 60)

    seed_accs, seed_preds, best_overall_acc, best_m2, best_pred2 = [], [], -1.0, None, None
    for run_seed in SEEDS_STAGE2:
        seed_all(run_seed)
        m2_run = Stage2NetV4(NUM_FEATURES)
        m2_run, acc_run, loss_run, pred_run = train_model(
            m2_run, Xtr2s, ytr2, Xva2s, yva2,
            epochs=STAGE2_EPOCHS, lr=STAGE2_LR, batch_size=BATCH_SIZE,
            class_weights=cw_values, patience=STAGE2_PATIENCE,
            weight_decay=STAGE2_WEIGHT_DECAY, amp_aug=AMP_AUG
        )
        seed_accs.append(acc_run)
        seed_preds.append(pred_run)
        print(f"  [seed={run_seed}] val_acc={acc_run*100:.2f}%")
        if acc_run > best_overall_acc:
            best_overall_acc = acc_run
            best_m2 = m2_run
            best_pred2 = pred_run
            acc2, loss2, pred2 = acc_run, loss_run, pred_run

    mean_acc = float(np.mean(seed_accs))
    std_acc  = float(np.std(seed_accs))
    print(f"\n  Multi-seed Stage 2: mean={mean_acc*100:.2f}%  std={std_acc*100:.2f}%  best={best_overall_acc*100:.2f}%")

    print("\nBest-seed Stage 2 Results:")
    print(confusion_matrix(yva2, pred2, labels=[0, 1, 2]))
    print(classification_report(yva2, pred2, target_names=CLASS_NAMES_STAGE2,
                                labels=[0, 1, 2], zero_division=0))
    print_pred_distribution(pred2, CLASS_NAMES_STAGE2, "Stage 2 (val)")
    per_config_accuracy(cfg_va2, yva2, pred2, "Stage 2 (val)")

    torch.save(best_m2.state_dict(), OUTPUT_DIR / "stage2_model.pth")
    np.savez(OUTPUT_DIR / "stage2_scaler.npz",
             mean=scaler2.mean_.astype(np.float32),
             std=scaler2.scale_.astype(np.float32))

    np.save(OUTPUT_DIR / "stage1_X_val.npy", Xva1.astype(np.float32))
    np.save(OUTPUT_DIR / "stage1_y_val.npy", y1_val.astype(np.int64))
    np.save(OUTPUT_DIR / "stage2_X_val.npy", Xva2s.astype(np.float32))
    np.save(OUTPUT_DIR / "stage2_y_val.npy", yva2.astype(np.int64))

    split_info["stage1"] = {"best_acc": float(acc1), "best_loss": float(loss1)}
    split_info["stage2"] = {"best_acc": float(acc2), "best_loss": float(loss2),
                            "multi_seed_mean": mean_acc, "multi_seed_std": std_acc,
                            "seeds": SEEDS_STAGE2, "per_seed_accs": seed_accs}
    split_info["v15_changes"] = {
        "window_size": WINDOW_SIZE, "hop_size": HOP_SIZE, "delta_hz": DELTA_HZ,
        "features_per_channel": NUM_FEATURES_PER_SENSOR, "total_features": NUM_FEATURES,
        "cosine_lr": True, "amp_aug_range": [AUG_SCALE_LO, AUG_SCALE_HI],
        "multi_seed_runs": MULTI_SEED_RUNS,
        "rf_baseline_stage2_acc": float(rf_acc2),
        "class_weights_stage2": cw_values.tolist(),
    }
    with open(OUTPUT_DIR / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    print("\n" + "=" * 80)
    print(" FINAL RESULTS (TRUE fault-size holdout) — v15")
    print("=" * 80)
    print(f"Stage 1 best acc:       {acc1 * 100:.2f}%")
    print(f"Stage 2 RF  acc:        {rf_acc2 * 100:.2f}%")
    print(f"Stage 2 NN  best acc:   {best_overall_acc * 100:.2f}%")
    print(f"Stage 2 NN  mean±std:   {mean_acc*100:.2f}% ± {std_acc*100:.2f}%")
    print(f"\n✅ Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()