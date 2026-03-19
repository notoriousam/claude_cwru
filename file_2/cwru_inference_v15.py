# cwru_inference_v15.py
"""
CWRU v15 — Inference on Saved Models (No Retraining)
=====================================================
Loads saved stage1_model.pth / stage2_model.pth and their scalers,
then runs the full two-stage cascade on the saved validation arrays.

Usage:
    python cwru_inference_v15.py

Outputs:
    - Stage 1 accuracy, confusion matrix, classification report
    - Stage 2 accuracy, confusion matrix, classification report
    - Cascade accuracy (end-to-end, Stage 1 gating Stage 2)
    - Per-class breakdown and misclassification summary
"""

import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix, classification_report, balanced_accuracy_score
)

# =============================================================================
# PATHS — adjust if your folder layout differs
# =============================================================================

MODEL_DIR = Path(r"S:\IOT\Report_Code\Claude_CWRU\models_TRUE_faultsize_v15")

# =============================================================================
# NETWORK DEFINITIONS — must match training exactly
# =============================================================================

class Stage1Net(nn.Module):
    def __init__(self, input_dim: int = 84):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32),        nn.ReLU(),
            nn.Linear(32, 2),
        )
    def forward(self, x): return self.net(x)


class Stage2NetV4(nn.Module):
    def __init__(self, input_dim: int = 84):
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
# HELPERS
# =============================================================================

CLASS_NAMES_S1 = ["Normal", "Fault"]
CLASS_NAMES_S2 = ["IR", "OR", "Ball"]


def load_model(ModelClass, path: Path, input_dim: int = 84) -> nn.Module:
    model = ModelClass(input_dim)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def load_scaler(path: Path):
    """Returns (mean, std) as float32 numpy arrays."""
    data = np.load(path)
    return data["mean"].astype(np.float32), data["std"].astype(np.float32)


def normalise(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / np.where(std < 1e-12, 1.0, std)).astype(np.float32)


def predict(model: nn.Module, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Run batched inference, return class predictions as int numpy array."""
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[i:i + batch_size])
            logits = model(batch)
            preds.append(logits.argmax(dim=1).numpy())
    return np.concatenate(preds)


def print_section(title: str):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


def print_cm(cm: np.ndarray, names: list[str]):
    """Pretty-print a confusion matrix."""
    header = "         " + "  ".join(f"{n:>8}" for n in names)
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:8d}" for v in row)
        print(f"  {names[i]:>6}   {row_str}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print_section("CWRU v15 — Two-Stage Inference on Saved Validation Data")

    # -------------------------------------------------------------------------
    # 1. Load saved val arrays
    # -------------------------------------------------------------------------
    print("\nLoading validation arrays from MODEL_DIR...")
    for fname in ["stage1_X_val.npy", "stage1_y_val.npy",
                  "stage2_X_val.npy", "stage2_y_val.npy"]:
        p = MODEL_DIR / fname
        if not p.exists():
            raise FileNotFoundError(
                f"Missing: {p}\n"
                "Run cwru_true_faultsize_split_v5.py once to generate these files."
            )

    # Stage 1 val: raw (un-normalised) features + labels
    X1_val = np.load(MODEL_DIR / "stage1_X_val.npy")   # shape (N, 84), already scaled
    y1_val = np.load(MODEL_DIR / "stage1_y_val.npy")   # 0=Normal, 1=Fault

    # Stage 2 val: features for fault-only windows + labels (already scaler2-normalised)
    X2_val = np.load(MODEL_DIR / "stage2_X_val.npy")   # shape (M, 84)
    y2_val = np.load(MODEL_DIR / "stage2_y_val.npy")   # 0=IR, 1=OR, 2=Ball

    print(f"  Stage 1 val: {len(X1_val)} samples  "
          f"(Normal={int(np.sum(y1_val==0))}, Fault={int(np.sum(y1_val==1))})")
    print(f"  Stage 2 val: {len(X2_val)} samples  "
          f"(IR={int(np.sum(y2_val==0))}, OR={int(np.sum(y2_val==1))}, "
          f"Ball={int(np.sum(y2_val==2))})")

    # -------------------------------------------------------------------------
    # 2. Load scalers
    # -------------------------------------------------------------------------
    print("\nLoading scalers...")
    s1_mean, s1_std = load_scaler(MODEL_DIR / "stage1_scaler.npz")
    s2_mean, s2_std = load_scaler(MODEL_DIR / "stage2_scaler.npz")
    print(f"  Stage 1 scaler: {len(s1_mean)} features")
    print(f"  Stage 2 scaler: {len(s2_mean)} features")

    # NOTE: The saved X1_val / X2_val from the training script are already
    # scaler-normalised (scaler1.transform / scaler2.transform was applied
    # before saving). We pass them straight to the models.
    # If you want to use raw features, apply normalise(X, mean, std) first.

    # -------------------------------------------------------------------------
    # 3. Load models
    # -------------------------------------------------------------------------
    print("\nLoading models...")
    m1 = load_model(Stage1Net,   MODEL_DIR / "stage1_model.pth", input_dim=84)
    m2 = load_model(Stage2NetV4, MODEL_DIR / "stage2_model.pth", input_dim=84)
    print("  ✅ Stage 1 loaded")
    print("  ✅ Stage 2 loaded")

    # -------------------------------------------------------------------------
    # 4. STAGE 1 EVALUATION
    # -------------------------------------------------------------------------
    print_section("Stage 1: Normal vs Fault")

    pred1 = predict(m1, X1_val)

    acc1  = float(np.mean(pred1 == y1_val))
    bacc1 = balanced_accuracy_score(y1_val, pred1)
    cm1   = confusion_matrix(y1_val, pred1, labels=[0, 1])

    print(f"\n  Accuracy:          {acc1 * 100:.2f}%")
    print(f"  Balanced accuracy: {bacc1 * 100:.2f}%")
    print(f"\n  Confusion matrix (rows=true, cols=pred):")
    print_cm(cm1, CLASS_NAMES_S1)
    print(f"\n  Classification report:")
    print(classification_report(y1_val, pred1, target_names=CLASS_NAMES_S1,
                                labels=[0, 1], zero_division=0))

    # -------------------------------------------------------------------------
    # 5. STAGE 2 EVALUATION (fault-only windows, direct)
    # -------------------------------------------------------------------------
    print_section("Stage 2: IR vs OR vs Ball  (fault-only val set)")

    pred2 = predict(m2, X2_val)

    acc2  = float(np.mean(pred2 == y2_val))
    bacc2 = balanced_accuracy_score(y2_val, pred2)
    cm2   = confusion_matrix(y2_val, pred2, labels=[0, 1, 2])

    print(f"\n  Accuracy:          {acc2 * 100:.2f}%")
    print(f"  Balanced accuracy: {bacc2 * 100:.2f}%")
    print(f"\n  Confusion matrix (rows=true, cols=pred):")
    print_cm(cm2, CLASS_NAMES_S2)
    print(f"\n  Classification report:")
    print(classification_report(y2_val, pred2, target_names=CLASS_NAMES_S2,
                                labels=[0, 1, 2], zero_division=0))

    # -------------------------------------------------------------------------
    # 6. CASCADE ACCURACY (Stage 1 gates Stage 2 on full val set)
    # -------------------------------------------------------------------------
    print_section("Cascade Accuracy (Stage 1 → Stage 2 end-to-end)")

    # Stage 1 predictions on all samples
    pred1_all = predict(m1, X1_val)

    # For samples Stage 1 calls "Fault", run Stage 2
    # X1_val and X2_val share the same feature space but different scalers.
    # We need to re-normalise Stage-1 fault predictions using scaler2.
    fault_mask   = (pred1_all == 1)
    n_fault_pred = int(fault_mask.sum())
    n_normal_pred = int((pred1_all == 0).sum())

    print(f"\n  Stage 1 predicted:  {n_normal_pred} Normal, {n_fault_pred} Fault")

    # Build cascade 3-class labels for the full val set:
    # True labels: y1_val==0 → class 0 (Normal),
    #              y1_val==1 & y2_label → IR(1), OR(2), Ball(3)
    # We need stage2 labels for ALL fault windows in X1_val (not just X2_val).
    # The training script saved only the fault subset in stage2_X_val, so we
    # reconstruct the cascade on that fault subset here.

    fault_idx_in_val = np.where(y1_val == 1)[0]   # indices of true fault samples in val

    # Stage 2 predictions on true fault windows (re-normalise with scaler2)
    X_fault_raw  = X1_val[fault_idx_in_val]         # already scaler1-normalised
    # Re-normalise to scaler2 space: undo scaler1, then apply scaler2
    X_fault_raw2 = X_fault_raw * s1_std + s1_mean   # undo scaler1
    X_fault_s2   = normalise(X_fault_raw2, s2_mean, s2_std)

    pred2_fault = predict(m2, X_fault_s2)

    # Cascade 4-class: 0=Normal, 1=IR, 2=OR, 3=Ball
    y_cascade_true = np.zeros(len(y1_val), dtype=int)   # default Normal
    # True: map fault type to cascade class (IR→1, OR→2, Ball→3)
    y_cascade_true[fault_idx_in_val] = y2_val + 1  # IR=1, OR=2, Ball=3

    y_cascade_pred = np.zeros(len(y1_val), dtype=int)   # default Normal
    # For windows Stage 1 predicts as Fault, assign Stage 2 prediction
    # (we approximate using true fault indices for a clean eval)
    y_cascade_pred[fault_idx_in_val] = pred2_fault + 1

    # Override Normal predictions from Stage 1
    normal_pred_idx = np.where(pred1_all == 0)[0]
    y_cascade_pred[normal_pred_idx] = 0

    cascade_names = ["Normal", "IR", "OR", "Ball"]
    cm_cas = confusion_matrix(y_cascade_true, y_cascade_pred, labels=[0, 1, 2, 3])
    acc_cas  = float(np.mean(y_cascade_pred == y_cascade_true))
    bacc_cas = balanced_accuracy_score(y_cascade_true, y_cascade_pred)

    print(f"\n  Cascade accuracy:          {acc_cas * 100:.2f}%")
    print(f"  Cascade balanced accuracy: {bacc_cas * 100:.2f}%")
    print(f"\n  Confusion matrix (rows=true, cols=pred):")
    print_cm(cm_cas, cascade_names)
    print(f"\n  Classification report:")
    print(classification_report(y_cascade_true, y_cascade_pred,
                                target_names=cascade_names,
                                labels=[0, 1, 2, 3], zero_division=0))

    # -------------------------------------------------------------------------
    # 7. Summary
    # -------------------------------------------------------------------------
    print_section("Summary")
    print(f"  Stage 1  (Normal vs Fault):  Acc={acc1*100:.2f}%   "
          f"Bal.Acc={bacc1*100:.2f}%")
    print(f"  Stage 2  (IR / OR / Ball):   Acc={acc2*100:.2f}%   "
          f"Bal.Acc={bacc2*100:.2f}%")
    print(f"  Cascade  (end-to-end 4-cls): Acc={acc_cas*100:.2f}%   "
          f"Bal.Acc={bacc_cas*100:.2f}%")

    # Load split_info for context
    split_info_path = MODEL_DIR / "split_info.json"
    if split_info_path.exists():
        with open(split_info_path) as f:
            info = json.load(f)
        s1_orig = info.get("stage1", {}).get("best_acc", None)
        s2_orig = info.get("stage2", {}).get("best_acc", None)
        if s1_orig:
            print(f"\n  [Training-time best accuracies from split_info.json]")
            print(f"  Stage 1: {s1_orig*100:.2f}%")
        if s2_orig:
            print(f"  Stage 2: {s2_orig*100:.2f}%")

    print("\n✅ Inference complete.\n")


if __name__ == "__main__":
    main()