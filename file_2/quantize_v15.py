# quantize_v15.py
"""
Quantize v15 TRUE Fault-Size Holdout Models
=============================================
Architecture from cwru_true_faultsize_split_v5.py:
  Stage 1: 84 -> 64 (BN+ReLU+Drop) -> 32 (ReLU) -> 2
  Stage 2: 84 -> 256 (BN+ReLU+Drop) -> 128 (BN+ReLU+Drop) -> 64 (BN+ReLU+Drop) -> 3

NOTE: BatchNorm is FUSED into preceding Linear at inference time.
      The fused weights are: W_fused = W * (gamma / sqrt(var+eps))
                             b_fused = (b - mean) * (gamma / sqrt(var+eps)) + beta
"""

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

MODEL_DIR = Path(r"S:/IOT/Claude_CWRU/models_TRUE_faultsize_v15")
OUT_DIR   = Path(r"S:\IOT\Claude_CWRU\file_2")
OUT_DIR.mkdir(exist_ok=True, parents=True)

NUM_FEATURES = 84   # 42 features × 2 sensors (DE + FE)


# =============================================================================
# NETWORK DEFINITIONS — MUST MATCH TRAINING EXACTLY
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
# BATCHNORM FUSION UTILITIES
# =============================================================================

def fuse_linear_bn(linear: nn.Linear, bn: nn.BatchNorm1d):
    """
    Fuse a Linear + BatchNorm into a single Linear (for inference).
    Returns (W_fused, b_fused) as float32 numpy arrays.
    """
    W = linear.weight.detach().cpu().numpy().astype(np.float64)
    b = linear.bias.detach().cpu().numpy().astype(np.float64) if linear.bias is not None \
        else np.zeros(W.shape[0], dtype=np.float64)

    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta  = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean  = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var   = bn.running_var.detach().cpu().numpy().astype(np.float64)
    eps   = bn.eps

    scale = gamma / np.sqrt(var + eps)        # shape: (out_features,)
    W_fused = W * scale[:, np.newaxis]         # (out, in)
    b_fused = (b - mean) * scale + beta        # (out,)

    return W_fused.astype(np.float32), b_fused.astype(np.float32)


# =============================================================================
# INT8 QUANTIZATION
# =============================================================================

def per_tensor_int8_quant(x):
    """Symmetric per-tensor int8 quantization."""
    maxv  = np.max(np.abs(x)) + 1e-12
    scale = maxv / 127.0
    q     = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, float(scale)


def write_array_h(f, name, arr, ctype, per_line=16):
    flat = arr.reshape(-1)
    f.write(f"static const {ctype} {name}[{len(flat)}] = {{\n  ")
    for i, v in enumerate(flat):
        f.write(f"{int(v)}" if ctype == "int8_t" else f"{float(v):.9f}f")
        if i < len(flat) - 1:
            f.write(",")
        if (i + 1) % per_line == 0 and i < len(flat) - 1:
            f.write("\n  ")
        elif i < len(flat) - 1:
            f.write(" ")
    f.write("\n};\n\n")


# =============================================================================
# STAGE 1 EXPORT
# =============================================================================

def export_stage1():
    print("\n" + "="*70)
    print(" QUANTIZING STAGE 1  (Normal vs Fault)  84->64->32->2")
    print("="*70)

    model_path = MODEL_DIR / "stage1_model.pth"
    if not model_path.exists():
        print(f"❌ Not found: {model_path}")
        return False

    model = Stage1Net(NUM_FEATURES)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    # Layer indices in net Sequential:
    # net[0]=Linear(84,64)  net[1]=BN(64)  net[2]=ReLU  net[3]=Dropout
    # net[4]=Linear(64,32)  net[5]=ReLU
    # net[6]=Linear(32,2)

    # Fuse BN into L1
    W1f, b1f = fuse_linear_bn(model.net[0], model.net[1])
    W2       = model.net[4].weight.detach().cpu().numpy().astype(np.float32)
    b2       = model.net[4].bias.detach().cpu().numpy().astype(np.float32)
    W3       = model.net[6].weight.detach().cpu().numpy().astype(np.float32)
    b3       = model.net[6].bias.detach().cpu().numpy().astype(np.float32)

    print(f"  L1 (fused BN): W{W1f.shape}, b{b1f.shape}")
    print(f"  L2:            W{W2.shape},  b{b2.shape}")
    print(f"  L3:            W{W3.shape},   b{b3.shape}")

    qW1, sW1 = per_tensor_int8_quant(W1f)
    qb1, sb1 = per_tensor_int8_quant(b1f)
    qW2, sW2 = per_tensor_int8_quant(W2)
    qb2, sb2 = per_tensor_int8_quant(b2)
    qW3, sW3 = per_tensor_int8_quant(W3)
    qb3, sb3 = per_tensor_int8_quant(b3)

    out_path = OUT_DIR / "stage1_model.h"
    with open(out_path, "w") as f:
        f.write("#ifndef STAGE1_MODEL_H\n#define STAGE1_MODEL_H\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write("/*\n"
                " * CWRU Stage 1: Normal vs Fault\n"
                " * Architecture: 84 -> 64(BN fused) -> 32 -> 2\n"
                " * Quantization: int8 per-tensor symmetric\n"
                " * TRUE fault-size holdout val accuracy: 100.00%%\n"
                " */\n\n")
        f.write("#define S1_IN   84\n")
        f.write("#define S1_H1   64\n")
        f.write("#define S1_H2   32\n")
        f.write("#define S1_OUT   2\n\n")
        f.write(f"#define S1_W1_SCALE {sW1:.9f}f\n")
        f.write(f"#define S1_W2_SCALE {sW2:.9f}f\n")
        f.write(f"#define S1_W3_SCALE {sW3:.9f}f\n")
        f.write(f"#define S1_B1_SCALE {sb1:.9f}f\n")
        f.write(f"#define S1_B2_SCALE {sb2:.9f}f\n")
        f.write(f"#define S1_B3_SCALE {sb3:.9f}f\n\n")
        f.write("// Layer 1: 84->64 (BatchNorm fused)\n")
        write_array_h(f, "S1_W1", qW1, "int8_t")
        write_array_h(f, "S1_B1", qb1, "int8_t")
        f.write("// Layer 2: 64->32\n")
        write_array_h(f, "S1_W2", qW2, "int8_t")
        write_array_h(f, "S1_B2", qb2, "int8_t")
        f.write("// Layer 3: 32->2\n")
        write_array_h(f, "S1_W3", qW3, "int8_t")
        write_array_h(f, "S1_B3", qb3, "int8_t")
        f.write("#endif // STAGE1_MODEL_H\n")

    total = W1f.size + b1f.size + W2.size + b2.size + W3.size + b3.size
    print(f"✅ {out_path}  ({total} params, {total} bytes int8)")
    return True


# =============================================================================
# STAGE 2 EXPORT
# =============================================================================

def export_stage2():
    print("\n" + "="*70)
    print(" QUANTIZING STAGE 2  (IR / OR / Ball)  84->256->128->64->3")
    print("="*70)

    model_path = MODEL_DIR / "stage2_model.pth"
    if not model_path.exists():
        print(f"❌ Not found: {model_path}")
        return False

    model = Stage2NetV4(NUM_FEATURES)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    # Sequential layout:
    # [0] Linear(84,256)  [1] BN(256)   [2] ReLU  [3] Dropout
    # [4] Linear(256,128) [5] BN(128)   [6] ReLU  [7] Dropout
    # [8] Linear(128,64)  [9] BN(64)   [10] ReLU [11] Dropout
    # [12] Linear(64,3)

    W1f, b1f = fuse_linear_bn(model.net[0], model.net[1])
    W2f, b2f = fuse_linear_bn(model.net[4], model.net[5])
    W3f, b3f = fuse_linear_bn(model.net[8], model.net[9])
    W4       = model.net[12].weight.detach().cpu().numpy().astype(np.float32)
    b4       = model.net[12].bias.detach().cpu().numpy().astype(np.float32)

    print(f"  L1 (fused BN): W{W1f.shape}, b{b1f.shape}")
    print(f"  L2 (fused BN): W{W2f.shape}, b{b2f.shape}")
    print(f"  L3 (fused BN): W{W3f.shape},  b{b3f.shape}")
    print(f"  L4:            W{W4.shape},   b{b4.shape}")

    qW1, sW1 = per_tensor_int8_quant(W1f)
    qb1, sb1 = per_tensor_int8_quant(b1f)
    qW2, sW2 = per_tensor_int8_quant(W2f)
    qb2, sb2 = per_tensor_int8_quant(b2f)
    qW3, sW3 = per_tensor_int8_quant(W3f)
    qb3, sb3 = per_tensor_int8_quant(b3f)
    qW4, sW4 = per_tensor_int8_quant(W4)
    qb4, sb4 = per_tensor_int8_quant(b4)

    out_path = OUT_DIR / "stage2_model.h"
    with open(out_path, "w") as f:
        f.write("#ifndef STAGE2_MODEL_H\n#define STAGE2_MODEL_H\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write("/*\n"
                " * CWRU Stage 2: IR / OR / Ball\n"
                " * Architecture: 84 -> 256(BN fused) -> 128(BN fused) -> 64(BN fused) -> 3\n"
                " * Quantization: int8 per-tensor symmetric\n"
                " * TRUE fault-size holdout val accuracy: 89.28%%\n"
                " */\n\n")
        f.write("#define S2_IN    84\n")
        f.write("#define S2_H1   256\n")
        f.write("#define S2_H2   128\n")
        f.write("#define S2_H3    64\n")
        f.write("#define S2_OUT    3\n\n")
        f.write(f"#define S2_W1_SCALE {sW1:.9f}f\n")
        f.write(f"#define S2_W2_SCALE {sW2:.9f}f\n")
        f.write(f"#define S2_W3_SCALE {sW3:.9f}f\n")
        f.write(f"#define S2_W4_SCALE {sW4:.9f}f\n")
        f.write(f"#define S2_B1_SCALE {sb1:.9f}f\n")
        f.write(f"#define S2_B2_SCALE {sb2:.9f}f\n")
        f.write(f"#define S2_B3_SCALE {sb3:.9f}f\n")
        f.write(f"#define S2_B4_SCALE {sb4:.9f}f\n\n")
        f.write("// Layer 1: 84->256 (BatchNorm fused)\n")
        write_array_h(f, "S2_W1", qW1, "int8_t")
        write_array_h(f, "S2_B1", qb1, "int8_t")
        f.write("// Layer 2: 256->128 (BatchNorm fused)\n")
        write_array_h(f, "S2_W2", qW2, "int8_t")
        write_array_h(f, "S2_B2", qb2, "int8_t")
        f.write("// Layer 3: 128->64 (BatchNorm fused)\n")
        write_array_h(f, "S2_W3", qW3, "int8_t")
        write_array_h(f, "S2_B3", qb3, "int8_t")
        f.write("// Layer 4: 64->3\n")
        write_array_h(f, "S2_W4", qW4, "int8_t")
        write_array_h(f, "S2_B4", qb4, "int8_t")
        f.write("#endif // STAGE2_MODEL_H\n")

    total = (W1f.size + b1f.size + W2f.size + b2f.size +
             W3f.size + b3f.size + W4.size + b4.size)
    print(f"✅ {out_path}  ({total} params, {total} bytes int8)")
    return True


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("  CWRU v15 TRUE FAULT-SIZE HOLDOUT — QUANTIZATION EXPORT")
    print("="*70)

    ok1 = export_stage1()
    ok2 = export_stage2()

    if ok1 and ok2:
        print("\n✅ Both stages exported successfully.")
        print(f"   Output: {OUT_DIR.absolute()}")
        print("\nNext steps:")
        print("  1. Run: python export_scalers_v15.py")
        print("  2. Copy all .h files to your CFS project  m4/src/")
        print("  3. Rebuild and flash")
    else:
        print("\n❌ Export failed — check that MODEL_DIR contains stage1_model.pth / stage2_model.pth")