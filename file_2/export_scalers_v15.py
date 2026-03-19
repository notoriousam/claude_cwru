# export_scalers_v15.py
"""
Export Scalers + Test Vectors for v15 TRUE Fault-Size Holdout Model
=====================================================================
Reads stage1_scaler.npz / stage2_scaler.npz and the corresponding
validation .npy files from MODEL_DIR and writes two C header files.
"""

import numpy as np
from pathlib import Path

MODEL_DIR = Path(r"S:/IOT/Claude_CWRU/models_TRUE_faultsize_v15")
OUT_DIR   = Path(r"S:\IOT\Claude_CWRU\file_2")
OUT_DIR.mkdir(exist_ok=True, parents=True)

SEED       = 42
N_TEST_S1  = 200   # 100 Normal + 100 Fault
N_TEST_S2  = 300   # 100 IR + 100 OR + 100 Ball


def write_float_array(f, name, arr, per_line=8):
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    f.write(f"static const float {name}[{len(arr)}] = {{\n  ")
    for i, v in enumerate(arr):
        f.write(f"{float(v):.9f}f")
        if i < len(arr) - 1:
            f.write(",")
        if (i + 1) % per_line == 0 and i < len(arr) - 1:
            f.write("\n  ")
        elif i < len(arr) - 1:
            f.write(" ")
    f.write("\n};\n\n")


def export_stage1_scaler():
    print("\n" + "="*60)
    print(" STAGE 1 SCALER + TEST VECTORS")
    print("="*60)

    scaler = np.load(MODEL_DIR / "stage1_scaler.npz")
    mean   = scaler['mean'].astype(np.float32)
    std    = scaler['std'].astype(np.float32)

    X_val = np.load(MODEL_DIR / "stage1_X_val.npy")
    y_val = np.load(MODEL_DIR / "stage1_y_val.npy")

    print(f"  Features: {len(mean)}  |  Val samples: {len(X_val)}")

    np.random.seed(SEED)
    idx_n = np.where(y_val == 0)[0]
    idx_f = np.where(y_val == 1)[0]
    n_n   = min(N_TEST_S1 // 2, len(idx_n))
    n_f   = min(N_TEST_S1 // 2, len(idx_f))
    sel   = np.concatenate([
        np.random.choice(idx_n, n_n, replace=False),
        np.random.choice(idx_f, n_f, replace=False),
    ])
    np.random.shuffle(sel)
    X_test = X_val[sel]
    y_test = y_val[sel]
    print(f"  Test: {len(X_test)} samples  (Normal={np.sum(y_test==0)}, Fault={np.sum(y_test==1)})")

    out = OUT_DIR / "stage1_scaler.h"
    with open(out, "w") as f:
        f.write("#ifndef STAGE1_SCALER_H\n#define STAGE1_SCALER_H\n\n")
        f.write("// Stage 1 Normalization: x_norm = (x - MEAN) / STD\n\n")
        f.write(f"#define S1_NUM_FEATURES {len(mean)}\n")
        f.write(f"#define S1_NUM_TEST     {len(X_test)}\n\n")
        write_float_array(f, "S1_SCALER_MEAN", mean)
        write_float_array(f, "S1_SCALER_STD",  std)
        f.write("// Test inputs (pre-normalized)\n")
        f.write("static const float S1_TEST_X[][S1_NUM_FEATURES] = {\n")
        for i, row in enumerate(X_test):
            f.write("  {" + ", ".join(f"{v:.6f}f" for v in row) + "}")
            f.write(",\n" if i < len(X_test)-1 else "\n")
        f.write("};\n\n")
        f.write("static const int8_t S1_TEST_Y[] = {")
        f.write(", ".join(str(int(l)) for l in y_test))
        f.write("};\n\n")
        f.write('static const char* S1_LABELS[] = {"Normal", "Fault"};\n\n')
        f.write("#endif // STAGE1_SCALER_H\n")

    print(f"✅ {out}  ({out.stat().st_size:,} bytes)")
    return True


def export_stage2_scaler():
    print("\n" + "="*60)
    print(" STAGE 2 SCALER + TEST VECTORS")
    print("="*60)

    scaler = np.load(MODEL_DIR / "stage2_scaler.npz")
    mean   = scaler['mean'].astype(np.float32)
    std    = scaler['std'].astype(np.float32)

    X_val = np.load(MODEL_DIR / "stage2_X_val.npy")
    y_val = np.load(MODEL_DIR / "stage2_y_val.npy")

    print(f"  Features: {len(mean)}  |  Val samples: {len(X_val)}")

    np.random.seed(SEED)
    n  = N_TEST_S2 // 3
    sel = np.concatenate([
        np.random.choice(np.where(y_val==0)[0], min(n, np.sum(y_val==0)), replace=False),
        np.random.choice(np.where(y_val==1)[0], min(n, np.sum(y_val==1)), replace=False),
        np.random.choice(np.where(y_val==2)[0], min(n, np.sum(y_val==2)), replace=False),
    ])
    np.random.shuffle(sel)
    X_test = X_val[sel]
    y_test = y_val[sel]
    print(f"  Test: {len(X_test)} samples  (IR={np.sum(y_test==0)}, OR={np.sum(y_test==1)}, Ball={np.sum(y_test==2)})")

    out = OUT_DIR / "stage2_scaler.h"
    with open(out, "w") as f:
        f.write("#ifndef STAGE2_SCALER_H\n#define STAGE2_SCALER_H\n\n")
        f.write("// Stage 2 Normalization: x_norm = (x - MEAN) / STD\n\n")
        f.write(f"#define S2_NUM_FEATURES {len(mean)}\n")
        f.write(f"#define S2_NUM_TEST     {len(X_test)}\n\n")
        write_float_array(f, "S2_SCALER_MEAN", mean)
        write_float_array(f, "S2_SCALER_STD",  std)
        f.write("// Test inputs (pre-normalized)\n")
        f.write("static const float S2_TEST_X[][S2_NUM_FEATURES] = {\n")
        for i, row in enumerate(X_test):
            f.write("  {" + ", ".join(f"{v:.6f}f" for v in row) + "}")
            f.write(",\n" if i < len(X_test)-1 else "\n")
        f.write("};\n\n")
        f.write("static const int8_t S2_TEST_Y[] = {")
        f.write(", ".join(str(int(l)) for l in y_test))
        f.write("};\n\n")
        f.write('static const char* S2_LABELS[] = {"IR", "OR", "Ball"};\n\n')
        f.write("#endif // STAGE2_SCALER_H\n")

    print(f"✅ {out}  ({out.stat().st_size:,} bytes)")
    return True


if __name__ == "__main__":
    ok1 = export_stage1_scaler()
    ok2 = export_stage2_scaler()
    if ok1 and ok2:
        print(f"\n✅ All scalers exported to {OUT_DIR.absolute()}")
        print("   Copy all .h files to your CFS project  m4/src/")