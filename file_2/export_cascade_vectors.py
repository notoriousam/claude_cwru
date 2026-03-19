# export_cascade_vectors.py
"""
Export matched cascade test vectors for on-device 4-class evaluation.
=====================================================================
For each true fault window in the Stage 1 val set:
  - X_s1:  normalised with scaler1  -> fed to Stage 1
  - X_s2:  same raw window re-normalised with scaler2  -> fed to Stage 2
  - y_cas: cascade label (0=Normal, 1=IR, 2=OR, 3=Ball)

Also exports Normal windows (X_s1 only, y_cas=0) for the Normal rows.

The result is a single header: cascade_test_vectors.h
"""

import numpy as np
from pathlib import Path

MODEL_DIR = Path(r"S:\IOT\Report_Code\Claude_CWRU\models_TRUE_faultsize_v15")
OUT_DIR   = Path(r"S:\IOT\Report_Code\Claude_CWRU\file_2")
OUT_DIR.mkdir(exist_ok=True, parents=True)

SEED          = 42
N_NORMAL      = 100   # Normal windows to include
N_FAULT_EACH  = 100   # per fault type (IR, OR, Ball)

NUM_FEATURES  = 84


def write_float_array_2d(f, name, arr, cols):
    """Write a 2D float array as C literal."""
    f.write(f"static const float {name}[][{cols}] = {{\n")
    for i, row in enumerate(arr):
        f.write("  {" + ", ".join(f"{float(v):.9f}f" for v in row) + "}")
        f.write(",\n" if i < len(arr) - 1 else "\n")
    f.write("};\n\n")


def main():
    print("Loading arrays and scalers...")

    # Stage 1 val arrays (scaler1-normalised)
    X1_val = np.load(MODEL_DIR / "stage1_X_val.npy").astype(np.float32)
    y1_val = np.load(MODEL_DIR / "stage1_y_val.npy")

    # Stage 2 val arrays (scaler2-normalised, fault only)
    X2_val = np.load(MODEL_DIR / "stage2_X_val.npy").astype(np.float32)
    y2_val = np.load(MODEL_DIR / "stage2_y_val.npy")

    # Scalers
    sc1    = np.load(MODEL_DIR / "stage1_scaler.npz")
    s1_mean, s1_std = sc1["mean"].astype(np.float64), sc1["std"].astype(np.float64)

    sc2    = np.load(MODEL_DIR / "stage2_scaler.npz")
    s2_mean, s2_std = sc2["mean"].astype(np.float64), sc2["std"].astype(np.float64)

    # -------------------------------------------------------------------------
    # Select Normal windows from Stage 1 val set
    # -------------------------------------------------------------------------
    np.random.seed(SEED)
    idx_normal = np.where(y1_val == 0)[0]
    sel_normal = np.random.choice(idx_normal,
                                  min(N_NORMAL, len(idx_normal)),
                                  replace=False)

    X_normal_s1 = X1_val[sel_normal]          # scaler1-normalised, shape (N_NORMAL, 84)
    # For Normal windows Stage 2 is never called, so we store zeros as placeholder
    X_normal_s2 = np.zeros_like(X_normal_s1)
    y_normal_cas = np.zeros(len(sel_normal), dtype=np.int8)   # cascade label 0

    print(f"  Normal windows selected: {len(sel_normal)}")

    # -------------------------------------------------------------------------
    # Select Fault windows — IR, OR, Ball — from Stage 1 val set
    # Recover raw features by undoing scaler1, then re-normalise with scaler2
    # -------------------------------------------------------------------------
    # We need the stage2 labels for fault windows in X1_val.
    # The training script saves fault windows in X2_val in the same order as
    # they appear in X1_val (fault subset). Verify counts match.
    fault_idx_in_val = np.where(y1_val == 1)[0]
    assert len(fault_idx_in_val) == len(X2_val), (
        f"Mismatch: {len(fault_idx_in_val)} fault rows in X1_val "
        f"but {len(X2_val)} rows in X2_val. "
        "Check that stage2_X_val was saved from the same fault subset."
    )

    # y2_val gives IR/OR/Ball labels aligned with fault_idx_in_val
    # Select balanced subset
    X_fault_s1_all  = X1_val[fault_idx_in_val]   # scaler1-normalised
    y_fault_type_all = y2_val                      # 0=IR, 1=OR, 2=Ball

    # Undo scaler1 to recover raw features
    s1_std_safe = np.where(s1_std < 1e-12, 1.0, s1_std)
    X_fault_raw = (X_fault_s1_all.astype(np.float64) * s1_std_safe) + s1_mean

    # Re-normalise with scaler2
    s2_std_safe = np.where(s2_std < 1e-12, 1.0, s2_std)
    X_fault_s2_all = ((X_fault_raw - s2_mean) / s2_std_safe).astype(np.float32)

    # Select balanced N_FAULT_EACH per class
    X_fault_s1_sel  = []
    X_fault_s2_sel  = []
    y_fault_cas_sel = []

    for cls in range(3):   # 0=IR, 1=OR, 2=Ball
        idx_cls = np.where(y_fault_type_all == cls)[0]
        n_sel   = min(N_FAULT_EACH, len(idx_cls))
        chosen  = np.random.choice(idx_cls, n_sel, replace=False)
        X_fault_s1_sel.append(X_fault_s1_all[chosen])
        X_fault_s2_sel.append(X_fault_s2_all[chosen])
        y_fault_cas_sel.append(np.full(n_sel, cls + 1, dtype=np.int8))
        print(f"  {['IR','OR','Ball'][cls]} fault windows selected: {n_sel}  "
              f"(cascade label {cls+1})")

    X_fault_s1_sel  = np.concatenate(X_fault_s1_sel,  axis=0)
    X_fault_s2_sel  = np.concatenate(X_fault_s2_sel,  axis=0)
    y_fault_cas_sel = np.concatenate(y_fault_cas_sel,  axis=0)

    # -------------------------------------------------------------------------
    # Combine Normal + Fault, shuffle
    # -------------------------------------------------------------------------
    X_all_s1  = np.concatenate([X_normal_s1,  X_fault_s1_sel],  axis=0)
    X_all_s2  = np.concatenate([X_normal_s2,  X_fault_s2_sel],  axis=0)
    y_all_cas = np.concatenate([y_normal_cas,  y_fault_cas_sel], axis=0)

    perm      = np.random.permutation(len(y_all_cas))
    X_all_s1  = X_all_s1[perm]
    X_all_s2  = X_all_s2[perm]
    y_all_cas = y_all_cas[perm]

    n_total = len(y_all_cas)
    print(f"\n  Total cascade test vectors: {n_total}")
    print(f"    Normal={int(np.sum(y_all_cas==0))}, IR={int(np.sum(y_all_cas==1))}, "
          f"OR={int(np.sum(y_all_cas==2))}, Ball={int(np.sum(y_all_cas==3))}")

    # -------------------------------------------------------------------------
    # Write header
    # -------------------------------------------------------------------------
    out = OUT_DIR / "cascade_test_vectors.h"
    with open(out, "w") as f:
        f.write("#ifndef CASCADE_TEST_VECTORS_H\n"
                "#define CASCADE_TEST_VECTORS_H\n\n"
                "#include <stdint.h>\n\n"
                "/*\n"
                " * Cascade test vectors for 4-class on-device evaluation.\n"
                " * CAS_TEST_X_S1[i]: window i normalised with Stage 1 scaler\n"
                " *                   -> feed to stage1_infer()\n"
                " * CAS_TEST_X_S2[i]: same window re-normalised with Stage 2 scaler\n"
                " *                   -> feed to stage2_infer() if Stage 1 says Fault\n"
                " * CAS_TEST_Y[i]:    true cascade label\n"
                " *                   0=Normal, 1=IR, 2=OR, 3=Ball\n"
                " * For Normal windows (CAS_TEST_Y[i]==0), CAS_TEST_X_S2[i] is all-zeros\n"
                " * and must NOT be passed to stage2_infer().\n"
                " */\n\n")
        f.write(f"#define CAS_NUM_TEST    {n_total}\n")
        f.write(f"#define CAS_NUM_FEATURES {NUM_FEATURES}\n\n")
        write_float_array_2d(f, "CAS_TEST_X_S1", X_all_s1, NUM_FEATURES)
        write_float_array_2d(f, "CAS_TEST_X_S2", X_all_s2, NUM_FEATURES)
        f.write("static const int8_t CAS_TEST_Y[] = {")
        f.write(", ".join(str(int(l)) for l in y_all_cas))
        f.write("};\n\n")
        f.write('static const char* CAS_LABELS[] = '
                '{"Normal", "IR", "OR", "Ball"};\n\n')
        f.write("#endif // CASCADE_TEST_VECTORS_H\n")

    print(f"\n✅  {out}  ({out.stat().st_size:,} bytes)")
    print("   Copy cascade_test_vectors.h to your CFS project m4/src/")
    print("   Add  #include \"cascade_test_vectors.h\"  to main.c")
    print("   Then use the cascade self-test section in main.c")


if __name__ == "__main__":
    main()