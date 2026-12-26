"""Train, ablate (v3 vs v5), stress-test on unseen cities, and export v1.0 ONNX."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

# Ensure project root is importable when invoked as `python scripts/train_and_export.py`
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src.dataset import build_trip_dataframe
from src.features import FEATURE_SETS, STATIONARY_GATE_KMH, STRIDE, V_REF_KMH, WINDOW_SIZE
from src.model import PavementClassifier
from src.physics import QuarterCarKalmanFilter


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def chronological_block_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    gap_windows: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split trip chronologically with guard gaps so 50%-overlapping windows never leak."""
    n = len(df)
    i_train_end = int(n * train_frac)
    i_val_start = i_train_end + gap_windows
    i_val_end = i_val_start + int(n * val_frac)
    i_test_start = i_val_end + gap_windows

    train_df = df.iloc[:i_train_end].reset_index(drop=True)
    val_df = df.iloc[i_val_start:i_val_end].reset_index(drop=True)
    test_df = df.iloc[i_test_start:].reset_index(drop=True)
    return train_df, val_df, test_df


def train_one_variant(
    feature_mode: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    epochs: int = 300,
    lr: float = 1e-2,
    seed: int = 42,
) -> tuple[PavementClassifier, dict]:
    set_seed(seed)
    cols = FEATURE_SETS[feature_mode]

    X_train = train_df[cols].to_numpy(dtype=np.float32)
    y_train = train_df["ri_class"].to_numpy(dtype=np.int64)
    X_val = val_df[cols].to_numpy(dtype=np.float32)
    y_val = val_df["ri_class"].to_numpy(dtype=np.int64)
    X_test = test_df[cols].to_numpy(dtype=np.float32)
    y_test = test_df["ri_class"].to_numpy(dtype=np.int64)

    # Fit scaler strictly on training split and bake into model buffers
    model = PavementClassifier(in_features=len(cols), hidden_dim=16, num_classes=4)
    model.set_scaler_stats(X_train.mean(axis=0), X_train.std(axis=0))

    # Inverse-frequency class weights (capped smoothly via sqrt to avoid over-predicting class 3)
    counts = np.bincount(y_train, minlength=4).astype(np.float64)
    raw_weights = np.where(counts > 0, len(y_train) / (4.0 * np.maximum(counts, 1.0)), 1.0)
    class_weights = np.sqrt(raw_weights)
    class_weights = class_weights / class_weights.mean()

    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.long)
    X_va_t = torch.tensor(X_val, dtype=torch.float32)
    X_te_t = torch.tensor(X_test, dtype=torch.float32)

    best_val_f1 = -1.0
    best_state = None

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(X_tr_t)
        loss = criterion(logits, y_tr_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds = torch.argmax(model(X_va_t), dim=1).numpy()
            val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_preds = torch.argmax(model(X_va_t), dim=1).numpy()
        test_preds = torch.argmax(model(X_te_t), dim=1).numpy()

    test_f1 = float(f1_score(y_test, test_preds, average="macro", zero_division=0))
    test_cm = confusion_matrix(y_test, test_preds, labels=[0, 1, 2, 3]).tolist()

    # Anomaly-type prediction breakdown on test split (inspect bump vs depression behavior)
    eval_test = test_df[["anomaly_type", "ri_class"]].copy()
    eval_test["pred_class"] = test_preds
    anomaly_breakdown = (
        pd.crosstab(eval_test["anomaly_type"], eval_test["pred_class"])
        .to_dict(orient="index")
    )

    print(f"\n{'=' * 65}")
    print(f"VARIANT: {feature_mode} ({len(cols)} features: {cols})")
    print(f"Best Val Macro-F1: {best_val_f1:.4f} | Test Macro-F1: {test_f1:.4f}")
    print("\nTest Classification Report:")
    print(classification_report(y_test, test_preds, labels=[0, 1, 2, 3], digits=3, zero_division=0))
    print("Test Confusion Matrix (rows=true 0..3, cols=pred 0..3):")
    print(np.array(test_cm))
    print("\nTest Predictions by Anomaly Type:")
    print(pd.crosstab(eval_test["anomaly_type"], eval_test["pred_class"], margins=True))

    metrics = {
        "feature_mode": feature_mode,
        "features": cols,
        "class_weights": [round(float(w), 4) for w in class_weights],
        "val_macro_f1": round(best_val_f1, 4),
        "test_macro_f1": round(test_f1, 4),
        "test_confusion_matrix": test_cm,
        "test_anomaly_breakdown": anomaly_breakdown,
        "train_class_counts": counts.astype(int).tolist(),
    }
    return model, metrics


def export_self_contained_onnx(
    model: PavementClassifier,
    onnx_path: str,
    in_features: int,
) -> None:
    """Export opset 18 ONNX, inline all tensors (no .onnx.data sidecar), and verify with ORT."""
    model.eval()
    dummy = torch.zeros((1, in_features), dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["kinematic_features"],
        output_names=["ri_class_scores"],
        dynamic_axes={
            "kinematic_features": {0: "batch_size"},
            "ri_class_scores": {0: "batch_size"},
        },
    )

    # Guarantee single self-contained .onnx file and clean up any empty sidecar
    proto = onnx.load(onnx_path, load_external_data=True)
    onnx.save_model(proto, onnx_path, save_as_external_data=False)
    sidecar = onnx_path + ".data"
    if os.path.exists(sidecar):
        os.remove(sidecar)

    # Verify numerical parity between PyTorch and ONNX Runtime
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    probe = np.random.default_rng(7).normal(0.0, 1.0, size=(4, in_features)).astype(np.float32)
    ort_out = sess.run([out_name], {in_name: probe})[0]
    with torch.no_grad():
        pt_out = model(torch.tensor(probe)).numpy()

    max_diff = float(np.max(np.abs(ort_out - pt_out)))
    assert ort_out.shape == (4, 4) and ort_out.dtype == np.float32, f"Bad ONNX output: {ort_out.shape}, {ort_out.dtype}"
    assert max_diff < 1e-5, f"PyTorch vs ORT mismatch: {max_diff}"
    size_kb = os.path.getsize(onnx_path) / 1024.0
    print(
        f"\n[OK] Exported {onnx_path} ({size_kb:.2f} KB, opset 18) | "
        f"in='{in_name}' [batch,{in_features}] -> out='{out_name}' [batch,4] | max_diff={max_diff:.2e}"
    )


def stress_test_unlabeled_trips(
    onnx_path: str,
    data_dir: str,
    feature_cols: list[str],
) -> dict:
    """Run exported ONNX across unlabeled Thessaloniki trips to verify realistic class distribution."""
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    results = {}
    for fp in sorted(glob.glob(os.path.join(data_dir, "thessaloniki_*.pkl"))):
        fname = os.path.basename(fp)
        print(f"\nStress-testing unseen city trip: {fname} ...")
        trip_df, _ = build_trip_dataframe(fp)
        X = trip_df[feature_cols].to_numpy(dtype=np.float32)
        logits = sess.run([out_name], {in_name: X})[0]
        preds = np.argmax(logits, axis=1)
        counts = np.bincount(preds, minlength=4)
        pcts = (100.0 * counts / max(len(preds), 1)).round(2)
        results[fname] = {
            "windows": int(len(preds)),
            "class_counts": counts.tolist(),
            "class_pct": pcts.tolist(),
            "max_abs_logit": round(float(np.max(np.abs(logits))), 3),
        }
        print(
            f"  {fname}: {len(preds)} moving windows | "
            f"Class % [0,1,2,3] = {pcts.tolist()} | max|logit| = {results[fname]['max_abs_logit']}"
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PlotHole v1.0 ML model and export ONNX.")
    parser.add_argument("--data-dir", required=True, help="Directory with larisa + thessaloniki .pkl files")
    parser.add_argument("--out-dir", default="outputs/v1.0", help="Output directory for ONNX and reports")
    parser.add_argument(
        "--select-mode",
        choices=["auto", "v3", "v5"],
        default="auto",
        help="Export best validation Macro-F1 variant ('auto') or force 'v3'/'v5'",
    )
    parser.add_argument(
        "--bump-max-class",
        type=int,
        default=3,
        choices=[1, 2, 3],
        help="Optional cap on 'bump' label severity (e.g., 2 prevents smooth bumps from labeling as Class 3)",
    )
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    larisa_path = os.path.join(args.data_dir, "larisa_07_10_2023.pkl")
    assert os.path.exists(larisa_path), f"Missing labeled dataset: {larisa_path}"

    print(f"Loading & filtering labeled dataset: {larisa_path}")
    larisa_df, _ = build_trip_dataframe(larisa_path, bump_max_class=args.bump_max_class)
    print(
        f"Moving windows (>= {STATIONARY_GATE_KMH} km/h): {len(larisa_df)} | "
        f"Class distribution: {larisa_df['ri_class'].value_counts().sort_index().to_dict()}"
    )

    train_df, val_df, test_df = chronological_block_split(larisa_df)
    print(f"Split sizes -> train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # Train & compare v3 ([1, 3]) vs v5 ([1, 5]) head-to-head
    models: dict[str, PavementClassifier] = {}
    ablation: dict[str, dict] = {}
    for mode in ("v3", "v5"):
        m, met = train_one_variant(mode, train_df, val_df, test_df, epochs=args.epochs)
        models[mode] = m
        ablation[mode] = met

    if args.select_mode == "auto":
        winner = "v5" if ablation["v5"]["val_macro_f1"] >= ablation["v3"]["val_macro_f1"] else "v3"
    else:
        winner = args.select_mode

    win_model = models[winner]
    win_cols = FEATURE_SETS[winner]
    print(f"\n>>> SELECTED MODEL VARIANT FOR EXPORT: {winner} ({win_cols})")

    onnx_path = os.path.join(args.out_dir, "PaveNet_Edge_Model.onnx")
    export_self_contained_onnx(win_model, onnx_path, in_features=len(win_cols))

    # Stress-test exported ONNX on both unlabeled Thessaloniki drives
    stress = stress_test_unlabeled_trips(onnx_path, args.data_dir, win_cols)

    # Save reproducible manifest for generate_golden.py and Android CONTRACTS.md handoff
    report = {
        "model_version": "v1.0",
        "selected_variant": winner,
        "feature_names": win_cols,
        "input_shape": [1, len(win_cols)],
        "output_shape": [1, 4],
        "bump_max_class": args.bump_max_class,
        "window_spec": {
            "sampling_rate_hz": 100.0,
            "window_size": WINDOW_SIZE,
            "stride": STRIDE,
            "v_ref_kmh": V_REF_KMH,
            "speed_floor_kmh": 1.0,
            "stationary_gate_kmh": STATIONARY_GATE_KMH,
        },
        "kf_spec": QuarterCarKalmanFilter().export_spec(),
        "dwt_spec": {
            "wavelet": "db4",
            "level": 1,
            "mode": "symmetric",
            "cA_length": 28,
            "cD_length": 28,
        },
        "ablation": ablation,
        "unseen_city_stress_test": stress,
    }

    report_path = os.path.join(args.out_dir, "training_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full training report & C++ spec to: {report_path}")


if __name__ == "__main__":
    main()