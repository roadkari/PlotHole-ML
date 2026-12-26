"""Generate 5 real golden parity test vectors from v1.0 ONNX for Android C++ unit tests."""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import onnxruntime as ort

from src.dataset import load_trip_pkl
from src.features import (
    FEATURE_SETS,
    STATIONARY_GATE_KMH,
    STRIDE,
    WINDOW_SIZE,
    extract_window_features_from_residuals,
)
from src.physics import QuarterCarKalmanFilter


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 5 real golden parity vectors for Android C++.")
    parser.add_argument("--data-dir", required=True, help="Directory containing larisa_07_10_2023.pkl")
    parser.add_argument("--out-dir", default="outputs/v1.0", help="Directory containing v1.0 ONNX & training_report.json")
    args = parser.parse_args()

    report_path = os.path.join(args.out_dir, "training_report.json")
    onnx_path = os.path.join(args.out_dir, "PaveNet_Edge_Model.onnx")
    larisa_path = os.path.join(args.data_dir, "larisa_07_10_2023.pkl")

    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    variant = report["selected_variant"]
    feat_cols = FEATURE_SETS[variant]

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    print(f"Loading real 100 Hz Larisa telemetry for {variant} ({feat_cols})...")
    uniform_trip, _ = load_trip_pkl(larisa_path)
    z_grid = uniform_trip["accel_z"]
    v_grid = uniform_trip["speed_kmh"]

    # Step KF continuously and capture 5 real windows (cold-start verified per standalone test)
    buckets = {0: None, 1: None, 2: None, 3: None}
    low_speed_edge = None

    for start in range(0, len(z_grid) - WINDOW_SIZE + 1, STRIDE):
        end = start + WINDOW_SIZE
        speed_kmh = float(v_grid[end - 1])
        if speed_kmh < STATIONARY_GATE_KMH:
            continue

        raw_z_50 = z_grid[start:end].astype(np.float32)

        # Cold-start KF on this 50-sample window makes every unit test completely standalone in C++
        kf = QuarterCarKalmanFilter()
        residuals_50 = kf.filter_stream(raw_z_50)
        feats_dict = extract_window_features_from_residuals(residuals_50, speed_kmh)

        x = np.array([[feats_dict[c] for c in feat_cols]], dtype=np.float32)
        logits = sess.run([out_name], {in_name: x})[0][0]
        ri_class = int(np.argmax(logits))

        vec = {
            "kf_mode": "cold_start_reset_before_window",
            "speed_kmh": round(speed_kmh, 4),
            "raw_z_50": [round(float(v), 6) for v in raw_z_50],
            "expected_residuals_50_first5": [round(float(v), 6) for v in residuals_50[:5]],
            "expected_features": {c: float(feats_dict[c]) for c in feat_cols},
            "expected_logits": [float(v) for v in logits],
            "expected_ri_class": ri_class,
        }

        if speed_kmh >= 20.0 and buckets[ri_class] is None:
            buckets[ri_class] = vec
        elif 5.0 <= speed_kmh <= 15.0 and ri_class in (1, 2, 3) and low_speed_edge is None:
            low_speed_edge = vec

        if all(v is not None for v in buckets.values()) and low_speed_edge is not None:
            break

    vectors = [{"name": f"class_{k}", **v} for k, v in buckets.items() if v is not None]
    if low_speed_edge is not None:
        vectors.append({"name": "low_speed_edge_case", **low_speed_edge})

    payload = {
        "model_file": "PaveNet_Edge_Model.onnx",
        "model_version": "v1.0",
        "selected_variant": variant,
        "input_name": in_name,
        "output_name": out_name,
        "feature_order": feat_cols,
        "kf_spec": report["kf_spec"],
        "dwt_spec": report["dwt_spec"],
        "vectors": vectors,
    }

    out_path = os.path.join(args.out_dir, "golden_parity_vectors.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    found = [v["name"] for v in vectors]
    print(f"[OK] Wrote {len(vectors)} real golden vectors ({found}) to {out_path}")


if __name__ == "__main__":
    main()