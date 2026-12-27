"""Generate 5 real golden parity test vectors from PaveNet 1D-CNN ONNX for Android tests."""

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

from src.dataset import build_trip_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 5 real golden parity vectors for Android.")
    parser.add_argument("--data-dir", required=True, help="Directory containing larisa_07_10_2023.pkl")
    parser.add_argument("--out-dir", default="outputs/v1.0-cnn", help="Directory containing ONNX & training_report.json")
    args = parser.parse_args()

    report_path = os.path.join(args.out_dir, "training_report.json")
    onnx_path = os.path.join(args.out_dir, "PaveNet_Edge_Model.onnx")
    larisa_path = os.path.join(args.data_dir, "larisa_07_10_2023.pkl")

    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_wf = sess.get_inputs()[0].name
    in_spd = sess.get_inputs()[1].name
    out_name = sess.get_outputs()[0].name

    X_wf, X_spd, _, _ = build_trip_dataset(larisa_path)

    buckets = {0: None, 1: None, 2: None, 3: None}
    low_speed_edge = None

    for i in range(len(X_wf)):
        wf_1 = X_wf[i : i + 1]        # [1, 1, 50] Float32
        spd_1 = X_spd[i : i + 1]      # [1, 1] Float32
        speed_val = float(spd_1[0, 0])

        logits = sess.run([out_name], {in_wf: wf_1, in_spd: spd_1})[0][0]
        ri_class = int(np.argmax(logits))

        vec = {
            "speed_kmh": round(speed_val, 4),
            "waveform_z_50": [round(float(v), 6) for v in wf_1[0, 0]],
            "expected_logits": [float(v) for v in logits],
            "expected_ri_class": ri_class,
        }

        if speed_val >= 20.0 and buckets[ri_class] is None:
            buckets[ri_class] = vec
        elif 5.0 <= speed_val <= 15.0 and ri_class in (1, 2, 3) and low_speed_edge is None:
            low_speed_edge = vec

        if all(v is not None for v in buckets.values()) and low_speed_edge is not None:
            break

    vectors = [{"name": f"class_{k}", **v} for k, v in buckets.items() if v is not None]
    if low_speed_edge is not None:
        vectors.append({"name": "low_speed_edge_case", **low_speed_edge})

    payload = {
        "model_file": "PaveNet_Edge_Model.onnx",
        "model_version": report["model_version"],
        "exported_choice": report["exported_choice"],
        "input_names": [in_wf, in_spd],
        "output_name": out_name,
        "window_spec": report["window_spec"],
        "vectors": vectors,
    }

    out_path = os.path.join(args.out_dir, "golden_parity_vectors.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[OK] Wrote {len(vectors)} real golden vectors ({[v['name'] for v in vectors]}) to {out_path}")


if __name__ == "__main__":
    main()