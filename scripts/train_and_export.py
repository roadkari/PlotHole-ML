"""Benchmark Choice 1 vs Choice 2 (5-fold contiguous block CV) for PaveNet 1D-CNN & export ONNX."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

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

from src.dataset import assign_window_labels, build_trip_dataset
from src.features import STATIONARY_GATE_KMH, STRIDE, TARGET_FS_HZ, WINDOW_SIZE
from src.model import PaveNet1DCNN

CHOICES = {
    "choice1_strict_severity": "keep",
    "choice2a_cap_bumps_at_2": "cap2",
    "choice2b_suppress_bumps": "zero",
}


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_contiguous_folds(
    n_samples: int,
    n_folds: int = 5,
    gap_windows: int = 4,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chronological block CV with guard gaps so 50%-overlapping windows never leak."""
    bounds = np.linspace(0, n_samples, n_folds + 1, dtype=int)
    folds = []
    for k in range(n_folds):
        val_start, val_end = int(bounds[k]), int(bounds[k + 1])
        val_idx = np.arange(val_start, val_end)
        left_end = max(0, val_start - gap_windows)
        right_start = min(n_samples, val_end + gap_windows)
        train_idx = np.concatenate([np.arange(0, left_end), np.arange(right_start, n_samples)])
        folds.append((train_idx, val_idx))
    return folds


def augment_waveforms(wf: torch.Tensor) -> torch.Tensor:
    """Physics-safe augmentation: small shift, mild positive scale, tiny noise (never flips sign)."""
    B = wf.shape[0]
    out = wf.clone()
    shifts = torch.randint(-3, 4, (B,), device=wf.device)
    for s in (-3, -2, -1, 1, 2, 3):
        mask = shifts == s
        if mask.any():
            sub = out[mask]
            if s > 0:
                pad = sub[:, :, :1].expand(-1, -1, s)
                out[mask] = torch.cat([pad, sub[:, :, :-s]], dim=2)
            else:
                k = -s
                pad = sub[:, :, -1:].expand(-1, -1, k)
                out[mask] = torch.cat([sub[:, :, k:], pad], dim=2)

    scale = 0.90 + 0.20 * torch.rand((B, 1, 1), device=wf.device)
    noise = torch.randn_like(out) * 0.03
    return out * scale + noise


def compute_class_weights(y_train: np.ndarray, power: float = 0.65) -> np.ndarray:
    counts = np.bincount(y_train, minlength=4).astype(np.float64)
    raw = np.where(counts > 0, len(y_train) / (4.0 * np.maximum(counts, 1.0)), 1.0)
    weights = np.power(raw, power)
    return weights / weights.mean()


def fit_single_model(
    X_wf_tr: np.ndarray,
    X_spd_tr: np.ndarray,
    y_tr: np.ndarray,
    X_wf_va: np.ndarray | None,
    X_spd_va: np.ndarray | None,
    y_va: np.ndarray | None,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> tuple[PaveNet1DCNN, int, float]:
    set_seed(seed)
    model = PaveNet1DCNN(window_size=WINDOW_SIZE, num_classes=4).to(device)
    model.set_norm_stats(
        wf_mean=float(X_wf_tr.mean()),
        wf_scale=float(X_wf_tr.std()),
        speed_mean=float(X_spd_tr.mean()),
        speed_scale=float(X_spd_tr.std()),
    )

    weights = compute_class_weights(y_tr, power=0.65)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    wf_tr_t = torch.tensor(X_wf_tr, dtype=torch.float32, device=device)
    spd_tr_t = torch.tensor(X_spd_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)

    has_val = X_wf_va is not None and y_va is not None
    if has_val:
        wf_va_t = torch.tensor(X_wf_va, dtype=torch.float32, device=device)
        spd_va_t = torch.tensor(X_spd_va, dtype=torch.float32, device=device)

    best_f1 = -1.0
    best_epoch = epochs
    best_state = None
    n_tr = len(y_tr)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            wf_b = augment_waveforms(wf_tr_t[idx])
            spd_b = spd_tr_t[idx]
            y_b = y_tr_t[idx]

            optimizer.zero_grad()
            loss = criterion(model(wf_b, spd_b), y_b)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if has_val:
            model.eval()
            with torch.no_grad():
                preds = torch.argmax(model(wf_va_t, spd_va_t), dim=1).cpu().numpy()
            val_f1 = float(f1_score(y_va, preds, average="macro", zero_division=0))
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if has_val and best_state is not None:
        model.load_state_dict(best_state)

    model.cpu().eval()
    return model, best_epoch, best_f1


def predict_numpy(model: PaveNet1DCNN, X_wf: np.ndarray, X_spd: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.tensor(X_wf, dtype=torch.float32),
            torch.tensor(X_spd, dtype=torch.float32),
        ).numpy()
    return logits


def evaluate_choice_cv(
    choice_name: str,
    bump_policy: str,
    X_wf: np.ndarray,
    X_spd: np.ndarray,
    meta_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> tuple[PaveNet1DCNN, dict]:
    labeled_df = assign_window_labels(meta_df, labels_df, bump_policy=bump_policy)
    y_all = labeled_df["ri_class"].to_numpy(dtype=np.int64)
    raw_sev_all = labeled_df["raw_severity"].to_numpy(dtype=np.int64)
    anom_all = labeled_df["anomaly_type"].to_numpy(dtype=object)

    oof_preds = np.full(len(y_all), -1, dtype=np.int64)
    fold_f1s: list[float] = []
    best_epochs: list[int] = []

    print(f"\n{'=' * 72}")
    print(f"BENCHMARK: {choice_name} (bump_policy='{bump_policy}')")
    print(f"Class counts: {pd.Series(y_all).value_counts().sort_index().to_dict()}")

    for k, (tr_idx, va_idx) in enumerate(folds):
        fold_model, best_ep, val_f1 = fit_single_model(
            X_wf[tr_idx], X_spd[tr_idx], y_all[tr_idx],
            X_wf[va_idx], X_spd[va_idx], y_all[va_idx],
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=42 + k, device=device,
        )
        logits_va = predict_numpy(fold_model, X_wf[va_idx], X_spd[va_idx])
        oof_preds[va_idx] = np.argmax(logits_va, axis=1)
        fold_f1s.append(val_f1)
        best_epochs.append(best_ep)
        print(f"  Fold {k + 1}/{len(folds)} | best_epoch={best_ep:2d} | val_macro_f1={val_f1:.4f}")

    oof_macro_f1 = float(f1_score(y_all, oof_preds, average="macro", zero_division=0))
    cm = confusion_matrix(y_all, oof_preds, labels=[0, 1, 2, 3]).tolist()

    # Key PlotHole product metrics on Out-Of-Fold predictions:
    # 1) Structural defect recall: real depressions & manholes with raw severity >= 2 (Rough/Severe)
    is_struct_hi = np.isin(anom_all, ["depression", "manhole"]) & (raw_sev_all >= 2)
    struct_recall_ge2 = float(np.mean(oof_preds[is_struct_hi] >= 2)) if is_struct_hi.any() else 0.0
    is_struct_3 = np.isin(anom_all, ["depression", "manhole"]) & (raw_sev_all == 3)
    struct_recall_3 = float(np.mean(oof_preds[is_struct_3] == 3)) if is_struct_3.any() else 0.0

    # 2) Speed bump false-alarm rates
    is_bump = anom_all == "bump"
    bump_red_pct = float(100.0 * np.mean(oof_preds[is_bump] == 3)) if is_bump.any() else 0.0
    bump_ge2_pct = float(100.0 * np.mean(oof_preds[is_bump] >= 2)) if is_bump.any() else 0.0

    # 3) Smooth road false-alarm rate
    is_smooth = anom_all == "smooth"
    smooth_ge2_pct = float(100.0 * np.mean(oof_preds[is_smooth] >= 2)) if is_smooth.any() else 0.0

    print(f"\n5-Fold OOF Macro-F1: {oof_macro_f1:.4f} (fold mean={np.mean(fold_f1s):.4f} +/- {np.std(fold_f1s):.4f})")
    print(f"Structural Pothole/Manhole (sev>=2, n={int(is_struct_hi.sum())}) caught as >=2: {100*struct_recall_ge2:.1f}%")
    print(f"Severe Pothole/Manhole     (sev==3, n={int(is_struct_3.sum())}) caught as  3: {100*struct_recall_3:.1f}%")
    print(f"Speed Bump (n={int(is_bump.sum())}) predicted as Red(3): {bump_red_pct:.1f}% | as >=2: {bump_ge2_pct:.1f}%")
    print(f"Smooth Road (n={int(is_smooth.sum())}) false alarm >=2: {smooth_ge2_pct:.2f}%")
    print("\nOOF Classification Report:")
    print(classification_report(y_all, oof_preds, labels=[0, 1, 2, 3], digits=3, zero_division=0))
    print("OOF Confusion Matrix (rows=true 0..3, cols=pred 0..3):")
    print(np.array(cm))

    anom_table = pd.crosstab(pd.Series(anom_all, name="anomaly_type"), pd.Series(oof_preds, name="pred_class"), margins=True)
    print("\nOOF Predictions by Anomaly Type:")
    print(anom_table)

    # Train final full-Larisa model for this choice using median best epoch from 5-fold CV
    final_epochs = max(15, int(round(float(np.median(best_epochs)))))
    final_model, _, _ = fit_single_model(
        X_wf, X_spd, y_all,
        None, None, None,
        epochs=final_epochs, batch_size=batch_size, lr=lr,
        seed=100, device=device,
    )

    metrics = {
        "choice": choice_name,
        "bump_policy": bump_policy,
        "oof_macro_f1": round(oof_macro_f1, 4),
        "fold_macro_f1s": [round(float(v), 4) for v in fold_f1s],
        "median_best_epoch": final_epochs,
        "struct_pothole_manhole_recall_ge2_pct": round(100.0 * struct_recall_ge2, 2),
        "struct_pothole_manhole_recall_3_pct": round(100.0 * struct_recall_3, 2),
        "bump_red_pct": round(bump_red_pct, 2),
        "bump_ge2_pct": round(bump_ge2_pct, 2),
        "smooth_false_ge2_pct": round(smooth_ge2_pct, 2),
        "oof_confusion_matrix": cm,
        "oof_anomaly_breakdown": pd.crosstab(
            pd.Series(anom_all), pd.Series(oof_preds)
        ).to_dict(orient="index"),
    }
    return final_model, metrics


def export_self_contained_onnx(model: PaveNet1DCNN, onnx_path: str) -> None:
    """Export opset 18 ONNX with dynamic batch size and verify batch=1 & batch=4 parity in ORT."""
    model.cpu().eval()
    # Use batch=2 for export so torch.export does not specialize batch_size to constant 1
    dummy_wf = torch.zeros((2, 1, WINDOW_SIZE), dtype=torch.float32)
    dummy_spd = torch.full((2, 1), 40.0, dtype=torch.float32)

    try:
        batch_dim = torch.export.Dim("batch_size", min=1, max=65536)
        torch.onnx.export(
            model,
            (dummy_wf, dummy_spd),
            onnx_path,
            export_params=True,
            opset_version=18,
            input_names=["waveform", "speed_kmh"],
            output_names=["ri_class_scores"],
            dynamic_shapes={"waveform": {0: batch_dim}, "speed_kmh": {0: batch_dim}},
        )
    except (TypeError, AttributeError):
        torch.onnx.export(
            model,
            (dummy_wf, dummy_spd),
            onnx_path,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=["waveform", "speed_kmh"],
            output_names=["ri_class_scores"],
            dynamic_axes={
                "waveform": {0: "batch_size"},
                "speed_kmh": {0: "batch_size"},
                "ri_class_scores": {0: "batch_size"},
            },
        )

    proto = onnx.load(onnx_path, load_external_data=True)
    onnx.save_model(proto, onnx_path, save_as_external_data=False)
    sidecar = onnx_path + ".data"
    if os.path.exists(sidecar):
        os.remove(sidecar)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_names = [inp.name for inp in sess.get_inputs()]
    out_name = sess.get_outputs()[0].name
    rng = np.random.default_rng(7)

    for b in (1, 4):
        wf_p = rng.normal(0.0, 0.8, size=(b, 1, WINDOW_SIZE)).astype(np.float32)
        spd_p = rng.uniform(10.0, 70.0, size=(b, 1)).astype(np.float32)
        ort_out = sess.run([out_name], {in_names[0]: wf_p, in_names[1]: spd_p})[0]
        pt_out = predict_numpy(model, wf_p, spd_p)
        diff = float(np.max(np.abs(ort_out - pt_out)))
        assert ort_out.shape == (b, 4) and ort_out.dtype == np.float32
        assert diff < 1e-5, f"PyTorch vs ORT mismatch (batch={b}): {diff}"

    size_kb = os.path.getsize(onnx_path) / 1024.0
    print(
        f"\n[OK] Exported {onnx_path} ({size_kb:.2f} KB, opset 18) | "
        f"inputs={in_names} -> output='{out_name}' | batch=1 & batch=4 parity verified."
    )


def stress_test_unlabeled_trips(
    models_by_choice: dict[str, PaveNet1DCNN],
    data_dir: str,
) -> dict:
    """Run all benchmarked choices on both unseen Thessaloniki drives (loaded once each)."""
    results: dict[str, dict] = {name: {} for name in models_by_choice}

    for fp in sorted(glob.glob(os.path.join(data_dir, "thessaloniki_*.pkl"))):
        fname = os.path.basename(fp)
        print(f"\nStress-testing unseen city trip: {fname} ...")
        X_wf, X_spd, _, _ = build_trip_dataset(fp)
        for name, model in models_by_choice.items():
            logits = predict_numpy(model, X_wf, X_spd)
            preds = np.argmax(logits, axis=1)
            counts = np.bincount(preds, minlength=4)
            pcts = (100.0 * counts / max(len(preds), 1)).round(2)
            results[name][fname] = {
                "windows": int(len(preds)),
                "class_pct": pcts.tolist(),
                "max_abs_logit": round(float(np.max(np.abs(logits))), 3),
            }
            print(
                f"  [{name:23s}] {fname}: Class % [0,1,2,3] = {pcts.tolist()} "
                f"| max|logit| = {results[name][fname]['max_abs_logit']}"
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Choice 1 vs Choice 2 with PaveNet 1D-CNN.")
    parser.add_argument("--data-dir", required=True, help="Directory containing .pkl trips")
    parser.add_argument("--out-dir", default="outputs/v1.0-cnn", help="Output directory")
    parser.add_argument(
        "--export-choice",
        choices=list(CHOICES.keys()),
        default="choice1_strict_severity",
        help="Which choice to export as PaveNet_Edge_Model.onnx",
    )
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    larisa_path = os.path.join(args.data_dir, "larisa_07_10_2023.pkl")
    assert os.path.exists(larisa_path), f"Missing labeled dataset: {larisa_path}"

    print(f"Loading 100 Hz waveforms once from: {larisa_path}")
    X_wf, X_spd, meta_df, labels_df = build_trip_dataset(larisa_path)
    print(f"Total moving windows (>= {STATIONARY_GATE_KMH} km/h): {len(meta_df)} | waveform shape={X_wf.shape}")

    folds = make_contiguous_folds(len(meta_df), n_folds=5, gap_windows=4)

    models_by_choice: dict[str, PaveNet1DCNN] = {}
    benchmark_metrics: dict[str, dict] = {}
    for choice_name, policy in CHOICES.items():
        m, met = evaluate_choice_cv(
            choice_name, policy, X_wf, X_spd, meta_df, labels_df,
            folds=folds, epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, device=device,
        )
        models_by_choice[choice_name] = m
        benchmark_metrics[choice_name] = met

    stress = stress_test_unlabeled_trips(models_by_choice, args.data_dir)

    # Compact side-by-side decision table
    print("\n" + "#" * 78)
    print("SIDE-BY-SIDE BENCHMARK SUMMARY (5-FOLD CONTIGUOUS BLOCK CV)")
    print("#" * 78)
    rows = []
    for name, met in benchmark_metrics.items():
        t1 = stress[name].get("thessaloniki_01_10_2023.pkl", {}).get("class_pct", [0, 0, 0, 0])
        t2 = stress[name].get("thessaloniki_19_11_2023.pkl", {}).get("class_pct", [0, 0, 0, 0])
        rows.append(
            {
                "choice": name,
                "oof_F1": met["oof_macro_f1"],
                "pothole_ge2%": met["struct_pothole_manhole_recall_ge2_pct"],
                "pothole_3%": met["struct_pothole_manhole_recall_3_pct"],
                "bump_red%": met["bump_red_pct"],
                "smooth_fp%": met["smooth_false_ge2_pct"],
                "thess1_C3%": t1[3],
                "thess2_C3%": t2[3],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    # Export selected choice
    export_model = models_by_choice[args.export_choice]
    onnx_path = os.path.join(args.out_dir, "PaveNet_Edge_Model.onnx")
    export_self_contained_onnx(export_model, onnx_path)

    report = {
        "model_version": "v1.0-cnn",
        "architecture": "PaveNet1DCNN",
        "trainable_params": int(sum(p.numel() for p in export_model.parameters())),
        "exported_choice": args.export_choice,
        "inputs": {
            "waveform": {"shape": ["batch_size", 1, WINDOW_SIZE], "dtype": "float32", "units": "m/s^2 gravity-free vertical"},
            "speed_kmh": {"shape": ["batch_size", 1], "dtype": "float32", "units": "km/h"},
        },
        "output": {
            "ri_class_scores": {"shape": ["batch_size", 4], "dtype": "float32", "type": "raw_logits"},
        },
        "embedded_norm_stats": export_model.export_norm_stats(),
        "window_spec": {
            "sampling_rate_hz": TARGET_FS_HZ,
            "window_size": WINDOW_SIZE,
            "stride": STRIDE,
            "stationary_gate_kmh": STATIONARY_GATE_KMH,
        },
        "benchmark_5fold_cv": benchmark_metrics,
        "unseen_city_stress_test": stress,
    }
    report_path = os.path.join(args.out_dir, "training_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved benchmark report to: {report_path}")


if __name__ == "__main__":
    main()