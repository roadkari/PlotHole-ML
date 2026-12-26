"""Uniform 100 Hz resampling, DWT feature extraction, and velocity normalization."""

from __future__ import annotations

import numpy as np
import pywt
from scipy.stats import entropy as scipy_entropy

from src.physics import DT, QuarterCarKalmanFilter

WINDOW_SIZE = 50        # 0.50 s at 100 Hz
STRIDE = 25             # 50% overlap -> 4.0 Hz cadence
V_REF_KMH = 50.0        # Reference speed for amplitude scaling
SPEED_FLOOR_KMH = 1.0   # Divisor floor matching C++ std::max(speed_kmh, 1.0f)
STATIONARY_GATE_KMH = 5.0  # Skip stationary windows (matches Android v1.3.0 red-light guard)

FEATURE_SETS = {
    "v3": ["norm_rms", "norm_variance", "entropy"],
    "v5": [
        "norm_rms",
        "norm_variance",
        "entropy",
        "low_high_ratio",
        "polarity_asymmetry",
    ],
}


def resample_to_100hz(
    rel_time_s: np.ndarray,
    accel_z: np.ndarray,
    speed_kmh: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> dict[str, np.ndarray]:
    """Interpolate jittery IMU + synced GPS onto an exact monotonic 100 Hz (10 ms) grid."""
    t_raw = np.asarray(rel_time_s, dtype=np.float64)
    order = np.argsort(t_raw)
    t_raw = t_raw[order]

    # Deduplicate identical timestamps before interpolation
    t_unique, uniq_idx = np.unique(t_raw, return_index=True)
    z_raw = np.asarray(accel_z, dtype=np.float64)[order][uniq_idx]
    v_raw = np.asarray(speed_kmh, dtype=np.float64)[order][uniq_idx]
    lat_raw = np.asarray(lat, dtype=np.float64)[order][uniq_idx]
    lon_raw = np.asarray(lon, dtype=np.float64)[order][uniq_idx]

    n_steps = int(np.floor((t_unique[-1] - t_unique[0]) / DT)) + 1
    t_grid = t_unique[0] + np.arange(n_steps, dtype=np.float64) * DT

    return {
        "rel_time_s": t_grid,
        "accel_z": np.interp(t_grid, t_unique, z_raw),
        "speed_kmh": np.interp(t_grid, t_unique, v_raw),
        "lat": np.interp(t_grid, t_unique, lat_raw),
        "lon": np.interp(t_grid, t_unique, lon_raw),
    }


def extract_window_features_from_residuals(
    residuals_50: np.ndarray,
    speed_kmh: float,
) -> dict[str, float]:
    """Compute all 5 candidate physics features from a 50-sample KF residual window."""
    res = np.asarray(residuals_50, dtype=np.float64)
    if res.shape != (WINDOW_SIZE,):
        raise ValueError(f"Expected residual window of length {WINDOW_SIZE}, got {res.shape}")

    # Single-level Daubechies-4 DWT (symmetric padding -> 28 cA and 28 cD coefficients)
    cA, cD = pywt.dwt(res, "db4", mode="symmetric")

    rms_d = float(np.sqrt(np.mean(cD ** 2)))
    rms_a = float(np.sqrt(np.mean(cA ** 2)))
    var_d = float(np.var(cD))

    energy = cD ** 2
    norm_energy = energy / (float(np.sum(energy)) + 1e-9)
    ent_val = float(scipy_entropy(norm_energy))

    # Velocity normalization to 50 km/h reference
    norm_scalar = V_REF_KMH / max(float(speed_kmh), SPEED_FLOOR_KMH)
    norm_rms = rms_d * norm_scalar
    norm_variance = var_d * (norm_scalar ** 2)

    # Scale-invariant shape features for speed-bump vs. pothole separation:
    # 1) low_high_ratio: bumps carry stronger low-freq cA energy; sharp potholes spike cD
    low_high_ratio = rms_a / (rms_d + 1e-6)
    # 2) polarity_asymmetry: >0 upward heave (speed bump), <0 downward wheel drop (pothole/manhole)
    max_abs = float(np.max(np.abs(res)))
    polarity_asymmetry = float((np.max(res) + np.min(res)) / (max_abs + 1e-6))

    return {
        "norm_rms": norm_rms,
        "norm_variance": norm_variance,
        "entropy": ent_val,
        "low_high_ratio": low_high_ratio,
        "polarity_asymmetry": polarity_asymmetry,
    }


def filter_and_extract_windows(
    uniform_trip: dict[str, np.ndarray],
    stationary_gate_kmh: float = STATIONARY_GATE_KMH,
) -> tuple[np.ndarray, list[dict]]:
    """Run continuous 100 Hz KF once, then slice 50-sample / 25-stride windows."""
    kf = QuarterCarKalmanFilter()
    residuals_all = kf.filter_stream(uniform_trip["accel_z"])

    t_grid = uniform_trip["rel_time_s"]
    v_grid = uniform_trip["speed_kmh"]
    z_grid = uniform_trip["accel_z"]
    n_total = len(residuals_all)

    windows: list[dict] = []
    for start in range(0, n_total - WINDOW_SIZE + 1, STRIDE):
        end = start + WINDOW_SIZE
        speed_kmh = float(v_grid[end - 1])
        if speed_kmh < stationary_gate_kmh:
            continue

        feats = extract_window_features_from_residuals(residuals_all[start:end], speed_kmh)
        windows.append(
            {
                "start_idx": start,
                "end_idx": end,
                "t_start": float(t_grid[start]),
                "t_end": float(t_grid[end - 1]),
                "speed_kmh": speed_kmh,
                "raw_z_mean": float(np.mean(z_grid[start:end])),
                "raw_z_var": float(np.var(z_grid[start:end])),
                **feats,
            }
        )

    return residuals_all, windows