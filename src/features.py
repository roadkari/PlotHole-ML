"""Uniform 100 Hz resampling and 50-sample waveform windowing for PaveNet 1D-CNN."""

from __future__ import annotations

import numpy as np

TARGET_FS_HZ = 100.0
DT = 1.0 / TARGET_FS_HZ      # 0.01 s (10 ms)
WINDOW_SIZE = 50             # 0.50 s at 100 Hz
STRIDE = 25                  # 50% overlap -> 4.0 Hz cadence
STATIONARY_GATE_KMH = 5.0    # Matches Android v1.3.0 red-light guard


def resample_to_100hz(
    rel_time_s: np.ndarray,
    accel_z: np.ndarray,
    speed_kmh: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> dict[str, np.ndarray]:
    """Interpolate jittery IMU + synced GPS onto an exact monotonic 100 Hz grid."""
    t_raw = np.asarray(rel_time_s, dtype=np.float64)
    order = np.argsort(t_raw)
    t_raw = t_raw[order]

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


def slice_waveform_windows(
    uniform_trip: dict[str, np.ndarray],
    stationary_gate_kmh: float = STATIONARY_GATE_KMH,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Slice moving 50-sample (0.50 s) vertical acceleration waveforms and speeds."""
    t_grid = uniform_trip["rel_time_s"]
    z_grid = uniform_trip["accel_z"]
    v_grid = uniform_trip["speed_kmh"]
    n_total = len(z_grid)

    waveforms: list[np.ndarray] = []
    speeds: list[float] = []
    meta: list[dict] = []

    for start in range(0, n_total - WINDOW_SIZE + 1, STRIDE):
        end = start + WINDOW_SIZE
        speed_kmh = float(v_grid[end - 1])
        if speed_kmh < stationary_gate_kmh:
            continue

        wf = z_grid[start:end].astype(np.float32)
        waveforms.append(wf)
        speeds.append(speed_kmh)
        meta.append(
            {
                "start_idx": start,
                "end_idx": end,
                "t_start": float(t_grid[start]),
                "t_end": float(t_grid[end - 1]),
                "speed_kmh": speed_kmh,
                "raw_z_mean": float(np.mean(wf)),
                "raw_z_var": float(np.var(wf)),
            }
        )

    X_wf = np.stack(waveforms, axis=0)[:, np.newaxis, :]  # [N, 1, 50]
    X_spd = np.asarray(speeds, dtype=np.float32)[:, np.newaxis]  # [N, 1]
    return X_wf, X_spd, meta