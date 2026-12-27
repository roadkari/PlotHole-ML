"""Dataset ingestion, dynamic gravity/bias removal, and ground-truth label alignment."""

from __future__ import annotations

import gc
import os
import numpy as np
import pandas as pd

from src.features import STATIONARY_GATE_KMH, resample_to_100hz, slice_waveform_windows

SEVERITY_TO_RI_CLASS = {
    "small_severity": 1,
    "middle_severity": 2,
    "high_severity": 3,
}


def load_trip_pkl(pkl_path: str) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Load one .pkl trip, drop camera, sync IMU+GPS, fix m/s->km/h, and resample to 100 Hz."""
    raw = pd.read_pickle(pkl_path)
    if "camera" in raw:
        del raw["camera"]
        gc.collect()

    df_imu = pd.DataFrame(
        {
            "time_abs": np.asarray(raw["imu"]["time"]["abs"], dtype=np.int64),
            "rel_time_s": np.asarray(raw["imu"]["time"]["rel"], dtype=np.float64),
            "accel_z": np.asarray(raw["imu"]["accel"]["z"], dtype=np.float64),
        }
    ).sort_values("time_abs")

    # Verified by 3-trip Haversine audit: raw gps['speed'] is in m/s -> multiply by 3.6
    df_gps = pd.DataFrame(
        {
            "time_abs": np.asarray(raw["gps"]["time"]["abs"], dtype=np.int64),
            "speed_kmh": np.asarray(raw["gps"]["speed"], dtype=np.float64) * 3.6,
            "lat": np.asarray(raw["gps"]["lat"], dtype=np.float64),
            "lon": np.asarray(raw["gps"]["lon"], dtype=np.float64),
        }
    ).sort_values("time_abs")

    merged = (
        pd.merge_asof(df_imu, df_gps, on="time_abs", direction="backward")
        .dropna()
        .reset_index(drop=True)
    )

    # Dynamic gravity + static MEMS bias removal (handles 9.807 on Larisa and 10.055 on Thessaloniki)
    z_vals = merged["accel_z"].to_numpy(dtype=np.float64)
    z_mean = float(np.mean(z_vals))
    if abs(z_mean) > 5.0:
        z_vals = z_vals - z_mean

    uniform_trip = resample_to_100hz(
        rel_time_s=merged["rel_time_s"].to_numpy(dtype=np.float64),
        accel_z=z_vals,
        speed_kmh=merged["speed_kmh"].to_numpy(dtype=np.float64),
        lat=merged["lat"].to_numpy(dtype=np.float64),
        lon=merged["lon"].to_numpy(dtype=np.float64),
    )

    labels_raw = raw.get("labels", [])
    labels_df = pd.DataFrame(labels_raw) if labels_raw else pd.DataFrame()

    del raw, df_imu, df_gps, merged
    gc.collect()
    return uniform_trip, labels_df


def assign_window_labels(
    meta_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    bump_policy: str = "keep",
) -> pd.DataFrame:
    """Assign ground-truth ri_class (0-3), raw_severity, and anomaly_type to each window.

    bump_policy:
      - 'keep': Choice 1 (keep original Larisa severity for bumps)
      - 'cap2': Choice 2A (cap bump labels at ri_class <= 2, never Red 3)
      - 'zero': Choice 2B (relabel all bumps to ri_class = 0 Smooth)
    """
    if bump_policy not in ("keep", "cap2", "zero"):
        raise ValueError(f"Unsupported bump_policy: {bump_policy}")

    df = meta_df.copy()
    if labels_df.empty:
        df["raw_severity"] = -1
        df["ri_class"] = -1
        df["anomaly_type"] = "unlabeled"
        return df

    valid = labels_df[labels_df["anomaly"] != "no_anomaly"].copy()
    valid["raw_severity"] = valid["severity"].map(SEVERITY_TO_RI_CLASS).fillna(0).astype(int)
    valid["ri_class"] = valid["raw_severity"].copy()

    is_bump = valid["anomaly"] == "bump"
    if bump_policy == "cap2":
        valid.loc[is_bump, "ri_class"] = np.minimum(valid.loc[is_bump, "ri_class"], 2)
    elif bump_policy == "zero":
        valid.loc[is_bump, "ri_class"] = 0

    ev_starts = valid["rel_t_start"].to_numpy(dtype=np.float64)
    ev_ends = valid["rel_t_end"].to_numpy(dtype=np.float64)
    ev_durs = np.maximum(ev_ends - ev_starts, 1e-6)
    # Require >=0.15s overlap for long anomalies, or >=50% overlap (min 0.05s) for sharp short hits
    ev_min_req = np.maximum(0.05, np.minimum(0.15, 0.5 * ev_durs))

    ev_raw_sev = valid["raw_severity"].to_numpy(dtype=np.int64)
    ev_classes = valid["ri_class"].to_numpy(dtype=np.int64)
    ev_types = valid["anomaly"].to_numpy(dtype=object)

    win_starts = df["t_start"].to_numpy(dtype=np.float64)
    win_ends = df["t_end"].to_numpy(dtype=np.float64)

    raw_sev_out = np.zeros(len(df), dtype=np.int64)
    ri_out = np.zeros(len(df), dtype=np.int64)
    type_out = np.full(len(df), "smooth", dtype=object)

    for i in range(len(df)):
        overlap = np.minimum(win_ends[i], ev_ends) - np.maximum(win_starts[i], ev_starts)
        hits = np.where(overlap >= ev_min_req)[0]
        if hits.size > 0:
            # Rank by policy class, then raw severity, then overlap duration
            best_idx = hits[np.lexsort((overlap[hits], ev_raw_sev[hits], ev_classes[hits]))[-1]]
            raw_sev_out[i] = ev_raw_sev[best_idx]
            ri_out[i] = ev_classes[best_idx]
            type_out[i] = ev_types[best_idx]

    df["raw_severity"] = raw_sev_out
    df["ri_class"] = ri_out
    df["anomaly_type"] = type_out
    return df


def build_trip_dataset(
    pkl_path: str,
    stationary_gate_kmh: float = STATIONARY_GATE_KMH,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Load one trip once into waveforms [N, 1, 50], speeds [N, 1], window metadata, and raw labels."""
    uniform_trip, labels_df = load_trip_pkl(pkl_path)
    X_wf, X_spd, meta_list = slice_waveform_windows(
        uniform_trip, stationary_gate_kmh=stationary_gate_kmh
    )
    meta_df = pd.DataFrame(meta_list)
    meta_df["trip"] = os.path.basename(pkl_path)
    return X_wf, X_spd, meta_df, labels_df