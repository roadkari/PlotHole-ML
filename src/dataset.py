"""Dataset ingestion, gravity/bias removal, and ground-truth label alignment."""

from __future__ import annotations

import gc
import os
import numpy as np
import pandas as pd

from src.features import (
    STATIONARY_GATE_KMH,
    filter_and_extract_windows,
    resample_to_100hz,
)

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

    # Verified by 3-trip Haversine audit: raw gps['speed'] is in m/s -> multiply by 3.6 for km/h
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
    windows_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    min_overlap_s: float = 0.05,
    bump_max_class: int = 3,
) -> pd.DataFrame:
    """Assign ground-truth ri_class (0-3) and dominant anomaly_type to each 0.50 s window."""
    df = windows_df.copy()
    if labels_df.empty:
        df["ri_class"] = -1
        df["anomaly_type"] = "unlabeled"
        return df

    valid_labels = labels_df[labels_df["anomaly"] != "no_anomaly"].copy()
    valid_labels["ri_class"] = valid_labels["severity"].map(SEVERITY_TO_RI_CLASS).fillna(0).astype(int)
    if bump_max_class < 3:
        is_bump = valid_labels["anomaly"] == "bump"
        valid_labels.loc[is_bump, "ri_class"] = np.minimum(
            valid_labels.loc[is_bump, "ri_class"], bump_max_class
        )

    ev_starts = valid_labels["rel_t_start"].to_numpy(dtype=np.float64)
    ev_ends = valid_labels["rel_t_end"].to_numpy(dtype=np.float64)
    ev_classes = valid_labels["ri_class"].to_numpy(dtype=np.int64)
    ev_types = valid_labels["anomaly"].to_numpy(dtype=object)

    win_starts = df["t_start"].to_numpy(dtype=np.float64)
    win_ends = df["t_end"].to_numpy(dtype=np.float64)

    ri_out = np.zeros(len(df), dtype=np.int64)
    type_out = np.full(len(df), "smooth", dtype=object)

    for i in range(len(df)):
        overlap = np.minimum(win_ends[i], ev_ends) - np.maximum(win_starts[i], ev_starts)
        hits = np.where(overlap >= min_overlap_s)[0]
        if hits.size > 0:
            # Pick highest severity among overlapping events (tie-break by largest overlap)
            best_idx = hits[np.lexsort((overlap[hits], ev_classes[hits]))[-1]]
            ri_out[i] = ev_classes[best_idx]
            type_out[i] = ev_types[best_idx]

    df["ri_class"] = ri_out
    df["anomaly_type"] = type_out
    return df


def build_trip_dataframe(
    pkl_path: str,
    stationary_gate_kmh: float = STATIONARY_GATE_KMH,
    bump_max_class: int = 3,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """End-to-end trip loader returning labeled feature DataFrame + uniform 100 Hz arrays."""
    uniform_trip, labels_df = load_trip_pkl(pkl_path)
    _, windows = filter_and_extract_windows(
        uniform_trip, stationary_gate_kmh=stationary_gate_kmh
    )
    windows_df = pd.DataFrame(windows)
    windows_df["trip"] = os.path.basename(pkl_path)
    labeled_df = assign_window_labels(
        windows_df, labels_df, bump_max_class=bump_max_class
    )
    return labeled_df, uniform_trip