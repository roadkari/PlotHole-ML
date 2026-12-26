"""Read-only audit of all .pkl road quality trips in a directory."""

from __future__ import annotations

import argparse
import gc
import glob
import os
import numpy as np
import pandas as pd


def infer_time_scale(t_arr: np.ndarray) -> tuple[np.ndarray, str]:
    t = np.asarray(t_arr, dtype=np.float64)
    mag = np.nanmedian(np.abs(t))
    if mag > 1e16:
        return t * 1e-9, "ns"
    if mag > 1e13:
        return t * 1e-6, "us"
    if mag > 1e11:
        return t * 1e-3, "ms"
    return t, "s"


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit PlotHole .pkl telemetry datasets.")
    parser.add_argument("--data-dir", required=True, help="Directory containing *.pkl trip files")
    args = parser.parse_args()

    pkl_files = sorted(glob.glob(os.path.join(args.data_dir, "*.pkl")))
    assert pkl_files, f"No .pkl files found in {args.data_dir}"

    rows = []
    for fp in pkl_files:
        fname = os.path.basename(fp)
        data = pd.read_pickle(fp)
        if "camera" in data:
            del data["camera"]
            gc.collect()

        imu_t, _ = infer_time_scale(data["imu"]["time"]["abs"])
        gps_t, _ = infer_time_scale(data["gps"]["time"]["abs"])
        az = np.asarray(data["imu"]["accel"]["z"], dtype=np.float64)
        lat = np.asarray(data["gps"]["lat"], dtype=np.float64)
        lon = np.asarray(data["gps"]["lon"], dtype=np.float64)
        spd = np.asarray(data["gps"]["speed"], dtype=np.float64)

        dt_gps = np.diff(gps_t)
        valid = (dt_gps > 0.05) & (dt_gps < 5.0)
        hav_mps = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])[valid] / dt_gps[valid]
        rep_mid = 0.5 * (spd[:-1][valid] + spd[1:][valid])
        moving = hav_mps > 3.0
        ratio = float(np.median(rep_mid[moving] / hav_mps[moving])) if moving.sum() > 10 else np.nan
        unit = "m/s" if 0.8 <= ratio <= 1.25 else ("km/h" if 3.0 <= ratio <= 4.2 else "UNKNOWN")

        rows.append(
            {
                "file": fname,
                "imu_n": len(imu_t),
                "dur_min": round((imu_t.max() - imu_t.min()) / 60.0, 1),
                "accel_z_mean": round(float(np.mean(az)), 4),
                "speed_unit": unit,
                "labels_n": len(data.get("labels", [])),
            }
        )
        del data
        gc.collect()

    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()