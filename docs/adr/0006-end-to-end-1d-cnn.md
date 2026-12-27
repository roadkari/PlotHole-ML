# ADR 0006: Replace Quarter-Car KF + `db4` DWT + MLP with End-to-End Compact 1D-CNN (`PaveNet1DCNN`)

- **Status:** Accepted (`v1.0-cnn` Frozen)
- **Date:** 2026-12-27
- **Supersedes:** Legacy `v0.1` Quarter-Car Kalman Filter + Level-1 `db4` DWT + `[1, 3]` MLP pipeline (`docs/adr/0005` DSP freeze resolved)
- **Repos Affected:** `PlotHole-ML`, `PlotHole-Android` (`native-lib.cpp`, `assets/PaveNet_Edge_Model.onnx`), `CONTRACTS.md`

---

## Context

Auditing the legacy `v0.1` Colab notebook (`Predictive Pavement Profilometry.ipynb`) and running controlled ablations on the verified Greek telemetry datasets (`larisa_07_10_2023.pkl`, `thessaloniki_01_10_2023.pkl`, `thessaloniki_19_11_2023.pkl`) revealed three structural flaws in the original hand-engineered DSP + MLP pipeline:

1. **Passband Mismatch (90% Anomaly Blind Spot):** Using standard passenger-car quarter-car parameters (`m_s = 350 kg`, `m_us = 45 kg`, `k_s = 22 kN/m`, `k_t = 200 kN/m`), unsprung wheel-hop / pothole impact resonance sits at `~11.2 Hz`. At `100 Hz`, Level-1 `db4` DWT splits at `25 Hz`—so computing RMS/variance/entropy strictly from `cD1` (`25–50 Hz`) discarded the primary `10–25 Hz` pothole impact band. Even after fixing matrix discretization (`expm(A * 0.01)`), true acceleration `H`, continuous stream filtering, and embedded scaling, the repaired `v5` MLP only reached `0.3372` Test Macro-F1 (`8–10%` recall on Classes `1–3`).
2. **Slow-Traffic Speed-Division Blowup:** Dividing vibration features by `speed_kmh` (`50 / v` for RMS, `(50 / v)²` for variance) violates ISO 8608 scaling (`RMS ∝ √v`) and amplifies the constant engine-idle / MEMS noise floor at low urban speeds (`10–25 km/h`). On the slow-traffic unseen city drive (`thessaloniki_01_10_2023.pkl`), this inflated predicted non-smooth road to `34.0%` (`4.07%` Class 3).
3. **High Cross-Platform Parity Burden:** Implementing a bit-exact `float64` stateful 4×4 Quarter-Car Kalman Filter and symmetric-padded `db4` DWT in Android C++ (`native-lib.cpp`) created ongoing drift risk against `scipy` / `PyWavelets`, while hardcoding one textbook vehicle suspension across diverse user cars.

---

## Decision

Adopt an **End-to-End Compact 1D-CNN (`PaveNet1DCNN`)** that ingests the raw uniform `100 Hz` 50-sample (`0.50 s`) gravity-free vertical acceleration waveform (`[batch, 1, 50]`) and vehicle speed (`[batch, 1]`, `km/h`) directly inside a single ONNX opset-18 graph:

- **Architecture:** `5,884` trainable parameters (`43.83 KB` self-contained `.onnx`):
  - Embedded `Float32` normalization buffers (`wf_mean`, `wf_scale`, `speed_mean`, `speed_scale`) inside `forward()` for zero-drift inference.
  - 3 lightweight `Conv1d` + `BatchNorm1d` + `ReLU` blocks (`1 -> 12 -> 24 -> 24`, kernels `7, 5, 5`, two `MaxPool1d(2)` stages → `~320 ms` receptive field) preserving temporal waveform shape and impact polarity.
  - Dual global pooling (`AvgPool` for sustained rough pavement + `MaxPool` for sharp localized impacts) concatenated with normalized `speed_kmh`, feeding a `49 -> 24 -> 4` MLP head (`Dropout` `0.25` / `0.20`).
- **Validation Protocol:** 5-fold chronological contiguous-block cross-validation (`gap_windows = 4` guard gap to prevent 50%-overlap leakage) with physics-safe training augmentation (edge-padded `±3` sample time shift, positive `0.90–1.10×` amplitude jitter, `0.03 m/s²` Gaussian noise — never inverting polarity).
- **Label Policy:** Freeze `choice1_strict_severity` (`bump_policy='keep'`), mapping Larisa's `564` human-annotated severity events directly to `ri_class` `0–3`.

---

## Alternatives Considered & Empirical Benchmark

All three `PaveNet1DCNN` bump-label policies were benchmarked on identical 5-fold contiguous CV splits on `larisa_07_10_2023.pkl` (`9,232` moving windows) and stress-tested on both unlabeled Thessaloniki drives:

| Model / Policy | Validation Method | Macro-F1 | Pothole/Manhole `>=2` Recall | Speed Bump Red (`3`) % | Smooth Road `>=2` FP % | Thess `01_10` Red (`3`) % | Thess `19_11` Red (`3`) % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Repaired `v3` (`KF + db4 + MLP`) | Chronological holdout | `0.3237` | — (`0%` C3 recall) | — | — | — | — |
| Repaired `v5` (`KF + db4 + shape + MLP`) | Chronological holdout | `0.3372` | — (`10%` C3 recall) | — | — | `4.07%` | `6.67%` |
| **`PaveNet1DCNN` — `choice1_strict_severity`** *(Selected)* | **5-Fold Contiguous OOF** | **`0.5925`** | `61.57%` (`91.5%`/`95.8%` `>=1`) | **`5.99%`** | **`0.08%`** (`0` Red) | **`0.54%`** | **`4.90%`** |
| `PaveNet1DCNN` — `choice2a_cap_bumps_at_2` | 5-Fold Contiguous OOF | `0.5915` | `61.57%` | `7.12%` | `0.17%` (`3` Red) | `2.04%` | `5.04%` |
| `PaveNet1DCNN` — `choice2b_suppress_bumps` | 5-Fold Contiguous OOF | `0.5620` | `64.71%` | `12.06%` | `0.31%` (`12` Red) | `2.14%` | `6.36%` |

### Why Alternatives Were Rejected
- **Patching `KF + db4 DWT` (clamping speed ratios / moving to Level-2 DWT):** Still requires maintaining non-trivial C++ DSP parity in `native-lib.cpp`, imposes fixed passenger-car suspension parameters, and discards intra-window temporal ordering.
- **Relabeling bumps to Smooth (`choice2b`) or capping bumps (`choice2a`):** Empirically degraded generalization—forcing a small-dataset CNN to treat strong vertical bumps as `0` doubled speed-bump Red false alarms (`12.06%` vs `5.99%`) and quadrupled smooth-road false positives (`0.31%` vs `0.08%`).

---

## Consequences

### Positive
- **Major accuracy & real-world traffic gain:** OOF Macro-F1 rose from `0.3372` to `0.5925`, smooth-road Red false alarms dropped to `0 / 7,517`, and slow-traffic unseen-city false Red alerts dropped from `4.07%` to `0.54%`.
- **Minimal Android C++ surface area:** `native-lib.cpp` drops the entire KF/DWT/scaler backlog and becomes a thin JNI wrapper passing `[1, 1, 50]` (`waveform`) + `[1, 1]` (`speed_kmh`) to ONNX Runtime (`< 1 ms` CPU latency at `4 Hz`).
- **Clean path to `v2.0` pothole vs. bump classification:** Because the backbone already learns temporal waveform shapes, `v2.0` only needs to add a second output head (`anomaly_type`) trained on labeled Indian-road `raw_sensor_snapshot` waveforms collected via Supabase.

### Negative / Trade-Offs
- **Slightly larger asset:** `43.83 KB` vs `6.50 KB` (negligible on modern Android APK/RAM budgets).
- **Two-input ONNX signature:** Requires updating `native-lib.cpp` from a single `[1, 3]` tensor (`kinematic_features`) to two named inputs (`waveform` `[1, 1, 50]` and `speed_kmh` `[1, 1]`).
- **Known `v1.0` confounder:** Severe speed bumps still register as `ri_class = 2` or `3` (`5.99%` Red OOF) until `v2.0` introduces a dedicated anomaly-type head.