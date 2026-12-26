"""Discretized 100 Hz Quarter-Car Linear Kalman Filter for suspension isolation."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

# Passenger-car baseline physical parameters
M_S = 350.0       # Sprung mass: vehicle body (kg)
M_US = 45.0       # Unsprung mass: wheel & axle (kg)
K_S = 22000.0     # Suspension stiffness (N/m)
C_S = 2000.0      # Suspension damping (Ns/m)
K_T = 200000.0    # Tire stiffness (N/m)

TARGET_FS_HZ = 100.0
DT = 1.0 / TARGET_FS_HZ  # 0.01 s

# Continuous-time state matrix A
# State vector x = [suspension_deflection, sprung_velocity, tire_deflection, unsprung_velocity]
A_CONTINUOUS = np.array(
    [
        [0.0, 1.0, 0.0, -1.0],
        [-K_S / M_S, -C_S / M_S, 0.0, C_S / M_S],
        [0.0, 0.0, 0.0, 1.0],
        [K_S / M_US, C_S / M_US, -K_T / M_US, -C_S / M_US],
    ],
    dtype=np.float64,
)

# Exact Zero-Order Hold discrete transition matrix at 100 Hz (max |eig| = 0.9762 < 1.0)
F_DISCRETE = expm(A_CONTINUOUS * DT)

# Observation matrix H: maps state x to sprung vertical acceleration (row 2 of A, m/s^2)
H_ACCEL = np.array([[-K_S / M_S, -C_S / M_S, 0.0, C_S / M_S]], dtype=np.float64)

Q_DIAG = 1e-4
R_VAR = 0.5
P0_DIAG = 1.0


class QuarterCarKalmanFilter:
    """Stable float64 linear Kalman filter for 1D vertical acceleration (m/s^2)."""

    def __init__(
        self,
        q_diag: float = Q_DIAG,
        r_var: float = R_VAR,
        p0_diag: float = P0_DIAG,
    ) -> None:
        self.F = F_DISCRETE.copy()
        self.H = H_ACCEL.copy()
        self.Q = np.eye(4, dtype=np.float64) * q_diag
        self.R = np.array([[r_var]], dtype=np.float64)
        self.I4 = np.eye(4, dtype=np.float64)
        self.p0_diag = p0_diag
        self.reset()

    def reset(self) -> None:
        self.x = np.zeros((4, 1), dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * self.p0_diag

    def step(self, z_accel_mps2: float) -> float:
        """Advance one 100 Hz tick and return the innovation residual (actual - predicted)."""
        # 1. Predict
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        # 2. Innovation residual (isolated road impact)
        expected = float((self.H @ self.x)[0, 0])
        y = float(z_accel_mps2) - expected

        # 3. Joseph-form numerically stable covariance update
        S = float((self.H @ self.P @ self.H.T)[0, 0]) + self.R[0, 0]
        K = (self.P @ self.H.T) / S
        self.x = self.x + K * y
        I_KH = self.I4 - (K @ self.H)
        self.P = (I_KH @ self.P @ I_KH.T) + (K @ self.R @ K.T)
        return y

    def filter_stream(self, z_stream: np.ndarray) -> np.ndarray:
        """Filter a continuous uniform 100 Hz Z-axis stream once without double-filtering."""
        z_arr = np.asarray(z_stream, dtype=np.float64)
        residuals = np.empty(len(z_arr), dtype=np.float64)
        for i, z in enumerate(z_arr):
            residuals[i] = self.step(float(z))
        return residuals

    def export_spec(self) -> dict:
        """Export exact numeric matrices for Android C++ parity."""
        return {
            "dt_s": DT,
            "target_fs_hz": TARGET_FS_HZ,
            "stateful_mode": "continuous_100hz_stream_before_windowing",
            "m_s": M_S,
            "m_us": M_US,
            "k_s": K_S,
            "c_s": C_S,
            "k_t": K_T,
            "F_discrete": self.F.tolist(),
            "H_accel": self.H[0].tolist(),
            "Q_diag": float(self.Q[0, 0]),
            "R": float(self.R[0, 0]),
            "P0_diag": self.p0_diag,
            "precision_requirement": "float64",
        }