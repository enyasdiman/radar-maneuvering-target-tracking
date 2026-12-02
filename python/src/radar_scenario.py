"""Radar sensor measurement models and agile fighter tactical trajectory generator.

Implements:
1. Nonlinear 2D polar + radial Doppler measurement model z = [R, theta, R_dot]^T
2. Analytic measurement Jacobian H_k = dh/dx for Extended Kalman Filtering
3. Unbiased polar-to-Cartesian conversion & exact error covariance (Lerro & Bar-Shalom, 1993)
4. 120-second multi-phase tactical fighter trajectory (CV -> +4.5g CT -> CA dash -> -5g CT -> CV egress)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

G0 = 9.80665  # Standard gravity [m/s^2]


@dataclass(frozen=True)
class RadarSensorConfig:
    """Surveillance/fire-control radar sensor parameters."""

    dt: float = 0.5  # Scan period T [s]
    duration: float = 120.0  # Total scenario duration [s]
    sigma_r: float = 15.0  # Range measurement std [m]
    sigma_theta_deg: float = 0.3  # Azimuth measurement std [deg]
    sigma_r_dot: float = 1.5  # Radial Doppler velocity std [m/s]

    @property
    def sigma_theta_rad(self) -> float:
        return float(np.deg2rad(self.sigma_theta_deg))

    @property
    def measurement_cov(self) -> np.ndarray:
        """3x3 polar + Doppler measurement noise covariance R."""
        return np.diag([
            self.sigma_r ** 2,
            self.sigma_theta_rad ** 2,
            self.sigma_r_dot ** 2,
        ])


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def nonlinear_radar_measurement(state: np.ndarray) -> np.ndarray:
    """Compute noiseless nonlinear radar measurement h(x) = [R, theta, R_dot]^T.

    Parameters
    ----------
    state : np.ndarray
        State vector whose first 4 elements are [px, py, vx, vy, ...].

    Returns
    -------
    z : np.ndarray, shape (3,)
        [range (m), azimuth (rad), range_rate (m/s)].
    """
    px, py, vx, vy = state[0], state[1], state[2], state[3]
    r = float(np.hypot(px, py))
    r_safe = max(r, 1e-6)
    theta = float(np.arctan2(py, px))
    r_dot = float((px * vx + py * vy) / r_safe)
    return np.array([r, theta, r_dot], dtype=float)


def radar_measurement_jacobian(state: np.ndarray, n_state: int | None = None) -> np.ndarray:
    """Compute exact analytic Jacobian H = dh/dx for z = [R, theta, R_dot]^T.

    Parameters
    ----------
    state : np.ndarray
        State vector [px, py, vx, vy, ...].
    n_state : int, optional
        Output column count (defaults to len(state)). Columns > 3 are zero.

    Returns
    -------
    H : np.ndarray, shape (3, n_state)
        Analytic measurement Jacobian evaluated at `state`.
    """
    dim = len(state) if n_state is None else n_state
    px, py, vx, vy = state[0], state[1], state[2], state[3]

    r2 = px * px + py * py
    r2_safe = max(r2, 1e-12)
    r = np.sqrt(r2_safe)
    r3 = r2_safe * r

    H = np.zeros((3, dim), dtype=float)

    # dR / d[px, py, vx, vy]
    H[0, 0] = px / r
    H[0, 1] = py / r

    # d(theta) / d[px, py, vx, vy]
    H[1, 0] = -py / r2_safe
    H[1, 1] = px / r2_safe

    # d(R_dot) / d[px, py, vx, vy]
    cross_term = px * vy - py * vx
    H[2, 0] = -py * cross_term / r3
    H[2, 1] = px * cross_term / r3
    H[2, 2] = px / r
    H[2, 3] = py / r

    return H


def polar_to_cartesian_unbiased(
    r_m: float,
    theta_m: float,
    sigma_r: float,
    sigma_theta_rad: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Debiased polar-to-Cartesian position conversion and exact covariance.

    Follows Lerro & Bar-Shalom (1993), "Tracking with Debiased Consistent
    Converted Measurements Versus EKF", IEEE Trans. Aerospace and Electronic Systems.

    Parameters
    ----------
    r_m : float
        Measured range [m].
    theta_m : float
        Measured azimuth [rad].
    sigma_r : float
        Range noise standard deviation [m].
    sigma_theta_rad : float
        Azimuth noise standard deviation [rad].

    Returns
    -------
    pos_xy : np.ndarray, shape (2,)
        Unbiased Cartesian position measurement [x_m, y_m]^T.
    R_xy : np.ndarray, shape (2, 2)
        Converted Cartesian error covariance matrix.
    """
    lam1 = np.exp(-0.5 * sigma_theta_rad ** 2)
    lam2 = np.exp(-2.0 * sigma_theta_rad ** 2)

    c = np.cos(theta_m)
    s = np.sin(theta_m)
    c2 = np.cos(2.0 * theta_m)
    s2 = np.sin(2.0 * theta_m)

    x_m = (r_m / lam1) * c
    y_m = (r_m / lam1) * s
    pos_xy = np.array([x_m, y_m], dtype=float)

    bias_factor = (lam1 ** -2) - 2.0
    r2 = r_m * r_m
    r2_plus_sr2 = r2 + sigma_r * sigma_r

    r_xx = bias_factor * r2 * (c * c) + 0.5 * r2_plus_sr2 * (1.0 + lam2 * c2)
    r_yy = bias_factor * r2 * (s * s) + 0.5 * r2_plus_sr2 * (1.0 - lam2 * c2)
    r_xy = bias_factor * r2 * s * c + 0.5 * r2_plus_sr2 * lam2 * s2

    R_xy = np.array([[r_xx, r_xy], [r_xy, r_yy]], dtype=float)
    R_xy = 0.5 * (R_xy + R_xy.T)
    return pos_xy, R_xy


def _propagate_exact_segment(
    px: float,
    py: float,
    speed: float,
    heading: float,
    a_tan: float,
    omega: float,
    dt: float,
) -> Tuple[float, float, float, float, float, float, float, float]:
    """Propagate 2D aircraft kinematics over dt using exact analytical solution
    (with 40-step RK4 when both a_tan and omega were nonzero, though phases are pure).
    Returns (px_new, py_new, vx_new, vy_new, ax_new, ay_new, speed_new, heading_new).
    """
    if abs(omega) < 1e-10:
        # Pure straight-line CV or tangential CA
        dist = speed * dt + 0.5 * a_tan * dt * dt
        px_new = px + dist * np.cos(heading)
        py_new = py + dist * np.sin(heading)
        speed_new = speed + a_tan * dt
        heading_new = heading
    elif abs(a_tan) < 1e-10:
        # Pure constant-speed Coordinated Turn (exact circular arc)
        heading_new = heading + omega * dt
        px_new = px + (speed / omega) * (np.sin(heading_new) - np.sin(heading))
        py_new = py - (speed / omega) * (np.cos(heading_new) - np.cos(heading))
        speed_new = speed
    else:
        # General combined turn + tangential accel via fine RK4
        n_sub = 40
        h = dt / n_sub
        x_s, y_s, v_s, psi_s = px, py, speed, heading
        for _ in range(n_sub):
            k1_x, k1_y = v_s * np.cos(psi_s), v_s * np.sin(psi_s)
            v_mid = v_s + 0.5 * h * a_tan
            psi_mid = psi_s + 0.5 * h * omega
            k2_x, k2_y = v_mid * np.cos(psi_mid), v_mid * np.sin(psi_mid)
            v_end = v_s + h * a_tan
            psi_end = psi_s + h * omega
            k4_x, k4_y = v_end * np.cos(psi_end), v_end * np.sin(psi_end)
            x_s += (h / 6.0) * (k1_x + 4.0 * k2_x + k4_x)
            y_s += (h / 6.0) * (k1_y + 4.0 * k2_y + k4_y)
            v_s = v_end
            psi_s = psi_end
        px_new, py_new, speed_new, heading_new = x_s, y_s, v_s, psi_s

    vx_new = speed_new * np.cos(heading_new)
    vy_new = speed_new * np.sin(heading_new)
    # Total Cartesian acceleration = tangential + centripetal
    ax_new = a_tan * np.cos(heading_new) - speed_new * omega * np.sin(heading_new)
    ay_new = a_tan * np.sin(heading_new) + speed_new * omega * np.cos(heading_new)
    return px_new, py_new, vx_new, vy_new, ax_new, ay_new, speed_new, heading_new


def generate_fighter_trajectory(
    cfg: RadarSensorConfig | None = None,
) -> Dict[str, object]:
    """Generate the 120-second multi-phase agile fighter ground-truth trajectory.

    Phases:
      - Phase 1 [0s - 30s]:  Constant Velocity (CV) cruise ingress at 280 m/s
      - Phase 2 [30s - 45s]: +4.5g Coordinated Turn (evasive break turn)
      - Phase 3 [45s - 70s]: +7.5 m/s^2 Tangential Constant Acceleration (CA) supersonic dash
      - Phase 4a [70s - 90s]: -5.0g Reverse S-Turn (Coordinated Turn)
      - Phase 4b [90s - 120s]: Steady Constant Velocity (CV) egress

    Also computes a pre-initiation ground-truth point at t = -dt for realistic
    two-point differencing track initiation.
    """
    if cfg is None:
        cfg = RadarSensorConfig()

    dt = cfg.dt
    n_steps = int(round(cfg.duration / dt)) + 1
    t = np.linspace(0.0, cfg.duration, n_steps)

    # Initial kinematic condition at t = 0 s
    px0 = -12000.0  # [m]
    py0 = 15000.0   # [m]
    speed0 = 280.0  # [m/s] (~Mach 0.84)
    heading0 = np.deg2rad(-30.0)  # East-Southeast ingress

    # Pre-scan state at t = -dt (pure CV cruise prior to t=0)
    px_pre = px0 - speed0 * dt * np.cos(heading0)
    py_pre = py0 - speed0 * dt * np.sin(heading0)
    vx_pre = speed0 * np.cos(heading0)
    vy_pre = speed0 * np.sin(heading0)
    truth_pre = np.array([px_pre, py_pre, vx_pre, vy_pre, 0.0, 0.0, 0.0], dtype=float)
    meas_pre = nonlinear_radar_measurement(truth_pre)

    truth = np.zeros((n_steps, 7), dtype=float)  # [px, py, vx, vy, ax, ay, omega]
    true_meas = np.zeros((n_steps, 3), dtype=float)
    a_tan_profile = np.zeros(n_steps, dtype=float)
    a_norm_profile = np.zeros(n_steps, dtype=float)
    g_load_profile = np.zeros(n_steps, dtype=float)
    phase_modes: List[str] = []

    px, py = px0, py0
    speed, heading = speed0, heading0

    def phase_command(time_sec: float, cur_speed: float) -> Tuple[float, float, str]:
        """Return (a_tan [m/s^2], omega [rad/s], mode_name) active at `time_sec`."""
        if time_sec < 30.0 - 1e-9:
            return 0.0, 0.0, "CV"
        elif time_sec < 45.0 - 1e-9:
            a_n = 4.5 * G0
            return 0.0, a_n / cur_speed, "CT"
        elif time_sec < 70.0 - 1e-9:
            return 7.5, 0.0, "CA"
        elif time_sec < 90.0 - 1e-9:
            a_n = -5.0 * G0
            return 0.0, a_n / cur_speed, "CT"
        else:
            return 0.0, 0.0, "CV"

    for k in range(n_steps):
        tk = t[k]
        if k > 0:
            # Propagate from t[k-1] to t[k] using command active over [t[k-1], t[k])
            a_cmd, w_cmd, _ = phase_command(t[k - 1], speed)
            px, py, _, _, _, _, speed, heading = _propagate_exact_segment(
                px, py, speed, heading, a_cmd, w_cmd, dt
            )

        a_now, w_now, mode_now = phase_command(tk, speed)
        vx = speed * np.cos(heading)
        vy = speed * np.sin(heading)
        ax = a_now * np.cos(heading) - speed * w_now * np.sin(heading)
        ay = a_now * np.sin(heading) + speed * w_now * np.cos(heading)

        truth[k] = [px, py, vx, vy, ax, ay, w_now]
        true_meas[k] = nonlinear_radar_measurement(truth[k])
        a_tan_profile[k] = a_now
        a_norm_profile[k] = speed * w_now
        g_load_profile[k] = np.hypot(ax, ay) / G0
        phase_modes.append(mode_now)

    phases_meta = [
        {
            "phase": "Phase 1",
            "mode": "CV",
            "t_start": 0.0,
            "t_end": 30.0,
            "label": "CV Ingress (0.0g)",
        },
        {
            "phase": "Phase 2",
            "mode": "CT",
            "t_start": 30.0,
            "t_end": 45.0,
            "label": "+4.5g Evasive Turn (CT)",
        },
        {
            "phase": "Phase 3",
            "mode": "CA",
            "t_start": 45.0,
            "t_end": 70.0,
            "label": "Tangential Dash +7.5 m/s² (CA)",
        },
        {
            "phase": "Phase 4a",
            "mode": "CT",
            "t_start": 70.0,
            "t_end": 90.0,
            "label": "-5.0g Reverse S-Turn (CT)",
        },
        {
            "phase": "Phase 4b",
            "mode": "CV",
            "t_start": 90.0,
            "t_end": 120.0,
            "label": "Steady Egress (CV)",
        },
    ]

    return {
        "config": cfg,
        "t": t,
        "truth": truth,
        "true_meas": true_meas,
        "truth_pre": truth_pre,
        "meas_pre": meas_pre,
        "a_tan": a_tan_profile,
        "a_norm": a_norm_profile,
        "g_load": g_load_profile,
        "phase_modes": phase_modes,
        "phases_meta": phases_meta,
    }


def simulate_radar_measurements(
    true_meas: np.ndarray,
    cfg: RadarSensorConfig,
    rng: np.random.Generator,
    meas_pre: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Generate noisy polar+Doppler radar measurements z_k = h(x_k) + v_k.

    Parameters
    ----------
    true_meas : np.ndarray, shape (N, 3)
        Noiseless [R, theta, R_dot] sequence.
    cfg : RadarSensorConfig
        Radar noise configuration.
    rng : np.random.Generator
        NumPy random generator.
    meas_pre : np.ndarray, optional, shape (3,)
        Optional pre-scan noiseless measurement at t = -dt.

    Returns
    -------
    noisy_meas : np.ndarray, shape (N, 3)
        Noisy [R_m, theta_m, R_dot_m] measurements.
    noisy_pre : np.ndarray or None
        Noisy pre-scan measurement if `meas_pre` was provided.
    """
    n_steps = true_meas.shape[0]
    stds = np.array([cfg.sigma_r, cfg.sigma_theta_rad, cfg.sigma_r_dot], dtype=float)
    noise = rng.normal(loc=0.0, scale=stds, size=(n_steps, 3))
    noisy_meas = true_meas + noise
    noisy_meas[:, 1] = wrap_angle(noisy_meas[:, 1])

    noisy_pre = None
    if meas_pre is not None:
        noise_pre = rng.normal(loc=0.0, scale=stds, size=3)
        noisy_pre = meas_pre + noise_pre
        noisy_pre[1] = float(wrap_angle(noisy_pre[1]))

    return noisy_meas, noisy_pre
