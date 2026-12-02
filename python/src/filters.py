"""Nonlinear Radar Target Tracking Filters: Alpha-Beta-Gamma, CMKF, EKF, UKF, and 3-Model IMM-UKF."""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np
from scipy.linalg import cholesky

from .radar_scenario import (
    RadarSensorConfig,
    nonlinear_radar_measurement,
    polar_to_cartesian_unbiased,
    radar_measurement_jacobian,
    wrap_angle,
)


def _sym_pd(mat: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Enforce symmetry and positive-definiteness."""
    s = 0.5 * (mat + mat.T)
    evals, evecs = np.linalg.eigh(s)
    if np.min(evals) < eps:
        evals = np.maximum(evals, eps)
        s = (evecs * evals[None, :]) @ evecs.T
        s = 0.5 * (s + s.T)
    return s


def _q_cv_block_1d(dt: float, sigma_a: float) -> np.ndarray:
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    return (sigma_a ** 2) * np.array([[0.25 * dt4, 0.5 * dt3], [0.5 * dt3, dt2]], dtype=float)


def _q_ca_block_1d(dt: float, sigma_j: float) -> np.ndarray:
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    dt5 = dt4 * dt
    return (sigma_j ** 2) * np.array(
        [
            [dt5 / 20.0, dt4 / 8.0, dt3 / 6.0],
            [dt4 / 8.0, dt3 / 3.0, dt2 / 2.0],
            [dt3 / 6.0, dt2 / 2.0, dt],
        ],
        dtype=float,
    )


def f_cv_7d(x: np.ndarray, dt: float) -> np.ndarray:
    px, py, vx, vy = x[0], x[1], x[2], x[3]
    return np.array([px + vx * dt, py + vy * dt, vx, vy, 0.0, 0.0, 0.0], dtype=float)


def f_ca_7d(x: np.ndarray, dt: float) -> np.ndarray:
    px, py, vx, vy, ax, ay = x[0], x[1], x[2], x[3], x[4], x[5]
    dt2 = 0.5 * dt * dt
    return np.array(
        [
            px + vx * dt + ax * dt2,
            py + vy * dt + ay * dt2,
            vx + ax * dt,
            vy + ay * dt,
            ax,
            ay,
            0.0,
        ],
        dtype=float,
    )


def f_ct_7d(x: np.ndarray, dt: float) -> np.ndarray:
    px, py, vx, vy, _, _, omega = x
    if abs(omega) < 1e-5:
        # Second-order Taylor expansion around omega -> 0
        px_n = px + vx * dt - 0.5 * omega * vy * dt * dt
        py_n = py + vy * dt + 0.5 * omega * vx * dt * dt
        vx_n = vx - omega * vy * dt
        vy_n = vy + omega * vx * dt
    else:
        wt = omega * dt
        sw = np.sin(wt)
        cw = np.cos(wt)
        px_n = px + (sw / omega) * vx - ((1.0 - cw) / omega) * vy
        py_n = py + ((1.0 - cw) / omega) * vx + (sw / omega) * vy
        vx_n = cw * vx - sw * vy
        vy_n = sw * vx + cw * vy
    ax_n = -omega * vy_n
    ay_n = omega * vx_n
    return np.array([px_n, py_n, vx_n, vy_n, ax_n, ay_n, omega], dtype=float)


def build_q_7d(mode: str, dt: float) -> np.ndarray:
    q = np.zeros((7, 7), dtype=float)
    if mode == "CV":
        b = _q_cv_block_1d(dt, sigma_a=1.2)
        q[np.ix_([0, 2], [0, 2])] = b
        q[np.ix_([1, 3], [1, 3])] = b
        q[4, 4] = 0.5
        q[5, 5] = 0.5
        q[6, 6] = 1e-4
    elif mode == "CA":
        b = _q_ca_block_1d(dt, sigma_j=5.5)
        q[np.ix_([0, 2, 4], [0, 2, 4])] = b
        q[np.ix_([1, 3, 5], [1, 3, 5])] = b
        q[6, 6] = 2e-4
    elif mode == "CT":
        b = _q_cv_block_1d(dt, sigma_a=6.5)
        q[np.ix_([0, 2], [0, 2])] = b
        q[np.ix_([1, 3], [1, 3])] = b
        q[4, 4] = 20.0
        q[5, 5] = 20.0
        q[6, 6] = (0.16 * dt) ** 2 + 0.002
    else:
        raise ValueError(f"Unknown mode '{mode}'.")
    return q


class MerweSigmaPoints:
    """Van der Merwe Scaled Unscented Sigma Point Generator."""

    def __init__(self, n: int, alpha: float = 0.25, beta: float = 2.0, kappa: float = 0.0):
        self.n = n
        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa
        self.lam = (alpha ** 2) * (n + kappa) - n
        self.num_sigmas = 2 * n + 1

        c = 0.5 / (n + self.lam)
        self.wm = np.full(self.num_sigmas, c, dtype=float)
        self.wc = np.full(self.num_sigmas, c, dtype=float)
        self.wm[0] = self.lam / (n + self.lam)
        self.wc[0] = self.lam / (n + self.lam) + (1.0 - alpha ** 2 + beta)

    def sigma_points(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        P_pd = _sym_pd(P)
        scale = np.sqrt(self.n + self.lam)
        S = cholesky(P_pd, lower=True)  # P = S @ S.T
        sigmas = np.empty((self.num_sigmas, self.n), dtype=float)
        sigmas[0] = x
        for i in range(self.n):
            col = scale * S[:, i]
            sigmas[i + 1] = x + col
            sigmas[self.n + i + 1] = x - col
        return sigmas


class AlphaBetaGammaFilter:
    """Fixed-gain kinematic alpha-beta-gamma filter operating on converted Cartesian positions."""

    def __init__(self, x0_6d: np.ndarray, dt: float, alpha: float = 0.52, beta: float = 0.18, gamma: float = 0.03):
        self.x = np.array(x0_6d[:6], dtype=float)  # [px, py, vx, vy, ax, ay]
        self.dt = dt
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.P = np.diag([225.0, 225.0, 400.0, 400.0, 100.0, 100.0])

    def step(self, z_polar: np.ndarray, cfg: RadarSensorConfig) -> Tuple[np.ndarray, np.ndarray]:
        dt = self.dt
        dt2 = 0.5 * dt * dt
        # Predict
        px_p = self.x[0] + self.x[2] * dt + self.x[4] * dt2
        py_p = self.x[1] + self.x[3] * dt + self.x[5] * dt2
        vx_p = self.x[2] + self.x[4] * dt
        vy_p = self.x[3] + self.x[5] * dt
        ax_p = self.x[4]
        ay_p = self.x[5]

        pos_xy, R_xy = polar_to_cartesian_unbiased(
            float(z_polar[0]), float(z_polar[1]), cfg.sigma_r, cfg.sigma_theta_rad
        )
        rx = pos_xy[0] - px_p
        ry = pos_xy[1] - py_p

        self.x[0] = px_p + self.alpha * rx
        self.x[1] = py_p + self.alpha * ry
        self.x[2] = vx_p + (self.beta / dt) * rx
        self.x[3] = vy_p + (self.beta / dt) * ry
        self.x[4] = ax_p + (2.0 * self.gamma / (dt * dt)) * rx
        self.x[5] = ay_p + (2.0 * self.gamma / (dt * dt)) * ry

        # Approximate steady-state covariance scaled by local Cartesian measurement covariance
        self.P[:2, :2] = (self.alpha ** 2) * R_xy
        return self.x.copy(), self.P.copy()


class CMKFFilter:
    """Debiased Converted-Measurement Linear Kalman Filter (CV model)."""

    def __init__(self, x0_4d: np.ndarray, P0_4d: np.ndarray, dt: float, sigma_a: float = 12.0):
        self.x = np.array(x0_4d[:4], dtype=float)
        self.P = _sym_pd(np.array(P0_4d[:4, :4], dtype=float))
        self.dt = dt
        self.F = np.array(
            [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=float,
        )
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=float)
        q1 = _q_cv_block_1d(dt, sigma_a)
        self.Q = np.zeros((4, 4), dtype=float)
        self.Q[np.ix_([0, 2], [0, 2])] = q1
        self.Q[np.ix_([1, 3], [1, 3])] = q1
        self.last_nis = 0.0

    def step(self, z_polar: np.ndarray, cfg: RadarSensorConfig) -> Tuple[np.ndarray, np.ndarray]:
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        z_xy, R_xy = polar_to_cartesian_unbiased(
            float(z_polar[0]), float(z_polar[1]), cfg.sigma_r, cfg.sigma_theta_rad
        )
        innov = z_xy - (self.H @ x_pred)
        S = self.H @ P_pred @ self.H.T + R_xy
        S_inv = np.linalg.inv(S)
        K = P_pred @ self.H.T @ S_inv

        self.x = x_pred + K @ innov
        I_KH = np.eye(4) - K @ self.H
        self.P = _sym_pd(I_KH @ P_pred @ I_KH.T + K @ R_xy @ K.T)
        self.last_nis = float(innov.T @ S_inv @ innov)
        return self.x.copy(), self.P.copy()


class EKFFilter:
    """Extended Kalman Filter directly fusing nonlinear [R, theta, R_dot]^T measurements."""

    def __init__(self, x0_4d: np.ndarray, P0_4d: np.ndarray, dt: float, sigma_a: float = 8.5):
        self.x = np.array(x0_4d[:4], dtype=float)
        self.P = _sym_pd(np.array(P0_4d[:4, :4], dtype=float))
        self.dt = dt
        self.F = np.array(
            [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=float,
        )
        q1 = _q_cv_block_1d(dt, sigma_a)
        self.Q = np.zeros((4, 4), dtype=float)
        self.Q[np.ix_([0, 2], [0, 2])] = q1
        self.Q[np.ix_([1, 3], [1, 3])] = q1
        self.last_nis = 0.0

    def step(self, z_polar: np.ndarray, cfg: RadarSensorConfig) -> Tuple[np.ndarray, np.ndarray]:
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        R = cfg.measurement_cov
        H = radar_measurement_jacobian(x_pred, n_state=4)
        z_pred = nonlinear_radar_measurement(x_pred)
        innov = z_polar - z_pred
        innov[1] = float(wrap_angle(innov[1]))

        S = H @ P_pred @ H.T + R
        S_inv = np.linalg.inv(S)
        K = P_pred @ H.T @ S_inv

        self.x = x_pred + K @ innov
        I_KH = np.eye(4) - K @ H
        self.P = _sym_pd(I_KH @ P_pred @ I_KH.T + K @ R @ K.T)
        self.last_nis = float(innov.T @ S_inv @ innov)
        return self.x.copy(), self.P.copy()


class UKFFilter:
    """Unscented Kalman Filter with 7D Coordinated-Turn / Kinematic State and Circular Azimuth Mean."""

    def __init__(
        self,
        x0_7d: np.ndarray,
        P0_7d: np.ndarray,
        dt: float,
        mode: str = "CT",
        Q_override: np.ndarray | None = None,
    ):
        self.x = np.array(x0_7d, dtype=float)
        self.P = _sym_pd(np.array(P0_7d, dtype=float))
        self.dt = dt
        self.mode = mode.upper()
        self.f_fn: Callable[[np.ndarray, float], np.ndarray] = {
            "CV": f_cv_7d,
            "CA": f_ca_7d,
            "CT": f_ct_7d,
        }[self.mode]
        self.Q = build_q_7d(self.mode, dt) if Q_override is None else Q_override
        self.points = MerweSigmaPoints(n=7, alpha=0.25, beta=2.0, kappa=0.0)
        self.last_nis = 0.0
        self.last_log_likelihood = 0.0

    def predict(self) -> None:
        sigmas = self.points.sigma_points(self.x, self.P)
        prop = np.array([self.f_fn(s, self.dt) for s in sigmas])
        x_pred = self.points.wm @ prop
        diff = prop - x_pred[None, :]
        P_pred = (diff.T * self.points.wc[None, :]) @ diff + self.Q
        self.x = x_pred
        self.P = _sym_pd(P_pred)

    def update(self, z_polar: np.ndarray, R: np.ndarray) -> float:
        sigmas = self.points.sigma_points(self.x, self.P)
        z_sig = np.array([nonlinear_radar_measurement(s) for s in sigmas])

        # Weighted measurement mean using exact circular mean on azimuth z[:, 1]
        z_mean = np.zeros(3, dtype=float)
        z_mean[0] = float(self.points.wm @ z_sig[:, 0])
        sin_m = float(self.points.wm @ np.sin(z_sig[:, 1]))
        cos_m = float(self.points.wm @ np.cos(z_sig[:, 1]))
        z_mean[1] = float(np.arctan2(sin_m, cos_m))
        z_mean[2] = float(self.points.wm @ z_sig[:, 2])

        dz = z_sig - z_mean[None, :]
        dz[:, 1] = wrap_angle(dz[:, 1])
        dx = sigmas - self.x[None, :]

        S = (dz.T * self.points.wc[None, :]) @ dz + R
        S = _sym_pd(S)
        P_xz = (dx.T * self.points.wc[None, :]) @ dz

        S_inv = np.linalg.inv(S)
        K = P_xz @ S_inv

        innov = z_polar - z_mean
        innov[1] = float(wrap_angle(innov[1]))

        self.x = self.x + K @ innov
        self.P = _sym_pd(self.P - K @ S @ K.T)

        nis = float(innov.T @ S_inv @ innov)
        self.last_nis = nis
        sign, logdet = np.linalg.slogdet(2.0 * np.pi * S)
        self.last_log_likelihood = float(-0.5 * (logdet + nis))
        return self.last_log_likelihood

    def step(self, z_polar: np.ndarray, cfg: RadarSensorConfig) -> Tuple[np.ndarray, np.ndarray]:
        self.predict()
        self.update(z_polar, cfg.measurement_cov)
        return self.x.copy(), self.P.copy()


class IMMUKFFilter:
    """3-Model Interacting Multiple Model Unscented Kalman Filter (CV + CA + CT)."""

    MODE_NAMES = ("CV", "CA", "CT")

    def __init__(
        self,
        x0_7d: np.ndarray,
        P0_7d: np.ndarray,
        dt: float,
        mu0: np.ndarray | None = None,
        trans_matrix: np.ndarray | None = None,
    ):
        self.dt = dt
        self.n_models = 3
        self.mu = (
            np.array([0.70, 0.15, 0.15], dtype=float)
            if mu0 is None
            else np.asarray(mu0, dtype=float) / np.sum(mu0)
        )
        if trans_matrix is None:
            self.pi = np.array(
                [
                    [0.95, 0.025, 0.025],
                    [0.04, 0.93, 0.03],
                    [0.03, 0.03, 0.94],
                ],
                dtype=float,
            )
        else:
            self.pi = np.asarray(trans_matrix, dtype=float)

        self.models = [
            UKFFilter(x0_7d, P0_7d, dt=dt, mode="CV"),
            UKFFilter(x0_7d, P0_7d, dt=dt, mode="CA"),
            UKFFilter(x0_7d, P0_7d, dt=dt, mode="CT"),
        ]
        self.x = np.array(x0_7d, dtype=float)
        self.P = _sym_pd(np.array(P0_7d, dtype=float))

    def step(self, z_polar: np.ndarray, cfg: RadarSensorConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # 1. Interaction / Mixing Probabilities
        c_bar = self.pi.T @ self.mu  # predicted mode probabilities c_j = sum_i pi_ij * mu_i
        c_bar = np.maximum(c_bar, 1e-15)

        x_prev = [m.x.copy() for m in self.models]
        P_prev = [m.P.copy() for m in self.models]

        for j in range(self.n_models):
            mu_ij = (self.pi[:, j] * self.mu) / c_bar[j]
            x_mix = sum(mu_ij[i] * x_prev[i] for i in range(self.n_models))
            P_mix = np.zeros_like(self.P)
            for i in range(self.n_models):
                dx = x_prev[i] - x_mix
                P_mix += mu_ij[i] * (P_prev[i] + np.outer(dx, dx))
            self.models[j].x = x_mix
            self.models[j].P = _sym_pd(P_mix)

        # 2. Mode-Conditioned UKF Prediction & Nonlinear Radar Measurement Update
        R = cfg.measurement_cov
        log_likes = np.empty(self.n_models, dtype=float)
        for j, model in enumerate(self.models):
            model.predict()
            log_likes[j] = model.update(z_polar, R)

        # 3. Mode Probability Update in Log-Space (numerically overflow-proof)
        log_post = np.log(c_bar) + log_likes
        log_post -= np.max(log_post)
        post = np.exp(log_post)
        post = np.maximum(post / np.sum(post), 1e-6)
        self.mu = post / np.sum(post)

        # 4. State and Covariance Combination (Moment Matching)
        x_comb = sum(self.mu[j] * self.models[j].x for j in range(self.n_models))
        P_comb = np.zeros_like(self.P)
        for j in range(self.n_models):
            dx = self.models[j].x - x_comb
            P_comb += self.mu[j] * (self.models[j].P + np.outer(dx, dx))

        self.x = x_comb
        self.P = _sym_pd(P_comb)
        return self.x.copy(), self.P.copy(), self.mu.copy()
