"""Two-point radar track initiation and 100-run Monte Carlo evaluation / ANEES consistency suite."""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
from scipy.stats import chi2

from .filters import AlphaBetaGammaFilter, CMKFFilter, EKFFilter, IMMUKFFilter, UKFFilter
from .radar_scenario import (
    RadarSensorConfig,
    generate_fighter_trajectory,
    polar_to_cartesian_unbiased,
    simulate_radar_measurements,
)


def initialize_track_two_point(
    z0: np.ndarray,
    z_pre: np.ndarray,
    cfg: RadarSensorConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Initialize 7D state [px, py, vx, vy, ax, ay, omega] and exact covariance P0
    via two-point differencing of debiased polar measurements at t = -dt and t = 0.
    """
    dt = cfg.dt
    pos0, R0 = polar_to_cartesian_unbiased(float(z0[0]), float(z0[1]), cfg.sigma_r, cfg.sigma_theta_rad)
    pos_pre, R_pre = polar_to_cartesian_unbiased(float(z_pre[0]), float(z_pre[1]), cfg.sigma_r, cfg.sigma_theta_rad)

    vel0 = (pos0 - pos_pre) / dt
    x0 = np.array([pos0[0], pos0[1], vel0[0], vel0[1], 0.0, 0.0, 0.0], dtype=float)

    P0 = np.zeros((7, 7), dtype=float)
    P0[0:2, 0:2] = R0
    P0[0:2, 2:4] = R0 / dt
    P0[2:4, 0:2] = R0 / dt
    P0[2:4, 2:4] = (R0 + R_pre) / (dt * dt)
    P0[4, 4] = 25.0
    P0[5, 5] = 25.0
    P0[6, 6] = 0.015 ** 2
    return x0, P0


def _nees_4d(err_4d: np.ndarray, P_4d: np.ndarray) -> float:
    return float(err_4d.T @ np.linalg.solve(P_4d, err_4d))


def run_monte_carlo_benchmark(
    n_runs: int = 100,
    seed: int = 2026,
    cfg: RadarSensorConfig | None = None,
) -> Dict[str, object]:
    """Execute `n_runs` Monte Carlo simulations across all 5 tracking filters."""
    if cfg is None:
        cfg = RadarSensorConfig()

    scen = generate_fighter_trajectory(cfg)
    t = scen["t"]
    truth = scen["truth"]
    true_meas = scen["true_meas"]
    meas_pre_true = scen["meas_pre"]
    n_steps = len(t)

    filter_names = ("AlphaBetaGamma", "CMKF", "EKF_CV", "UKF_CT", "IMM_UKF")
    pos_sq_err = {f: np.zeros((n_runs, n_steps), dtype=float) for f in filter_names}
    vel_sq_err = {f: np.zeros((n_runs, n_steps), dtype=float) for f in filter_names}
    nees_4d = {f: np.zeros((n_runs, n_steps), dtype=float) for f in filter_names}
    raw_pos_sq_err = np.zeros((n_runs, n_steps), dtype=float)
    imm_mu_accum = np.zeros((n_steps, 3), dtype=float)
    cpu_time_sec = {f: 0.0 for f in filter_names}

    sample_tracks: Dict[str, np.ndarray] = {}
    sample_meas_xy: np.ndarray | None = None

    master_rng = np.random.default_rng(seed)

    for run_idx in range(n_runs):
        noisy_meas, noisy_pre = simulate_radar_measurements(true_meas, cfg, master_rng, meas_pre=meas_pre_true)
        x0, P0 = initialize_track_two_point(noisy_meas[0], noisy_pre, cfg)

        abg = AlphaBetaGammaFilter(x0, dt=cfg.dt)
        cmkf = CMKFFilter(x0[:4], P0[:4, :4], dt=cfg.dt)
        ekf = EKFFilter(x0[:4], P0[:4, :4], dt=cfg.dt)
        q_ukf = np.zeros((7, 7), dtype=float)
        b_u = (9.5 ** 2) * np.array([[0.25 * cfg.dt**4, 0.5 * cfg.dt**3], [0.5 * cfg.dt**3, cfg.dt**2]])
        q_ukf[np.ix_([0, 2], [0, 2])] = b_u
        q_ukf[np.ix_([1, 3], [1, 3])] = b_u
        q_ukf[4, 4] = 25.0
        q_ukf[5, 5] = 25.0
        q_ukf[6, 6] = (0.12 * cfg.dt) ** 2 + 4e-4
        ukf = UKFFilter(x0, P0, dt=cfg.dt, mode="CT", Q_override=q_ukf)
        imm = IMMUKFFilter(x0, P0, dt=cfg.dt)

        est_hist = {f: np.zeros((n_steps, 4), dtype=float) for f in filter_names}
        meas_xy_run = np.zeros((n_steps, 2), dtype=float)

        for k in range(n_steps):
            zk = noisy_meas[k]
            pos_m, _ = polar_to_cartesian_unbiased(float(zk[0]), float(zk[1]), cfg.sigma_r, cfg.sigma_theta_rad)
            meas_xy_run[k] = pos_m
            raw_pos_sq_err[run_idx, k] = float(np.sum((pos_m - truth[k, :2]) ** 2))

            if k == 0:
                for f in filter_names:
                    est_hist[f][0] = x0[:4]
                    err0 = x0[:4] - truth[0, :4]
                    pos_sq_err[f][run_idx, 0] = float(err0[0] ** 2 + err0[1] ** 2)
                    vel_sq_err[f][run_idx, 0] = float(err0[2] ** 2 + err0[3] ** 2)
                    nees_4d[f][run_idx, 0] = _nees_4d(err0, P0[:4, :4])
                imm_mu_accum[0] += imm.mu
                continue

            # 1. Alpha-Beta-Gamma
            t0 = time.perf_counter()
            x_abg, P_abg = abg.step(zk, cfg)
            cpu_time_sec["AlphaBetaGamma"] += time.perf_counter() - t0

            # 2. CMKF
            t0 = time.perf_counter()
            x_cm, P_cm = cmkf.step(zk, cfg)
            cpu_time_sec["CMKF"] += time.perf_counter() - t0

            # 3. EKF-CV
            t0 = time.perf_counter()
            x_ekf, P_ekf = ekf.step(zk, cfg)
            cpu_time_sec["EKF_CV"] += time.perf_counter() - t0

            # 4. UKF-CT
            t0 = time.perf_counter()
            x_ukf, P_ukf = ukf.step(zk, cfg)
            cpu_time_sec["UKF_CT"] += time.perf_counter() - t0

            # 5. IMM-UKF
            t0 = time.perf_counter()
            x_imm, P_imm, mu_k = imm.step(zk, cfg)
            cpu_time_sec["IMM_UKF"] += time.perf_counter() - t0
            imm_mu_accum[k] += mu_k

            states_k = {
                "AlphaBetaGamma": (x_abg[:4], P_abg[:4, :4]),
                "CMKF": (x_cm[:4], P_cm[:4, :4]),
                "EKF_CV": (x_ekf[:4], P_ekf[:4, :4]),
                "UKF_CT": (x_ukf[:4], P_ukf[:4, :4]),
                "IMM_UKF": (x_imm[:4], P_imm[:4, :4]),
            }

            for f, (xf, Pf) in states_k.items():
                est_hist[f][k] = xf
                err = xf - truth[k, :4]
                pos_sq_err[f][run_idx, k] = float(err[0] ** 2 + err[1] ** 2)
                vel_sq_err[f][run_idx, k] = float(err[2] ** 2 + err[3] ** 2)
                if f != "AlphaBetaGamma":
                    nees_4d[f][run_idx, k] = _nees_4d(err, Pf)

        if run_idx == 0:
            sample_tracks = est_hist
            sample_meas_xy = meas_xy_run

    pos_rmse_t = {f: np.sqrt(np.mean(pos_sq_err[f], axis=0)) for f in filter_names}
    vel_rmse_t = {f: np.sqrt(np.mean(vel_sq_err[f], axis=0)) for f in filter_names}
    raw_pos_rmse_t = np.sqrt(np.mean(raw_pos_sq_err, axis=0))
    anees_t = {f: np.mean(nees_4d[f], axis=0) for f in filter_names}
    imm_mu_mean = imm_mu_accum / float(n_runs)

    # Exact two-sided 95% chi-square bounds for ANEES of 4-DOF state averaged over n_runs
    dof_total = 4 * n_runs
    anees_lo = float(chi2.ppf(0.025, dof_total) / n_runs)
    anees_hi = float(chi2.ppf(0.975, dof_total) / n_runs)

    # Turn-maneuver mask ([30..45s] U [70..90s])
    turn_mask = ((t >= 30.0) & (t <= 45.0)) | ((t >= 70.0) & (t <= 90.0))
    total_updates = float(n_runs * (n_steps - 1))

    metrics_table = {}
    for f in filter_names:
        in_bounds_pct = (
            float(100.0 * np.mean((anees_t[f][1:] >= anees_lo) & (anees_t[f][1:] <= anees_hi)))
            if f != "AlphaBetaGamma"
            else 0.0
        )
        metrics_table[f] = {
            "overall_pos_rmse_m": float(np.sqrt(np.mean(pos_sq_err[f]))),
            "overall_vel_rmse_mps": float(np.sqrt(np.mean(vel_sq_err[f]))),
            "peak_maneuver_pos_rmse_m": float(np.max(pos_rmse_t[f][turn_mask])),
            "mean_anees_4d": float(np.mean(anees_t[f][1:])) if f != "AlphaBetaGamma" else None,
            "anees_in_95pct_bounds_ratio": in_bounds_pct,
            "cpu_latency_us_per_scan": float(1e6 * cpu_time_sec[f] / total_updates),
        }

    return {
        "scenario": scen,
        "n_runs": n_runs,
        "raw_meas_overall_pos_rmse_m": float(np.sqrt(np.mean(raw_pos_sq_err))),
        "raw_pos_rmse_t": raw_pos_rmse_t,
        "pos_rmse_t": pos_rmse_t,
        "vel_rmse_t": vel_rmse_t,
        "anees_t": anees_t,
        "anees_bounds_95": (anees_lo, anees_hi),
        "imm_mu_mean": imm_mu_mean,
        "sample_tracks": sample_tracks,
        "sample_meas_xy": sample_meas_xy,
        "summary_table": metrics_table,
    }
