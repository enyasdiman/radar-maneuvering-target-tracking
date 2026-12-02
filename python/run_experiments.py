"""Generate all 100-run Monte Carlo tracking figures (300 DPI) and metrics JSON.

Usage (from repo root):
    python python/run_experiments.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.src import RadarSensorConfig, run_monte_carlo_benchmark  # noqa: E402

FIG_DIR = ROOT / "docs" / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.30,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
    }
)
DPI = 300

LABELS = {
    "AlphaBetaGamma": r"$\alpha$-$\beta$-$\gamma$ Fixed-Gain",
    "CMKF": "Debiased CMKF (CV)",
    "EKF_CV": "Extended KF (Polar+Doppler CV)",
    "UKF_CT": "Unscented KF (CT)",
    "IMM_UKF": "3-Model IMM-UKF (CV+CA+CT)",
}
COLORS = {
    "AlphaBetaGamma": "0.45",
    "CMKF": "C1",
    "EKF_CV": "C0",
    "UKF_CT": "C2",
    "IMM_UKF": "C3",
}


def _shade_phases(ax, phases_meta):
    palette = {"CV": "#eef5fb", "CT": "#fde8e8", "CA": "#fff6dc"}
    for ph in phases_meta:
        ax.axvspan(ph["t_start"], ph["t_end"], color=palette[ph["mode"]], alpha=0.65, zorder=0)


def plot_all(mc: dict) -> None:
    scen = mc["scenario"]
    t = scen["t"]
    truth = scen["truth"]
    phases = scen["phases_meta"]
    tracks = mc["sample_tracks"]
    meas_xy = mc["sample_meas_xy"]

    # 1. Bird's-eye tactical trajectory + zoomed inset on +4.5g break turn
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    ax.scatter(
        meas_xy[:, 0] / 1e3,
        meas_xy[:, 1] / 1e3,
        s=11,
        color="0.68",
        alpha=0.65,
        label="Debiased Polar Measurements",
    )
    ax.plot(truth[:, 0] / 1e3, truth[:, 1] / 1e3, "k-", lw=2.2, label="True Agile Fighter Trajectory")
    for k in ("EKF_CV", "UKF_CT", "IMM_UKF"):
        ls = "--" if k == "EKF_CV" else ("-." if k == "UKF_CT" else "-")
        ax.plot(tracks[k][:, 0] / 1e3, tracks[k][:, 1] / 1e3, color=COLORS[k], ls=ls, lw=1.6, label=LABELS[k])
    ax.plot(0.0, 0.0, marker="^", ms=11, color="navy", ls="none", label="Radar Sensor Origin (0, 0)")
    ax.set(
        title="2D Tactical Fighter Trajectory Tracking (+4.5g / -5.0g Evasive Maneuvers)",
        xlabel="East X [km]",
        ylabel="North Y [km]",
    )
    ax.legend(loc="lower left", fontsize=8.8)

    # Inset zoom around Phase 2 (+4.5g break turn, t in [28s, 48s])
    mask_z = (t >= 28.0) & (t <= 48.0)
    axins = inset_axes(ax, width="41%", height="42%", loc="upper right", borderpad=1.5)
    axins.scatter(meas_xy[mask_z, 0] / 1e3, meas_xy[mask_z, 1] / 1e3, s=12, color="0.72")
    axins.plot(truth[mask_z, 0] / 1e3, truth[mask_z, 1] / 1e3, "k-", lw=2.0)
    axins.plot(tracks["EKF_CV"][mask_z, 0] / 1e3, tracks["EKF_CV"][mask_z, 1] / 1e3, "--", color=COLORS["EKF_CV"], lw=1.5)
    axins.plot(tracks["UKF_CT"][mask_z, 0] / 1e3, tracks["UKF_CT"][mask_z, 1] / 1e3, "-.", color=COLORS["UKF_CT"], lw=1.5)
    axins.plot(tracks["IMM_UKF"][mask_z, 0] / 1e3, tracks["IMM_UKF"][mask_z, 1] / 1e3, "-", color=COLORS["IMM_UKF"], lw=1.8)
    axins.set_title("Zoom: +4.5g Break Turn", fontsize=8.5)
    axins.tick_params(labelsize=7.5)

    fig.savefig(FIG_DIR / "01_tactical_trajectory_tracking.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    # 2. 100-Run Monte Carlo Position & Velocity RMSE
    fig, axes = plt.subplots(2, 1, figsize=(13.2, 7.4), sharex=True)
    _shade_phases(axes[0], phases)
    _shade_phases(axes[1], phases)
    axes[0].plot(t, mc["raw_pos_rmse_t"], color="0.75", lw=1.0, label="Raw Polar Measurement RMSE")
    for k in ("AlphaBetaGamma", "CMKF", "EKF_CV", "UKF_CT", "IMM_UKF"):
        lw = 2.1 if k == "IMM_UKF" else 1.45
        axes[0].plot(t, mc["pos_rmse_t"][k], color=COLORS[k], lw=lw, label=LABELS[k])
        axes[1].plot(t, mc["vel_rmse_t"][k], color=COLORS[k], lw=lw, label=LABELS[k])

    axes[0].set(title="100-Run Monte Carlo Position & Velocity RMSE Across Maneuver Phases", ylabel="Position RMSE [m]", xlim=(0, 120))
    axes[0].legend(fontsize=8.3, ncol=3, loc="upper left")
    axes[1].set(xlabel="Time [s]", ylabel="Velocity RMSE [m/s]", xlim=(0, 120))
    for ph in phases:
        mid = 0.5 * (ph["t_start"] + ph["t_end"])
        axes[1].text(mid, axes[1].get_ylim()[1] * 0.90, ph["mode"], ha="center", fontsize=8.5, fontweight="bold", color="0.3")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_monte_carlo_rmse_comparison.png", dpi=DPI)
    plt.close(fig)

    # 3. IMM Mode Probabilities vs Ground-Truth Acceleration/G-Load
    mu = mc["imm_mu_mean"]
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 6.8), sharex=True)
    _shade_phases(axes[0], phases)
    axes[0].plot(t, mu[:, 0], lw=2.0, color="C0", label=r"$\mu_{\mathrm{CV}}(t)$ — Constant Velocity")
    axes[0].plot(t, mu[:, 1], lw=2.0, color="C1", label=r"$\mu_{\mathrm{CA}}(t)$ — Tangential Constant Accel")
    axes[0].plot(t, mu[:, 2], lw=2.0, color="C3", label=r"$\mu_{\mathrm{CT}}(t)$ — Coordinated Turn")
    axes[0].set(
        title="Dynamic IMM-UKF Mode Probability Switching (100-Run Mean)",
        ylabel="Mode Probability $\\mu_j(t)$",
        ylim=(-0.03, 1.05),
    )
    axes[0].legend(loc="center right", fontsize=9)

    axes[1].plot(t, scen["g_load"], lw=1.8, color="purple", label="Total Normal+Tangential G-Load [g]")
    axes[1].plot(t, scen["a_tan"] / 9.80665, lw=1.5, ls="--", color="C1", label="Tangential Accel [g]")
    axes[1].set(xlabel="Time [s]", ylabel="True Aircraft Load [g]", xlim=(0, 120))
    axes[1].legend(loc="upper right", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_imm_mode_probabilities.png", dpi=DPI)
    plt.close(fig)

    # 4. ANEES Statistical Filter Consistency Analysis
    lo, hi = mc["anees_bounds_95"]
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 6.8), sharex=True)
    for k in ("CMKF", "EKF_CV", "UKF_CT", "IMM_UKF"):
        axes[0].semilogy(t[1:], mc["anees_t"][k][1:], color=COLORS[k], lw=1.6, label=LABELS[k])
    axes[0].axhspan(lo, hi, color="limegreen", alpha=0.22, label=f"95% $\\chi^2$ Consistency Band [{lo:.2f}, {hi:.2f}]")
    axes[0].set(
        title="4-DOF Average Normalized Estimation Error Squared (ANEES) — Log Scale",
        ylabel="ANEES (log scale)",
    )
    axes[0].legend(fontsize=8.5, loc="upper left")

    axes[1].plot(t[1:], mc["anees_t"]["UKF_CT"][1:], color=COLORS["UKF_CT"], lw=1.5, ls="--", label=LABELS["UKF_CT"])
    axes[1].plot(t[1:], mc["anees_t"]["IMM_UKF"][1:], color=COLORS["IMM_UKF"], lw=1.9, label=LABELS["IMM_UKF"])
    axes[1].axhspan(lo, hi, color="limegreen", alpha=0.25, label="95% $\\chi^2$ Acceptance Region")
    axes[1].axhline(4.0, color="k", ls=":", lw=1.0, label="Ideal Expected Value E[NEES] = 4.0")
    axes[1].set(
        title="Zoomed Linear Scale Demonstrating IMM-UKF Covariance Consistency",
        xlabel="Time [s]",
        ylabel="ANEES",
        xlim=(0, 120),
        ylim=(1.5, 9.5),
    )
    axes[1].legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_anees_consistency_analysis.png", dpi=DPI)
    plt.close(fig)

    # 5. Accuracy vs Compute Latency Trade-Off
    tbl = mc["summary_table"]
    order = ["AlphaBetaGamma", "CMKF", "EKF_CV", "UKF_CT", "IMM_UKF"]
    short = [r"$\alpha$-$\beta$-$\gamma$", "CMKF", "EKF-CV", "UKF-CT", "IMM-UKF"]
    pos_vals = [tbl[k]["overall_pos_rmse_m"] for k in order]
    peak_vals = [tbl[k]["peak_maneuver_pos_rmse_m"] for k in order]
    lat_vals = [tbl[k]["cpu_latency_us_per_scan"] for k in order]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    x = np.arange(len(order))
    w = 0.37
    axes[0].bar(x - w / 2, pos_vals, width=w, color="C0", label="Overall Position RMSE [m]")
    axes[0].bar(x + w / 2, peak_vals, width=w, color="C3", label="Peak Maneuver Lag RMSE [m]")
    axes[0].axhline(mc["raw_meas_overall_pos_rmse_m"], color="0.4", ls="--", lw=1.2, label=f"Raw Sensor RMSE ({mc['raw_meas_overall_pos_rmse_m']:.1f} m)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short)
    axes[0].set(title="Tracking Error Comparison (100 Monte Carlo Runs)", ylabel="Position Error [m]")
    axes[0].legend(fontsize=8.3)

    for k, sh in zip(order, short):
        axes[1].scatter(tbl[k]["cpu_latency_us_per_scan"], tbl[k]["overall_pos_rmse_m"], s=110, color=COLORS[k], zorder=4)
        axes[1].annotate(
            sh,
            (tbl[k]["cpu_latency_us_per_scan"], tbl[k]["overall_pos_rmse_m"]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].set_xscale("log")
    axes[1].set(
        title="Accuracy vs. Per-Scan CPU Compute Latency",
        xlabel="CPU Time per Radar Scan Update [µs] (log scale)",
        ylabel="Overall Position RMSE [m]",
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_filter_accuracy_vs_compute_tradeoff.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    cfg = RadarSensorConfig(dt=0.5, duration=120.0, sigma_r=15.0, sigma_theta_deg=0.3, sigma_r_dot=1.5)
    mc = run_monte_carlo_benchmark(n_runs=100, seed=2026, cfg=cfg)
    plot_all(mc)

    out_json = {
        "sensor_config": {
            "dt_s": cfg.dt,
            "duration_s": cfg.duration,
            "sigma_r_m": cfg.sigma_r,
            "sigma_theta_deg": cfg.sigma_theta_deg,
            "sigma_r_dot_mps": cfg.sigma_r_dot,
        },
        "n_monte_carlo_runs": mc["n_runs"],
        "raw_measurement_pos_rmse_m": mc["raw_meas_overall_pos_rmse_m"],
        "anees_95pct_bounds_4dof": list(mc["anees_bounds_95"]),
        "filters": mc["summary_table"],
    }
    (RES_DIR / "metrics_summary.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print("Tracking Monte Carlo complete.")
    for k, v in mc["summary_table"].items():
        print(
            f"{k:15s}: PosRMSE={v['overall_pos_rmse_m']:6.2f} m | VelRMSE={v['overall_vel_rmse_mps']:6.2f} m/s | "
            f"PeakTurn={v['peak_maneuver_pos_rmse_m']:6.2f} m | ANEES={str(round(v['mean_anees_4d'],2)) if v['mean_anees_4d'] else 'N/A':>6s} | "
            f"CPU={v['cpu_latency_us_per_scan']:6.1f} us"
        )
