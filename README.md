# Maneuvering Radar Target Tracking: EKF, UKF & 3-Model IMM-UKF

Nonlinear radar state estimation and agile maneuvering fighter tracking suite in **Python** and **MATLAB (R2025b)**, evaluating five kinematic tracking filters over a 120-second tactical profile (`CV Ingress -> +4.5g Break Turn -> +7.5 m/s² Supersonic Dash -> -5.0g Reverse S-Turn -> CV Egress`) with nonlinear polar+Doppler radar measurements $\mathbf{z}_k = [R_k, \theta_k, \dot{R}_k]^T$:
- **$\alpha$-$\beta$-$\gamma$ Fixed-Gain Tracker** (lightweight converted-Cartesian baseline)
- **Debiased CMKF** (Lerro & Bar-Shalom unbiased polar-to-Cartesian Converted Measurement Kalman Filter)
- **Extended Kalman Filter (EKF)** (analytic $3\times 4$ range/azimuth/range-rate Jacobian)
- **Unscented Kalman Filter (UKF)** (Van der Merwe scaled sigma points + exact circular azimuth mean)
- **3-Model IMM-UKF** (Interacting Multiple Model fusing **CV**, **CA**, and **Coordinated Turn CT** models via Markov switching)

> 🇹🇷 Detailed Turkish Technical Report: [`docs/TECHNICAL_REPORT_TR.md`](docs/TECHNICAL_REPORT_TR.md)

![Tactical Trajectory Tracking](docs/figures/01_tactical_trajectory_tracking.png)

*2D tactical radar tracking map with zoomed inset on the +4.5g break turn: single-model CV-EKF exhibits severe ballistic overshoot (`663.9 m` peak error), whereas **UKF-CT** and **3-Model IMM-UKF** stay tightly locked onto the aircraft trajectory.*

---

## Nonlinear Measurement & IMM State-Space Architecture

A surveillance/fire-control radar at the origin observes nonlinear polar + radial Doppler measurements corrupted by $\mathbf{v}_k \sim \mathcal{N}(\mathbf{0}, \mathrm{diag}(\sigma_R^2, \sigma_\theta^2, \sigma_{\dot{R}}^2))$:

$$\mathbf{h}(\mathbf{x}) = \begin{bmatrix} \sqrt{p_x^2 + p_y^2} \\[4pt] \mathrm{atan2}(p_y, p_x) \\[4pt] \dfrac{p_x v_x + p_y v_y}{\sqrt{p_x^2 + p_y^2}} \end{bmatrix}$$

```mermaid
flowchart LR
    Z["Polar + Doppler z_k = [R, θ, R_dot]"] --> MIX["IMM Markov Mixing (Π)"]
    MIX --> M1["Model 1: UKF-CV (Low-Noise Cruise)"]
    MIX --> M2["Model 2: UKF-CA (Tangential Dash)"]
    MIX --> M3["Model 3: UKF-CT (Unknown Turn Rate ω)"]
    M1 & M2 & M3 --> LIKE["Log-Likelihood Mode Update μ_j(k)"]
    LIKE --> COMB["Moment-Matched State & Covariance x_hat, P"]
```

---

## 100-Run Monte Carlo Benchmark ($\Delta t = 0.5\text{ s}$, $\sigma_R=15\text{ m}$, $\sigma_\theta=0.3^\circ$, $\sigma_{\dot{R}}=1.5\text{ m/s}$)

*Raw debiased polar-to-Cartesian sensor position RMSE across the scenario: **`110.84 m`**. Theoretical 4-DOF expected ANEES: **`4.00`** (95% $\chi^2$ interval `[3.46, 4.57]`).*

| Tracking Filter | Overall Pos RMSE [m] | Overall Vel RMSE [m/s] | Peak Maneuver Pos RMSE [m] | Mean 4-DOF ANEES | CPU Time / Scan [µs] |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **$\alpha$-$\beta$-$\gamma$ Filter** | 79.32 | 76.76 | 123.23 | — | **20.0 µs** |
| **Debiased CMKF (CV)** | 151.03 | 74.32 | 451.98 | 25.89 *(divergent)* | 98.1 µs |
| **Extended KF (CV)** | 219.45 | 80.49 | 663.88 | 66.23 *(divergent)* | 102.7 µs |
| **Unscented KF (High-$Q$ CT)** | **50.99** | **31.41** | **84.02** | 3.14 *(over-conservative)* | 494.2 µs |
| **3-Model IMM-UKF (CV+CA+CT)** | **56.91** | **39.32** | **120.08** | **3.94 *(consistent!)*** | 1,658.3 µs |

![Monte Carlo RMSE Comparison](docs/figures/02_monte_carlo_rmse_comparison.png)
![IMM Mode Probabilities](docs/figures/03_imm_mode_probabilities.png)

### Why Statistical Consistency (`ANEES = 3.94`) Matters
Single-model trackers face an inescapable **noise-vs-lag dilemma**:
- Low/moderate process noise (`EKF-CV`, `CMKF`) yields smooth cruise tracks but diverges catastrophically during +4.5g / -5g break turns (`ANEES = 66.2`, `Peak RMSE = 663.9 m`).
- High process noise (`UKF-CT` with inflated $Q$) tracks violent turns well (`50.99 m` RMSE), but over-inflates its state covariance during straight-line cruise (`ANEES = 3.14 < 3.46`), degrading data-association gating in multi-target environments.
- **3-Model IMM-UKF** automatically switches between low-noise `CV` ($\mu_{\mathrm{CV}} > 0.90$ in cruise) and high-agility `CT`/`CA` within 2 radar scans, achieving **`56.91 m` RMSE** while maintaining **statistically consistent mean `ANEES = 3.94`** right on the theoretical `4.00` expectation!

![ANEES Consistency](docs/figures/04_anees_consistency_analysis.png)
![Accuracy vs Compute](docs/figures/05_filter_accuracy_vs_compute_tradeoff.png)

---

## Repository Structure

```text
python/
  src/
    radar_scenario.py   # Nonlinear [R, θ, R_dot] sensor, analytic Jacobian & 120s fighter trajectory
    filters.py          # Merwe sigma points, α-β-γ, CMKF, EKF, UKF & 3-Model IMM-UKF
    evaluation.py       # Two-point initiation, 100-run Monte Carlo & 4-DOF ANEES consistency
  run_experiments.py    # Generates all 5 300-DPI figures & results/metrics_summary.json
matlab/
  ekf_ukf_imm_radar_tracker.m   # Verified on MATLAB R2025b (EKF 219.43 m vs IMM 45.11 m)
tests/
  test_tracking_filters.py      # Finite-difference Jacobian, PD covariance & IMM tests
docs/
  figures/
  TECHNICAL_REPORT_TR.md
```

## Quickstart

```bash
pip install -r requirements.txt
python python/run_experiments.py
python -m unittest discover -s tests -v
```

**MATLAB (verified on R2025b, zero toolboxes required):**
```matlab
addpath('matlab');
ekf_ukf_imm_radar_tracker;
```

## License
MIT
