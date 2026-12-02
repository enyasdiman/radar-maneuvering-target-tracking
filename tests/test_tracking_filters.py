"""Unit tests for EKF, UKF, and 3-Model IMM-UKF Radar Target Tracking Suite."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python.src import (  # noqa: E402
    IMMUKFFilter,
    MerweSigmaPoints,
    RadarSensorConfig,
    UKFFilter,
    nonlinear_radar_measurement,
    radar_measurement_jacobian,
    run_monte_carlo_benchmark,
)


class TrackingFiltersTests(unittest.TestCase):
    def test_analytic_jacobian_matches_finite_differences(self):
        x = np.array([8450.0, -11200.0, 210.0, -145.0, 3.0, -2.0, 0.05], dtype=float)
        H_ana = radar_measurement_jacobian(x, n_state=7)
        eps = 1e-3
        H_num = np.zeros_like(H_ana)
        for j in range(7):
            dx = np.zeros_like(x)
            dx[j] = eps
            H_num[:, j] = (nonlinear_radar_measurement(x + dx) - nonlinear_radar_measurement(x - dx)) / (2.0 * eps)
        np.testing.assert_allclose(H_ana, H_num, atol=1e-9)

    def test_ukf_sigma_weights_and_covariance_pd(self):
        sp = MerweSigmaPoints(n=7, alpha=0.25, beta=2.0, kappa=0.0)
        self.assertAlmostEqual(float(np.sum(sp.wm)), 1.0, places=12)

        x0 = np.array([10000.0, 5000.0, -200.0, 120.0, 0.0, 0.0, 0.08], dtype=float)
        P0 = np.diag([200.0, 200.0, 50.0, 50.0, 10.0, 10.0, 0.01])
        cfg = RadarSensorConfig()
        ukf = UKFFilter(x0, P0, dt=cfg.dt, mode="CT")
        z = nonlinear_radar_measurement(x0)
        _, P_post = ukf.step(z, cfg)
        evals = np.linalg.eigvalsh(P_post)
        self.assertTrue(np.all(evals > 0.0))

    def test_imm_mode_probabilities_sum_to_one(self):
        cfg = RadarSensorConfig()
        x0 = np.array([-12000.0, 15000.0, 240.0, -140.0, 0.0, 0.0, 0.0], dtype=float)
        P0 = np.diag([225.0, 225.0, 100.0, 100.0, 25.0, 25.0, 0.001])
        imm = IMMUKFFilter(x0, P0, dt=cfg.dt)
        for _ in range(10):
            z = nonlinear_radar_measurement(imm.x)
            _, _, mu = imm.step(z, cfg)
            self.assertAlmostEqual(float(np.sum(mu)), 1.0, places=12)
            self.assertTrue(np.all(mu > 0.0))

    def test_imm_ukf_beats_single_model_cv_on_maneuvers(self):
        mc = run_monte_carlo_benchmark(n_runs=12, seed=42)
        tbl = mc["summary_table"]
        self.assertLess(tbl["IMM_UKF"]["overall_pos_rmse_m"], tbl["EKF_CV"]["overall_pos_rmse_m"])
        self.assertLess(tbl["IMM_UKF"]["overall_pos_rmse_m"], tbl["CMKF"]["overall_pos_rmse_m"])
        self.assertLess(tbl["IMM_UKF"]["peak_maneuver_pos_rmse_m"], tbl["EKF_CV"]["peak_maneuver_pos_rmse_m"])


if __name__ == "__main__":
    unittest.main()
