"""Unit tests for Phase 7c: DDPM/DDIM exact reverse recovery, CE9 high-noise error amplification,
and time-localized reserved dead-lane editing on eps_theta(x_t, t)."""

from __future__ import annotations

import unittest
import numpy as np

from phase7c_diffusion_ddim import (
    certify_noise_mlp_dead_units,
    ddim_forward_sample,
    ddim_predict_x0,
    ddim_reverse_step,
    make_demo_noise_mlp,
    make_linear_beta_schedule,
)
from run_phase7c import run_phase7c


class TestPhase7cDiffusionDDIM(unittest.TestCase):
    def test_ddim_rejects_invalid_alpha_bar(self) -> None:
        with self.assertRaises(ValueError):
            ddim_predict_x0(np.zeros((1, 2)), np.zeros((1, 2)), 0.0)
        with self.assertRaises(ValueError):
            ddim_predict_x0(np.zeros((1, 2)), np.zeros((1, 2)), 1.5)
        with self.assertRaises(ValueError):
            ddim_predict_x0(np.zeros((1, 2)), np.zeros((1, 2)), float("nan"))
        with self.assertRaises(ValueError):
            ddim_forward_sample(np.zeros((1, 2)), np.zeros((1, 2)), -0.1)
        with self.assertRaises(ValueError):
            ddim_reverse_step(np.zeros((1, 2)), np.zeros((1, 2)), 0.5, 1.2)
        with self.assertRaises(ValueError):
            make_linear_beta_schedule(0)
        with self.assertRaises(ValueError):
            make_linear_beta_schedule(10, 0.01, 1.0)
        with self.assertRaises(ValueError):
            certify_noise_mlp_dead_units(make_demo_noise_mlp(), -1.0)

    def test_ddim_recovery_ce9_and_time_gated_edit(self) -> None:
        obs = run_phase7c()
        self.assertLessEqual(obs["rq7c_1_ddim_exact_recovery"]["max_step_x0_recovery_err"], 1.0e-12)
        self.assertLessEqual(obs["rq7c_1_ddim_exact_recovery"]["final_x0_recovery_err"], 1.0e-12)
        self.assertTrue(obs["ce9_high_noise_error_amplification"]["counterexample_triggered"])
        self.assertGreater(obs["ce9_high_noise_error_amplification"]["amplification_factor"], 95.0)
        self.assertTrue(obs["rq7c_2_time_localized_dead_lane_eib"]["exact_zero_early_t_leakage"])
        self.assertLessEqual(obs["rq7c_2_time_localized_dead_lane_eib"]["late_t_max_e_err"], 1.0e-12)


if __name__ == "__main__":
    unittest.main()
