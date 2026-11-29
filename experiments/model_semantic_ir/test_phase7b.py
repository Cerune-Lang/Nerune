"""Unit tests for Phase 7b: GAN input orthogonal symmetry, dead-lane G/D composition zero-leakage,
non-orthogonal rejection, and CE8 Dirac-GAN simultaneous GDA divergence."""

from __future__ import annotations

import unittest
import numpy as np

from phase7b_gan_game import make_demo_gan, rotate_generator_input
from run_phase7b import run_phase7b


class TestPhase7bGANGame(unittest.TestCase):
    def test_reject_non_orthogonal_generator_rotation(self) -> None:
        gan = make_demo_gan(seed=2026)
        with self.assertRaises(ValueError):
            rotate_generator_input(gan, 2.0 * np.eye(2))

    def test_gan_symmetry_composition_and_dirac_ce8(self) -> None:
        obs = run_phase7b()
        self.assertLessEqual(obs["rq7b_1_generator_orthogonal_symmetry"]["g_max_diff"], 1.0e-12)
        self.assertLessEqual(obs["rq7b_1_generator_orthogonal_symmetry"]["dg_max_diff"], 1.0e-12)
        self.assertTrue(obs["rq7b_2_generator_dead_lane_eib"]["exact_zero_gd_i_leakage"])
        self.assertLessEqual(obs["rq7b_2_generator_dead_lane_eib"]["max_g_e_err"], 1.0e-12)
        self.assertTrue(obs["ce8_dirac_gan_simultaneous_gda_divergence"]["counterexample_triggered"])
        self.assertLessEqual(obs["ce8_dirac_gan_simultaneous_gda_divergence"]["ratio_err"], 1.0e-12)


if __name__ == "__main__":
    unittest.main()
