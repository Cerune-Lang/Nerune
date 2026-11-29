"""Unit tests for Phase 7a: VAE orthogonal latent symmetry (mean-mode), CE7 anisotropic sigma
symmetry-breaking, collapsed latent channel E/I/B, and stochastic noise caveat."""

from __future__ import annotations

import unittest
import numpy as np
from phase7a_vae_latent import apply_orthogonal_latent_rotation, make_demo_vae
from run_phase7a import run_phase7a


class TestPhase7aVAELatent(unittest.TestCase):
    def test_reject_non_orthogonal_rotation(self) -> None:
        vae = make_demo_vae(seed=2026)
        with self.assertRaises(ValueError):
            apply_orthogonal_latent_rotation(vae, 2.0 * np.eye(3))

    def test_vae_orthogonal_symmetry_ce7_and_collapsed_channel(self) -> None:
        obs = run_phase7a()
        self.assertLessEqual(obs["rq7a_1_orthogonal_rotation_invariance"]["mean_mode_max_diff"], 1.0e-12)
        self.assertTrue(obs["rq7a_1_orthogonal_rotation_invariance"]["kl_nonneg_verified"])
        self.assertTrue(obs["ce7_anisotropic_sigma_breaks_orthogonal_symmetry"]["counterexample_triggered"])
        self.assertEqual(obs["rq7a_2_collapsed_latent_channel_eib"]["certified_collapsed_channels"], [2])
        self.assertTrue(obs["rq7a_2_collapsed_latent_channel_eib"]["mean_mode_exact_zero_i_leakage"])
        self.assertLessEqual(obs["rq7a_2_collapsed_latent_channel_eib"]["mean_mode_max_e_err"], 1.0e-12)
        # Stochastic caveat: nonzero std_k=1.0 leaks noise into I-region even when mu_k=0
        self.assertGreater(obs["rq7a_2_collapsed_latent_channel_eib"]["stochastic_i_leakage_when_std_nonzero_audit"], 1.0e-2)


if __name__ == "__main__":
    unittest.main()
