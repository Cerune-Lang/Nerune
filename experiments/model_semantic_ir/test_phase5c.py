"""Unit tests for Phase 5c (deep L-layer MLPs, IBP dead certification, deep dead-channel chain)."""

from __future__ import annotations

import unittest
import numpy as np

from phase5a_noisy_curved import sample_ood_shell_nd
from phase5c_deep_layers import (
    DeepReLUMLP,
    apply_deep_dead_channel_chain,
    apply_deep_symmetry,
    audit_deep_ibp_and_regions,
    canonicalize_deep_mlp,
    compute_ibp_bounds,
    evaluate_deep_on_frozen,
    freeze_deep_eib,
)


class TestPhase5cDeepLayers(unittest.TestCase):
    def test_four_layer_symmetry_canonicalization_invariance(self) -> None:
        rng = np.random.default_rng(5401)
        dims = [2, 6, 6, 6, 6, 1]  # L = 4 hidden layers
        weights = [rng.normal(0.0, 0.8, size=(dims[l + 1], dims[l])) for l in range(len(dims) - 1)]
        biases = [rng.uniform(-0.2, 0.2, size=(dims[l + 1],)) for l in range(len(dims) - 1)]
        m = DeepReLUMLP(weights, biases)
        X = rng.uniform(-1.0, 1.0, size=(500, 2))

        perms = [rng.permutation(6) for _ in range(4)]
        scales = [rng.uniform(0.4, 2.5, size=(6,)) for _ in range(4)]
        m_sym = apply_deep_symmetry(m, perms, scales)

        # Output equivalence under 4-layer symmetry
        self.assertLessEqual(float(np.max(np.abs(m.forward(X) - m_sym.forward(X)))), 1e-12)

        c1 = canonicalize_deep_mlp(m)
        c2 = canonicalize_deep_mlp(m_sym)
        self.assertLessEqual(float(np.max(np.abs(c1.forward(X) - m.forward(X)))), 1e-12)
        for W1, W2, b1, b2 in zip(c1.weights, c2.weights, c1.biases, c2.biases):
            self.assertLessEqual(float(np.max(np.abs(W1 - W2))), 1e-10)
            self.assertLessEqual(float(np.max(np.abs(b1 - b2))), 1e-10)

    def test_deep_ibp_dead_chain_exact_zero_leakage_4_layers_id_and_ood(self) -> None:
        rng = np.random.default_rng(5402)
        dims = [2, 6, 6, 6, 6, 1]  # L = 4 hidden layers
        weights = [rng.normal(0.0, 0.6, size=(dims[l + 1], dims[l])) for l in range(len(dims) - 1)]
        biases = [rng.uniform(-0.2, 0.2, size=(dims[l + 1],)) for l in range(len(dims) - 1)]
        # Plant 1 guaranteed IBP-dead unit (index 5) in each of the 4 hidden layers
        for l in range(4):
            biases[l][5] = -50.0
        m = DeepReLUMLP(weights, biases)

        X_id = rng.uniform(-1.0, 1.0, size=(2000, 2))
        X_ood = sample_ood_shell_nd(2000, d=2, seed=5403)
        audit = audit_deep_ibp_and_regions(m, X_id[:1000], X_id[1000:], domain_radius=1.0)
        self.assertEqual(audit["ibp_sound_violations"], 0)
        for l in range(4):
            self.assertIn(5, audit["ibp_dead_per_layer"][l])

        n0 = np.array([1.0, 0.0], dtype=np.float64)
        c0 = -0.20
        f_id = freeze_deep_eib(m, n0, c0, 1.2, X_id)
        f_ood = freeze_deep_eib(m, n0, c0, 1.2, X_ood)

        edited, meta = apply_deep_dead_channel_chain(m, audit["ibp_dead_per_layer"], n0, c0, 1.2)
        self.assertIsNotNone(edited)
        self.assertTrue(meta["applicable"])
        assert edited is not None

        r_id = evaluate_deep_on_frozen(m, edited, f_id)
        r_ood = evaluate_deep_on_frozen(m, edited, f_ood)
        self.assertTrue(r_id["passed"])
        self.assertTrue(r_ood["passed"])
        self.assertLessEqual(r_id["mae_E"]["value"], 1e-12)
        self.assertEqual(r_id["mae_I"]["value"], 0.0)
        self.assertLessEqual(r_ood["mae_E"]["value"], 1e-12)
        self.assertEqual(r_ood["mae_I"]["value"], 0.0)


if __name__ == "__main__":
    unittest.main()
