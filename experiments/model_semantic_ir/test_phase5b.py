"""Unit tests for Phase 5b (smooth activations: Softplus, GELU, SiLU)."""

from __future__ import annotations

import unittest
import numpy as np

from phase5b_smooth_activations import (
    SmoothMLP,
    apply_permutation_only,
    apply_positive_scaling_only,
    apply_sharpness_controlled_quasi_dead_alloc,
    evaluate_smooth_on_frozen,
    extract_smooth_semantic_ir,
    freeze_hard_hinge_eib_2d,
    get_activation_spec,
)


class TestPhase5bSmoothActivations(unittest.TestCase):
    def test_symmetry_group_shrinkage_relu_vs_smooth(self) -> None:
        rng = np.random.default_rng(101)
        W1 = np.array([[1.2, -0.5], [-0.8, 1.1], [0.4, 0.9]], dtype=np.float64)
        b1 = np.array([-0.2, 0.1, -0.3], dtype=np.float64)
        W2 = np.array([[1.5, -1.0, 0.8]], dtype=np.float64)
        b2 = np.array([0.25], dtype=np.float64)
        X = rng.uniform(-1.0, 1.0, size=(500, 2))
        perm = np.array([2, 0, 1])
        scales = np.array([2.5, 0.4, 3.0])

        for act_name in ("relu", "softplus_b5", "gelu", "silu"):
            act = get_activation_spec(act_name)
            m = SmoothMLP(W1, b1, W2, b2, act)
            ir = extract_smooth_semantic_ir(m, domain_radius=1.0)
            # Exact extraction fidelity
            self.assertLessEqual(float(np.max(np.abs(m.forward(X) - ir.evaluate_exact_ir(X)))), 1e-12)

            # Permutation symmetry MUST hold for all activations
            m_perm = apply_permutation_only(m, perm)
            ir_perm = extract_smooth_semantic_ir(m_perm, domain_radius=1.0)
            self.assertEqual(ir.canonical_signature(), ir_perm.canonical_signature())
            self.assertLessEqual(float(np.max(np.abs(m.forward(X) - m_perm.forward(X)))), 1e-12)

            # Positive scaling symmetry holds ONLY for ReLU and BREAKS for smooth activations!
            m_scale = apply_positive_scaling_only(m, scales)
            scale_diff = float(np.max(np.abs(m.forward(X) - m_scale.forward(X))))
            if act_name == "relu":
                self.assertLessEqual(scale_diff, 1e-12)
            else:
                self.assertGreater(scale_diff, 1e-2)

    def test_non_monotonic_interval_bound_soundness_gelu_and_silu(self) -> None:
        # Construct unit whose pre-activation interval [-2.5, -0.1] strictly contains
        # both GELU_MIN_Z (-0.7518) and SILU_MIN_Z (-1.2785), where |phi(z)| peaks INSIDE!
        rng = np.random.default_rng(202)
        X = rng.uniform(-1.0, 1.0, size=(10000, 2))
        for act_name in ("gelu", "silu", "softplus_b2", "softplus_b10", "relu"):
            act = get_activation_spec(act_name)
            W1 = np.array([[1.2, 0.0], [1.0, 0.0]], dtype=np.float64)
            b1 = np.array([-1.3, -12.0], dtype=np.float64)  # u0: [-2.5, -0.1], u1: [-13, -11]
            W2 = np.array([[2.0, 1.5]], dtype=np.float64)
            b2 = np.array([0.0], dtype=np.float64)
            m = SmoothMLP(W1, b1, W2, b2, act)
            ir = extract_smooth_semantic_ir(m, domain_radius=1.0, eps_dead=1e-3)

            # Verify analytic bound is >= empirical max for every unit
            for i, u in enumerate(ir.units):
                emp = float(np.max(np.abs(W2[0, i] * act.fn(X @ W1[i] + b1[i]))))
                self.assertLessEqual(emp, u.analytic_sup_contrib + 1e-12)

            # Unit 0 in GELU/SiLU dips significantly negative, so it must NOT be quasi-dead!
            if act_name in ("gelu", "silu"):
                self.assertEqual(ir.units[0].state, "active_transition")
                self.assertEqual(ir.units[1].state, "epsilon_quasi_dead")
            elif act_name == "relu":
                self.assertEqual(ir.units[0].state, "mathematically_dead")
                self.assertEqual(ir.units[1].state, "mathematically_dead")

            # Pruned IR error must NEVER exceed quasi_dead_error_upper_bound
            pruned_err = float(np.max(np.abs(m.forward(X) - ir.evaluate_pruned_ir(X))))
            self.assertLessEqual(pruned_err, ir.quasi_dead_error_upper_bound + 1e-12)

    def test_sharpness_controlled_quasi_dead_alloc_reduces_tail_leakage(self) -> None:
        rng = np.random.default_rng(303)
        X = rng.uniform(-1.0, 1.0, size=(3000, 2))
        n0 = np.array([1.0, 0.0], dtype=np.float64)
        c0 = -0.20

        for act_name in ("softplus_b2", "silu", "gelu"):
            act = get_activation_spec(act_name)
            m = SmoothMLP(
                W1=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64),
                b1=np.array([-0.1, -15.0], dtype=np.float64),  # unit 1 is epsilon_quasi_dead
                W2=np.array([[1.0, 1.0]], dtype=np.float64),
                b2=np.array([0.2], dtype=np.float64),
                activation=act,
            )
            ir = extract_smooth_semantic_ir(m, domain_radius=1.0, eps_dead=1e-4)
            self.assertEqual(len(ir.quasi_dead_indices), 1)
            frozen = freeze_hard_hinge_eib_2d(ir, n0, c0, 1.5, X, margin_eps=0.04)

            m_low, meta_low = apply_sharpness_controlled_quasi_dead_alloc(
                m, ir, n0, c0, 1.5, gamma_alloc=1.0, margin_eps=0.04
            )
            m_high, meta_high = apply_sharpness_controlled_quasi_dead_alloc(
                m, ir, n0, c0, 1.5, gamma_alloc=40.0, margin_eps=0.04
            )
            assert m_low is not None and m_high is not None
            r_low = evaluate_smooth_on_frozen(m, m_low, frozen)
            r_high = evaluate_smooth_on_frozen(m, m_high, frozen)

            # Analytic bound must soundly upper-bound actual max_I
            self.assertLessEqual(r_low["max_I"]["value"], meta_low["analytic_total_I_bound"] + 1e-12)
            self.assertLessEqual(r_high["max_I"]["value"], meta_high["analytic_total_I_bound"] + 1e-12)
            # High sharpness must crush tail leakage and pass cleanly!
            self.assertLess(r_high["max_I"]["value"], r_low["max_I"]["value"] * 0.05)
            self.assertTrue(r_high["passed"])


if __name__ == "__main__":
    unittest.main()
