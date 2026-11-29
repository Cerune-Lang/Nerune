"""Unit tests for Phase 5a (noise robustness & non-piecewise-linear curved tabular tasks)."""

from __future__ import annotations

import unittest
import numpy as np

from phase3_highdim import NDReLUMLP
from phase4a_strict_ir import extract_strict_nd_ir_v2
from phase5a_noisy_curved import (
    analyze_bundle_shattering,
    apply_nd_stage1_5_readout_reg,
    apply_strict_bundle_stage1,
    apply_strict_math_dead_alloc,
    evaluate_nd_reg_on_frozen,
    freeze_nd_eib,
    make_4hinge_d6_truth,
    make_curved_risk_tabular_d6,
    make_friedman1_tabular_d6,
    sample_correlated_tabular_d6,
    sample_ood_shell_nd,
    verify_generic_self_consistency,
)


class TestPhase5aNoisyCurved(unittest.TestCase):
    def test_correlated_tabular_sampler_bounds_and_correlation(self) -> None:
        X = sample_correlated_tabular_d6(n=5000, seed=42, rho=0.6)
        self.assertEqual(X.shape, (5000, 6))
        self.assertLessEqual(float(np.max(np.abs(X))), 1.0)
        corr03 = float(np.corrcoef(X[:, 0], X[:, 3])[0, 1])
        corr14 = float(np.corrcoef(X[:, 1], X[:, 4])[0, 1])
        self.assertGreater(corr03, 0.45)
        self.assertLess(corr14, -0.35)

    def test_shattering_metrics_and_algebraic_self_consistency_on_curved_model(self) -> None:
        # Random fragmented ReLU MLP (no crisp semantic bundles, many oblique units)
        rng = np.random.default_rng(12345)
        W1 = rng.normal(0.0, 1.0, size=(16, 6))
        b1 = rng.uniform(-0.3, 0.3, size=(16,))
        W2 = rng.normal(0.0, 0.5, size=(1, 16))
        b2 = np.array([0.1], dtype=np.float64)
        # Make last unit strictly mathematically_dead on [-1, 1]^6
        W1[15] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        b1[15] = -5.0
        m = NDReLUMLP(W1, b1, W2, b2)

        ir = extract_strict_nd_ir_v2(m, "regression", domain_radius=1.0)
        shat = analyze_bundle_shattering(ir)
        self.assertGreaterEqual(shat["n_bundles"], 10)
        self.assertGreater(shat["effective_bundle_count"], 5.0)
        self.assertEqual(shat["state_counts"]["mathematically_dead"], 1)

        X_id = rng.uniform(-1.0, 1.0, size=(1500, 6))
        X_ood = sample_ood_shell_nd(1500, d=6, seed=99)

        # Algebraic self-consistency on the model's OWN top bundle must STILL be exact
        sc = verify_generic_self_consistency(m, ir, X_id, X_ood)
        self.assertTrue(sc["applicable"])
        self.assertTrue(sc["results"]["scale"]["id"]["passed"])
        self.assertEqual(sc["results"]["scale"]["id"]["mae_I"]["value"], 0.0)
        self.assertTrue(sc["results"]["shift"]["ood"]["passed"])
        self.assertEqual(sc["results"]["shift"]["ood"]["mae_I"]["value"], 0.0)

        # Meanwhile a human semantic edit on curved risk task should trigger pre-edit conflict
        # on single-bundle patch, yet succeed with 0.0 leakage via mathematically_dead alloc!
        curved = make_curved_risk_tabular_d6()
        edit = curved["semantic_edit"]
        f_id = freeze_nd_eib(ir, edit, X_id)
        f_ood = freeze_nd_eib(ir, edit, X_ood)

        _, meta_b1 = apply_strict_bundle_stage1(m, ir, edit)
        self.assertTrue(meta_b1["conflict_predicted"])

        m_dead, meta_dead = apply_strict_math_dead_alloc(m, ir, edit)
        self.assertIsNotNone(m_dead)
        self.assertTrue(meta_dead["applicable"])
        assert m_dead is not None
        res_id = evaluate_nd_reg_on_frozen(m, m_dead, f_id)
        res_ood = evaluate_nd_reg_on_frozen(m, m_dead, f_ood)
        self.assertTrue(res_id["passed"])
        self.assertEqual(res_id["mae_I"]["value"], 0.0)
        self.assertTrue(res_ood["passed"])
        self.assertEqual(res_ood["mae_I"]["value"], 0.0)

    def test_friedman1_and_stage1_5_readout_run(self) -> None:
        f1 = make_friedman1_tabular_d6()
        X = f1["sampler"](200, 7)
        Y = f1["oracle_fn"](X)
        self.assertEqual(Y.shape, (200, 1))
        self.assertTrue(np.all(np.isfinite(Y)))

        rng = np.random.default_rng(77)
        m = NDReLUMLP(
            rng.normal(0.0, 0.8, size=(12, 6)),
            rng.uniform(-0.2, 0.2, size=(12,)),
            rng.normal(0.0, 0.3, size=(1, 12)),
            np.array([0.0]),
        )
        ir = extract_strict_nd_ir_v2(m, "regression", domain_radius=1.0)
        edited, meta = apply_nd_stage1_5_readout_reg(m, ir, f1["semantic_edit"], n_anchors=600)
        self.assertEqual(meta["grad_evals"], 0)
        # Layer 1 must remain strictly unchanged
        self.assertTrue(np.array_equal(edited.W1, m.W1))
        self.assertTrue(np.array_equal(edited.b1, m.b1))


if __name__ == "__main__":
    unittest.main()
