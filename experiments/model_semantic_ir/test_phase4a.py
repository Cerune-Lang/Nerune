"""Automated verification tests for Phase 4a (IR v2 strict contracts)."""

from __future__ import annotations

import unittest

import numpy as np

from phase2_ir_v1 import TwoLayerReLUMLP
from phase3_highdim import NDReLUMLP
from phase4a_strict_ir import (
    classify_error_tier,
    extract_strict_nd_ir_v2,
    extract_strict_two_layer_ir_v2,
)


class TestPhase4aStrictIRv2(unittest.TestCase):
    def test_five_state_unit_separation_including_constant_active_bugfix(self) -> None:
        # 6 hidden units on D = [-1, 1]^2 covering all distinct states:
        #   0: mathematically_dead (w=[1,0], b=-1.5 => max=-0.5 <= 0)
        #   1: constant_active (w=[0,0], b=+2.0, v=+3.0 => contributes +6.0 everywhere!)
        #   2: mathematically_always_on (w=[0.5, 0], b=+1.0, v=+2.0 => min=+0.5 >= 0)
        #   3: exact_zero_output (w=[1,0], b=0.0, v=0.0 => active but exact 0 output)
        #   4: negligible_contrib (w=[1,0], b=0.0, v=1e-9 => active, max_contrib=1e-9 < 1e-7)
        #   5: observed_boundary (w=[1,0], b=-0.2, v=+1.5)
        W1 = np.array(
            [
                [1.0, 0.0],
                [0.0, 0.0],
                [0.5, 0.0],
                [1.0, 0.0],
                [1.0, 0.0],
                [1.0, 0.0],
            ],
            dtype=np.float64,
        )
        b1 = np.array([-1.5, 2.0, 1.0, 0.0, 0.0, -0.2], dtype=np.float64)
        W2 = np.array([[5.0, 3.0, 2.0, 0.0, 1e-9, 1.5]], dtype=np.float64)
        b2 = np.array([0.25], dtype=np.float64)
        m = NDReLUMLP(W1, b1, W2, b2)

        ir = extract_strict_nd_ir_v2(m, "regression", domain_radius=1.0, contrib_tol=1e-7)
        self.assertEqual(ir.state_indices("mathematically_dead"), [0])
        self.assertEqual(ir.state_indices("constant_active"), [1])
        self.assertEqual(ir.state_indices("mathematically_always_on"), [2])
        self.assertEqual(ir.state_indices("exact_zero_output"), [3])
        self.assertEqual(ir.state_indices("negligible_contrib"), [4])
        self.assertEqual(ir.state_indices("observed_boundary"), [5])

        # Verify constant_active unit (+6.0) was NOT dropped (fixes Phase 3 latent bug!)
        rng = np.random.default_rng(42)
        X = rng.uniform(-1.0, 1.0, size=(1000, 2))
        diff = float(np.max(np.abs(m.forward(X) - ir.evaluate_canonical_planes(X))))
        self.assertLessEqual(diff, ir.uncertainty["negligible_error_upper_bound"] + 1e-12)
        self.assertGreater(diff, 0.0)  # negligible unit 4 contributes ~1e-9, tracked transparently!
        self.assertEqual(ir.guarantee_level["canonical_plane_evaluation"], "within_tolerance")

    def test_error_tier_distinction(self) -> None:
        self.assertEqual(classify_error_tier(0.0, 1e-3), "exact_zero")
        self.assertEqual(classify_error_tier(4.44e-16, 1e-3), "machine_precision")
        self.assertEqual(classify_error_tier(1e-7, 1e-3), "within_tolerance")
        self.assertEqual(classify_error_tier(2e-3, 1e-3), "exceeds_tolerance")

    def test_two_layer_region_table_reports_unknown_misses_explicitly(self) -> None:
        # Build a 2-layer MLP with a thin active strip near x1 > 0.96 that a coarse 5x5 grid
        # only hits at x1 = 1.0, or better: a narrow sliver between grid points x1 in (0.05, 0.45)
        # Wait: a 3x3 grid has x1 in {-1, 0, +1}, so a unit active ONLY on x1 > 0.5 and x2 > 0.5
        # vs x1 in (0.1, 0.9) cleanly tests miss detection!
        W1 = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float64)
        b1 = np.array([-0.2, 0.8], dtype=np.float64)  # strip 0.2 < x1 < 0.8 (missed by 3x3 grid {-1,0,1}!)
        W2 = np.array([[1.0, 1.0]], dtype=np.float64)
        b2 = np.array([-0.5], dtype=np.float64)
        W3 = np.array([[1.0]], dtype=np.float64)
        b3 = np.array([0.0], dtype=np.float64)
        m = TwoLayerReLUMLP(W1, b1, W2, b2, W3, b3)

        ir_coarse = extract_strict_two_layer_ir_v2(m, "regression", probe_steps=3)
        X_sliver = np.array([[0.5, 0.0], [0.6, 0.0]], dtype=np.float64)
        rt = ir_coarse.evaluate_region_table(X_sliver)
        # Must explicitly report misses rather than silently falling back to canon_model!
        self.assertEqual(rt["unknown_region_count"], 2)
        self.assertTrue(np.all(np.isnan(rt["predictions"])))


if __name__ == "__main__":
    unittest.main()
