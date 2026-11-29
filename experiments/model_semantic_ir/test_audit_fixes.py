"""Regression tests for bugs identified in the Phase 1-5c critical audit."""

from __future__ import annotations

import unittest
import numpy as np

from phase3_highdim import NDReLUMLP
from phase4b_generic_blind import evaluate_generic_writeback
from phase5b_smooth_activations import GELU_MIN_Z, SILU_MIN_Z, get_activation_spec


class TestAuditFixes(unittest.TestCase):
    def test_evaluate_generic_writeback_rejects_empty_E_or_I(self) -> None:
        m = NDReLUMLP(
            W1=np.array([[1.0, 0.0]], dtype=np.float64),
            b1=np.array([0.0], dtype=np.float64),
            W2=np.array([[1.0]], dtype=np.float64),
            b2=np.array([0.0], dtype=np.float64),
        )
        X_nonempty = np.array([[0.5, 0.0]], dtype=np.float64)
        X_empty = np.zeros((0, 2), dtype=np.float64)

        # Empty E must fail (not vacuously pass!)
        frozen_empty_e = {
            "X_E": X_empty,
            "target_E": np.zeros((0, 1)),
            "X_I": X_nonempty,
            "target_I": m.forward(X_nonempty),
            "n_E": 0,
            "n_I": 1,
            "n_B": 0,
        }
        res_e = evaluate_generic_writeback(m, m, frozen_empty_e, "regression")
        self.assertFalse(res_e["passed"])
        self.assertEqual(res_e["n_E"], 0)

        # Empty I must also fail
        frozen_empty_i = {
            "X_E": X_nonempty,
            "target_E": m.forward(X_nonempty),
            "X_I": X_empty,
            "target_I": np.zeros((0, 1)),
            "n_E": 1,
            "n_I": 0,
            "n_B": 0,
        }
        res_i = evaluate_generic_writeback(m, m, frozen_empty_i, "regression")
        self.assertFalse(res_i["passed"])
        self.assertEqual(res_i["n_I"], 0)

        # Classification empty E must also fail
        m_cls = NDReLUMLP(
            W1=np.array([[1.0, 0.0]], dtype=np.float64),
            b1=np.array([0.0], dtype=np.float64),
            W2=np.array([[1.0], [-1.0]], dtype=np.float64),
            b2=np.array([0.0, 0.0], dtype=np.float64),
        )
        frozen_cls_empty = {
            "X_E": X_empty,
            "target_E": np.zeros((0,), dtype=np.int64),
            "X_I": X_nonempty,
            "target_I": np.array([0], dtype=np.int64),
            "n_E": 0,
            "n_I": 1,
            "n_B": 0,
        }
        res_cls = evaluate_generic_writeback(m_cls, m_cls, frozen_cls_empty, "classification")
        self.assertFalse(res_cls["passed"])

    def test_sup_linear_gap_analytic_exact_on_positive_interior_extrema(self) -> None:
        # Must capture exact positive-side interior peak z = +|z*| on GELU and SiLU
        # even over a wide interval where coarse grids miss the peak!
        dense = np.linspace(0.01, 20.0, 200001)
        for name, pos_crit in (
            ("gelu", abs(GELU_MIN_Z)),
            ("silu", abs(SILU_MIN_Z)),
            ("softplus_b5", None),
            ("relu", None),
        ):
            spec = get_activation_spec(name)
            analytic = spec.sup_linear_gap_on_interval(0.01, 20.0)
            emp = float(np.max(np.abs(spec.fn(dense) - dense)))
            self.assertGreaterEqual(analytic + 1e-12, emp)
            if pos_crit is not None:
                peak = float(abs(spec.fn(np.array([pos_crit]))[0] - pos_crit))
                self.assertAlmostEqual(analytic, peak, places=12)


if __name__ == "__main__":
    unittest.main()
