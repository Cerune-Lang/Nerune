"""Verification tests for Phase 4b (task-agnostic Generic IR Edit DSL & blind discovery)."""

from __future__ import annotations

import unittest

import numpy as np

from phase3_highdim import NDReLUMLP, make_nd_task_b_handcrafted
from phase4a_strict_ir import extract_strict_nd_ir_v2
from phase4b_generic_blind import (
    GenericIREditOp,
    apply_generic_bundle_patch,
    apply_generic_math_dead_alloc,
    blind_discover_rules_1layer,
    evaluate_generic_writeback,
    freeze_generic_eib,
    score_blind_discovery_against_sealed_truth,
)


class TestPhase4bGenericBlind(unittest.TestCase):
    def test_task_agnostic_generic_dsl_zero_oracle_roundtrip(self) -> None:
        # Take an arbitrary 8D regression MLP + 2 mathematically dead units; edit purely by IR bundle_id!
        d = 8
        base = make_nd_task_b_handcrafted(d)
        W1 = np.vstack([base.W1, np.zeros((2, d))])
        W1[3, 0] = 1.0
        W1[4, 1] = 1.0
        b1 = np.concatenate([base.b1, np.array([-3.0, -3.0])])
        W2 = np.hstack([base.W2, np.array([[1.0, 1.0]])])
        m = NDReLUMLP(W1, b1, W2, base.b2.copy())

        rng = np.random.default_rng(4444)
        X_eval = rng.uniform(-1.0, 1.0, size=(2000, d))

        # Blind discovery produces bundle IDs without any oracle reference
        disc = blind_discover_rules_1layer(m, "regression", min_sig_output_norm=0.2)
        self.assertEqual(disc["discovered_count"], 3)
        ir = disc["ir"]
        bid = disc["top_bundle_id"]

        for op in (
            GenericIREditOp(op_type="shift_bundle", bundle_id=bid, delta_offset=+0.15),
            GenericIREditOp(
                op_type="scale_bundle_output",
                bundle_id=bid,
                delta_output_vec=np.array([+0.75], dtype=np.float64),
            ),
        ):
            frozen = freeze_generic_eib(ir, op, X_eval)
            self.assertGreater(frozen["n_E"], 100)
            self.assertGreater(frozen["n_I"], 100)

            m_bp = apply_generic_bundle_patch(m, ir, op)
            ev_bp = evaluate_generic_writeback(m, m_bp, frozen, "regression")
            self.assertTrue(ev_bp["passed"])
            self.assertLessEqual(ev_bp["mae_E"]["value"], 1e-12)
            self.assertLessEqual(ev_bp["mae_I"]["value"], 1e-12)

            m_du, st = apply_generic_math_dead_alloc(m, ir, op)
            self.assertTrue(st["applicable"])
            ev_du = evaluate_generic_writeback(m, m_du, frozen, "regression")  # type: ignore[arg-type]
            self.assertTrue(ev_du["passed"])
            self.assertLessEqual(ev_du["mae_E"]["value"], 1e-12)
            self.assertLessEqual(ev_du["mae_I"]["value"], 1e-12)

    def test_blind_scoring_detects_false_discoveries_and_misses(self) -> None:
        true_n = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        true_o = [-0.2, -0.3]
        disc_rules = [
            {"bundle_id": "B0", "normal": [1.0, 0.0], "offset": -0.2},  # TP
            {"bundle_id": "B1", "normal": [0.7071, 0.7071], "offset": 0.0},  # FP (spurious oblique)
        ]
        sc = score_blind_discovery_against_sealed_truth(disc_rules, true_n, true_o)
        self.assertEqual(sc["true_positives"], 1)
        self.assertEqual(sc["false_discoveries"], 1)
        self.assertEqual(sc["missed_truths"], 1)
        self.assertAlmostEqual(sc["precision"], 0.5)
        self.assertAlmostEqual(sc["recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
