"""Verification tests for Phase 3 P3-3 (2-layer dead channels & cross-layer L1->L2 tap)."""

from __future__ import annotations

import unittest

import numpy as np

from phase2_ir_v1 import TwoLayerReLUMLP, extract_two_layer_ir
from run_phase3_p33_multilayer import apply_two_layer_dead_channel, eval_2l
from tasks import freeze_heldout_sets, get_task_b_edits, make_task_b_handcrafted


class TestPhase3MultiLayer(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(33333)
        self.X_eval = rng.uniform(-1.0, 1.0, size=(2000, 2))

    def test_paired_l1_l2_dead_channel_exact_zero_leakage(self) -> None:
        # Lift 1-layer handcrafted Task B into 2-layer MLP + 2 dead units in L1 & L2
        b1m = make_task_b_handcrafted()
        W1 = np.vstack([b1m.W1, np.array([[1.0, 0.0], [0.0, 1.0]])])
        b1 = np.concatenate([b1m.b1, np.array([-5.0, -5.0])])
        W2 = np.zeros((5, 5), dtype=np.float64)
        W2[:3, :3] = np.eye(3)
        b2 = np.array([0.0, 0.0, 0.0, -5.0, -5.0], dtype=np.float64)
        W3 = np.hstack([b1m.W2.copy(), np.zeros((1, 2))])
        m2 = TwoLayerReLUMLP(W1, b1, W2, b2, W3, b1m.b2.copy())

        ir = extract_two_layer_ir(m2, "regression")
        for edit in get_task_b_edits():
            frozen = freeze_heldout_sets(ir, edit, self.X_eval, margin_eps=0.04)  # type: ignore[arg-type]
            md, info = apply_two_layer_dead_channel(m2, edit)
            self.assertTrue(info["applicable"])
            self.assertEqual(info["mode"], "paired_l1_l2_dead_channel")
            ev = eval_2l(m2, md, frozen, "regression")  # type: ignore[arg-type]
            self.assertTrue(ev["passed"])
            self.assertLess(ev["mae_E"], 1e-12)
            self.assertLess(ev["mae_I"], 1e-12)

    def test_cross_layer_l1_tap_to_l2_dead_when_l1_has_no_dead_units(self) -> None:
        # L1 has 0 dead units (3 aligned hinges), L2 has 1 dead unit
        b1m = make_task_b_handcrafted()
        W2 = np.zeros((4, 3), dtype=np.float64)
        W2[:3, :3] = np.eye(3)
        b2 = np.array([0.0, 0.0, 0.0, -5.0], dtype=np.float64)
        W3 = np.hstack([b1m.W2.copy(), np.zeros((1, 1))])
        m2 = TwoLayerReLUMLP(b1m.W1.copy(), b1m.b1.copy(), W2, b2, W3, b1m.b2.copy())

        ir = extract_two_layer_ir(m2, "regression")
        edit_b1 = get_task_b_edits()[0]
        frozen = freeze_heldout_sets(ir, edit_b1, self.X_eval, margin_eps=0.04)  # type: ignore[arg-type]
        md, info = apply_two_layer_dead_channel(m2, edit_b1)
        self.assertTrue(info["applicable"])
        self.assertEqual(info["mode"], "cross_layer_l1_tap_to_l2_dead")
        ev = eval_2l(m2, md, frozen, "regression")  # type: ignore[arg-type]
        self.assertTrue(ev["passed"])
        self.assertLess(ev["mae_E"], 1e-12)
        self.assertLess(ev["mae_I"], 1e-12)


if __name__ == "__main__":
    unittest.main()
