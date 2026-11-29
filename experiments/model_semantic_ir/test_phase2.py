"""Automated verification tests for Phase 2 (IR v1 and Hypotheses H1-H4)."""

from __future__ import annotations

import unittest

import numpy as np

from ir_core import ReLUMLP, apply_symmetry_transform, extract_model_semantic_ir
from phase2_ir_v1 import (
    TwoLayerReLUMLP,
    apply_dead_unit_allocation_patch,
    apply_stage1_5_readout_patch,
    apply_stage1_bundle_patch,
    apply_stage2_stabilized_solver,
    apply_two_layer_symmetry_transform,
    build_plane_bundles,
    compare_two_layer_signatures,
    extract_pairwise_decision_boundaries,
    extract_two_layer_ir,
)
from tasks import (
    freeze_heldout_sets,
    get_task_a_edits,
    get_task_b_edits,
    make_task_a_handcrafted,
    make_task_b_handcrafted,
)
from writeback import evaluate_writeback


class TestPhase2ModelSemanticIR(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(77777)
        self.X_eval = rng.uniform(-1.0, 1.0, size=(2000, 2))

    def test_h2_plane_bundle_merges_split_parallel_units(self) -> None:
        # Split the right hinge of handcrafted Task B into two parallel half-weight units
        base = make_task_b_handcrafted()
        W1 = np.vstack([base.W1, np.array([[2.0, 0.0]])])
        b1 = np.concatenate([base.b1, np.array([-0.40])])
        W2 = np.hstack([base.W2.copy(), np.array([[0.375]])])
        W2[0, 0] = 0.75  # 0.75 * ReLU(x1-0.2) + 0.375 * ReLU(2x1-0.4) = 1.5 * ReLU(x1-0.2)
        split_model = ReLUMLP(W1, b1, W2, base.b2.copy())

        self.assertLess(
            float(np.max(np.abs(base.forward(self.X_eval) - split_model.forward(self.X_eval)))),
            1e-12,
        )
        ir = extract_model_semantic_ir(split_model, "regression", {"kind": "split"})
        self.assertEqual(len(ir.boundary_planes), 4)
        bundles = build_plane_bundles(ir)
        self.assertEqual(len(bundles), 3)

        edit_b1 = get_task_b_edits()[0]
        frozen = freeze_heldout_sets(ir, edit_b1, self.X_eval, margin_eps=0.04)
        wb = apply_stage1_bundle_patch(split_model, ir, edit_b1)
        ev = evaluate_writeback(split_model, wb, frozen, "regression")
        self.assertTrue(ev["passed"])
        self.assertFalse(ev["conflict_predicted"])
        self.assertLess(ev["metrics"]["mae_E"], 1e-12)
        self.assertLess(ev["metrics"]["mae_I_vs_orig"], 1e-12)

    def test_h3a_dead_unit_reactivation_exact_zero_leakage(self) -> None:
        # Add two provably dead units (b = -5.0 on [-1, 1]^2) to handcrafted Task B
        base = make_task_b_handcrafted()
        W1 = np.vstack([base.W1, np.array([[1.0, 0.0], [0.0, 1.0]])])
        b1 = np.concatenate([base.b1, np.array([-5.0, -5.0])])
        W2 = np.hstack([base.W2, np.array([[1.0, -1.0]])])
        with_dead = ReLUMLP(W1, b1, W2, base.b2.copy())
        ir = extract_model_semantic_ir(with_dead, "regression", {"kind": "with_dead"})
        self.assertEqual(ir.unit_summary["dead"], 2)

        for edit in get_task_b_edits():
            frozen = freeze_heldout_sets(ir, edit, self.X_eval, margin_eps=0.04)
            wb, status = apply_dead_unit_allocation_patch(with_dead, ir, edit)
            self.assertTrue(status["applicable"])
            self.assertIsNotNone(wb)
            ev = evaluate_writeback(with_dead, wb, frozen, "regression")  # type: ignore[arg-type]
            self.assertTrue(ev["passed"], f"Dead-unit alloc failed for {edit.edit_id}: {ev}")
            self.assertLess(ev["metrics"]["mae_E"], 1e-12)
            self.assertLess(ev["metrics"]["mae_I_vs_orig"], 1e-12)

        # Model with zero dead units must cleanly report not applicable
        ir_no_dead = extract_model_semantic_ir(base, "regression", {"kind": "no_dead"})
        wb_none, status_none = apply_dead_unit_allocation_patch(
            base, ir_no_dead, get_task_b_edits()[0]
        )
        self.assertIsNone(wb_none)
        self.assertFalse(status_none["applicable"])
        self.assertEqual(status_none["reason"], "insufficient_dead_units")

    def test_h1_and_h3b_classification_extensions(self) -> None:
        m = make_task_a_handcrafted()
        ir = extract_model_semantic_ir(m, "classification", {"kind": "hc"})
        boundaries = extract_pairwise_decision_boundaries(ir)
        self.assertGreater(len(boundaries), 0)

        # On handcrafted Task A, A3 (relabel TOP -> LEFT) is solvable by readout-only Stage 1.5
        edit_a3 = get_task_a_edits()[2]
        frozen = freeze_heldout_sets(ir, edit_a3, self.X_eval, margin_eps=0.04)
        wb15 = apply_stage1_5_readout_patch(m, ir, edit_a3)
        ev15 = evaluate_writeback(m, wb15, frozen, "classification")
        self.assertTrue(ev15["passed"], f"Stage 1.5 failed on handcrafted A3: {ev15}")

        # Stage 2 stabilized symmetry check on handcrafted A1
        sym_m, _ = apply_symmetry_transform(m, seed=555)
        sym_ir = extract_model_semantic_ir(sym_m, "classification", {"kind": "hc_sym"})
        edit_a1 = get_task_a_edits()[0]
        frozen_a1 = freeze_heldout_sets(ir, edit_a1, self.X_eval, margin_eps=0.04)
        wb2 = apply_stage2_stabilized_solver(m, ir, edit_a1)
        wb2_sym = apply_stage2_stabilized_solver(sym_m, sym_ir, edit_a1)
        ev2 = evaluate_writeback(m, wb2, frozen_a1, "classification")
        self.assertTrue(ev2["passed"])
        self.assertEqual(
            float(
                np.mean(
                    wb2.edited_model.predict_class(self.X_eval)
                    == wb2_sym.edited_model.predict_class(self.X_eval)
                )
            ),
            1.0,
        )
        self.assertLess(
            float(np.max(np.abs(wb2.edited_model.forward(self.X_eval) - wb2_sym.edited_model.forward(self.X_eval)))),
            5e-2,
        )

    def test_h4b_two_layer_mlp_exact_extraction_and_symmetry(self) -> None:
        rng = np.random.default_rng(12345)
        m = TwoLayerReLUMLP(
            W1=rng.normal(0.0, 1.0, size=(5, 2)),
            b1=rng.uniform(-0.3, 0.3, size=(5,)),
            W2=rng.normal(0.0, 0.8, size=(4, 5)),
            b2=rng.uniform(-0.2, 0.2, size=(4,)),
            W3=rng.normal(0.0, 0.8, size=(2, 4)),
            b3=rng.uniform(-0.1, 0.1, size=(2,)),
        )
        ir = extract_two_layer_ir(m, task_kind="regression")
        self.assertLess(float(np.max(np.abs(m.forward(self.X_eval) - ir.evaluate(self.X_eval)))), 1e-12)

        sym_m, _ = apply_two_layer_symmetry_transform(m, seed=999)
        self.assertLess(
            float(np.max(np.abs(m.forward(self.X_eval) - sym_m.forward(self.X_eval)))), 1e-12
        )
        sym_ir = extract_two_layer_ir(sym_m, task_kind="regression")
        matched, diff = compare_two_layer_signatures(
            ir.canonical_signature(), sym_ir.canonical_signature()
        )
        self.assertTrue(matched, f"2-layer canonical IR mismatch under symmetry: diff={diff}")


if __name__ == "__main__":
    unittest.main()
