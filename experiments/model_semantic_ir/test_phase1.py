"""Automated verification tests for the Phase 1 Model Semantic IR harness.

Verifies:
  1. Exact IR extraction fidelity on handcrafted Task A and Task B models.
  2. Strict permutation + positive-scaling symmetry invariance of canonical IR
     and of both Stage 1 and Stage 2 write-back results.
  3. Exact Stage 1 and Stage 2 bidirectional pass on handcrafted models.
  4. Negative tests: deliberately corrupted edits MUST be rejected by E/I evaluators
     (preventing false-positive pass bugs in the harness).
"""

from __future__ import annotations

import unittest

import numpy as np

from ir_core import (
    apply_symmetry_transform,
    compare_canonical_signatures,
    extract_model_semantic_ir,
)
from tasks import (
    freeze_heldout_sets,
    get_task_a_edits,
    get_task_b_edits,
    make_task_a_handcrafted,
    make_task_b_handcrafted,
)
from writeback import (
    WriteBackResult,
    apply_stage1_analytical_patch,
    apply_stage2_constrained_solver,
    evaluate_writeback,
)


class TestPhase1ModelSemanticIR(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(424242)
        self.X_eval = rng.uniform(-1.0, 1.0, size=(2000, 2))

    def test_handcrafted_extraction_and_symmetry_task_a(self) -> None:
        m = make_task_a_handcrafted()
        ir = extract_model_semantic_ir(m, task_kind="classification", provenance={"kind": "hc"})
        self.assertEqual(len(ir.boundary_planes), 3)
        self.assertLess(float(np.max(np.abs(m.forward(self.X_eval) - ir.evaluate(self.X_eval)))), 1e-12)

        sym_m, _ = apply_symmetry_transform(m, seed=777)
        sym_ir = extract_model_semantic_ir(
            sym_m, task_kind="classification", provenance={"kind": "hc_sym"}
        )
        matched, diff = compare_canonical_signatures(
            ir.canonical_signature(), sym_ir.canonical_signature()
        )
        self.assertTrue(matched, f"Canonical IR mismatch under symmetry: diff={diff}")

        for edit in get_task_a_edits():
            frozen = freeze_heldout_sets(ir, edit, self.X_eval, margin_eps=0.04)
            self.assertGreater(frozen.X_E.shape[0], 50)
            self.assertGreater(frozen.X_I.shape[0], 200)

            wb1 = apply_stage1_analytical_patch(m, ir, edit)
            wb1_sym = apply_stage1_analytical_patch(sym_m, sym_ir, edit)
            ev1 = evaluate_writeback(m, wb1, frozen, task_kind="classification")
            self.assertTrue(ev1["passed"], f"Stage 1 failed on handcrafted {edit.edit_id}: {ev1}")
            self.assertLess(
                float(np.max(np.abs(wb1.edited_model.forward(self.X_eval) - wb1_sym.edited_model.forward(self.X_eval)))),
                1e-11,
            )

            wb2 = apply_stage2_constrained_solver(m, ir, edit)
            wb2_sym = apply_stage2_constrained_solver(sym_m, sym_ir, edit)
            ev2 = evaluate_writeback(m, wb2, frozen, task_kind="classification")
            self.assertTrue(ev2["passed"], f"Stage 2 failed on handcrafted {edit.edit_id}: {ev2}")
            self.assertEqual(
                float(np.mean(wb2.edited_model.predict_class(self.X_eval) == wb2_sym.edited_model.predict_class(self.X_eval))),
                1.0,
            )
            self.assertLess(
                float(np.max(np.abs(wb2.edited_model.forward(self.X_eval) - wb2_sym.edited_model.forward(self.X_eval)))),
                2e-2,
            )

    def test_handcrafted_extraction_and_symmetry_task_b(self) -> None:
        m = make_task_b_handcrafted()
        ir = extract_model_semantic_ir(m, task_kind="regression", provenance={"kind": "hc"})
        self.assertEqual(len(ir.boundary_planes), 3)
        self.assertEqual(len(ir.regions), 6)
        self.assertLess(float(np.max(np.abs(m.forward(self.X_eval) - ir.evaluate(self.X_eval)))), 1e-12)

        sym_m, _ = apply_symmetry_transform(m, seed=888)
        sym_ir = extract_model_semantic_ir(
            sym_m, task_kind="regression", provenance={"kind": "hc_sym"}
        )
        matched, diff = compare_canonical_signatures(
            ir.canonical_signature(), sym_ir.canonical_signature()
        )
        self.assertTrue(matched, f"Canonical IR mismatch under symmetry: diff={diff}")

        for edit in get_task_b_edits():
            frozen = freeze_heldout_sets(ir, edit, self.X_eval, margin_eps=0.04)
            self.assertGreater(frozen.X_E.shape[0], 100)
            self.assertGreater(frozen.X_I.shape[0], 100)

            wb1 = apply_stage1_analytical_patch(m, ir, edit)
            wb1_sym = apply_stage1_analytical_patch(sym_m, sym_ir, edit)
            ev1 = evaluate_writeback(m, wb1, frozen, task_kind="regression")
            self.assertTrue(ev1["passed"], f"Stage 1 failed on handcrafted {edit.edit_id}: {ev1}")
            self.assertLess(ev1["metrics"]["mae_E"], 1e-12)
            self.assertLess(ev1["metrics"]["mae_I_vs_orig"], 1e-12)
            self.assertLess(
                float(np.max(np.abs(wb1.edited_model.forward(self.X_eval) - wb1_sym.edited_model.forward(self.X_eval)))),
                1e-11,
            )

            wb2 = apply_stage2_constrained_solver(m, ir, edit)
            wb2_sym = apply_stage2_constrained_solver(sym_m, sym_ir, edit)
            ev2 = evaluate_writeback(m, wb2, frozen, task_kind="regression")
            self.assertTrue(ev2["passed"], f"Stage 2 failed on handcrafted {edit.edit_id}: {ev2}")
            self.assertLess(
                float(np.max(np.abs(wb2.edited_model.forward(self.X_eval) - wb2_sym.edited_model.forward(self.X_eval)))),
                1e-4,
            )

    def test_negative_noop_and_corrupted_edits_are_rejected(self) -> None:
        # 1. No-op edit MUST fail efficacy on E
        m_a = make_task_a_handcrafted()
        ir_a = extract_model_semantic_ir(m_a, task_kind="classification", provenance={"kind": "hc"})
        edit_a1 = get_task_a_edits()[0]
        frozen_a1 = freeze_heldout_sets(ir_a, edit_a1, self.X_eval, margin_eps=0.04)
        noop_wb = WriteBackResult(
            stage="stage1_analytical",
            edited_model=m_a.copy(),
            conflict_predicted=False,
            conflict_reasons=[],
            matched_plane_ids=[],
            param_l2_change_canon=0.0,
            diagnostics={},
        )
        ev_noop = evaluate_writeback(m_a, noop_wb, frozen_a1, task_kind="classification")
        self.assertFalse(ev_noop["passed"])
        self.assertIn("insufficient_efficacy", ev_noop["failure_modes"])

        # 2. Global bias shift on regression MUST fail locality on I
        m_b = make_task_b_handcrafted()
        ir_b = extract_model_semantic_ir(m_b, task_kind="regression", provenance={"kind": "hc"})
        edit_b1 = get_task_b_edits()[0]
        frozen_b1 = freeze_heldout_sets(ir_b, edit_b1, self.X_eval, margin_eps=0.04)
        corrupted = m_b.copy()
        corrupted.b2[0] += 1.0
        corrupt_wb = WriteBackResult(
            stage="stage1_analytical",
            edited_model=corrupted,
            conflict_predicted=False,
            conflict_reasons=[],
            matched_plane_ids=[],
            param_l2_change_canon=1.0,
            diagnostics={},
        )
        ev_corrupt = evaluate_writeback(m_b, corrupt_wb, frozen_b1, task_kind="regression")
        self.assertFalse(ev_corrupt["passed"])
        self.assertIn("locality_leakage", ev_corrupt["failure_modes"])


if __name__ == "__main__":
    unittest.main()
