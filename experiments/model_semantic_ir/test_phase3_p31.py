"""Verification tests for Phase 3 P3-1 (grid-free high-dimensional IR in R^d)."""

from __future__ import annotations

import unittest

import numpy as np

from phase3_highdim import (
    NDReLUMLP,
    apply_nd_bundle_stage1,
    apply_nd_dead_unit_alloc,
    apply_nd_symmetry_transform,
    compare_nd_signatures,
    evaluate_nd_edit,
    extract_nd_semantic_ir,
    freeze_nd_heldout,
    get_nd_edits,
    make_nd_task_a_handcrafted,
    make_nd_task_b_handcrafted,
)


class TestPhase3HighDim(unittest.TestCase):
    def test_exact_l1_dead_vs_rare_corner_distinction_d16(self) -> None:
        # Unit 0: provably dead on [-1, 1]^16 (||w||_1 = 16 * 0.1 = 1.6, b = -1.7 => max = -0.1 < 0)
        # Unit 1: rare-corner unit (||w||_1 = 1.6, b = -1.5 => active only near corner (+1,...,+1), volume ~ 2^-16!)
        # Unit 2: provably always-on (||w||_1 = 1.6, b = +1.7 => min = +0.1 > 0)
        d = 16
        W1 = np.full((3, d), 0.1, dtype=np.float64)
        b1 = np.array([-1.7, -1.5, +1.7], dtype=np.float64)
        W2 = np.array([[1.0, 1.0, 1.0]], dtype=np.float64)
        b2 = np.array([0.0], dtype=np.float64)
        m = NDReLUMLP(W1, b1, W2, b2)

        ir = extract_nd_semantic_ir(m, "regression", probe_samples=2048, probe_seed=42)
        self.assertEqual(ir.provably_dead_indices, [0])
        self.assertEqual(ir.empirically_dead_non_provable_indices, [1])
        self.assertEqual(ir.unit_summary["provably_always_on"], 1)
        self.assertEqual(ir.unit_summary["empirically_dead_rare_corner"], 1)

        # Verify exact IR evaluation even at the extreme rare corner (+1, ..., +1)
        X_corner = np.ones((1, d), dtype=np.float64)
        self.assertAlmostEqual(
            float(m.forward(X_corner)[0, 0]), float(ir.evaluate(X_corner)[0, 0]), places=12
        )

    def test_nd_handcrafted_symmetry_and_bundle_edit_d8_d16_d32(self) -> None:
        for d in (8, 16, 32):
            rng = np.random.default_rng(100 + d)
            X_eval = rng.uniform(-1.0, 1.0, size=(2000, d))

            for kind, m in (
                ("classification", make_nd_task_a_handcrafted(d)),
                ("regression", make_nd_task_b_handcrafted(d)),
            ):
                ir = extract_nd_semantic_ir(m, kind)
                self.assertLess(float(np.max(np.abs(m.forward(X_eval) - ir.evaluate(X_eval)))), 1e-12)
                sym_m, _ = apply_nd_symmetry_transform(m, seed=500 + d)
                sym_ir = extract_nd_semantic_ir(sym_m, kind)
                ok, diff = compare_nd_signatures(ir.canonical_signature(), sym_ir.canonical_signature())
                self.assertTrue(ok, f"Symmetry mismatch at d={d} {kind}: diff={diff}")

            # Verify exact Bundle Stage 1 and Provably-Dead Allocation on d-D Task B
            mb = make_nd_task_b_handcrafted(d)
            # Add 2 provably dead units
            W1 = np.vstack([mb.W1, np.zeros((2, d))])
            W1[3, 0] = 1.0
            W1[4, 1] = 1.0
            b1 = np.concatenate([mb.b1, np.array([-2.0, -2.0])])
            W2 = np.hstack([mb.W2, np.array([[1.0, 1.0]])])
            mb_dead = NDReLUMLP(W1, b1, W2, mb.b2.copy())
            irb = extract_nd_semantic_ir(mb_dead, "regression")
            self.assertEqual(len(irb.provably_dead_indices), 2)

            for edit in get_nd_edits(d, "regression"):
                frozen = freeze_nd_heldout(irb, edit, X_eval)
                m1, _ = apply_nd_bundle_stage1(mb_dead, irb, edit)
                ev1 = evaluate_nd_edit(mb_dead, m1, frozen, "regression")
                self.assertTrue(ev1["passed"], f"d={d} Bundle S1 failed: {ev1}")
                self.assertLess(ev1["mae_E"], 1e-12)
                self.assertLess(ev1["mae_I_vs_orig"], 1e-12)

                md, dd = apply_nd_dead_unit_alloc(mb_dead, irb, edit)
                self.assertTrue(dd["applicable"])
                evd = evaluate_nd_edit(mb_dead, md, frozen, "regression")  # type: ignore[arg-type]
                self.assertTrue(evd["passed"], f"d={d} Dead alloc failed: {evd}")
                self.assertLess(evd["mae_E"], 1e-12)
                self.assertLess(evd["mae_I_vs_orig"], 1e-12)


if __name__ == "__main__":
    unittest.main()
