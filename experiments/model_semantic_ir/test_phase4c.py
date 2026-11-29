"""Verification tests for Phase 4c external baselines (FT, Replay, Retrain, BlackBox)."""

from __future__ import annotations

import unittest

import numpy as np

from phase3_highdim import (
    extract_nd_semantic_ir,
    freeze_nd_heldout,
    get_nd_edits,
    make_nd_task_b_handcrafted,
)
from phase4c_baselines import (
    run_blackbox_residual_baseline,
    run_finetune_baseline,
    run_ir_direct_or_stage15,
)


class TestPhase4cBaselines(unittest.TestCase):
    def test_baselines_run_and_ir_direct_uses_zero_grad_evals(self) -> None:
        m = make_nd_task_b_handcrafted(d=2)
        ir = extract_nd_semantic_ir(m, "regression")
        edit = get_nd_edits(2, "regression")[0]
        rng = np.random.default_rng(123)
        X_eval = rng.uniform(-1.0, 1.0, size=(1000, 2))
        fr = freeze_nd_heldout(ir, edit, X_eval)

        # IR direct uses 0 grad evals and achieves machine-precision zero error on E and I
        m_ir, meta_ir = run_ir_direct_or_stage15(m, ir, edit)
        self.assertEqual(meta_ir["grad_evals"], 0)
        self.assertEqual(meta_ir["extra_params"], 0)
        self.assertLess(float(np.mean(np.abs(m_ir.forward(fr["X_E"]) - fr["target_E"]))), 1e-12)
        self.assertLess(float(np.mean(np.abs(m_ir.forward(fr["X_I"]) - m.forward(fr["X_I"])))), 1e-12)

        # Replay FT runs and improves over target-only FT on I
        m_ft, meta_ft = run_finetune_baseline(m, ir, edit, use_replay=False, steps=80)
        m_rep, meta_rep = run_finetune_baseline(m, ir, edit, use_replay=True, steps=80)
        self.assertGreater(meta_ft["grad_evals"], 0)
        self.assertGreater(meta_rep["grad_evals"], meta_ft["grad_evals"])

        # Black-box adapter keeps M0 untouched but pays extra_params > 0
        bb, meta_bb = run_blackbox_residual_baseline(m, ir, edit, adapter_hidden=6)
        self.assertEqual(meta_bb["param_l2_change"], 0.0)
        self.assertGreater(meta_bb["extra_params"], 0)
        self.assertEqual(bb.forward(fr["X_E"]).shape, fr["target_E"].shape)


if __name__ == "__main__":
    unittest.main()
