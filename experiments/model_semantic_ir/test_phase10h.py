"""Unit tests for Phase 10h: Integrated End-to-End Neural HLS Pipeline."""

from __future__ import annotations

import unittest

from phase8b_multilayer_causal_lm import (
    make_induction_recall_dataset,
    make_multilayer_causal_lm,
    train_induction_lm,
)
from phase9b_das_subspace_abstraction import train_generalized_induction_lm
from phase10c_resource_cost_model import ResourceBudget
from phase10h_integrated_hls_pipeline import (
    IntegratedPipelineRefusalError,
    run_integrated_neural_hls_pipeline,
)


class TestPhase10hIntegratedHLSPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model_b, _ = train_generalized_induction_lm(steps=700, lr=0.01, seed=42)
        cls.das_train_xs, _ = make_induction_recall_dataset(num_seqs=160, seq_len=6, vocab_size=6, seed=88001)
        cls.eval_xs, _ = make_induction_recall_dataset(num_seqs=192, seq_len=6, vocab_size=6, seed=10899)
        cls.budget_ok = ResourceBudget(max_params=30_000, max_memory_bytes=512_000, max_flops=5_000_000)

    def test_integrated_end_to_end_pipeline_success(self) -> None:
        res = run_integrated_neural_hls_pipeline(
            source_model=self.model_b,
            eval_xs=self.eval_xs,
            das_train_xs=self.das_train_xs,
            budget=self.budget_ok,
            target_d_model=24,
            target_n_layers=3,
            target_d_ff=48,
            basis_seed=10801,
            v_trigger=2,
            v_target=4,
            lane_idx=0,
            das_steps=120,
        )
        self.assertGreaterEqual(res.io_agreement_source_vs_transfer, 0.99)
        self.assertEqual(res.transfer_rotated_iia, 1.0)
        self.assertEqual(res.transfer_rotated_control, 1.0)
        self.assertEqual(res.dead_lanes_after, res.dead_lanes_before - 1)
        self.assertEqual(res.eib_vs_transferred["edit_set_modified_spec_acc"], 1.0)
        self.assertEqual(res.eib_vs_transferred["invariant_set_last_logit_max_abs_diff"], 0.0)
        self.assertEqual(res.eib_vs_transferred["invariant_set_full_matrix_max_abs_diff"], 0.0)
        self.assertEqual(res.eib_vs_original_source["edit_set_modified_spec_acc"], 1.0)
        self.assertGreaterEqual(res.eib_vs_original_source["invariant_set_pred_preservation_acc"], 0.99)

    def test_integrated_pipeline_fail_closed_controls(self) -> None:
        # 1. CE12 memorized source rejected
        mem_xs, mem_ys = make_induction_recall_dataset(num_seqs=96, seq_len=6, vocab_size=6, seed=777)
        model_mem = make_multilayer_causal_lm(
            n_layers=2, vocab_size=6, seq_len=6, d_model=16, n_heads=2, d_ff=32, seed=777
        )
        train_induction_lm(model_mem, mem_xs, mem_ys, steps=200, lr=0.02)
        with self.assertRaises(IntegratedPipelineRefusalError):
            run_integrated_neural_hls_pipeline(
                model_mem, self.eval_xs, self.das_train_xs, budget=self.budget_ok, das_steps=40
            )

        # 2. Tight resource budget rejected
        with self.assertRaises(IntegratedPipelineRefusalError):
            run_integrated_neural_hls_pipeline(
                self.model_b, self.eval_xs, self.das_train_xs, budget=ResourceBudget(max_params=100), das_steps=120
            )

        # 3. Exhausted / invalid dead lane rejected
        with self.assertRaises(IntegratedPipelineRefusalError):
            run_integrated_neural_hls_pipeline(
                self.model_b, self.eval_xs, self.das_train_xs, budget=self.budget_ok, lane_idx=999, das_steps=120
            )


if __name__ == "__main__":
    unittest.main()
