"""Unit tests for Phase 8b: Multi-Layer Causal Transformer LM (Induction / Associative Recall),
multi-layer analytic backward check, symmetry, KV-cache, final-layer E/I, CE11, and scaling."""

from __future__ import annotations

import unittest
import numpy as np

from phase8a_trained_causal_transformer import cross_entropy_logits_loss_and_grad
from phase8b_multilayer_causal_lm import (
    benchmark_multilayer_scaling,
    make_induction_recall_dataset,
    make_multilayer_causal_lm,
    train_induction_lm,
)
from run_phase8b import run_phase8b


class TestPhase8bMultiLayerCausalLM(unittest.TestCase):
    def test_multilayer_analytic_backward_matches_finite_differences(self) -> None:
        xs, ys = make_induction_recall_dataset(num_seqs=2, seq_len=6, vocab_size=6, seed=11)
        model = make_multilayer_causal_lm(
            n_layers=2,
            vocab_size=6,
            seq_len=6,
            d_model=4,
            n_heads=2,
            d_ff=6,
            seed=11,
            reserve_dead_ffn_all_layers=False,
        )
        logits, cache = model.forward_with_cache(xs)
        dlogits = np.zeros_like(logits)
        _, dl = cross_entropy_logits_loss_and_grad(logits[:, -1:, :], ys[:, -1:])
        dlogits[:, -1:, :] = dl
        grads = model.backward(dlogits, cache)

        eps = 1.0e-6
        params = model.param_dict()
        for name in ("tok_emb", "L0.w_q", "L0.w_1", "L1.w_v", "L1.w_2", "w_lm"):
            p = params[name]
            idx = tuple([0] * p.ndim)
            orig = float(p[idx])
            p[idx] = orig + eps
            lp, _ = cross_entropy_logits_loss_and_grad(model.forward(xs)[:, -1:, :], ys[:, -1:])
            p[idx] = orig - eps
            lm, _ = cross_entropy_logits_loss_and_grad(model.forward(xs)[:, -1:, :], ys[:, -1:])
            p[idx] = orig
            self.assertAlmostEqual(float(grads[name][idx]), (lp - lm) / (2.0 * eps), places=5)

    def test_phase8b_induction_symmetry_ce11_and_scaling(self) -> None:
        obs, perf = run_phase8b()
        tr = obs["training"]
        self.assertLess(tr["final_query_loss"], tr["initial_query_loss"] * 0.25)
        self.assertGreaterEqual(tr["final_query_acc"], 0.90)

        r1 = obs["rq8b_1_multilayer_symmetry_and_causality"]
        self.assertLessEqual(r1["multilayer_gauge_max_logit_err"], 1.0e-12)
        self.assertTrue(r1["exact_zero_future_leakage"])
        self.assertLessEqual(r1["kv_cache_max_logit_err"], 1.0e-12)

        r2 = obs["rq8b_2_final_layer_dead_lane_eib"]
        self.assertTrue(r2["exact_zero_i_leakage"])
        self.assertLessEqual(r2["e_region_max_logit_err"], 1.0e-12)

        ce11 = obs["ce11_intermediate_layer_downstream_causal_propagation"]
        self.assertTrue(ce11["counterexample_triggered"])
        self.assertTrue(ce11["exact_zero_past_leakage"])
        self.assertEqual(ce11["l0_non_target_positions_max_diff"], 0.0)

        self.assertEqual(len(perf["scaling_rows"]), 6)

    def test_phase8b_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            make_multilayer_causal_lm(n_layers=0)
        with self.assertRaises(ValueError):
            make_induction_recall_dataset(num_seqs=2, seq_len=7, vocab_size=8)
        with self.assertRaises(ValueError):
            benchmark_multilayer_scaling(repeats=0)
        xs, ys = make_induction_recall_dataset(num_seqs=2, seq_len=6, vocab_size=6, seed=1)
        m = make_multilayer_causal_lm(n_layers=2, vocab_size=6, seq_len=6, d_model=4, n_heads=2, d_ff=6)
        with self.assertRaises(ValueError):
            train_induction_lm(m, xs, ys, steps=0, lr=0.01)
        with self.assertRaises(ValueError):
            train_induction_lm(m, xs, ys, steps=1, lr=float("nan"))


if __name__ == "__main__":
    unittest.main()
