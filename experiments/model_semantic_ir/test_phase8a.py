"""Unit tests for Phase 8a: Trained Causal Transformer LM, analytic gradient check,
trained-weight symmetry/causality/KV-cache, T8 dead-lane editing, CE10, and scaling benchmark."""

from __future__ import annotations

import unittest
import numpy as np

from phase8a_trained_causal_transformer import (
    benchmark_causal_transformer_scaling,
    cross_entropy_logits_loss_and_grad,
    make_causal_transformer_lm,
    make_sequence_dataset,
    train_causal_transformer,
)
from run_phase8a import run_phase8a


class TestPhase8aTrainedCausalTransformer(unittest.TestCase):
    def test_analytic_backward_matches_finite_differences(self) -> None:
        xs, ys = make_sequence_dataset(num_seqs=2, seq_len=4, vocab_size=6, seed=99)
        model = make_causal_transformer_lm(
            vocab_size=6,
            seq_len=4,
            d_model=4,
            n_heads=2,
            d_ff=6,
            seed=99,
            use_final_ln=True,
            reserve_dead_ffn=False,
        )
        logits, cache = model.forward_with_cache(xs)
        _, dlogits = cross_entropy_logits_loss_and_grad(logits, ys)
        grads = model.backward(dlogits, cache)

        eps = 1.0e-6
        params = model.param_dict()
        for name, p in params.items():
            idx = tuple([0] * p.ndim)
            orig = float(p[idx])
            p[idx] = orig + eps
            lp, _ = cross_entropy_logits_loss_and_grad(model.forward(xs), ys)
            p[idx] = orig - eps
            lm, _ = cross_entropy_logits_loss_and_grad(model.forward(xs), ys)
            p[idx] = orig
            num_grad = (lp - lm) / (2.0 * eps)
            self.assertAlmostEqual(
                float(grads[name][idx]),
                num_grad,
                places=5,
                msg=f"Analytic vs numerical grad mismatch for {name}",
            )

    def test_phase8a_trained_lm_verification_and_scaling(self) -> None:
        obs, perf = run_phase8a()
        tr = obs["training"]
        self.assertLess(tr["final_loss"], tr["initial_loss"] * 0.3)
        self.assertGreaterEqual(tr["final_context_acc"], 0.95)

        r1 = obs["rq8a_1_trained_symmetry_and_causality"]
        self.assertLessEqual(r1["mha_gauge_max_logit_err"], 1.0e-12)
        self.assertTrue(r1["exact_zero_future_leakage"])
        self.assertLessEqual(r1["kv_cache_max_logit_err"], 1.0e-12)

        r2 = obs["rq8a_2_trained_ffn_dead_lane_eib"]
        self.assertGreaterEqual(len(r2["certified_dead_units"]), 1)
        self.assertTrue(r2["exact_zero_i_leakage"])
        self.assertLessEqual(r2["e_region_max_logit_err"], 1.0e-12)

        ce10 = obs["ce10_final_layernorm_cross_vocab_coupling"]
        self.assertTrue(ce10["counterexample_triggered"])

        self.assertEqual(len(perf["scaling_rows"]), 8)
        for row in perf["scaling_rows"]:
            self.assertGreater(row["numpy_median_ms"], 0.0)
            self.assertGreater(row["est_neir_memory_bytes"], 0)

    def test_phase8a_rejects_invalid_hyperparameters(self) -> None:
        with self.assertRaises(ValueError):
            make_sequence_dataset(num_seqs=0, seq_len=4, vocab_size=8)
        with self.assertRaises(ValueError):
            make_sequence_dataset(num_seqs=2, seq_len=1, vocab_size=8)
        with self.assertRaises(ValueError):
            make_sequence_dataset(num_seqs=2, seq_len=4, vocab_size=2)
        with self.assertRaises(ValueError):
            benchmark_causal_transformer_scaling(repeats=0)
        xs, ys = make_sequence_dataset(num_seqs=2, seq_len=4, vocab_size=6, seed=1)
        m = make_causal_transformer_lm(vocab_size=6, seq_len=4, d_model=4, n_heads=2, d_ff=6, seed=1)
        with self.assertRaises(ValueError):
            train_causal_transformer(m, xs, ys, steps=0, lr=0.01)
        with self.assertRaises(ValueError):
            train_causal_transformer(m, xs, ys, steps=1, lr=-0.01)


if __name__ == "__main__":
    unittest.main()
