"""Unit tests for Phase 10e: Neural HLS Reverse Synthesis & Semantic Equivalence Checking."""

from __future__ import annotations

import unittest
import numpy as np

from phase8b_multilayer_causal_lm import (
    make_induction_recall_dataset,
    make_multilayer_causal_lm,
    train_induction_lm,
)
from phase9b_das_subspace_abstraction import train_generalized_induction_lm
from phase10d_algo_to_transformer_synth import (
    AlgorithmicSpec,
    synthesize_algorithm_to_transformer,
)
from phase10e_reverse_synthesis_and_sec import (
    check_semantic_equivalence,
    closed_loop_roundtrip_resynthesis,
    reverse_synthesize_transformer_to_spec,
)


class TestPhase10eReverseSynthesisAndSEC(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec_ar = AlgorithmicSpec(kind="associative_recall", vocab_size=6, seq_len=6)
        cls.art_a = synthesize_algorithm_to_transformer(cls.spec_ar)
        cls.model_b, cls.train_b_info = train_generalized_induction_lm(steps=700, lr=0.01, seed=42)
        cls.das_train_xs, _ = make_induction_recall_dataset(num_seqs=160, seq_len=6, vocab_size=6, seed=88001)
        cls.eval_xs, _ = make_induction_recall_dataset(num_seqs=128, seq_len=6, vocab_size=6, seed=99001)

    def test_positive_sec_model_a_vs_trained_model_b_and_roundtrip(self) -> None:
        sec = check_semantic_equivalence(
            self.art_a.model,
            self.model_b,
            eval_xs=self.eval_xs,
            das_train_xs=self.das_train_xs,
            das_steps=120,
        )
        self.assertTrue(sec["equivalent"])
        self.assertEqual(sec["shared_spec"]["kind"], "associative_recall")
        self.assertGreaterEqual(sec["io_agreement_rate"], 0.99)
        self.assertEqual(sec["model_a"]["certificate"]["alignment_method"], "standard_basis")
        self.assertEqual(sec["model_b"]["certificate"]["alignment_method"], "das_orthogonal")
        self.assertGreaterEqual(sec["model_b"]["certificate"]["causal_iia"], 0.90)
        self.assertGreaterEqual(sec["model_b"]["certificate"]["control_acc"], 0.90)
        self.assertLess(sec["model_b"]["certificate"]["orthonormality_err"], 1.0e-12)

        # Closed-loop B4 round-trip: Trained Model B -> S2 Spec -> NEIR v2 Model A'
        cert_b = reverse_synthesize_transformer_to_spec(
            self.model_b, eval_xs=self.eval_xs, das_train_xs=self.das_train_xs, das_steps=120
        )
        art_rt = closed_loop_roundtrip_resynthesis(cert_b)
        preds_b = np.argmax(self.model_b.forward(self.eval_xs)[:, -1, :], axis=-1)
        preds_rt = np.argmax(art_rt.model.forward(self.eval_xs)[:, -1, :], axis=-1)
        self.assertGreaterEqual(float(np.mean(preds_b == preds_rt)), 0.99)

    def test_negative_controls_reject_ce12_wrong_spec_and_untrained(self) -> None:
        # 1. Wrong spec (first_token_copy)
        art_ftc = synthesize_algorithm_to_transformer(
            AlgorithmicSpec(kind="first_token_copy", vocab_size=6, seq_len=6)
        )
        sec_ftc = check_semantic_equivalence(
            self.art_a.model, art_ftc.model, eval_xs=self.eval_xs, das_train_xs=self.das_train_xs, das_steps=40
        )
        self.assertFalse(sec_ftc["equivalent"])

        # 2. Untrained random model
        model_rand = make_multilayer_causal_lm(
            n_layers=2, vocab_size=6, seq_len=6, d_model=16, n_heads=2, d_ff=32, seed=1234
        )
        cert_rand = reverse_synthesize_transformer_to_spec(
            model_rand, eval_xs=self.eval_xs, das_train_xs=self.das_train_xs, das_steps=40
        )
        self.assertEqual(cert_rand.status, "rejected")
        self.assertIsNone(cert_rand.recovered_spec)

        # 3. CE12 memorized model (overfits 96-seq training set, fails causal/generalization)
        mem_xs, mem_ys = make_induction_recall_dataset(num_seqs=96, seq_len=6, vocab_size=6, seed=777)
        model_mem = make_multilayer_causal_lm(
            n_layers=2, vocab_size=6, seq_len=6, d_model=16, n_heads=2, d_ff=32, seed=777
        )
        train_induction_lm(model_mem, mem_xs, mem_ys, steps=200, lr=0.02)
        cert_mem_heldout = reverse_synthesize_transformer_to_spec(
            model_mem, eval_xs=self.eval_xs, das_train_xs=self.das_train_xs, das_steps=40
        )
        self.assertEqual(cert_mem_heldout.status, "rejected")
        cert_mem_train = reverse_synthesize_transformer_to_spec(
            model_mem, eval_xs=mem_xs, das_train_xs=self.das_train_xs, das_steps=40
        )
        self.assertEqual(cert_mem_train.status, "rejected")


if __name__ == "__main__":
    unittest.main()
