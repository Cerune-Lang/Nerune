"""Unit tests for Phase 9a: Causal Abstraction & Human-Readable Algorithm Extraction."""

from __future__ import annotations

import unittest

from phase8b_multilayer_causal_lm import make_induction_recall_dataset, make_multilayer_causal_lm
from phase9a_causal_abstraction import evaluate_causal_abstraction
from run_phase9a import run_phase9a


class TestPhase9aCausalAbstraction(unittest.TestCase):
    def test_aligned_induction_lm_certified_and_ce12_memorized_rejected(self) -> None:
        obs = run_phase9a()
        al = obs["aligned_induction_lm"]
        self.assertEqual(al["heldout_query_acc"], 1.0)
        self.assertGreaterEqual(al["causal_abstraction"]["matched_iia"], 0.95)
        self.assertGreaterEqual(al["causal_abstraction"]["control_preservation_rate"], 0.95)
        self.assertTrue(al["certified_faithful"])
        self.assertIn("CERTIFIED FAITHFUL", al["human_readable_report"])

        ce12 = obs["ce12_memorized_lm_unaligned_contrast"]
        self.assertGreaterEqual(ce12["train_query_acc"], 0.95)
        self.assertLess(ce12["causal_abstraction"]["matched_iia"], 0.50)
        self.assertTrue(ce12["counterexample_triggered"])
        self.assertIn("REJECTED", ce12["human_readable_report"])

    def test_rejects_invalid_max_pairs(self) -> None:
        xs, ys = make_induction_recall_dataset(num_seqs=4, seq_len=6, vocab_size=6, seed=1)
        m = make_multilayer_causal_lm(n_layers=2, vocab_size=6, seq_len=6, d_model=4, n_heads=2, d_ff=6)
        with self.assertRaises(ValueError):
            evaluate_causal_abstraction(m, xs, ys, max_pairs=0)


if __name__ == "__main__":
    unittest.main()
