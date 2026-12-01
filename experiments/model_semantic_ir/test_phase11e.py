"""Unit tests for Phase 11e: Natural-Language Level Semantic Extraction (Probe vs Causal IIA)."""

from __future__ import annotations

import unittest

from phase11a_tokenizer import NeruneTokenizer
from phase11e_text_semantic_extraction import (
    extract_text_s2_semantics,
    make_utf8_recall_batch,
    train_generalized_text_recall_lm,
    train_memorized_text_recall_lm,
)


class TestPhase11eTextSemanticExtraction(unittest.TestCase):
    def test_generalized_utf8_lm_certified_and_ce12_memorizer_rejected_despite_high_probe(self) -> None:
        tok = NeruneTokenizer.byte_tokenizer()
        das_train = make_utf8_recall_batch(96, tok, seed=115801)
        eval_heldout = make_utf8_recall_batch(96, tok, seed=115802)

        model_gen, _ = train_generalized_text_recall_lm(tok, steps=850, batch_size=64, lr=0.01, seed=42)
        rep_gen = extract_text_s2_semantics(model_gen, tok, das_train, eval_heldout, das_steps=100)
        self.assertEqual(rep_gen["status"], "certified")
        self.assertEqual(rep_gen["recovered_s2_spec"], "utf8_kv_associative_recall")
        self.assertGreaterEqual(rep_gen["utf8_text_acc"], 0.90)
        self.assertGreaterEqual(rep_gen["causal_intervention"]["slot_causal_iia"], 0.90)
        self.assertGreaterEqual(rep_gen["causal_intervention"]["slot_non_matched_control_acc"], 0.90)
        self.assertGreaterEqual(rep_gen["causal_intervention"]["das_query_bottleneck_iia"], 0.85)
        self.assertLess(rep_gen["causal_intervention"]["orthonormality_err"], 1.0e-12)

        # CE12 memorized model: 100% train acc & high correlational probe, yet REJECTED by causal IIA!
        mem_set = make_utf8_recall_batch(48, tok, seed=115777)
        model_mem, _ = train_memorized_text_recall_lm(tok, mem_set, steps=220, lr=0.02, seed=777)
        rep_mem_train = extract_text_s2_semantics(model_mem, tok, mem_set, mem_set, das_steps=60)
        self.assertEqual(rep_mem_train["status"], "rejected")
        self.assertGreaterEqual(rep_mem_train["utf8_text_acc"], 0.95)
        self.assertGreaterEqual(rep_mem_train["correlational_linear_probe_acc"], 0.90)
        self.assertLess(rep_mem_train["causal_intervention"]["slot_non_matched_control_acc"], 0.75)


if __name__ == "__main__":
    unittest.main()
