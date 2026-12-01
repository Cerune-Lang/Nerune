"""Unit tests for Phase 11f: Natural-Language Partial Re-Synthesis & 4-Layer Preservation."""

from __future__ import annotations

import unittest

from phase11a_tokenizer import NeruneTokenizer
from phase11e_text_semantic_extraction import (
    make_utf8_recall_batch,
    train_generalized_text_recall_lm,
)
from phase11f_text_partial_resynthesis import (
    evaluate_4layer_preservation_contract,
    make_utf8_aligned_recall_circuit,
    method1_resynth_dead_lane_patch,
    method2_direct_edit_on_trained_model,
    method3_finetune_on_edit_set,
    partition_frozen_eib_sets,
)


class TestPhase11fTextPartialResynthesis(unittest.TestCase):
    def test_four_way_comparison_and_bit_exact_resynth_zero_leakage(self) -> None:
        tok = NeruneTokenizer.byte_tokenizer()
        eval_all = make_utf8_recall_batch(160, tok, seed=116999)
        e_set, i_set, b_set = partition_frozen_eib_sets(eval_all, trigger_char="c")
        calib = make_utf8_recall_batch(120, tok, seed=116100)
        e_calib, _, _ = partition_frozen_eib_sets(calib, trigger_char="c")

        # Method 1: Reverse-synthesized Model A' + dead lane -> 100% E, 0.0 logit diff on I & B!
        model_a = make_utf8_aligned_recall_circuit(tok)
        m1 = method1_resynth_dead_lane_patch(model_a, trigger_char="c", target_char="e", lane_idx=0)
        rep1 = evaluate_4layer_preservation_contract(model_a, m1, tok, e_set, i_set, b_set)
        self.assertEqual(rep1["layer1_string"]["E_override_acc"], 1.0)
        self.assertEqual(rep1["layer1_string"]["I_preservation_acc"], 1.0)
        self.assertEqual(rep1["layer1_string"]["B_boundary_preservation_acc"], 1.0)
        self.assertEqual(rep1["layer3_logit_max_abs_diff"]["I_max_abs_diff"], 0.0)
        self.assertEqual(rep1["layer3_logit_max_abs_diff"]["B_boundary_max_abs_diff"], 0.0)
        self.assertEqual(rep1["layer4_autoregressive_seq_preservation_I"], 1.0)

        # Method 2 & 3 on gradient-trained Model B
        model_b, _ = train_generalized_text_recall_lm(tok, steps=850, batch_size=64, lr=0.01, seed=42)
        m2 = method2_direct_edit_on_trained_model(model_b, calib, tok, trigger_char="c", target_char="e")
        rep2 = evaluate_4layer_preservation_contract(model_b, m2, tok, e_set, i_set, b_set)
        self.assertGreaterEqual(rep2["layer1_string"]["E_override_acc"], 0.50)
        self.assertGreaterEqual(rep2["layer1_string"]["I_preservation_acc"], 0.90)
        self.assertGreater(rep2["layer3_logit_max_abs_diff"]["I_max_abs_diff"], 0.0)

        m3 = method3_finetune_on_edit_set(model_b, e_calib, tok, target_char="e", steps=40, lr=0.01)
        rep3 = evaluate_4layer_preservation_contract(model_b, m3, tok, e_set, i_set, b_set)
        # Fine-tuning on E alone causes severe forgetting & logit drift on I!
        self.assertGreater(rep3["layer3_logit_max_abs_diff"]["I_max_abs_diff"], 1.0)
        self.assertLess(rep3["layer1_string"]["I_preservation_acc"], 0.80)


if __name__ == "__main__":
    unittest.main()
