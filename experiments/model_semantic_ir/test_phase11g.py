"""Unit tests for Phase 11g: Cross-Tokenizer String-Level SEC & Boundary-Fusion Counterexample."""

from __future__ import annotations

import unittest

from phase11a_tokenizer import BYTE_OFFSET, MergeRule, NeruneTokenizer
from phase11g_cross_tokenizer_sec import (
    _make_prefix_aware_recall_lm,
    evaluate_string_level_sec,
    make_string_recall_items,
)


class TestPhase11gCrossTokenizerSEC(unittest.TestCase):
    def test_cross_tokenizer_byte_vs_bpe_rotated_sec_and_boundary_fusion_ce(self) -> None:
        items = make_string_recall_items(num_items=128, seed=11701)

        tok_byte = NeruneTokenizer.byte_tokenizer()
        tok_bpe = NeruneTokenizer(
            kind="bpe",
            merges=[MergeRule(left=BYTE_OFFSET + ord("Q"), right=BYTE_OFFSET + ord(":"), merged=260)],
        )
        m_byte = _make_prefix_aware_recall_lm(tok_byte, prefix_token_len=2, n_layers=2, d_model=20, d_ff=40)
        m_bpe = _make_prefix_aware_recall_lm(
            tok_bpe, prefix_token_len=1, n_layers=3, d_model=24, d_ff=48, rotate_seed=11707
        )

        sec = evaluate_string_level_sec(m_byte, tok_byte, m_bpe, tok_bpe, items)
        self.assertTrue(sec["equivalent"])
        self.assertEqual(sec["string_io_agreement"], 1.0)
        self.assertEqual(sec["model_x"]["token_lengths_observed"], [8])
        self.assertEqual(sec["model_y"]["token_lengths_observed"], [7])
        self.assertEqual(sec["model_x"]["string_span_iia"], 1.0)
        self.assertEqual(sec["model_y"]["string_span_iia"], 1.0)
        self.assertEqual(sec["model_x"]["string_span_control"], 1.0)
        self.assertEqual(sec["model_y"]["string_span_control"], 1.0)

        # Boundary-fusion counterexample: merging "a"+"b" -> 261 breaks single-token slot alignment
        tok_fused = NeruneTokenizer(
            kind="bpe",
            merges=[
                MergeRule(left=BYTE_OFFSET + ord("Q"), right=BYTE_OFFSET + ord(":"), merged=260),
                MergeRule(left=BYTE_OFFSET + ord("a"), right=BYTE_OFFSET + ord("b"), merged=261),
            ],
        )
        m_fused = _make_prefix_aware_recall_lm(tok_fused, prefix_token_len=1, n_layers=2, d_model=20, d_ff=40)
        fused_items = [it for it in items if "ab" in it.prompt]
        self.assertGreater(len(fused_items), 5)
        sec_ce = evaluate_string_level_sec(m_byte, tok_byte, m_fused, tok_fused, fused_items)
        self.assertFalse(sec_ce["equivalent"])
        self.assertLess(sec_ce["model_y"]["string_spec_acc"], 0.80)


if __name__ == "__main__":
    unittest.main()
