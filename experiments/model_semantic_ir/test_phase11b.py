"""Unit tests for Phase 11b: Tokenizer Semantics & Randomized Differential Testing."""

from __future__ import annotations

import unittest

from phase11b_tokenizer_differential import run_randomized_tokenizer_pbt


class TestPhase11bTokenizerDifferential(unittest.TestCase):
    def test_randomized_multilingual_pbt_and_invalid_fuzz_rejections(self) -> None:
        rep = run_randomized_tokenizer_pbt(
            num_strings=120,
            num_fuzz_invalid=40,
            merge_counts=(0, 8, 32),
            seed=11021,
        )
        self.assertEqual(rep["total_roundtrips_verified"], 360)
        self.assertEqual(rep["total_invalid_utf8_rejected"], 40)
        self.assertEqual(rep["total_invalid_tokens_rejected"], 10)
        for entry in rep["per_vocab_summary"]:
            self.assertLessEqual(entry["max_len_ratio_vs_byte"], 1.0)


if __name__ == "__main__":
    unittest.main()
