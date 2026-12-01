"""Unit tests for Phase 11h: End-to-End Natural-Language Neural HLS Integrated Pipeline."""

from __future__ import annotations

import unittest

from phase11a_tokenizer import NeruneTokenizer, TokenizerError
from phase11e_text_semantic_extraction import (
    make_utf8_recall_batch,
    train_generalized_text_recall_lm,
    train_memorized_text_recall_lm,
)
from phase11h_nl_hls_integrated import (
    NaturalLanguageHLSRefusalError,
    run_end_to_end_nl_hls_pipeline,
)


class TestPhase11hNLHLSIntegrated(unittest.TestCase):
    def test_end_to_end_nl_hls_pipeline_and_fail_closed_controls(self) -> None:
        tok = NeruneTokenizer.byte_tokenizer()
        das_train = make_utf8_recall_batch(96, tok, seed=118101)
        eval_heldout = make_utf8_recall_batch(128, tok, seed=118102)

        model_gen, _ = train_generalized_text_recall_lm(tok, steps=850, batch_size=64, lr=0.01, seed=42)
        rep = run_end_to_end_nl_hls_pipeline(
            model_gen, tok, das_train, eval_heldout, trigger_char="c", target_char="e", das_steps=80, verify_rust_cli=False
        )
        fl = rep["four_layer_preservation"]
        self.assertEqual(fl["layer1_string"]["E_override_acc"], 1.0)
        self.assertEqual(fl["layer1_string"]["I_preservation_acc"], 1.0)
        self.assertEqual(fl["layer1_string"]["B_boundary_preservation_acc"], 1.0)
        self.assertEqual(fl["layer3_logit_max_abs_diff"]["I_max_abs_diff"], 0.0)
        self.assertEqual(fl["layer3_logit_max_abs_diff"]["B_boundary_max_abs_diff"], 0.0)
        self.assertEqual(fl["layer4_autoregressive_seq_preservation_I"], 1.0)
        self.assertLess(rep["kv_cache_max_abs_logit_diff"], 1.0e-12)
        self.assertTrue(rep["bundle_save_restore"]["reload_decoded_override_exact"])

        # Fail-closed on CE12 memorized model
        mem_set = make_utf8_recall_batch(48, tok, seed=115777)
        model_mem, _ = train_memorized_text_recall_lm(tok, mem_set, steps=220, lr=0.02, seed=777)
        with self.assertRaises(NaturalLanguageHLSRefusalError):
            run_end_to_end_nl_hls_pipeline(model_mem, tok, mem_set, mem_set, das_steps=40, verify_rust_cli=False)

        # Fail-closed on invalid UTF-8
        with self.assertRaises(TokenizerError):
            tok.encode_bytes(b"\xED\xA0\x80")


if __name__ == "__main__":
    unittest.main()
