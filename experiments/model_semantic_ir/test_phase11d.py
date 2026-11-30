"""Unit tests for Phase 11d: Persistent KV-Cache, Sampling, Stop Contracts & Tiny Chat Save/Restore."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from phase8b_multilayer_causal_lm import make_multilayer_causal_lm
from phase11a_tokenizer import NeruneTokenizer
from phase11d_tiny_chat import (
    GenerationBudgetError,
    TinyChatSession,
    generate_with_kv_cache,
    load_tiny_chat_bundle,
    save_tiny_chat_bundle,
    verify_kv_cache_vs_uncached_parity,
)


class TestPhase11dTinyChat(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = NeruneTokenizer.byte_tokenizer()
        cls.model = make_multilayer_causal_lm(
            n_layers=2,
            vocab_size=cls.tok.vocab_size,
            seq_len=32,
            d_model=16,
            n_heads=2,
            d_ff=32,
            seed=11401,
            reserve_dead_ffn_all_layers=False,
        )

    def test_kv_cache_matches_uncached_to_machine_precision(self) -> None:
        rep = verify_kv_cache_vs_uncached_parity(self.model, self.tok, "user: hi\nassistant:", max_new_tokens=8)
        self.assertGreaterEqual(rep["steps_compared"], 1)
        self.assertLess(rep["max_abs_logit_diff"], 1.0e-12)

    def test_sampling_determinism_stop_contracts_and_bundle_save_restore(self) -> None:
        prompt = "user: hello\nassistant:"
        g1 = generate_with_kv_cache(
            self.model, self.tok, prompt, max_new_tokens=6, strategy="sample", temperature=0.7, top_k=5, top_p=0.9, seed=99
        )
        g2 = generate_with_kv_cache(
            self.model, self.tok, prompt, max_new_tokens=6, strategy="sample", temperature=0.7, top_k=5, top_p=0.9, seed=99
        )
        self.assertEqual(g1.generated_ids, g2.generated_ids)
        self.assertIn(g1.stop_reason, ("eos", "max_new_tokens", "context_limit"))

        # Tight KV budget must fail closed
        with self.assertRaises(GenerationBudgetError):
            generate_with_kv_cache(self.model, self.tok, prompt, max_new_tokens=4, max_kv_memory_bytes=64)

        # Save / restore bundle + TinyChatSession exact match + tamper rejection
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "bundle"
            save_tiny_chat_bundle(self.model, self.tok, bdir)
            m_rt, t_rt = load_tiny_chat_bundle(bdir)
            s1 = TinyChatSession(self.model, self.tok, max_new_tokens=5)
            s2 = TinyChatSession(m_rt, t_rt, max_new_tokens=5)
            r1 = s1.send("hello", strategy="greedy")
            r2 = s2.send("hello", strategy="greedy")
            self.assertEqual(r1.generated_ids, r2.generated_ids)

            # Tamper weights -> SHA-256 mismatch
            wpath = bdir / "model_weights.npz"
            wpath.write_bytes(wpath.read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                load_tiny_chat_bundle(bdir)


if __name__ == "__main__":
    unittest.main()
