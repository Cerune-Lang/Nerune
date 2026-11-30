"""Unit tests for Phase 11c: Tiny Causal Language Model & Dataset Split Audit."""

from __future__ import annotations

import unittest

from phase11a_tokenizer import NeruneTokenizer
from phase11c_tiny_causal_lm import (
    audit_dataset_split,
    make_tiny_dialogue_corpus,
    train_tiny_causal_lm,
)


class TestPhase11cTinyCausalLM(unittest.TestCase):
    def test_dataset_split_audit_clean_and_catches_overlap(self) -> None:
        train_docs, val_docs = make_tiny_dialogue_corpus(seed=11301)
        rep = audit_dataset_split(train_docs, val_docs)
        self.assertTrue(rep["clean"])
        self.assertEqual(rep["exact_cross_split_overlap"], 0)
        self.assertEqual(rep["normalized_cross_split_overlap"], 0)

        # Injecting a leaked document must fail audit
        with self.assertRaises(ValueError):
            audit_dataset_split(train_docs, val_docs + [train_docs[0]])

    def test_tiny_lm_trains_and_reduces_loss_on_byte_and_bpe_real_text(self) -> None:
        train_docs, val_docs = make_tiny_dialogue_corpus(seed=11301)
        tok_byte = NeruneTokenizer.byte_tokenizer()
        _, rep_byte = train_tiny_causal_lm(
            train_docs,
            val_docs,
            tok_byte,
            n_layers=2,
            d_model=32,
            n_heads=2,
            d_ff=64,
            seq_len=48,
            steps=25,
            batch_size=12,
            lr=0.02,
            seed=42,
        )
        self.assertLess(rep_byte["final_train_loss"], rep_byte["initial_train_loss"] * 0.5)
        self.assertGreater(rep_byte["val_acc"], 0.40)
        self.assertGreater(rep_byte["inference_tokens_per_sec"], 0.0)
        self.assertGreater(rep_byte["param_count"], 0)

        tok_bpe = NeruneTokenizer.train_bpe(train_docs, num_merges=32)
        _, rep_bpe = train_tiny_causal_lm(
            train_docs,
            val_docs,
            tok_bpe,
            n_layers=2,
            d_model=32,
            n_heads=2,
            d_ff=64,
            seq_len=48,
            steps=20,
            batch_size=12,
            lr=0.02,
            seed=42,
        )
        self.assertLess(rep_bpe["final_train_loss"], rep_bpe["initial_train_loss"] * 0.5)
        self.assertGreater(rep_bpe["val_acc"], 0.15)


if __name__ == "__main__":
    unittest.main()
