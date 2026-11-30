"""Unit tests for Phase 11a: Reversible UTF-8 Byte Tokenizer & Deterministic BPE."""

from __future__ import annotations

import unittest

from phase11a_tokenizer import (
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    NeruneTokenizer,
    PAD_ID,
    TokenizerError,
    UNK_ID,
)


class TestPhase11aTokenizer(unittest.TestCase):
    def test_byte_and_bpe_exact_roundtrip_unicode_emoji_combining_nul_and_specials(self) -> None:
        corpus = [
            "user: hello nerune\nassistant: hello user\n",
            "user: こんにちは\nassistant: こんにちは、Nerune です。\n",
            "user: 😀🇯🇵\nassistant: e\u0301 and \u00e9 and \x00\n",
        ]
        tok_byte = NeruneTokenizer.byte_tokenizer()
        tok_bpe = NeruneTokenizer.train_bpe(corpus, num_merges=24)

        samples = [
            "",
            "Hello, Nerune!",
            "日本語テスト：可逆性・決定性",
            "😀🚀🇯🇵👨‍👩‍👧‍👦",
            "e\u0301",  # NFD combining acute
            "\u00e9",   # NFC precomposed
            "a\x00b\x00c",
            "<PAD><BOS><EOS><UNK>",
        ]
        for s in samples:
            for tok in (tok_byte, tok_bpe):
                ids = tok.encode(s, add_bos=True, add_eos=True)
                self.assertEqual(ids[0], BOS_ID)
                self.assertEqual(ids[-1], EOS_ID)
                # Literal "<EOS>" etc. must never emit special token IDs in the interior
                for tid in ids[1:-1]:
                    self.assertGreaterEqual(tid, BYTE_OFFSET)
                    self.assertLess(tid, tok.vocab_size)
                self.assertEqual(tok.decode(ids, strip_special=True), s)

        # NFD and NFC must remain distinct (zero lossy normalization)
        self.assertNotEqual(tok_byte.encode("e\u0301"), tok_byte.encode("\u00e9"))
        self.assertNotEqual(tok_bpe.encode("e\u0301"), tok_bpe.encode("\u00e9"))

    def test_bpe_determinism_compression_and_sha256_serialization(self) -> None:
        corpus = ["abracadabra " * 4, "abracadabra " * 3, "こんにちはこんにちは"]
        t1 = NeruneTokenizer.train_bpe(corpus, num_merges=16)
        t2 = NeruneTokenizer.train_bpe(corpus, num_merges=16)
        doc1, raw1 = t1.to_canonical_dict_and_json()
        doc2, raw2 = t2.to_canonical_dict_and_json()
        self.assertEqual(raw1, raw2)
        self.assertEqual(doc1["content_digest_sha256"], doc2["content_digest_sha256"])
        # Compression strictly reduces token count on repeated corpus text
        self.assertLess(len(t1.encode("abracadabra abracadabra")), len("abracadabra abracadabra"))

        loaded = NeruneTokenizer.from_json(raw1)
        self.assertEqual(loaded.encode("abracadabra こんにちは"), t1.encode("abracadabra こんにちは"))

        # Tampered digest rejected
        with self.assertRaises(TokenizerError):
            NeruneTokenizer.from_json(raw1.replace('"kind":"bpe"', '"kind":"byte"'))

    def test_rejects_invalid_utf8_and_invalid_token_sequences(self) -> None:
        tok = NeruneTokenizer.byte_tokenizer()
        for bad in (
            b"\xC0\xAF",          # overlong 2-byte
            b"\xE0\x80\x80",      # overlong 3-byte
            b"\xED\xA0\x80",      # UTF-16 surrogate
            b"\xF4\x90\x80\x80",  # > U+10FFFF
            b"\xE3\x81",          # truncated Japanese char
            b"\x80",              # unexpected continuation
            b"\xFF",              # invalid lead
        ):
            with self.assertRaises(TokenizerError):
                tok.encode_bytes(bad)

        # Lone surrogate str rejected
        with self.assertRaises(TokenizerError):
            tok.encode("\ud800")

        # Invalid token IDs rejected
        for bad_ids in ([-1], [tok.vocab_size], [UNK_ID], [BYTE_OFFSET + 0xE3], [True]):
            with self.assertRaises(TokenizerError):
                tok.decode(bad_ids)

        # Special tokens rejected when strip_special=False
        with self.assertRaises(TokenizerError):
            tok.decode([PAD_ID, BYTE_OFFSET + 65], strip_special=False)


if __name__ == "__main__":
    unittest.main()
