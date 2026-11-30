"""Phase 11b: Randomized Property-Based & Differential Testing for `nerune-tok-v1` Tokenizer.

Verifies across hundreds of randomized multilingual Unicode strings (ASCII, Japanese, Emoji/ZWJ,
combining characters NFD/NFC, embedded NUL, literal special-token strings) and multiple BPE vocabularies:
  1. Exact reversibility: `decode(encode(text)) == text`
  2. Strict determinism: repeated encodes produce identical token lists
  3. Strict token ID bounds: all interior IDs lie in `[4, vocab_size)` (never colliding with 0..3)
  4. BPE length monotonicity: `len(bpe.encode(s)) <= len(byte.encode(s))`
  5. Strict rejection of randomly fuzzed invalid UTF-8 byte sequences & invalid token IDs.
"""

from __future__ import annotations

import random
from typing import Any

from phase11a_tokenizer import (
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    NeruneTokenizer,
    PAD_ID,
    TokenizerError,
    UNK_ID,
)

MULTILINGUAL_POOL: list[str] = [
    "a", "b", "z", "0", "9", " ", "\n", "\t", "\x00",
    "あ", "い", "漢", "字", "ネ", "ル", "ネ", "。", "、",
    "😀", "🚀", "🇯🇵", "👨‍👩‍👧‍👦", "e\u0301", "\u00e9",
    "<PAD>", "<BOS>", "<EOS>", "<UNK>", "user:", "assistant:",
]


def generate_random_unicode_strings(num_samples: int = 200, seed: int = 11021) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = [""]
    for _ in range(num_samples - 1):
        k = rng.randint(1, 24)
        out.append("".join(rng.choice(MULTILINGUAL_POOL) for _ in range(k)))
    return out


def generate_invalid_utf8_fuzz_cases(num_cases: int = 60, seed: int = 11022) -> list[bytes]:
    rng = random.Random(seed)
    cases: list[bytes] = [
        b"\xC0\xAF",          # overlong 2-byte
        b"\xC1\xBF",          # overlong 2-byte
        b"\xE0\x80\x80",      # overlong 3-byte
        b"\xED\xA0\x80",      # UTF-16 high surrogate
        b"\xED\xBF\xBF",      # UTF-16 low surrogate
        b"\xF0\x80\x80\x80",  # overlong 4-byte
        b"\xF4\x90\x80\x80",  # > U+10FFFF
        b"\xF5\x80\x80\x80",  # invalid lead > F4
        b"\x80",              # lone continuation
        b"\xBF",              # lone continuation
        b"\xE3\x81",          # truncated 3-byte
        b"\xF0\x9F\x98",      # truncated 4-byte emoji
    ]
    while len(cases) < num_cases:
        kind = rng.randint(0, 4)
        prefix = rng.choice(["", "ok", "日本語", "😀"]).encode("utf-8")
        suffix = rng.choice(["", "end", "終"]).encode("utf-8")
        if kind == 0:
            bad = bytes([rng.choice([0xC0, 0xC1, 0xF5, 0xFE, 0xFF])])
        elif kind == 1:
            bad = bytes([0xED, rng.randint(0xA0, 0xBF), rng.randint(0x80, 0xBF)])
        elif kind == 2:
            bad = bytes([0xF4, rng.randint(0x90, 0xBF), rng.randint(0x80, 0xBF), rng.randint(0x80, 0xBF)])
        elif kind == 3:
            bad = bytes([rng.randint(0x80, 0xBF)])
        else:
            # Truncated multi-byte at end
            bad = bytes([0xE3, 0x81])
            suffix = b""
        cases.append(prefix + bad + suffix)
    return cases


def run_randomized_tokenizer_pbt(
    num_strings: int = 200,
    num_fuzz_invalid: int = 60,
    merge_counts: tuple[int, ...] = (0, 8, 32, 64),
    seed: int = 11021,
) -> dict[str, Any]:
    """Executes randomized property-based & fuzz verification across Byte and BPE tokenizers."""
    samples = generate_random_unicode_strings(num_samples=num_strings, seed=seed)
    corpus = samples[:40]
    tok_byte = NeruneTokenizer.byte_tokenizer()

    total_roundtrips = 0
    total_invalid_utf8_rejected = 0
    total_invalid_tokens_rejected = 0
    per_vocab_summary: list[dict[str, Any]] = []

    for m in merge_counts:
        tok = tok_byte if m == 0 else NeruneTokenizer.train_bpe(corpus, num_merges=m)
        doc, raw = tok.to_canonical_dict_and_json()
        tok_rt = NeruneTokenizer.from_json(raw)

        max_compression_ratio = 1.0
        min_compression_ratio = 1.0
        for s in samples:
            b_ids = tok_byte.encode(s, add_bos=False, add_eos=False)
            ids1 = tok.encode(s, add_bos=True, add_eos=True)
            ids2 = tok_rt.encode(s, add_bos=True, add_eos=True)
            if ids1 != ids2:
                raise AssertionError(f"Non-deterministic encode on {s!r}")
            if ids1[0] != BOS_ID or ids1[-1] != EOS_ID:
                raise AssertionError("Missing BOS/EOS framing")
            interior = ids1[1:-1]
            for tid in interior:
                if tid < BYTE_OFFSET or tid >= tok.vocab_size:
                    raise AssertionError(f"Token ID {tid} out of range [4, {tok.vocab_size})")
            if len(interior) > len(b_ids):
                raise AssertionError(f"BPE length {len(interior)} exceeded byte length {len(b_ids)}")
            if len(b_ids) > 0:
                ratio = len(interior) / float(len(b_ids))
                min_compression_ratio = min(min_compression_ratio, ratio)
                max_compression_ratio = max(max_compression_ratio, ratio)

            dec = tok_rt.decode(ids1, strip_special=True)
            if dec != s:
                raise AssertionError(f"Round-trip mismatch: {dec!r} != {s!r}")
            total_roundtrips += 1

        per_vocab_summary.append(
            {
                "kind": tok.kind,
                "requested_merges": m,
                "actual_merges": len(tok.merges),
                "vocab_size": tok.vocab_size,
                "content_digest_sha256": doc["content_digest_sha256"],
                "min_len_ratio_vs_byte": min_compression_ratio,
                "max_len_ratio_vs_byte": max_compression_ratio,
            }
        )

    # Fuzz invalid UTF-8 bytes
    bad_utf8 = generate_invalid_utf8_fuzz_cases(num_cases=num_fuzz_invalid, seed=seed + 1)
    for bad in bad_utf8:
        try:
            tok_byte.encode_bytes(bad)
            raise AssertionError(f"Failed to reject invalid UTF-8 bytes: {bad!r}")
        except TokenizerError:
            total_invalid_utf8_rejected += 1

    # Fuzz invalid token sequences
    tok_bpe32 = NeruneTokenizer.train_bpe(corpus, num_merges=32)
    invalid_token_seqs = [
        [-1],
        [UNK_ID],
        [tok_bpe32.vocab_size],
        [tok_bpe32.vocab_size + 100],
        [BYTE_OFFSET + 0xE3],
        [BYTE_OFFSET + 0xF0, BYTE_OFFSET + 0x9F],
        [BYTE_OFFSET + 0xED, BYTE_OFFSET + 0xA0, BYTE_OFFSET + 0x80],
    ]
    for bad_ids in invalid_token_seqs:
        try:
            tok_bpe32.decode(bad_ids, strip_special=True)
            raise AssertionError(f"Failed to reject invalid token IDs: {bad_ids!r}")
        except TokenizerError:
            total_invalid_tokens_rejected += 1

    # Disallowed special tokens when strip_special=False
    for sp in (PAD_ID, BOS_ID, EOS_ID):
        try:
            tok_bpe32.decode([sp], strip_special=False)
            raise AssertionError(f"Failed to reject special token {sp} with strip_special=False")
        except TokenizerError:
            total_invalid_tokens_rejected += 1

    return {
        "phase": "11b",
        "title": "Tokenizer Semantics & Randomized Differential Verification",
        "num_strings_per_vocab": num_strings,
        "total_roundtrips_verified": total_roundtrips,
        "total_invalid_utf8_rejected": total_invalid_utf8_rejected,
        "total_invalid_tokens_rejected": total_invalid_tokens_rejected,
        "per_vocab_summary": per_vocab_summary,
    }
