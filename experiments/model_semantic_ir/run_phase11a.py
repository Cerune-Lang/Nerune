"""Run Phase 11a: Reversible UTF-8 Byte Tokenizer & Deterministic BPE Observation Harness.
Generates frozen `observations_phase11a.json`."""

from __future__ import annotations

import json
from pathlib import Path

from phase11a_tokenizer import (
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    NeruneTokenizer,
    TokenizerError,
    UNK_ID,
)


SAMPLE_TEXTS: dict[str, str] = {
    "empty": "",
    "ascii": "Hello, Nerune Neural HLS!",
    "japanese": "日本語のトークナイザ検証：可逆性と決定性。",
    "emoji_and_zwj": "😀🚀🇯🇵👨‍👩‍👧‍👦",
    "combining_nfd_vs_nfc": "e\u0301 vs \u00e9 (no lossy norm)",
    "embedded_nul": "head\x00mid\x00tail",
    "literal_special_like": "<PAD><BOS><EOS><UNK>",
}

BPE_CORPUS: list[str] = [
    "user: hello nerune\nassistant: hello user\n",
    "user: what is your name?\nassistant: my name is nerune.\n",
    "user: こんにちは\nassistant: こんにちは、Nerune です。\n",
    "user: hello nerune\nassistant: hello! 😀\n",
    "user: what is 2 + 2?\nassistant: 2 + 2 = 4.\n",
]


def main() -> None:
    tok_byte = NeruneTokenizer.byte_tokenizer()
    tok_bpe = NeruneTokenizer.train_bpe(BPE_CORPUS, num_merges=32)

    byte_doc, byte_raw = tok_byte.to_canonical_dict_and_json()
    bpe_doc, bpe_raw = tok_bpe.to_canonical_dict_and_json()

    # Verify JSON round-trip & SHA-256 identity
    tok_byte_rt = NeruneTokenizer.from_json(byte_raw)
    tok_bpe_rt = NeruneTokenizer.from_json(bpe_raw)

    roundtrip_results: dict[str, dict] = {}
    for name, text in SAMPLE_TEXTS.items():
        ids_b = tok_byte_rt.encode(text, add_bos=True, add_eos=True)
        dec_b = tok_byte_rt.decode(ids_b, strip_special=True)
        assert dec_b == text, f"Byte roundtrip failed for {name}"

        ids_p = tok_bpe_rt.encode(text, add_bos=True, add_eos=True)
        dec_p = tok_bpe_rt.decode(ids_p, strip_special=True)
        assert dec_p == text, f"BPE roundtrip failed for {name}"

        roundtrip_results[name] = {
            "utf8_byte_len": len(text.encode("utf-8")),
            "byte_token_len_with_bos_eos": len(ids_b),
            "bpe_token_len_with_bos_eos": len(ids_p),
            "byte_roundtrip_exact": dec_b == text,
            "bpe_roundtrip_exact": dec_p == text,
        }

    # Explicit invalid input rejections
    invalid_utf8_cases = {
        "overlong_2byte": b"\xC0\xAF",
        "overlong_3byte": b"\xE0\x80\x80",
        "utf16_surrogate": b"\xED\xA0\x80",
        "above_u10ffff": b"\xF4\x90\x80\x80",
        "truncated_japanese": b"\xE3\x81",
        "lone_continuation": b"\x80",
    }
    utf8_rejections: dict[str, bool] = {}
    for name, bad in invalid_utf8_cases.items():
        rejected = False
        try:
            tok_byte.encode_bytes(bad)
        except TokenizerError:
            rejected = True
        utf8_rejections[name] = rejected

    invalid_token_cases = {
        "negative_id": [-1],
        "out_of_range_id": [tok_bpe.vocab_size],
        "reserved_unk": [UNK_ID],
        "truncated_utf8_token": [BYTE_OFFSET + 0xE3],
        "special_disallowed_when_no_strip": [BOS_ID, BYTE_OFFSET + 65, EOS_ID],
    }
    token_rejections: dict[str, bool] = {}
    for name, tids in invalid_token_cases.items():
        rejected = False
        try:
            tok_bpe.decode(tids, strip_special=(name != "special_disallowed_when_no_strip"))
        except TokenizerError:
            rejected = True
        token_rejections[name] = rejected

    # Tampered SHA-256 rejection
    tampered_rejected = False
    try:
        NeruneTokenizer.from_json(bpe_raw.replace('"kind":"bpe"', '"kind":"byte"'))
    except TokenizerError:
        tampered_rejected = True

    obs = {
        "phase": "11a",
        "title": "Reversible UTF-8 Byte Tokenizer & Deterministic BPE (nerune-tok-v1)",
        "byte_tokenizer": {
            "vocab_size": tok_byte.vocab_size,
            "content_digest_sha256": byte_doc["content_digest_sha256"],
        },
        "bpe_tokenizer": {
            "vocab_size": tok_bpe.vocab_size,
            "num_merges_learned": len(tok_bpe.merges),
            "content_digest_sha256": bpe_doc["content_digest_sha256"],
            "first_5_merges": [[r.left, r.right, r.merged] for r in tok_bpe.merges[:5]],
        },
        "roundtrip_samples": roundtrip_results,
        "invalid_utf8_rejections": utf8_rejections,
        "invalid_token_rejections": token_rejections,
        "tampered_digest_rejected": tampered_rejected,
    }

    out_path = Path(__file__).resolve().parent / "observations_phase11a.json"
    out_path.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Byte digest={byte_doc['content_digest_sha256']}, "
        f"BPE (merges={len(tok_bpe.merges)}, V={tok_bpe.vocab_size}) digest={bpe_doc['content_digest_sha256']}"
    )
    print(
        f"All roundtrips exact={all(v['byte_roundtrip_exact'] and v['bpe_roundtrip_exact'] for v in roundtrip_results.values())}, "
        f"UTF8 rejections={all(utf8_rejections.values())}, "
        f"Token rejections={all(token_rejections.values())}, tampered_rejected={tampered_rejected}"
    )


if __name__ == "__main__":
    main()
