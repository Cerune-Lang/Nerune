"""Phase 11a: Reversible UTF-8 Byte Tokenizer & Deterministic BPE (`nerune-tok-v1`).

Design guarantees:
  - Strictly separated ID spaces:
      0: <PAD>, 1: <BOS>, 2: <EOS>, 3: <UNK> (reserved; never emitted by reversible encoder)
      4..259: raw UTF-8 bytes 0..255 (`token_id = 4 + byte`)
      260..:  BPE merged tokens (`merged_id = 260 + rank`, acyclic DAG)
  - Zero lossy normalization (preserves Japanese, English, emoji, combining chars, NUL `\\x00`).
  - Strict RFC 3629 UTF-8 validation: explicitly rejects overlong encodings, UTF-16 surrogates,
    code points > U+10FFFF, unexpected continuation bytes, and truncated multi-byte sequences.
  - Deterministic BPE training (tie-break: lexicographically smallest `(left_id, right_id)`) and
    deterministic rank-ordered greedy encoding.
  - Canonical JSON serialization with SHA-256 content digest (`nerune-tok-v1`), byte-identical
    to the independent Rust implementation in `experiments/bidirectional_compiler/src/tokenizer.rs`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any


TOKENIZER_SCHEMA_V1 = "nerune-tok-v1"

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
BYTE_OFFSET = 4
BASE_VOCAB_SIZE = 260  # 4 special + 256 byte tokens

SPECIAL_TOKENS: dict[str, int] = {
    "<PAD>": PAD_ID,
    "<BOS>": BOS_ID,
    "<EOS>": EOS_ID,
    "<UNK>": UNK_ID,
}


class TokenizerError(ValueError):
    """Explicit rejection error for invalid UTF-8, invalid token IDs, or corrupted tokenizer specs."""


def validate_utf8_bytes_strict(data: bytes) -> None:
    """Strict RFC 3629 UTF-8 byte sequence validator (matches Rust & Cerune implementations).
    Rejects overlong encodings, UTF-16 surrogates (U+D800..U+DFFF), > U+10FFFF, and truncation."""
    n = len(data)
    i = 0
    while i < n:
        b0 = data[i]
        if b0 <= 0x7F:
            i += 1
        elif 0xC2 <= b0 <= 0xDF:
            if i + 1 >= n:
                raise TokenizerError(f"Truncated 2-byte UTF-8 sequence at byte {i}")
            b1 = data[i + 1]
            if not (0x80 <= b1 <= 0xBF):
                raise TokenizerError(f"Invalid UTF-8 continuation byte 0x{b1:02X} at byte {i + 1}")
            i += 2
        elif b0 == 0xE0:
            if i + 2 >= n:
                raise TokenizerError(f"Truncated 3-byte UTF-8 sequence at byte {i}")
            b1, b2 = data[i + 1], data[i + 2]
            if not (0xA0 <= b1 <= 0xBF) or not (0x80 <= b2 <= 0xBF):
                raise TokenizerError(f"Overlong or invalid 3-byte UTF-8 at byte {i}")
            i += 3
        elif (0xE1 <= b0 <= 0xEC) or (0xEE <= b0 <= 0xEF):
            if i + 2 >= n:
                raise TokenizerError(f"Truncated 3-byte UTF-8 sequence at byte {i}")
            b1, b2 = data[i + 1], data[i + 2]
            if not (0x80 <= b1 <= 0xBF) or not (0x80 <= b2 <= 0xBF):
                raise TokenizerError(f"Invalid 3-byte UTF-8 continuation at byte {i}")
            i += 3
        elif b0 == 0xED:
            if i + 2 >= n:
                raise TokenizerError(f"Truncated 3-byte UTF-8 sequence at byte {i}")
            b1, b2 = data[i + 1], data[i + 2]
            # Reject UTF-16 surrogates U+D800..U+DFFF (b1 >= 0xA0)
            if not (0x80 <= b1 <= 0x9F) or not (0x80 <= b2 <= 0xBF):
                raise TokenizerError(f"UTF-16 surrogate or invalid 3-byte UTF-8 at byte {i}")
            i += 3
        elif b0 == 0xF0:
            if i + 3 >= n:
                raise TokenizerError(f"Truncated 4-byte UTF-8 sequence at byte {i}")
            b1, b2, b3 = data[i + 1], data[i + 2], data[i + 3]
            if not (0x90 <= b1 <= 0xBF) or not (0x80 <= b2 <= 0xBF) or not (0x80 <= b3 <= 0xBF):
                raise TokenizerError(f"Overlong or invalid 4-byte UTF-8 at byte {i}")
            i += 4
        elif 0xF1 <= b0 <= 0xF3:
            if i + 3 >= n:
                raise TokenizerError(f"Truncated 4-byte UTF-8 sequence at byte {i}")
            b1, b2, b3 = data[i + 1], data[i + 2], data[i + 3]
            if not (0x80 <= b1 <= 0xBF) or not (0x80 <= b2 <= 0xBF) or not (0x80 <= b3 <= 0xBF):
                raise TokenizerError(f"Invalid 4-byte UTF-8 continuation at byte {i}")
            i += 4
        elif b0 == 0xF4:
            if i + 3 >= n:
                raise TokenizerError(f"Truncated 4-byte UTF-8 sequence at byte {i}")
            b1, b2, b3 = data[i + 1], data[i + 2], data[i + 3]
            # Reject code points > U+10FFFF (b1 >= 0x90)
            if not (0x80 <= b1 <= 0x8F) or not (0x80 <= b2 <= 0xBF) or not (0x80 <= b3 <= 0xBF):
                raise TokenizerError(f"Out-of-range (>U+10FFFF) or invalid 4-byte UTF-8 at byte {i}")
            i += 4
        else:
            raise TokenizerError(f"Invalid UTF-8 lead byte 0x{b0:02X} at byte {i}")


def _apply_merge_left_to_right(seq: list[int], left: int, right: int, merged: int) -> list[int]:
    out: list[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == left and seq[i + 1] == right:
            out.append(merged)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


@dataclass(frozen=True)
class MergeRule:
    left: int
    right: int
    merged: int


class NeruneTokenizer:
    """Reversible UTF-8 Byte Tokenizer & Deterministic BPE (`nerune-tok-v1`)."""

    def __init__(self, kind: str = "byte", merges: list[MergeRule] | None = None) -> None:
        if kind not in ("byte", "bpe"):
            raise TokenizerError(f"Unsupported tokenizer kind `{kind}`")
        self.kind = kind
        self.merges: list[MergeRule] = list(merges or [])
        if kind == "byte" and self.merges:
            raise TokenizerError("Byte tokenizer cannot contain BPE merges")

        self._pair_to_rank_and_id: dict[tuple[int, int], tuple[int, int]] = {}
        self._id_to_bytes: dict[int, bytes] = {BYTE_OFFSET + b: bytes([b]) for b in range(256)}

        for rank, rule in enumerate(self.merges):
            expected_id = BASE_VOCAB_SIZE + rank
            if rule.merged != expected_id:
                raise TokenizerError(
                    f"Merge rank {rank} must have merged id {expected_id}, got {rule.merged}"
                )
            if rule.left < BYTE_OFFSET or rule.left >= expected_id:
                raise TokenizerError(f"Invalid merge left id {rule.left} at rank {rank}")
            if rule.right < BYTE_OFFSET or rule.right >= expected_id:
                raise TokenizerError(f"Invalid merge right id {rule.right} at rank {rank}")
            if (rule.left, rule.right) in self._pair_to_rank_and_id:
                raise TokenizerError(f"Duplicate merge pair ({rule.left}, {rule.right}) at rank {rank}")
            self._pair_to_rank_and_id[(rule.left, rule.right)] = (rank, rule.merged)
            self._id_to_bytes[rule.merged] = self._id_to_bytes[rule.left] + self._id_to_bytes[rule.right]

        self.vocab_size: int = BASE_VOCAB_SIZE + len(self.merges)

    @classmethod
    def byte_tokenizer(cls) -> NeruneTokenizer:
        return cls(kind="byte", merges=[])

    @classmethod
    def train_bpe(cls, corpus_texts: list[str], num_merges: int) -> NeruneTokenizer:
        """Deterministically trains a Byte-Level BPE tokenizer on `corpus_texts`.
        Tie-breaking rule: highest frequency, then lexicographically smallest `(left_id, right_id)`."""
        if num_merges < 0:
            raise TokenizerError(f"num_merges must be >= 0, got {num_merges}")
        seqs: list[list[int]] = []
        for text in corpus_texts:
            try:
                raw = text.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise TokenizerError(f"Invalid Unicode string in BPE corpus: {exc}") from exc
            validate_utf8_bytes_strict(raw)
            seqs.append([BYTE_OFFSET + b for b in raw])

        merges: list[MergeRule] = []
        for rank in range(num_merges):
            counts: dict[tuple[int, int], int] = {}
            for seq in seqs:
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            # Highest count; tie-break by smallest (left, right)
            best_pair, best_count = min(counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
            if best_count < 2:
                break
            merged_id = BASE_VOCAB_SIZE + rank
            merges.append(MergeRule(left=best_pair[0], right=best_pair[1], merged=merged_id))
            seqs = [_apply_merge_left_to_right(s, best_pair[0], best_pair[1], merged_id) for s in seqs]

        return cls(kind="bpe", merges=merges)

    def encode_bytes(
        self, raw_bytes: bytes, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        """Encodes strict UTF-8 bytes into token IDs (reversibly, never emitting <UNK>)."""
        validate_utf8_bytes_strict(raw_bytes)
        seq = [BYTE_OFFSET + b for b in raw_bytes]

        if self.kind == "bpe" and len(seq) >= 2 and self._pair_to_rank_and_id:
            while len(seq) >= 2:
                best_rank: int | None = None
                best_pair: tuple[int, int] | None = None
                best_merged: int = -1
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    hit = self._pair_to_rank_and_id.get(pair)
                    if hit is not None:
                        rank, merged_id = hit
                        if best_rank is None or rank < best_rank:
                            best_rank = rank
                            best_pair = pair
                            best_merged = merged_id
                if best_pair is None:
                    break
                seq = _apply_merge_left_to_right(seq, best_pair[0], best_pair[1], best_merged)

        out: list[int] = []
        if add_bos:
            out.append(BOS_ID)
        out.extend(seq)
        if add_eos:
            out.append(EOS_ID)
        return out

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Encodes a Unicode string into token IDs without any lossy normalization."""
        if not isinstance(text, str):
            raise TokenizerError(f"Expected str, got {type(text).__name__}")
        try:
            raw = text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise TokenizerError(f"Invalid Unicode string (e.g. lone surrogate): {exc}") from exc
        return self.encode_bytes(raw, add_bos=add_bos, add_eos=add_eos)

    def decode_to_bytes(self, token_ids: list[int], strip_special: bool = True) -> bytes:
        """Decodes token IDs back to raw bytes. Explicitly rejects out-of-range IDs and <UNK>."""
        chunks: list[bytes] = []
        for idx, tid in enumerate(token_ids):
            if not isinstance(tid, int) or isinstance(tid, bool):
                raise TokenizerError(f"Non-integer token id at index {idx}: {tid!r}")
            if tid < 0 or tid >= self.vocab_size:
                raise TokenizerError(f"Out-of-range token id {tid} (vocab_size={self.vocab_size}) at index {idx}")
            if tid == UNK_ID:
                raise TokenizerError(f"Reserved <UNK> token id {UNK_ID} cannot be reversibly decoded (index {idx})")
            if tid in (PAD_ID, BOS_ID, EOS_ID):
                if strip_special:
                    continue
                raise TokenizerError(f"Special token id {tid} disallowed when strip_special=False (index {idx})")
            chunks.append(self._id_to_bytes[tid])
        raw = b"".join(chunks)
        validate_utf8_bytes_strict(raw)
        return raw

    def decode(self, token_ids: list[int], strip_special: bool = True) -> str:
        """Decodes token IDs into a strict UTF-8 string."""
        raw = self.decode_to_bytes(token_ids, strip_special=strip_special)
        return raw.decode("utf-8", errors="strict")

    def to_canonical_dict_and_json(self) -> tuple[dict[str, Any], str]:
        """Serializes the tokenizer to canonical `nerune-tok-v1` JSON with SHA-256 content digest."""
        doc: dict[str, Any] = {
            "schema": TOKENIZER_SCHEMA_V1,
            "kind": self.kind,
            "vocab_size": self.vocab_size,
            "special_tokens": {
                "pad": PAD_ID,
                "bos": BOS_ID,
                "eos": EOS_ID,
                "unk": UNK_ID,
            },
            "byte_offset": BYTE_OFFSET,
            "merges": [[r.left, r.right, r.merged] for r in self.merges],
            "content_digest_sha256": "",
        }
        unsigned = json.dumps(doc, separators=(",", ":"), ensure_ascii=True)
        digest = "sha256:" + hashlib.sha256(unsigned.encode("utf-8")).hexdigest()
        doc["content_digest_sha256"] = digest
        signed = json.dumps(doc, separators=(",", ":"), ensure_ascii=True)
        return doc, signed

    @classmethod
    def from_json(cls, raw_json: str) -> NeruneTokenizer:
        """Loads and verifies SHA-256 content digest of a `nerune-tok-v1` JSON artifact."""
        try:
            doc = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise TokenizerError(f"Invalid tokenizer JSON: {exc}") from exc
        if not isinstance(doc, dict) or doc.get("schema") != TOKENIZER_SCHEMA_V1:
            raise TokenizerError(f"Unsupported tokenizer schema: {doc.get('schema') if isinstance(doc, dict) else None}")

        claimed = doc.get("content_digest_sha256")
        if not isinstance(claimed, str) or not claimed.startswith("sha256:"):
            raise TokenizerError("Missing or malformed content_digest_sha256")

        doc_unsigned = {
            "schema": doc["schema"],
            "kind": doc["kind"],
            "vocab_size": doc["vocab_size"],
            "special_tokens": doc["special_tokens"],
            "byte_offset": doc["byte_offset"],
            "merges": doc["merges"],
            "content_digest_sha256": "",
        }
        unsigned = json.dumps(doc_unsigned, separators=(",", ":"), ensure_ascii=True)
        expected = "sha256:" + hashlib.sha256(unsigned.encode("utf-8")).hexdigest()
        if claimed != expected:
            raise TokenizerError(f"Tokenizer SHA-256 digest mismatch: claimed={claimed}, expected={expected}")

        if doc["byte_offset"] != BYTE_OFFSET or doc["special_tokens"] != {
            "pad": PAD_ID,
            "bos": BOS_ID,
            "eos": EOS_ID,
            "unk": UNK_ID,
        }:
            raise TokenizerError("Unsupported special_tokens or byte_offset layout")

        merges = [MergeRule(left=int(m[0]), right=int(m[1]), merged=int(m[2])) for m in doc["merges"]]
        tok = cls(kind=doc["kind"], merges=merges)
        if tok.vocab_size != doc["vocab_size"]:
            raise TokenizerError(f"vocab_size mismatch: header={doc['vocab_size']}, actual={tok.vocab_size}")
        return tok
