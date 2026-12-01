"""Fast exact incremental BPE trainer (`nerune-tok-v1`) with inverted index + lazy max-heap.

Guaranteed bit-for-bit identical merge sequence and `content_digest_sha256` to the
reference `NeruneTokenizer.train_bpe` in `phase11a_tokenizer.py`, while avoiding
full-corpus rescans on every merge step and reporting live `tqdm` progress.
"""

from __future__ import annotations

from collections import Counter
import heapq
from pathlib import Path
import sys
from typing import Iterable

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_IR_DIR = REPO_ROOT / "experiments" / "model_semantic_ir"
if str(MODEL_IR_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_IR_DIR))

from phase11a_tokenizer import (  # noqa: E402
    BASE_VOCAB_SIZE,
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    MergeRule,
    NeruneTokenizer,
    TokenizerError,
    _apply_merge_left_to_right,
    validate_utf8_bytes_strict,
)


def encode_bpe_bytes_fast(
    raw_bytes: bytes,
    pair_to_rank_and_id: dict[tuple[int, int], tuple[int, int]],
    add_bos: bool = False,
    add_eos: bool = False,
) -> list[int]:
    """Exact O(N log N) Byte-Level BPE encoder using a doubly-linked list + min-heap.

    Guaranteed bit-for-bit identical token IDs to `NeruneTokenizer.encode_bytes`
    (which runs in O(N^2) pure Python). Because every merge rule at rank `r` produces
    token ID `BASE_VOCAB_SIZE + r` strictly greater than its operands, popping the
    globally smallest `(rank, left_index)` from a min-heap applies every rank pass
    strictly left-to-right before any higher-rank rule can trigger.
    """
    validate_utf8_bytes_strict(raw_bytes)
    n = len(raw_bytes)
    if n == 0:
        out: list[int] = []
        if add_bos:
            out.append(BOS_ID)
        if add_eos:
            out.append(EOS_ID)
        return out

    if not pair_to_rank_and_id or n == 1:
        out = [BOS_ID] if add_bos else []
        out.extend(BYTE_OFFSET + b for b in raw_bytes)
        if add_eos:
            out.append(EOS_ID)
        return out

    vals = [BYTE_OFFSET + b for b in raw_bytes]
    prev = list(range(-1, n - 1))
    nxt = list(range(1, n))
    nxt.append(-1)
    alive = [True] * n

    pair_get = pair_to_rank_and_id.get
    # Pack `(rank, pos)` into a single non-negative int `(rank << 32) | pos` for
    # faster C-level int comparisons in heapq (exact same ordering as `(rank, pos)`).
    if n < (1 << 32):
        heap_int: list[int] = []
        heap_append = heap_int.append
        for i in range(n - 1):
            hit = pair_get((vals[i], vals[i + 1]))
            if hit is not None:
                heap_append((hit[0] << 32) | i)
        heapq.heapify(heap_int)

        heappop = heapq.heappop
        heappush = heapq.heappush
        mask32 = 0xFFFFFFFF
        while heap_int:
            item = heappop(heap_int)
            i = item & mask32
            if not alive[i]:
                continue
            j = nxt[i]
            if j == -1:
                continue
            rank = item >> 32
            hit = pair_get((vals[i], vals[j]))
            if hit is None or hit[0] != rank:
                continue
            merged_id = hit[1]
            vals[i] = merged_id
            alive[j] = False
            k = nxt[j]
            nxt[i] = k
            if k != -1:
                prev[k] = i
            p = prev[i]
            if p != -1:
                h_left = pair_get((vals[p], merged_id))
                if h_left is not None:
                    heappush(heap_int, (h_left[0] << 32) | p)
            if k != -1:
                h_right = pair_get((merged_id, vals[k]))
                if h_right is not None:
                    heappush(heap_int, (h_right[0] << 32) | i)
    else:
        heap: list[tuple[int, int]] = []
        heap_append_t = heap.append
        for i in range(n - 1):
            hit = pair_get((vals[i], vals[i + 1]))
            if hit is not None:
                heap_append_t((hit[0], i))
        heapq.heapify(heap)

        heappop = heapq.heappop
        heappush = heapq.heappush
        while heap:
            rank, i = heappop(heap)
            if not alive[i]:
                continue
            j = nxt[i]
            if j == -1:
                continue
            hit = pair_get((vals[i], vals[j]))
            if hit is None or hit[0] != rank:
                continue
            merged_id = hit[1]
            vals[i] = merged_id
            alive[j] = False
            k = nxt[j]
            nxt[i] = k
            if k != -1:
                prev[k] = i
            p = prev[i]
            if p != -1:
                h_left = pair_get((vals[p], merged_id))
                if h_left is not None:
                    heappush(heap, (h_left[0], p))
            if k != -1:
                h_right = pair_get((merged_id, vals[k]))
                if h_right is not None:
                    heappush(heap, (h_right[0], i))

    out = [BOS_ID] if add_bos else []
    out_append = out.append
    cur = 0
    while cur != -1:
        out_append(vals[cur])
        cur = nxt[cur]
    if add_eos:
        out_append(EOS_ID)
    return out


def encode_bpe_fast(
    tokenizer: NeruneTokenizer,
    text: str,
    add_bos: bool = False,
    add_eos: bool = False,
) -> list[int]:
    """Exact O(N log N) drop-in replacement for `NeruneTokenizer.encode`."""
    try:
        raw = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise TokenizerError(f"Invalid Unicode string during encode: {exc}") from exc
    pair_map = tokenizer._pair_to_rank_and_id if tokenizer.kind == "bpe" else {}
    return encode_bpe_bytes_fast(raw, pair_map, add_bos=add_bos, add_eos=add_eos)


def train_bpe_fast(
    corpus_texts: Iterable[str],
    num_merges: int,
    show_progress: bool = True,
) -> NeruneTokenizer:
    """Exact incremental Byte-Level BPE trainer matching `NeruneTokenizer.train_bpe` bit-for-bit.

    Uses:
      1. Identical-sequence deduplication with integer multiplicities.
      2. Inverted index (`pair -> set[seq_idx]`) so each merge only updates affected sequences.
      3. Lazy max-heap keyed by `(-count, left_id, right_id)` for exact tie-breaking.
    """
    if num_merges < 0:
        raise TokenizerError(f"num_merges must be >= 0, got {num_merges}")

    seq_counter: Counter[tuple[int, ...]] = Counter()
    for text in corpus_texts:
        try:
            raw = text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise TokenizerError(f"Invalid Unicode string in BPE corpus: {exc}") from exc
        validate_utf8_bytes_strict(raw)
        if len(raw) >= 2:
            seq_counter[tuple(BYTE_OFFSET + b for b in raw)] += 1

    seqs: list[list[int]] = [list(k) for k in seq_counter.keys()]
    mults: list[int] = list(seq_counter.values())

    pair_counts: dict[tuple[int, int], int] = {}
    pair_to_seqs: dict[tuple[int, int], set[int]] = {}
    for idx, seq in enumerate(seqs):
        w = mults[idx]
        for i in range(len(seq) - 1):
            pair = (seq[i], seq[i + 1])
            pair_counts[pair] = pair_counts.get(pair, 0) + w
            bucket = pair_to_seqs.get(pair)
            if bucket is None:
                pair_to_seqs[pair] = {idx}
            else:
                bucket.add(idx)

    heap: list[tuple[int, int, int]] = [
        (-cnt, p[0], p[1]) for p, cnt in pair_counts.items() if cnt >= 2
    ]
    heapq.heapify(heap)

    merges: list[MergeRule] = []
    pbar = (
        tqdm(total=num_merges, desc="Training BPE", dynamic_ncols=True)
        if (show_progress and tqdm is not None and num_merges > 0)
        else None
    )

    for rank in range(num_merges):
        best_pair: tuple[int, int] | None = None
        best_count = 0
        while heap:
            neg_cnt, left, right = heapq.heappop(heap)
            cand = (left, right)
            cur = pair_counts.get(cand, 0)
            if cur == -neg_cnt and cur >= 2:
                best_pair = cand
                best_count = cur
                break
        if best_pair is None or best_count < 2:
            break

        left, right = best_pair
        merged_id = BASE_VOCAB_SIZE + rank
        merges.append(MergeRule(left=left, right=right, merged=merged_id))

        affected = pair_to_seqs.pop(best_pair, set())
        touched_pairs: set[tuple[int, int]] = set()

        for idx in affected:
            old_seq = seqs[idx]
            new_seq = _apply_merge_left_to_right(old_seq, left, right, merged_id)
            if len(new_seq) == len(old_seq):
                continue
            w = mults[idx]
            for i in range(len(old_seq) - 1):
                p = (old_seq[i], old_seq[i + 1])
                pair_counts[p] = pair_counts.get(p, 0) - w
                touched_pairs.add(p)
            seqs[idx] = new_seq
            for i in range(len(new_seq) - 1):
                p = (new_seq[i], new_seq[i + 1])
                pair_counts[p] = pair_counts.get(p, 0) + w
                bucket = pair_to_seqs.get(p)
                if bucket is None:
                    pair_to_seqs[p] = {idx}
                else:
                    bucket.add(idx)
                touched_pairs.add(p)

        for p in touched_pairs:
            cnt = pair_counts.get(p, 0)
            if cnt >= 2:
                heapq.heappush(heap, (-cnt, p[0], p[1]))
            elif cnt <= 0:
                pair_counts.pop(p, None)

        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        pbar.close()

    return NeruneTokenizer(kind="bpe", merges=merges)
