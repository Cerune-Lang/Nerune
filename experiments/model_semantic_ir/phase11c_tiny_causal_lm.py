"""Phase 11c: Tiny Causal Language Model on Real Text (CPU f64, Byte & BPE Tokenizers).

Uses Nerune's existing `MultiLayerCausalTransformerLM` (Pre-Norm, analytical backward, Adam, f64)
with Phase 11a's reversible `NeruneTokenizer` (`nerune-tok-v1`), providing:
  1. Document/conversation-level train/val dataset generator with strict deduplication & overlap audit.
  2. Masked cross-entropy loss & exact gradient ignoring `<PAD>` (`PAD_ID = 0`).
  3. Full quantitative telemetry: train/val loss, perplexity, next-token accuracy, greedy decoded
     generation samples, train/inference wall time, tokens/sec, param count, static memory, FLOPs.
  4. CPU `f64` scaling benchmark across `(L=2/4, d_model=64/128, n_heads=2/4, T=64/128)`.
"""

from __future__ import annotations

import math
import time
from typing import Any
import numpy as np

from phase8b_multilayer_causal_lm import (
    MultiLayerCausalTransformerLM,
    make_multilayer_causal_lm,
)
from phase11a_tokenizer import EOS_ID, NeruneTokenizer, PAD_ID


def make_tiny_dialogue_corpus(seed: int = 11301) -> tuple[list[str], list[str]]:
    """Constructs a strictly document/conversation-disjoint limited-domain corpus (EN + JA)
    for in-context recall, key-value lookup, and structured Q&A."""
    rng = np.random.default_rng(seed)

    # Strictly disjoint entity pools between train and val (zero document or entity overlap)
    train_names_en = ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Heidi", "Ivan", "Judy", "Karl", "Liam"]
    val_names_en = ["Mona", "Nate", "Olivia", "Paul"]

    train_cities = ["Tokyo", "Osaka", "Kyoto", "Sapporo", "Sendai", "Kobe", "Nara", "Nagoya"]
    val_cities = ["Fukuoka", "Yokohama", "Hiroshima"]

    train_colors = ["red", "blue", "green", "gold", "pink", "cyan"]
    val_colors = ["amber", "violet", "silver"]

    train_names_ja = ["ハナ", "タロウ", "ユキ", "ケン", "ミオ", "レン"]
    val_names_ja = ["ソラ", "アオイ"]

    train_docs: list[str] = []
    val_docs: list[str] = []

    # 1. Name recall conversations (EN)
    for name in train_names_en:
        for city in rng.choice(train_cities, size=2, replace=False):
            train_docs.append(f"user: name={name} city={city}; ask name?\nassistant: {name}\n")
            train_docs.append(f"user: name={name} city={city}; ask city?\nassistant: {city}\n")
    for name in val_names_en:
        for city in val_cities[:2]:
            val_docs.append(f"user: name={name} city={city}; ask name?\nassistant: {name}\n")
            val_docs.append(f"user: name={name} city={city}; ask city?\nassistant: {city}\n")

    # 2. Color attribute recall (EN)
    for name in train_names_en[:8]:
        for col in rng.choice(train_colors, size=2, replace=False):
            train_docs.append(f"user: {name} likes {col}. color?\nassistant: {col}\n")
    for name in val_names_en:
        for col in val_colors[:2]:
            val_docs.append(f"user: {name} likes {col}. color?\nassistant: {col}\n")

    # 3. Japanese name recall conversations
    for name in train_names_ja:
        train_docs.append(f"user: 名前は{name}です。名前は？\nassistant: {name}\n")
        train_docs.append(f"user: こんにちは{name}さん\nassistant: こんにちは{name}\n")
    for name in val_names_ja:
        val_docs.append(f"user: 名前は{name}です。名前は？\nassistant: {name}\n")
        val_docs.append(f"user: こんにちは{name}さん\nassistant: こんにちは{name}\n")

    # Deduplicate deterministically while preserving order
    train_docs = list(dict.fromkeys(train_docs))
    val_docs = list(dict.fromkeys(val_docs))
    return train_docs, val_docs


def audit_dataset_split(train_docs: list[str], val_docs: list[str]) -> dict[str, Any]:
    """Audits train/val split at the document/conversation level for exact and normalized overlap."""
    if not train_docs or not val_docs:
        raise ValueError("Both train_docs and val_docs must be non-empty")
    train_set = set(train_docs)
    val_set = set(val_docs)
    exact_overlap = train_set & val_set

    norm_train = {" ".join(d.split()).lower() for d in train_docs}
    norm_val = {" ".join(d.split()).lower() for d in val_docs}
    norm_overlap = norm_train & norm_val

    report = {
        "train_doc_count": len(train_docs),
        "val_doc_count": len(val_docs),
        "train_internal_duplicates": len(train_docs) - len(train_set),
        "val_internal_duplicates": len(val_docs) - len(val_set),
        "exact_cross_split_overlap": len(exact_overlap),
        "normalized_cross_split_overlap": len(norm_overlap),
        "clean": (
            len(exact_overlap) == 0
            and len(norm_overlap) == 0
            and len(train_docs) == len(train_set)
            and len(val_docs) == len(val_set)
        ),
    }
    if not report["clean"]:
        raise ValueError(f"Dataset split audit failed: {report}")
    return report


def encode_docs_to_lm_arrays(
    docs: list[str],
    tokenizer: NeruneTokenizer,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encodes documents with BOS/EOS into fixed-length next-token `(xs, ys)` arrays padded with `PAD_ID`."""
    if seq_len < 4:
        raise ValueError(f"seq_len must be >= 4, got {seq_len}")
    xs = np.full((len(docs), seq_len), PAD_ID, dtype=np.int64)
    ys = np.full((len(docs), seq_len), PAD_ID, dtype=np.int64)
    for i, doc in enumerate(docs):
        ids = tokenizer.encode(doc, add_bos=True, add_eos=True)
        # Need seq_len + 1 tokens to form (xs[0..T-1], ys[1..T]); truncate safely if longer
        usable = ids[: seq_len + 1]
        n_in = min(len(usable) - 1, seq_len)
        if n_in > 0:
            xs[i, :n_in] = usable[:n_in]
            ys[i, :n_in] = usable[1 : n_in + 1]
    return xs, ys


def masked_cross_entropy_loss_and_grad(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = PAD_ID,
) -> tuple[float, np.ndarray, float, int]:
    """Exact cross-entropy loss & gradient over non-PAD tokens only.
    Returns `(mean_loss, dlogits, next_token_acc, valid_token_count)`."""
    mask = targets != ignore_index
    valid_count = int(np.sum(mask))
    if valid_count == 0:
        raise ValueError("No valid (non-PAD) target tokens in batch")

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)

    b, t, v = logits.shape
    flat_probs = probs.reshape(-1, v)
    flat_tgt = targets.reshape(-1)
    flat_mask = mask.reshape(-1)

    valid_idx = np.nonzero(flat_mask)[0]
    p_true = np.clip(flat_probs[valid_idx, flat_tgt[valid_idx]], 1.0e-30, 1.0)
    mean_loss = float(-np.mean(np.log(p_true)))

    preds = np.argmax(flat_probs[valid_idx], axis=-1)
    acc = float(np.mean(preds == flat_tgt[valid_idx]))

    dlogits = np.zeros_like(flat_probs)
    dlogits[valid_idx] = flat_probs[valid_idx]
    dlogits[valid_idx, flat_tgt[valid_idx]] -= 1.0
    dlogits /= float(valid_count)
    return mean_loss, dlogits.reshape(b, t, v), acc, valid_count


def estimate_lm_forward_flops(
    n_layers: int, seq_len: int, d_model: int, d_ff: int, vocab_size: int
) -> int:
    """Analytical FLOPs (2 * MACs) for a single sequence forward pass of `MultiLayerCausalTransformerLM`."""
    per_layer_attn_proj = 4 * (2 * seq_len * d_model * d_model)
    per_layer_sdpa = 2 * (2 * seq_len * seq_len * d_model)
    per_layer_ffn = 2 * (2 * seq_len * d_model * d_ff)
    lm_head = 2 * seq_len * d_model * vocab_size
    return int(n_layers * (per_layer_attn_proj + per_layer_sdpa + per_layer_ffn) + lm_head)


def greedy_generate_text(
    model: MultiLayerCausalTransformerLM,
    tokenizer: NeruneTokenizer,
    prompt: str,
    max_new_tokens: int = 24,
) -> tuple[str, list[int]]:
    """Deterministic greedy autoregressive generation up to `EOS_ID` or `max_new_tokens`."""
    ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        window = ids[-model.seq_len :]
        x_arr = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
        x_arr[0, : len(window)] = window
        logits = model.forward(x_arr)
        next_tid = int(np.argmax(logits[0, len(window) - 1, :]))
        ids.append(next_tid)
        generated.append(next_tid)
        if next_tid == EOS_ID:
            break
    # Decode generated tokens safely (fallback to valid UTF-8 prefix if truncated mid-char)
    try:
        gen_text = tokenizer.decode(generated, strip_special=True)
    except Exception:
        gen_text = "<incomplete_utf8_generation>"
    return gen_text, generated


def train_tiny_causal_lm(
    train_docs: list[str],
    val_docs: list[str],
    tokenizer: NeruneTokenizer,
    n_layers: int = 2,
    d_model: int = 64,
    n_heads: int = 2,
    d_ff: int = 128,
    seq_len: int = 64,
    steps: int = 40,
    batch_size: int = 16,
    lr: float = 0.015,
    seed: int = 42,
) -> tuple[MultiLayerCausalTransformerLM, dict[str, Any]]:
    """Trains a Tiny Causal LM on CPU `f64` and records full Phase 11c metrics."""
    if steps < 1 or batch_size < 1:
        raise ValueError(f"steps and batch_size must be >= 1, got ({steps}, {batch_size})")
    train_xs, train_ys = encode_docs_to_lm_arrays(train_docs, tokenizer, seq_len=seq_len)
    val_xs, val_ys = encode_docs_to_lm_arrays(val_docs, tokenizer, seq_len=seq_len)

    model = make_multilayer_causal_lm(
        n_layers=n_layers,
        vocab_size=tokenizer.vocab_size,
        seq_len=seq_len,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        seed=seed,
        reserve_dead_ffn_all_layers=False,
    )
    params = model.param_dict()
    param_count = int(sum(p.size for p in params.values()))
    static_mem_bytes = param_count * 8
    fwd_flops_per_seq = estimate_lm_forward_flops(n_layers, seq_len, d_model, d_ff, tokenizer.vocab_size)

    mm = {k: np.zeros_like(v) for k, v in params.items()}
    vv = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1.0e-8
    rng = np.random.default_rng(seed + 1000)

    init_train_loss, _, init_train_acc, _ = masked_cross_entropy_loss_and_grad(
        model.forward(train_xs[: min(len(train_xs), 32)]),
        train_ys[: min(len(train_ys), 32)],
    )

    t0 = time.perf_counter()
    total_train_tokens = 0
    for step in range(1, steps + 1):
        idx = rng.integers(0, train_xs.shape[0], size=min(batch_size, train_xs.shape[0]))
        bx, by = train_xs[idx], train_ys[idx]
        logits, cache = model.forward_with_cache(bx)
        _, dlogits, _, n_tok = masked_cross_entropy_loss_and_grad(logits, by)
        total_train_tokens += n_tok
        grads = model.backward(dlogits, cache)
        b1c = 1.0 - beta1**step
        b2c = 1.0 - beta2**step
        for name, p in params.items():
            g = grads[name]
            mm[name] = beta1 * mm[name] + (1.0 - beta1) * g
            vv[name] = beta2 * vv[name] + (1.0 - beta2) * (g * g)
            p -= lr * (mm[name] / b1c) / (np.sqrt(vv[name] / b2c) + eps)
    train_wall_ms = (time.perf_counter() - t0) * 1000.0

    # Evaluate on full train & val sets + measure inference throughput
    final_train_loss, _, final_train_acc, _ = masked_cross_entropy_loss_and_grad(
        model.forward(train_xs), train_ys
    )
    t_inf0 = time.perf_counter()
    val_logits = model.forward(val_xs)
    inf_wall_ms = (time.perf_counter() - t_inf0) * 1000.0
    val_loss, _, val_acc, val_valid_tokens = masked_cross_entropy_loss_and_grad(val_logits, val_ys)

    total_val_positions = int(val_xs.shape[0] * seq_len)
    inf_tokens_per_sec = total_val_positions / max(inf_wall_ms / 1000.0, 1.0e-9)
    train_tokens_per_sec = total_train_tokens / max(train_wall_ms / 1000.0, 1.0e-9)

    sample_prompt = "user: name=Mona city=Fukuoka; ask name?\nassistant:"
    sample_gen, _ = greedy_generate_text(model, tokenizer, sample_prompt, max_new_tokens=16)

    return model, {
        "seed": seed,
        "tokenizer_kind": tokenizer.kind,
        "vocab_size": tokenizer.vocab_size,
        "config": {
            "n_layers": n_layers,
            "d_model": d_model,
            "n_heads": n_heads,
            "d_ff": d_ff,
            "seq_len": seq_len,
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
        },
        "param_count": param_count,
        "static_param_memory_bytes": static_mem_bytes,
        "estimated_forward_flops_per_seq": fwd_flops_per_seq,
        "initial_train_loss": init_train_loss,
        "initial_train_acc": init_train_acc,
        "final_train_loss": final_train_loss,
        "final_train_ppl": float(math.exp(min(final_train_loss, 50.0))),
        "final_train_acc": final_train_acc,
        "val_loss": val_loss,
        "val_ppl": float(math.exp(min(val_loss, 50.0))),
        "val_acc": val_acc,
        "val_valid_tokens": val_valid_tokens,
        "train_wall_ms": train_wall_ms,
        "train_tokens_per_sec": train_tokens_per_sec,
        "inference_wall_ms_full_val": inf_wall_ms,
        "inference_tokens_per_sec": inf_tokens_per_sec,
        "sample_prompt": sample_prompt,
        "sample_greedy_generation": sample_gen,
    }


def benchmark_tiny_lm_inference_scaling(vocab_size: int = 324) -> list[dict[str, Any]]:
    """Benchmarks CPU `f64` inference latency, tokens/sec, param count, memory, and FLOPs across
    `(L=2/4, d_model=64/128, n_heads=2/4, T=64/128)`."""
    configs = [
        (2, 64, 2, 128, 64),
        (4, 64, 2, 128, 64),
        (2, 128, 4, 256, 64),
        (4, 128, 4, 256, 128),
    ]
    rows: list[dict[str, Any]] = []
    for n_layers, d_model, n_heads, d_ff, seq_len in configs:
        model = make_multilayer_causal_lm(
            n_layers=n_layers,
            vocab_size=vocab_size,
            seq_len=seq_len,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            seed=11399,
            reserve_dead_ffn_all_layers=False,
        )
        param_count = int(sum(p.size for p in model.param_dict().values()))
        flops = estimate_lm_forward_flops(n_layers, seq_len, d_model, d_ff, vocab_size)
        x = np.full((1, seq_len), 69, dtype=np.int64)
        # Warmup + timed 3 runs
        _ = model.forward(x)
        t0 = time.perf_counter()
        iters = 3
        for _ in range(iters):
            _ = model.forward(x)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / iters
        rows.append(
            {
                "n_layers": n_layers,
                "d_model": d_model,
                "n_heads": n_heads,
                "d_ff": d_ff,
                "seq_len": seq_len,
                "vocab_size": vocab_size,
                "param_count": param_count,
                "static_param_memory_bytes": param_count * 8,
                "estimated_forward_flops_per_seq": flops,
                "avg_forward_ms": avg_ms,
                "tokens_per_sec": seq_len / max(avg_ms / 1000.0, 1.0e-9),
            }
        )
    return rows
