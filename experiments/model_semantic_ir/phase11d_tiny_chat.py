"""Phase 11d: Autoregressive Generation & Nerune Tiny Chat Interface.

Implements:
  1. Persistent Multi-Layer KV-Cache (`MultiLayerKVCache`) with strict Prefill / Decode separation
     and `<= 1e-12` logit equivalence against full uncached forward recomputation.
  2. Explicit-state deterministic Park-Miller PRNG (matching Cerune `src/train/rng.ceru`:
     `a = 48271, m = 2147483647`).
  3. Greedy, Temperature, Top-k (Fan et al. 2018), and Top-p / Nucleus (Holtzman et al. 2020) sampling.
  4. Explicit stop contracts: `"eos"`, `"max_new_tokens"`, `"context_limit"`, and KV memory budget guard.
  5. `TinyChatSession` conversation history manager + SHA-256 verified save/restore bundle for
     `(MultiLayerCausalTransformerLM + NeruneTokenizer)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any
import numpy as np

from phase8b_multilayer_causal_lm import (
    CausalTransformerLayer,
    MultiLayerCausalTransformerLM,
)
from phase11a_tokenizer import BOS_ID, EOS_ID, NeruneTokenizer, PAD_ID


class GenerationBudgetError(ValueError):
    """Explicit refusal when prompt/KV-cache exceeds context length or memory budget."""


class ParkMillerRng:
    """Explicit-state Park-Miller LCG matching Cerune `src/train/rng.ceru`."""

    M = 2147483647
    A = 48271

    def __init__(self, seed: int) -> None:
        s = abs(int(seed)) % (self.M - 1)
        self.state = s + 1

    def next_uniform(self) -> float:
        self.state = (self.A * self.state) % self.M
        return float(self.state) / float(self.M)


def _layernorm_1d(x: np.ndarray, eps: float) -> np.ndarray:
    mean = float(np.mean(x))
    diff = x - mean
    var = float(np.mean(diff * diff))
    return diff / float(np.sqrt(var + eps))


@dataclass
class LayerKVCache:
    k: np.ndarray  # [n_heads, cur_len, d_head]
    v: np.ndarray  # [n_heads, cur_len, d_head]


@dataclass
class MultiLayerKVCache:
    layers: list[LayerKVCache]
    seq_len: int
    max_seq_len: int
    max_memory_bytes: int | None = None

    @property
    def memory_bytes(self) -> int:
        return int(sum((lkv.k.size + lkv.v.size) * 8 for lkv in self.layers))


def _layer_prefill(
    layer: CausalTransformerLayer, x: np.ndarray
) -> tuple[np.ndarray, LayerKVCache]:
    """Prefills a single layer on `x: [P, d_model]` and returns `(h2: [P, d_model], LayerKVCache)`."""
    p = x.shape[0]
    h2_batch, cache = layer.forward_with_cache(x[None, :, :])
    # cache["head_caches"][h]["k"]: [1, P, d_head]
    k_c = np.stack([hc["k"][0].copy() for hc in cache["head_caches"]], axis=0)
    v_c = np.stack([hc["v"][0].copy() for hc in cache["head_caches"]], axis=0)
    return h2_batch[0], LayerKVCache(k=k_c, v=v_c)


def _layer_decode_step(
    layer: CausalTransformerLayer, x_t: np.ndarray, kv: LayerKVCache
) -> tuple[np.ndarray, LayerKVCache]:
    """Runs single-token decode for `x_t: [d_model]` using & extending `kv`."""
    ln1 = _layernorm_1d(x_t, layer.eps)  # [d]
    scale = 1.0 / np.sqrt(float(layer.d_head))

    k_new_list = []
    v_new_list = []
    attn_sum = np.zeros((layer.d_model,), dtype=np.float64)
    for h in range(layer.n_heads):
        qh = ln1 @ layer.w_q[h]  # [d_head]
        kh = ln1 @ layer.w_k[h]  # [d_head]
        vh = ln1 @ layer.w_v[h]  # [d_head]

        k_all = np.concatenate([kv.k[h], kh[None, :]], axis=0)  # [P+1, d_head]
        v_all = np.concatenate([kv.v[h], vh[None, :]], axis=0)  # [P+1, d_head]
        k_new_list.append(k_all)
        v_new_list.append(v_all)

        scores = (qh @ k_all.T) * scale  # [P+1]
        scores = scores - float(np.max(scores))
        exp_s = np.exp(scores)
        weights = exp_s / float(np.sum(exp_s))
        ctx = weights @ v_all  # [d_head]
        attn_sum += ctx @ layer.w_o[h]

    h1 = x_t + attn_sum
    ln2 = _layernorm_1d(h1, layer.eps)
    ff_pre = ln2 @ layer.w_1 + layer.b_1
    ff_act = np.maximum(ff_pre, 0.0)
    h2 = h1 + (ff_act @ layer.w_2 + layer.b_2)
    return h2, LayerKVCache(k=np.stack(k_new_list, axis=0), v=np.stack(v_new_list, axis=0))


def kv_prefill(
    model: MultiLayerCausalTransformerLM,
    token_ids: list[int],
    max_memory_bytes: int | None = None,
) -> tuple[np.ndarray, MultiLayerKVCache]:
    """Prefill stage: encodes prompt `token_ids` and builds persistent `MultiLayerKVCache`."""
    if not token_ids:
        raise GenerationBudgetError("Prompt token_ids must be non-empty")
    if len(token_ids) > model.seq_len:
        raise GenerationBudgetError(
            f"Prompt length {len(token_ids)} exceeds model context limit {model.seq_len}"
        )
    p = len(token_ids)
    # Check KV memory budget before allocation: L * 2 (K,V) * P * d_model * 8 bytes
    req_bytes = len(model.layers) * 2 * p * model.d_model * 8
    if max_memory_bytes is not None and req_bytes > max_memory_bytes:
        raise GenerationBudgetError(
            f"KV-Cache prefill requires {req_bytes} bytes > budget {max_memory_bytes}"
        )

    idx = np.array(token_ids, dtype=np.int64)
    h = model.tok_emb[idx] + model.pos_emb[:p]  # [P, d_model]
    layer_kvs: list[LayerKVCache] = []
    for lay in model.layers:
        h, lkv = _layer_prefill(lay, h)
        layer_kvs.append(lkv)
    logits_last = h[-1] @ model.w_lm + model.b_lm  # [vocab_size]
    kv = MultiLayerKVCache(
        layers=layer_kvs,
        seq_len=p,
        max_seq_len=model.seq_len,
        max_memory_bytes=max_memory_bytes,
    )
    return logits_last, kv


def kv_decode_step(
    model: MultiLayerCausalTransformerLM,
    next_token_id: int,
    kv: MultiLayerKVCache,
) -> tuple[np.ndarray, MultiLayerKVCache]:
    """Decode stage: processes 1 new token using persistent KV-Cache."""
    pos = kv.seq_len
    if pos >= kv.max_seq_len:
        raise GenerationBudgetError(
            f"Context limit reached: pos={pos} >= max_seq_len={kv.max_seq_len}"
        )
    next_bytes = len(model.layers) * 2 * (pos + 1) * model.d_model * 8
    if kv.max_memory_bytes is not None and next_bytes > kv.max_memory_bytes:
        raise GenerationBudgetError(
            f"KV-Cache memory budget exceeded: {next_bytes} > {kv.max_memory_bytes}"
        )

    h = model.tok_emb[next_token_id] + model.pos_emb[pos]  # [d_model]
    new_layers: list[LayerKVCache] = []
    for lay, lkv in zip(model.layers, kv.layers):
        h, new_lkv = _layer_decode_step(lay, h, lkv)
        new_layers.append(new_lkv)
    logits_next = h @ model.w_lm + model.b_lm
    new_kv = MultiLayerKVCache(
        layers=new_layers,
        seq_len=pos + 1,
        max_seq_len=kv.max_seq_len,
        max_memory_bytes=kv.max_memory_bytes,
    )
    return logits_next, new_kv


def select_next_token(
    logits: np.ndarray,
    strategy: str = "greedy",
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    rng: ParkMillerRng | None = None,
) -> int:
    """Deterministic next-token selector supporting Greedy, Temperature, Top-k, and Top-p (Nucleus)."""
    if strategy == "greedy":
        return int(np.argmax(logits))
    if strategy in ("top_p", "top_k", "temperature"):
        strategy = "sample"
    if strategy != "sample":
        raise ValueError(f"Unsupported decoding strategy `{strategy}`")
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if top_p is not None and (top_p <= 0.0 or top_p > 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    if rng is None:
        raise ValueError("strategy='sample' requires an explicit deterministic ParkMillerRng")

    scaled = logits / float(temperature)
    scaled = scaled - float(np.max(scaled))
    probs = np.exp(scaled)
    probs /= float(np.sum(probs))

    v = probs.shape[0]
    order = np.argsort(-probs, kind="mergesort")  # deterministic tie-break by smaller ID
    if top_k is not None and top_k < v:
        order = order[:top_k]

    sorted_probs = probs[order]
    if top_p is not None and top_p < 1.0:
        cum = np.cumsum(sorted_probs)
        # Keep smallest prefix whose cumulative probability >= top_p (always at least 1 token)
        cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
        cutoff = max(1, min(cutoff, len(order)))
        order = order[:cutoff]
        sorted_probs = sorted_probs[:cutoff]

    sorted_probs = sorted_probs / float(np.sum(sorted_probs))
    u = rng.next_uniform()
    cum = np.cumsum(sorted_probs)
    pick = int(np.searchsorted(cum, u, side="right"))
    pick = min(pick, len(order) - 1)
    return int(order[pick])


@dataclass
class GenerationResult:
    prompt_ids: list[int]
    generated_ids: list[int]
    decoded_text: str
    stop_reason: str  # "eos" | "max_new_tokens" | "context_limit" | "kv_memory_budget"
    kv_memory_bytes: int
    prefill_ms: float
    decode_ms: float
    step_logits: list[np.ndarray] = field(default_factory=list)


def generate_with_kv_cache(
    model: MultiLayerCausalTransformerLM,
    tokenizer: NeruneTokenizer,
    prompt: str,
    max_new_tokens: int = 24,
    strategy: str = "greedy",
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int = 42,
    max_kv_memory_bytes: int | None = None,
    record_logits: bool = False,
) -> GenerationResult:
    """Runs Prefill + persistent KV-Cache Decode with explicit stop contracts."""
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    rng = ParkMillerRng(seed)

    t0 = time.perf_counter()
    logits, kv = kv_prefill(model, prompt_ids, max_memory_bytes=max_kv_memory_bytes)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    generated: list[int] = []
    step_logits: list[np.ndarray] = []
    stop_reason = "max_new_tokens"

    t_dec0 = time.perf_counter()
    for step in range(max_new_tokens):
        if record_logits:
            step_logits.append(logits.copy())
        next_tid = select_next_token(
            logits,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            rng=rng,
        )
        generated.append(next_tid)
        if next_tid == EOS_ID:
            stop_reason = "eos"
            break
        if step + 1 >= max_new_tokens:
            stop_reason = "max_new_tokens"
            break
        if kv.seq_len >= kv.max_seq_len:
            stop_reason = "context_limit"
            break
        next_bytes = len(model.layers) * 2 * (kv.seq_len + 1) * model.d_model * 8
        if kv.max_memory_bytes is not None and next_bytes > kv.max_memory_bytes:
            stop_reason = "kv_memory_budget"
            break
        logits, kv = kv_decode_step(model, next_tid, kv)
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0

    try:
        decoded_text = tokenizer.decode(generated, strip_special=True)
    except Exception:
        decoded_text = "<incomplete_utf8_generation>"

    return GenerationResult(
        prompt_ids=prompt_ids,
        generated_ids=generated,
        decoded_text=decoded_text,
        stop_reason=stop_reason,
        kv_memory_bytes=kv.memory_bytes,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        step_logits=step_logits,
    )


def verify_kv_cache_vs_uncached_parity(
    model: MultiLayerCausalTransformerLM,
    tokenizer: NeruneTokenizer,
    prompt: str,
    max_new_tokens: int = 8,
) -> dict[str, Any]:
    """Compares persistent KV-Cache step logits against full uncached forward recomputation."""
    gen = generate_with_kv_cache(
        model, tokenizer, prompt, max_new_tokens=max_new_tokens, strategy="greedy", record_logits=True
    )
    running_ids = list(gen.prompt_ids)
    max_err = 0.0
    for step_idx, cached_logits in enumerate(gen.step_logits):
        x_arr = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
        x_arr[0, : len(running_ids)] = running_ids
        uncached_logits = model.forward(x_arr)[0, len(running_ids) - 1, :]
        err = float(np.max(np.abs(cached_logits - uncached_logits)))
        max_err = max(max_err, err)
        running_ids.append(gen.generated_ids[step_idx])
    return {
        "steps_compared": len(gen.step_logits),
        "max_abs_logit_diff": max_err,
        "stop_reason": gen.stop_reason,
        "kv_memory_bytes": gen.kv_memory_bytes,
    }


class TinyChatSession:
    """Stateful limited-domain conversation wrapper for Nerune Tiny Chat."""

    def __init__(
        self,
        model: MultiLayerCausalTransformerLM,
        tokenizer: NeruneTokenizer,
        max_new_tokens: int = 20,
        max_kv_memory_bytes: int | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.max_kv_memory_bytes = max_kv_memory_bytes
        self.history: list[tuple[str, str]] = []

    def format_prompt(self, user_message: str) -> str:
        lines = []
        for role, msg in self.history:
            lines.append(f"{role}: {msg}\n")
        lines.append(f"user: {user_message}\nassistant:")
        return "".join(lines)

    def send(
        self,
        user_message: str,
        strategy: str = "greedy",
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int = 42,
    ) -> GenerationResult:
        prompt = self.format_prompt(user_message)
        res = generate_with_kv_cache(
            self.model,
            self.tokenizer,
            prompt,
            max_new_tokens=self.max_new_tokens,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            max_kv_memory_bytes=self.max_kv_memory_bytes,
        )
        self.history.append(("user", user_message))
        self.history.append(("assistant", res.decoded_text.strip()))
        return res


def save_tiny_chat_bundle(
    model: MultiLayerCausalTransformerLM,
    tokenizer: NeruneTokenizer,
    bundle_dir: Path,
) -> dict[str, str]:
    """Saves `(model.npz + tokenizer.ntok.json + manifest.json)` with SHA-256 integrity digests."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    tok_doc, tok_raw = tokenizer.to_canonical_dict_and_json()
    tok_path = bundle_dir / "tokenizer.ntok.json"
    tok_path.write_text(tok_raw, encoding="utf-8")

    weights_path = bundle_dir / "model_weights.npz"
    arrays: dict[str, np.ndarray] = {
        "tok_emb": model.tok_emb,
        "pos_emb": model.pos_emb,
        "w_lm": model.w_lm,
        "b_lm": model.b_lm,
    }
    for li, lay in enumerate(model.layers):
        arrays[f"l{li}_wq"] = lay.w_q
        arrays[f"l{li}_wk"] = lay.w_k
        arrays[f"l{li}_wv"] = lay.w_v
        arrays[f"l{li}_wo"] = lay.w_o
        arrays[f"l{li}_w1"] = lay.w_1
        arrays[f"l{li}_b1"] = lay.b_1
        arrays[f"l{li}_w2"] = lay.w_2
        arrays[f"l{li}_b2"] = lay.b_2
    np.savez(weights_path, **arrays)
    weights_sha = "sha256:" + hashlib.sha256(weights_path.read_bytes()).hexdigest()

    layer_d_ffs = [int(lay.w_1.shape[1]) for lay in model.layers]
    layer_n_heads = [int(lay.w_q.shape[0]) for lay in model.layers]
    model_cfg: dict[str, Any] = {
        "vocab_size": model.vocab_size,
        "seq_len": model.seq_len,
        "d_model": model.d_model,
        "n_heads": model.n_heads,
        "d_ff": int(layer_d_ffs[-1]),
        "n_layers": len(model.layers),
        "eps": float(model.eps),
    }
    if len(set(layer_d_ffs)) > 1:
        model_cfg["layer_d_ff"] = layer_d_ffs
    if len(set(layer_n_heads)) > 1:
        model_cfg["layer_n_heads"] = layer_n_heads
    manifest = {
        "schema": "nerune-tiny-chat-bundle-v1",
        "model_config": model_cfg,
        "tokenizer_digest_sha256": tok_doc["content_digest_sha256"],
        "weights_sha256": weights_sha,
    }
    (bundle_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "tokenizer_digest_sha256": tok_doc["content_digest_sha256"],
        "weights_sha256": weights_sha,
    }


def load_tiny_chat_bundle(bundle_dir: Path) -> tuple[MultiLayerCausalTransformerLM, NeruneTokenizer]:
    """Loads and verifies SHA-256 integrity of a saved Nerune Tiny Chat bundle."""
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "nerune-tiny-chat-bundle-v1":
        raise ValueError(f"Unsupported bundle schema: {manifest.get('schema')}")

    tok_raw = (bundle_dir / "tokenizer.ntok.json").read_text(encoding="utf-8")
    tokenizer = NeruneTokenizer.from_json(tok_raw)
    tok_doc, _ = tokenizer.to_canonical_dict_and_json()
    if tok_doc["content_digest_sha256"] != manifest["tokenizer_digest_sha256"]:
        raise ValueError("Tokenizer digest mismatch against bundle manifest")

    weights_path = bundle_dir / "model_weights.npz"
    actual_sha = "sha256:" + hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if actual_sha != manifest["weights_sha256"]:
        raise ValueError(f"Weights SHA-256 mismatch: {actual_sha} != {manifest['weights_sha256']}")

    cfg = manifest["model_config"]
    cfg_layer_d_ff = cfg.get("layer_d_ff")
    cfg_layer_n_heads = cfg.get("layer_n_heads")
    with np.load(weights_path) as data:
        layers = []
        for li in range(cfg["n_layers"]):
            wq_arr = np.asarray(data[f"l{li}_wq"], dtype=np.float64).copy()
            w1_arr = np.asarray(data[f"l{li}_w1"], dtype=np.float64).copy()
            lay_dff = (
                int(cfg_layer_d_ff[li])
                if isinstance(cfg_layer_d_ff, list) and li < len(cfg_layer_d_ff)
                else int(w1_arr.shape[1])
            )
            lay_nh = (
                int(cfg_layer_n_heads[li])
                if isinstance(cfg_layer_n_heads, list) and li < len(cfg_layer_n_heads)
                else int(wq_arr.shape[0])
            )
            layers.append(
                CausalTransformerLayer(
                    d_model=cfg["d_model"],
                    n_heads=lay_nh,
                    d_ff=lay_dff,
                    eps=cfg["eps"],
                    reserved_dead_ffn_idx=None,
                    w_q=wq_arr,
                    w_k=np.asarray(data[f"l{li}_wk"], dtype=np.float64).copy(),
                    w_v=np.asarray(data[f"l{li}_wv"], dtype=np.float64).copy(),
                    w_o=np.asarray(data[f"l{li}_wo"], dtype=np.float64).copy(),
                    w_1=w1_arr,
                    b_1=np.asarray(data[f"l{li}_b1"], dtype=np.float64).copy(),
                    w_2=np.asarray(data[f"l{li}_w2"], dtype=np.float64).copy(),
                    b_2=np.asarray(data[f"l{li}_b2"], dtype=np.float64).copy(),
                )
            )
        model = MultiLayerCausalTransformerLM(
            vocab_size=cfg["vocab_size"],
            seq_len=cfg["seq_len"],
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            d_ff=int(layers[-1].d_ff),
            eps=cfg["eps"],
            tok_emb=np.asarray(data["tok_emb"], dtype=np.float64).copy(),
            pos_emb=np.asarray(data["pos_emb"], dtype=np.float64).copy(),
            layers=layers,
            w_lm=np.asarray(data["w_lm"], dtype=np.float64).copy(),
            b_lm=np.asarray(data["b_lm"], dtype=np.float64).copy(),
        )
    return model, tokenizer
