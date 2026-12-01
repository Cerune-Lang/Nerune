"""Local Nerune Bundle Inspector, Fast-f32 Streaming Chat, Head Scanner & Dead-Lane Editor CLI.

Pure NumPy (zero PyTorch dependency). Loads any `nerune-tiny-chat-bundle-v1` directory
or `.zip` archive exported from Google Colab (`colab/nerune_colab_train.py`) or local
Nerune training (`phase11d_tiny_chat.save_tiny_chat_bundle`).

Subcommands:
  inspect         <bundle>   Verify SHA-256 digests, architecture, dead-lane integrity, KV-Cache parity
  audit           <bundle>   Run unseen-entity CE12 shortcut & attention audit
  scan-heads      <bundle>   Scan all (layer, head) circuits for prev-token, induction-copy & BOS-sink roles
  patch-dead-lane <bundle>   Gradient-free analytical rank-1 edit on the reserved dead FFN lane (0.0 control leak)
  chat            <bundle>   Run one-shot (`--prompt`) or interactive chat (`--fast-f32`, `--stream`)
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Iterator
import zipfile

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase11a_tokenizer import EOS_ID, PAD_ID, NeruneTokenizer  # noqa: E402
from phase11d_tiny_chat import (  # noqa: E402
    ParkMillerRng,
    TinyChatSession,
    generate_with_kv_cache,
    load_tiny_chat_bundle,
    save_tiny_chat_bundle,
    select_next_token,
    verify_kv_cache_vs_uncached_parity,
)
from phase8b_multilayer_causal_lm import MultiLayerCausalTransformerLM  # noqa: E402


@contextmanager
def open_bundle_dir(path: Path) -> Iterator[Path]:
    """Yields a bundle directory, transparently extracting `.zip` archives into a temp dir."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Bundle path not found: {p}")
    if p.is_dir():
        yield p
        return
    if p.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(prefix="nerune_bundle_") as td:
            td_path = Path(td)
            with zipfile.ZipFile(p, "r") as zf:
                zf.extractall(td_path)
            if (td_path / "manifest.json").exists():
                yield td_path
                return
            subdirs = [d for d in td_path.iterdir() if d.is_dir() and (d / "manifest.json").exists()]
            if len(subdirs) == 1:
                yield subdirs[0]
                return
            raise ValueError(f"Zip archive {p} does not contain manifest.json at root or single subdir")
    raise ValueError(f"Expected bundle directory or .zip archive, got: {p}")


def check_reserved_dead_lane(model: MultiLayerCausalTransformerLM, lane_idx: int | None = None) -> dict[str, Any]:
    """Checks whether the final layer's reserved dead FFN lane has exact zero contribution.

    A ReLU FFN lane `idx` is strictly dead (exact 0.0 contribution to all outputs) when
    `w_1[:, idx] == 0.0`, `w_2[idx, :] == 0.0`, and `b_1[idx] <= 0.0` (either `0.0` as in
    PyTorch Colab export or `-50.0` as in `make_multilayer_causal_lm`).
    """
    final_layer = model.layers[-1]
    idx = (final_layer.d_ff - 1) if lane_idx is None else lane_idx
    if idx < 0 or idx >= final_layer.d_ff:
        raise ValueError(f"Invalid dead lane index {idx} for d_ff={final_layer.d_ff}")
    w1_max = float(np.max(np.abs(final_layer.w_1[:, idx])))
    b1_val = float(final_layer.b_1[idx])
    w2_max = float(np.max(np.abs(final_layer.w_2[idx, :])))
    intact = (w1_max == 0.0) and (w2_max == 0.0) and (b1_val <= 0.0)
    return {
        "layer_idx": len(model.layers) - 1,
        "lane_idx": idx,
        "w1_max_abs": w1_max,
        "b1_value": b1_val,
        "w2_max_abs": w2_max,
        "intact_exact_zero": bool(intact),
    }


# ---------------------------------------------------------------------------
# Fast float32 KV-Cache inference + UTF-8 incremental streaming (for 45M/125M)
# ---------------------------------------------------------------------------


@dataclass
class FastF32Layer:
    w_q: np.ndarray  # [H, d, d_h] float32
    w_k: np.ndarray
    w_v: np.ndarray
    w_o: np.ndarray  # [H, d_h, d] float32
    w_1: np.ndarray  # [d, d_ff] float32
    b_1: np.ndarray
    w_2: np.ndarray  # [d_ff, d] float32
    b_2: np.ndarray


class FastF32CausalLM:
    """Memory-efficient float32 KV-Cache engine for local CPU chat on 11M–125M bundles."""

    def __init__(self, bundle_dir: Path) -> None:
        manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != "nerune-tiny-chat-bundle-v1":
            raise ValueError(f"Unsupported bundle schema: {manifest.get('schema')}")
        tok_raw = (bundle_dir / "tokenizer.ntok.json").read_text(encoding="utf-8")
        self.tokenizer = NeruneTokenizer.from_json(tok_raw)
        tok_doc, _ = self.tokenizer.to_canonical_dict_and_json()
        if tok_doc["content_digest_sha256"] != manifest["tokenizer_digest_sha256"]:
            raise ValueError("Tokenizer digest mismatch against bundle manifest")

        weights_path = bundle_dir / "model_weights.npz"
        actual_sha = "sha256:" + hashlib.sha256(weights_path.read_bytes()).hexdigest()
        if actual_sha != manifest["weights_sha256"]:
            raise ValueError(f"Weights SHA-256 mismatch: {actual_sha} != {manifest['weights_sha256']}")

        cfg = manifest["model_config"]
        self.vocab_size = int(cfg["vocab_size"])
        self.seq_len = int(cfg["seq_len"])
        self.d_model = int(cfg["d_model"])
        self.n_heads = int(cfg["n_heads"])
        self.d_head = self.d_model // self.n_heads
        self.d_ff = int(cfg["d_ff"])
        self.n_layers = int(cfg["n_layers"])
        self.eps = np.float32(cfg["eps"])
        self.scale = np.float32(1.0 / math.sqrt(float(self.d_head)))

        with np.load(weights_path) as data:
            self.tok_emb = np.asarray(data["tok_emb"], dtype=np.float32)
            self.pos_emb = np.asarray(data["pos_emb"], dtype=np.float32)
            self.w_lm = np.asarray(data["w_lm"], dtype=np.float32)
            self.b_lm = np.asarray(data["b_lm"], dtype=np.float32)
            self.layers: list[FastF32Layer] = []
            for li in range(self.n_layers):
                self.layers.append(
                    FastF32Layer(
                        w_q=np.asarray(data[f"l{li}_wq"], dtype=np.float32),
                        w_k=np.asarray(data[f"l{li}_wk"], dtype=np.float32),
                        w_v=np.asarray(data[f"l{li}_wv"], dtype=np.float32),
                        w_o=np.asarray(data[f"l{li}_wo"], dtype=np.float32),
                        w_1=np.asarray(data[f"l{li}_w1"], dtype=np.float32),
                        b_1=np.asarray(data[f"l{li}_b1"], dtype=np.float32),
                        w_2=np.asarray(data[f"l{li}_w2"], dtype=np.float32),
                        b_2=np.asarray(data[f"l{li}_b2"], dtype=np.float32),
                    )
                )

    @staticmethod
    def _ln(x: np.ndarray, eps: np.float32) -> np.ndarray:
        mean = np.mean(x, axis=-1, keepdims=True, dtype=np.float32)
        xc = x - mean
        var = np.mean(xc * xc, axis=-1, keepdims=True, dtype=np.float32)
        return xc / np.sqrt(var + eps)

    def prefill(self, token_ids: list[int]) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        t = len(token_ids)
        if t < 1 or t > self.seq_len:
            raise ValueError(f"Prompt length {t} out of bounds [1, {self.seq_len}]")
        h = self.tok_emb[token_ids] + self.pos_emb[:t]  # [T, d]
        kv_cache: list[tuple[np.ndarray, np.ndarray]] = []
        causal_mask = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)

        for lay in self.layers:
            ln1 = self._ln(h, self.eps)
            # Vectorized multi-head Q, K, V: [H, T, d_h]
            q = np.einsum("td,hdk->htk", ln1, lay.w_q)
            k = np.einsum("td,hdk->htk", ln1, lay.w_k)
            v = np.einsum("td,hdk->htk", ln1, lay.w_v)
            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * self.scale + causal_mask
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            exps = np.exp(scores)
            weights = exps / np.sum(exps, axis=-1, keepdims=True)
            ctx = np.matmul(weights, v)  # [H, T, d_h]
            attn_sum = np.einsum("htk,hkd->td", ctx, lay.w_o)
            h1 = h + attn_sum
            ln2 = self._ln(h1, self.eps)
            ff = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
            h = h1 + (ff @ lay.w_2 + lay.b_2)
            # Pre-allocate KV cache up to seq_len for O(1) slice append
            k_buf = np.zeros((self.n_heads, self.seq_len, self.d_head), dtype=np.float32)
            v_buf = np.zeros((self.n_heads, self.seq_len, self.d_head), dtype=np.float32)
            k_buf[:, :t, :] = k
            v_buf[:, :t, :] = v
            kv_cache.append((k_buf, v_buf))

        logits = (h[-1] @ self.w_lm + self.b_lm).astype(np.float64)
        return logits, kv_cache

    def decode_step(
        self, token_id: int, pos: int, kv_cache: list[tuple[np.ndarray, np.ndarray]]
    ) -> np.ndarray:
        if pos >= self.seq_len:
            raise ValueError(f"Position {pos} exceeds seq_len={self.seq_len}")
        h = self.tok_emb[token_id] + self.pos_emb[pos]  # [d]
        cur_len = pos + 1
        for li, lay in enumerate(self.layers):
            ln1 = self._ln(h, self.eps)
            q = np.einsum("d,hdk->hk", ln1, lay.w_q)  # [H, d_h]
            k_new = np.einsum("d,hdk->hk", ln1, lay.w_k)
            v_new = np.einsum("d,hdk->hk", ln1, lay.w_v)
            k_buf, v_buf = kv_cache[li]
            k_buf[:, pos, :] = k_new
            v_buf[:, pos, :] = v_new
            k_view = k_buf[:, :cur_len, :]  # [H, cur_len, d_h]
            v_view = v_buf[:, :cur_len, :]
            scores = np.einsum("hk,htk->ht", q, k_view) * self.scale
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            exps = np.exp(scores)
            weights = exps / np.sum(exps, axis=-1, keepdims=True)
            ctx = np.einsum("ht,htk->hk", weights, v_view)
            attn_sum = np.einsum("hk,hkd->d", ctx, lay.w_o)
            h1 = h + attn_sum
            ln2 = self._ln(h1, self.eps)
            ff = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
            h = h1 + (ff @ lay.w_2 + lay.b_2)
        return (h @ self.w_lm + self.b_lm).astype(np.float64)

    def generate_streaming(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        strategy: str = "greedy",
        temperature: float = 0.8,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int = 42,
        on_text_chunk: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        prompt_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        if len(prompt_ids) >= self.seq_len:
            prompt_ids = prompt_ids[-(self.seq_len - 1) :]
        rng = ParkMillerRng(seed)

        t0 = time.perf_counter()
        logits, kv_cache = self.prefill(prompt_ids)
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        generated: list[int] = []
        emitted_len = 0
        stop_reason = "max_new_tokens"
        pos = len(prompt_ids)

        t_dec0 = time.perf_counter()
        for step in range(max_new_tokens):
            next_tid = select_next_token(
                logits,
                strategy=strategy,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                rng=rng,
            )
            generated.append(next_tid)

            # Incremental UTF-8 streaming: emit newly completed valid UTF-8 characters
            if on_text_chunk is not None and next_tid != EOS_ID:
                try:
                    cur_text = self.tokenizer.decode(generated, strip_special=True)
                    if len(cur_text) > emitted_len:
                        on_text_chunk(cur_text[emitted_len:])
                        emitted_len = len(cur_text)
                except Exception:
                    pass  # Wait for remaining UTF-8 continuation bytes

            if next_tid == EOS_ID:
                stop_reason = "eos"
                break
            if step + 1 >= max_new_tokens:
                stop_reason = "max_new_tokens"
                break
            if pos >= self.seq_len:
                stop_reason = "context_limit"
                break
            logits = self.decode_step(next_tid, pos, kv_cache)
            pos += 1

        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        try:
            decoded_text = self.tokenizer.decode(generated, strip_special=True)
        except Exception:
            decoded_text = "<incomplete_utf8_generation>"

        tok_per_sec = len(generated) / max(decode_ms / 1000.0, 1e-6)
        kv_bytes = self.n_layers * 2 * pos * self.d_model * 4
        return {
            "prompt": prompt,
            "decoded_text": decoded_text,
            "generated_tokens": len(generated),
            "stop_reason": stop_reason,
            "dtype": "float32",
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "tok_per_sec": tok_per_sec,
            "kv_memory_bytes": kv_bytes,
        }


# ---------------------------------------------------------------------------
# Inspection, CE12 Audit, Head Scanning, and Gradient-Free Dead-Lane Patching
# ---------------------------------------------------------------------------


def inspect_bundle(path: Path) -> dict[str, Any]:
    """Loads, verifies SHA-256 integrity, checks dead lane and KV-Cache parity."""
    with open_bundle_dir(path) as bdir:
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        model, tok = load_tiny_chat_bundle(bdir)
        cfg = manifest["model_config"]
        dead_lane_idx = cfg.get("reserved_dead_ffn_idx")
        dead_lane = check_reserved_dead_lane(model, lane_idx=dead_lane_idx)
        kv_check = verify_kv_cache_vs_uncached_parity(
            model, tok, prompt="Hello Nerune", max_new_tokens=6
        )
        # Also verify fast-f32 prefill vs exact f64 forward
        f32_model = FastF32CausalLM(bdir)
        p_ids = tok.encode("Hello Nerune", add_bos=True, add_eos=False)
        f32_logits, _ = f32_model.prefill(p_ids)
        x_arr = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
        x_arr[0, : len(p_ids)] = p_ids
        f64_logits = model.forward(x_arr)[0, len(p_ids) - 1, :]
        f32_vs_f64_err = float(np.max(np.abs(f32_logits - f64_logits)))

        param_count = sum(int(arr.size) for arr in model.param_dict().values())
        return {
            "schema": manifest["schema"],
            "sha256_verified": True,
            "tokenizer_kind": tok.kind,
            "vocab_size": tok.vocab_size,
            "tokenizer_digest_sha256": manifest["tokenizer_digest_sha256"],
            "weights_sha256": manifest["weights_sha256"],
            "model_config": cfg,
            "param_count": param_count,
            "reserved_dead_lane": dead_lane,
            "kv_cache_parity": kv_check,
            "fast_f32_max_abs_logit_diff": f32_vs_f64_err,
            "training_metadata": manifest.get("training_metadata"),
        }


def audit_bundle_ce12(path: Path) -> dict[str, Any]:
    """Runs unseen-entity in-context copying & attention audit to flag CE12 shortcut collapse."""
    with open_bundle_dir(path) as bdir:
        model, tok = load_tiny_chat_bundle(bdir)
        dead_lane = check_reserved_dead_lane(model)

        unseen_probes = [
            ("メモ: オ光=オ風。オ光は？\n答:", "オ風"),
            ("メモ: オ空=オ海。オ空は？\n答:", "オ海"),
            ("Note: Vkor=Vtan.\nQ: Vkor?\nA:", "Vtan"),
            ("Note: Vsor=Vhar.\nQ: Vsor?\nA:", "Vhar"),
        ]

        probe_results: list[dict[str, Any]] = []
        hits = 0
        max_unseen_attns: list[float] = []
        for prompt, expected in unseen_probes:
            prompt_ids = tok.encode(prompt, add_bos=True, add_eos=False)
            if len(prompt_ids) + 4 > model.seq_len:
                continue
            max_gen = min(16, model.seq_len - len(prompt_ids))
            gen = generate_with_kv_cache(model, tok, prompt, max_new_tokens=max_gen, strategy="greedy")
            matched = expected in gen.decoded_text
            if matched:
                hits += 1

            val_ids = tok.encode(expected, add_bos=False, add_eos=False)
            val_start = -1
            for i in range(len(prompt_ids) - len(val_ids) + 1):
                if prompt_ids[i : i + len(val_ids)] == val_ids:
                    val_start = i
                    break

            max_attn_to_val = 0.0
            if val_start >= 0 and len(prompt_ids) <= model.seq_len:
                x_arr = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
                x_arr[0, : len(prompt_ids)] = prompt_ids
                _, cache = model.forward_with_cache(x_arr)
                q_pos = len(prompt_ids) - 1
                for lay_cache in cache["layer_caches"]:
                    for hc in lay_cache["head_caches"]:
                        span_attn = hc["weights"][0, q_pos, val_start : val_start + len(val_ids)]
                        max_attn_to_val = max(max_attn_to_val, float(np.max(span_attn)))
            max_unseen_attns.append(max_attn_to_val)

            probe_results.append(
                {
                    "expected": expected,
                    "generated": gen.decoded_text,
                    "contains_expected": matched,
                    "max_attn_on_unseen_value_span": max_attn_to_val,
                }
            )

        copy_acc = hits / max(len(probe_results), 1)
        peak_attn = max(max_unseen_attns) if max_unseen_attns else 0.0
        status = (
            "in_context_copy_observed"
            if copy_acc >= 0.5
            else ("suspect_ce12_shortcut_or_undertrained" if peak_attn < 0.05 else "partial_attention_no_exact_copy")
        )
        return {
            "audit_status": status,
            "unseen_copy_acc": copy_acc,
            "max_attn_on_unseen_value_span": peak_attn,
            "reserved_dead_lane": dead_lane,
            "probes": probe_results,
        }


def scan_attention_heads(path: Path) -> dict[str, Any]:
    """Scans all `(layer, head)` circuits on repeated-pattern probes to rank mechanistic roles.

    Measures per head:
      - `prev_token_score`: mean attention from position `t` to `t-1` (induction precursor)
      - `induction_copy_score`: mean attention from the second occurrence of a prefix `A`
        to the token immediately following the first occurrence of `A` (`B` in `... A B ... A`)
      - `bos_sink_score`: mean attention onto position 0 (`BOS`)
      - `mean_entropy`: average Shannon entropy of attention weights (nats)
    """
    with open_bundle_dir(path) as bdir:
        model, tok = load_tiny_chat_bundle(bdir)
        # Construct repeated sequence `[BOS] + seg + seg` that fits inside `model.seq_len`
        base_str = "alpha beta gamma delta "
        seg_ids = tok.encode(base_str, add_bos=False, add_eos=False)
        max_seg = max(4, (model.seq_len - 2) // 2)
        seg_ids = seg_ids[:max_seg]
        seq_ids = [1] + seg_ids + seg_ids  # BOS=1
        n = len(seq_ids)
        seg_len = len(seg_ids)

        x_arr = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
        x_arr[0, :n] = seq_ids
        _, cache = model.forward_with_cache(x_arr)

        head_reports: list[dict[str, Any]] = []
        for li, lay_cache in enumerate(cache["layer_caches"]):
            for hi, hc in enumerate(lay_cache["head_caches"]):
                w = hc["weights"][0, :n, :n]  # [n, n]
                # 1. Previous-token score (positions 2..n-1 attending to pos-1)
                prev_scores = [float(w[t, t - 1]) for t in range(2, n)]
                prev_score = float(np.mean(prev_scores)) if prev_scores else 0.0

                # 2. Induction score: at second copy `t = 1 + seg_len + k`, attend to `1 + k + 1`
                ind_scores = [
                    float(w[1 + seg_len + k, 1 + k + 1])
                    for k in range(seg_len - 1)
                    if (1 + seg_len + k) < n
                ]
                ind_score = float(np.mean(ind_scores)) if ind_scores else 0.0

                # 3. BOS sink score
                bos_score = float(np.mean(w[1:, 0]))

                # 4. Mean entropy
                w_safe = np.clip(w[1:, :], 1e-30, 1.0)
                ent = float(np.mean(-np.sum(w_safe * np.log(w_safe), axis=-1)))

                head_reports.append(
                    {
                        "layer": li,
                        "head": hi,
                        "prev_token_score": prev_score,
                        "induction_copy_score": ind_score,
                        "bos_sink_score": bos_score,
                        "mean_entropy": ent,
                    }
                )

        top_prev = sorted(head_reports, key=lambda r: r["prev_token_score"], reverse=True)[:3]
        top_ind = sorted(head_reports, key=lambda r: r["induction_copy_score"], reverse=True)[:3]
        top_bos = sorted(head_reports, key=lambda r: r["bos_sink_score"], reverse=True)[:3]
        return {
            "n_layers": len(model.layers),
            "n_heads_per_layer": model.n_heads,
            "total_heads": len(head_reports),
            "probe_seq_len": n,
            "top_prev_token_heads": top_prev,
            "top_induction_copy_heads": top_ind,
            "top_bos_sink_heads": top_bos,
            "all_heads": head_reports,
        }


def patch_reserved_dead_lane(
    path: Path,
    trigger_prompt: str,
    target_text: str,
    out_bundle_dir: Path,
    cosine_threshold: float = 0.995,
    logit_boost: float = 40.0,
) -> dict[str, Any]:
    """Gradient-free analytical rank-1 patch on the final layer's reserved dead FFN lane.

    Activates ONLY when the final-layer `ln2` unit direction has cosine similarity
    `> cosine_threshold` with `trigger_prompt`'s final token, boosting `target_text`'s
    first token ID while leaving unrelated control prompts at exact `0.0` logit diff.
    """
    with open_bundle_dir(path) as bdir:
        model, tok = load_tiny_chat_bundle(bdir)

    dead_before = check_reserved_dead_lane(model)
    if not dead_before["intact_exact_zero"]:
        raise ValueError(
            f"Final layer lane {dead_before['lane_idx']} is NOT an intact dead lane: {dead_before}"
        )

    trig_ids = tok.encode(trigger_prompt, add_bos=True, add_eos=False)
    target_ids = tok.encode(target_text, add_bos=False, add_eos=False)
    if not target_ids:
        raise ValueError("target_text must encode to at least 1 token")
    if len(trig_ids) > model.seq_len:
        raise ValueError(f"trigger_prompt length {len(trig_ids)} exceeds seq_len={model.seq_len}")
    target_tid = target_ids[0]

    def _eval_last_token(prompt_str: str) -> tuple[np.ndarray, np.ndarray]:
        ids = tok.encode(prompt_str, add_bos=True, add_eos=False)
        x = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
        x[0, : len(ids)] = ids
        logits, cache = model.forward_with_cache(x)
        pos = len(ids) - 1
        ln2_vec = cache["layer_caches"][-1]["ln2"][0, pos, :].copy()
        return logits[0, pos, :].copy(), ln2_vec

    control_prompts = [
        "Hello Nerune, how are you?",
        "今日はとても良い天気ですね。",
        "1 + 1 = 2",
    ]
    control_prompts = [c for c in control_prompts if c != trigger_prompt]

    trig_logits_before, trig_ln2 = _eval_last_token(trigger_prompt)
    before_top1 = int(np.argmax(trig_logits_before))
    ctrl_logits_before = [_eval_last_token(c)[0] for c in control_prompts]

    # Analytical rank-1 dead-lane weights:
    # Since `ln2` has norm `sqrt(d_model)`, `u = trig_ln2 / ||trig_ln2||` gives
    # `u @ trig_ln2 = ||trig_ln2||`. With `w_1[:, idx] = u / ||trig_ln2||` and
    # `b_1[idx] = -cosine_threshold`, activation on trigger is `1.0 - cosine_threshold > 0`,
    # and strictly `0.0` on any input whose cosine similarity with `trig_ln2` is <= `cosine_threshold`.
    ln2_norm = float(np.linalg.norm(trig_ln2))
    if ln2_norm < 1e-12:
        raise ValueError("Degenerate zero ln2 norm on trigger_prompt")

    idx = dead_before["lane_idx"]
    final_layer = model.layers[-1]
    u_unit = trig_ln2 / ln2_norm
    final_layer.w_1[:, idx] = u_unit / ln2_norm
    final_layer.b_1[idx] = -float(cosine_threshold)

    # Choose w_2[idx, :] along w_lm[:, target_tid] so `act * (w_2[idx] @ w_lm[:, target_tid]) == logit_boost`
    act_on_trig = 1.0 - float(cosine_threshold)
    w_col = model.w_lm[:, target_tid]
    w_col_norm_sq = float(np.dot(w_col, w_col))
    if w_col_norm_sq < 1e-12:
        raise ValueError(f"Degenerate zero w_lm column for target token id {target_tid}")
    final_layer.w_2[idx, :] = (float(logit_boost) / act_on_trig) * (w_col / w_col_norm_sq)

    trig_logits_after, _ = _eval_last_token(trigger_prompt)
    after_top1 = int(np.argmax(trig_logits_after))
    ctrl_diffs = [
        float(np.max(np.abs(_eval_last_token(c)[0] - b_log)))
        for c, b_log in zip(control_prompts, ctrl_logits_before)
    ]
    max_ctrl_diff = max(ctrl_diffs) if ctrl_diffs else 0.0

    digests = save_tiny_chat_bundle(model, tok, out_bundle_dir)
    return {
        "out_bundle_dir": str(out_bundle_dir),
        "lane_idx": idx,
        "trigger_prompt": trigger_prompt,
        "target_text": target_text,
        "target_first_token_id": target_tid,
        "before_top1_token_id": before_top1,
        "after_top1_token_id": after_top1,
        "target_became_top1": bool(after_top1 == target_tid),
        "control_prompts_checked": len(control_prompts),
        "control_max_abs_logit_diff": max_ctrl_diff,
        "zero_control_leakage": bool(max_ctrl_diff == 0.0),
        "bundle_digests": digests,
    }


def _spherical_max_safe_cosine(tau1: float, tau2: float) -> float:
    """Theorem T68 spherical Cauchy-Schwarz disjointness threshold on unit ball ||z||_2 <= 1."""
    s1 = float(np.sqrt(max(0.0, 1.0 - tau1 * tau1)))
    s2 = float(np.sqrt(max(0.0, 1.0 - tau2 * tau2)))
    return float(tau1 * tau2 - s1 * s2)


def _find_free_final_dead_lanes(
    model: MultiLayerCausalTransformerLM, allocated_lanes: set[int]
) -> list[int]:
    lay = model.layers[-1]
    free: list[int] = []
    for idx in range(lay.d_ff):
        if idx in allocated_lanes:
            continue
        if (
            float(np.max(np.abs(lay.w_1[:, idx]))) == 0.0
            and float(np.max(np.abs(lay.w_2[idx, :]))) == 0.0
            and float(lay.b_1[idx]) <= 0.0
        ):
            free.append(idx)
    return free


def _append_reserved_dead_lane_all_layers(model: MultiLayerCausalTransformerLM) -> int:
    """Appends 1 canonical dead FFN lane (w1=0, b1=-50, w2=0) across all layers (zero output change)."""
    new_idx = model.d_ff
    for lay in model.layers:
        lay.w_1 = np.concatenate([lay.w_1, np.zeros((lay.d_model, 1), dtype=np.float64)], axis=1)
        lay.b_1 = np.concatenate([lay.b_1, np.asarray([-50.0], dtype=np.float64)], axis=0)
        lay.w_2 = np.concatenate([lay.w_2, np.zeros((1, lay.d_model), dtype=np.float64)], axis=0)
        lay.d_ff += 1
    model.d_ff += 1
    return new_idx


def list_linked_skills(path: Path) -> dict[str, Any]:
    """Lists all linked Transformer dead-lane skills/phrases and free reserved capacity in a bundle."""
    with open_bundle_dir(path) as bdir:
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)
    skills: list[dict[str, Any]] = list(manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(manifest.get("linked_phrases", []))
    used: set[int] = {int(s["lane_idx"]) for s in skills}
    for ph in phrases:
        used.update(int(l) for l in ph["lanes"])
    free_lanes = _find_free_f32_dead_lanes(m, used)
    return {
        "d_ff": m.d_ff,
        "linked_skill_count": len(skills),
        "linked_phrase_count": len(phrases),
        "free_reserved_dead_lanes": free_lanes,
        "linked_skills": [
            {k: v for k, v in s.items() if k != "trigger_unit_key"}
            for s in skills
        ],
        "linked_phrases": [
            {k: v for k, v in ph.items() if k != "steps"}
            for ph in phrases
        ],
    }


def link_skill_to_bundle(
    path: Path,
    symbol: str,
    trigger_prompt: str,
    target_text: str,
    out_bundle_dir: Path,
    cosine_threshold: float = 0.995,
    logit_boost: float = 40.0,
    auto_reserve_lane: bool = True,
) -> dict[str, Any]:
    """Links a named skill into a Transformer bundle's final-layer reserved dead FFN lane
    with Lean-4-proven Theorem T68 Spherical Cauchy-Schwarz conflict checking and
    automatic slot reclamation / expansion.
    """
    with open_bundle_dir(path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        model, tok = load_tiny_chat_bundle(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    if any(s["symbol"] == symbol for s in skills):
        raise ValueError(f"Duplicate linked skill symbol: {symbol!r}")

    trig_ids = tok.encode(trigger_prompt, add_bos=True, add_eos=False)
    target_ids = tok.encode(target_text, add_bos=False, add_eos=False)
    if not target_ids:
        raise ValueError("target_text must encode to at least 1 token")
    if len(trig_ids) > model.seq_len:
        raise ValueError(f"trigger_prompt length {len(trig_ids)} exceeds seq_len={model.seq_len}")
    target_tid = target_ids[0]

    def _eval_last(prompt_str: str) -> tuple[np.ndarray, np.ndarray]:
        ids = tok.encode(prompt_str, add_bos=True, add_eos=False)
        x = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
        x[0, : len(ids)] = ids
        logits, cache = model.forward_with_cache(x)
        pos = len(ids) - 1
        return logits[0, pos, :].copy(), cache["layer_caches"][-1]["ln2"][0, pos, :].copy()

    trig_logits_before, trig_ln2 = _eval_last(trigger_prompt)
    ln2_norm = float(np.linalg.norm(trig_ln2))
    if ln2_norm < 1e-12:
        raise ValueError("Degenerate zero ln2 norm on trigger_prompt")
    u_unit = trig_ln2 / ln2_norm

    # Theorem T68 Spherical Cauchy-Schwarz conflict guard against all currently linked skills!
    for ex in skills:
        ex_u = np.asarray(ex["trigger_unit_key"], dtype=np.float64)
        cos_sim = float(np.dot(u_unit, ex_u))
        max_safe = _spherical_max_safe_cosine(float(ex["cosine_threshold"]), float(cosine_threshold))
        if cos_sim > max_safe:
            raise ValueError(
                f"Spherical trigger conflict (Theorem T68) between {symbol!r} and {ex['symbol']!r}: "
                f"cos={cos_sim:.6f} > max_safe={max_safe:.6f}"
            )

    used_lanes = {int(s["lane_idx"]) for s in skills}
    free_lanes = _find_free_final_dead_lanes(model, used_lanes)
    expanded = False
    if free_lanes:
        lane_idx = free_lanes[0]
    elif auto_reserve_lane:
        lane_idx = _append_reserved_dead_lane_all_layers(model)
        expanded = True
    else:
        raise ValueError("No free reserved dead FFN lane available and auto_reserve_lane=False")

    control_prompts = [
        c
        for c in ("Hello Nerune, how are you?", "今日はとても良い天気ですね。", "1 + 1 = 2")
        if c != trigger_prompt and all(c != ex["trigger_prompt"] for ex in skills)
    ]
    ctrl_before = [_eval_last(c)[0] for c in control_prompts]

    final_layer = model.layers[-1]
    final_layer.w_1[:, lane_idx] = u_unit / ln2_norm
    final_layer.b_1[lane_idx] = -float(cosine_threshold)
    act_on_trig = 1.0 - float(cosine_threshold)
    w_col = model.w_lm[:, target_tid]
    w_col_norm_sq = float(np.dot(w_col, w_col))
    if w_col_norm_sq < 1e-12:
        raise ValueError(f"Degenerate zero w_lm column for target token id {target_tid}")
    final_layer.w_2[lane_idx, :] = (float(logit_boost) / act_on_trig) * (w_col / w_col_norm_sq)

    trig_logits_after, _ = _eval_last(trigger_prompt)
    after_top1 = int(np.argmax(trig_logits_after))
    max_ctrl_diff = max(
        (float(np.max(np.abs(_eval_last(c)[0] - b))) for c, b in zip(control_prompts, ctrl_before)),
        default=0.0,
    )

    digests = save_tiny_chat_bundle(model, tok, out_bundle_dir)
    # Persist linked_skills table (and preserve training_metadata) inside manifest.json
    new_manifest = json.loads((out_bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if "training_metadata" in orig_manifest:
        new_manifest["training_metadata"] = orig_manifest["training_metadata"]
    skills.append(
        {
            "symbol": symbol,
            "lane_idx": int(lane_idx),
            "trigger_prompt": trigger_prompt,
            "target_text": target_text,
            "target_first_token_id": int(target_tid),
            "cosine_threshold": float(cosine_threshold),
            "logit_boost": float(logit_boost),
            "trigger_unit_key": [float(v) for v in u_unit.tolist()],
        }
    )
    new_manifest["linked_skills"] = skills
    (out_bundle_dir / "manifest.json").write_text(
        json.dumps(new_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "symbol": symbol,
        "lane_idx": int(lane_idx),
        "expanded_d_ff": expanded,
        "new_d_ff": model.d_ff,
        "total_linked_skills": len(skills),
        "before_top1_token_id": int(np.argmax(trig_logits_before)),
        "after_top1_token_id": after_top1,
        "target_became_top1": bool(after_top1 == target_tid),
        "control_max_abs_logit_diff": max_ctrl_diff,
        "zero_control_leakage": bool(max_ctrl_diff == 0.0),
        "bundle_digests": digests,
    }


def unlink_skill_from_bundle(
    path: Path,
    symbol: str,
    out_bundle_dir: Path,
) -> dict[str, Any]:
    """Deallocates a linked skill by scrubbing its owned FFN lane back to canonical dead
    `(w1=0, b1=-50, w2=0)` (Theorem T65) so the lane is immediately reusable.
    """
    with open_bundle_dir(path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        model, tok = load_tiny_chat_bundle(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    match_idx = next((i for i, s in enumerate(skills) if s["symbol"] == symbol), None)
    if match_idx is None:
        raise ValueError(f"Unresolved linked skill symbol: {symbol!r}")

    removed = skills.pop(match_idx)
    lane_idx = int(removed["lane_idx"])
    final_layer = model.layers[-1]
    final_layer.w_1[:, lane_idx] = 0.0
    final_layer.b_1[lane_idx] = -50.0
    final_layer.w_2[lane_idx, :] = 0.0

    digests = save_tiny_chat_bundle(model, tok, out_bundle_dir)
    new_manifest = json.loads((out_bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if "training_metadata" in orig_manifest:
        new_manifest["training_metadata"] = orig_manifest["training_metadata"]
    new_manifest["linked_skills"] = skills
    (out_bundle_dir / "manifest.json").write_text(
        json.dumps(new_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "unlinked_symbol": symbol,
        "reclaimed_lane_idx": lane_idx,
        "remaining_linked_skills": len(skills),
        "bundle_digests": digests,
    }


def _f32_forward_last_logits_and_ln2(
    m: FastF32CausalLM, token_ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    t = len(token_ids)
    h = (m.tok_emb[token_ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
    causal_mask = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
    last_ln2 = None
    for li, lay in enumerate(m.layers):
        ln1 = m._ln(h, m.eps)
        q = np.einsum("td,hdk->htk", ln1, lay.w_q)
        k = np.einsum("td,hdk->htk", ln1, lay.w_k)
        v = np.einsum("td,hdk->htk", ln1, lay.w_v)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + causal_mask
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        exps = np.exp(scores)
        weights = exps / np.sum(exps, axis=-1, keepdims=True)
        ctx = np.matmul(weights, v)
        attn_sum = np.einsum("htk,hkd->td", ctx, lay.w_o)
        h1 = h + attn_sum
        ln2 = m._ln(h1, m.eps)
        if li == m.n_layers - 1:
            last_ln2 = ln2[-1].copy()
        ff_act = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
        h = h1 + (ff_act @ lay.w_2 + lay.b_2)
    assert last_ln2 is not None
    return (h[-1] @ m.w_lm + m.b_lm).astype(np.float32), last_ln2


def _save_f32_bundle(
    m: FastF32CausalLM,
    orig_manifest: dict[str, Any],
    out_bundle_dir: Path,
    linked_skills: list[dict[str, Any]],
    linked_phrases: list[dict[str, Any]],
) -> dict[str, str]:
    """Saves a `FastF32CausalLM` directly to `nerune-tiny-chat-bundle-v1` (preserving storage_dtype)."""
    out_bundle_dir = Path(out_bundle_dir)
    out_bundle_dir.mkdir(parents=True, exist_ok=True)
    storage_dtype = orig_manifest.get("model_config", {}).get("storage_dtype", "float32")
    np_dt = np.float32 if storage_dtype == "float32" else np.float64

    tok_doc, tok_json = m.tokenizer.to_canonical_dict_and_json()
    (out_bundle_dir / "tokenizer.ntok.json").write_text(tok_json, encoding="utf-8")

    arrays: dict[str, np.ndarray] = {
        "tok_emb": m.tok_emb.astype(np_dt),
        "pos_emb": m.pos_emb.astype(np_dt),
        "w_lm": m.w_lm.astype(np_dt),
        "b_lm": m.b_lm.astype(np_dt),
    }
    for li, lay in enumerate(m.layers):
        arrays[f"l{li}_wq"] = lay.w_q.astype(np_dt)
        arrays[f"l{li}_wk"] = lay.w_k.astype(np_dt)
        arrays[f"l{li}_wv"] = lay.w_v.astype(np_dt)
        arrays[f"l{li}_wo"] = lay.w_o.astype(np_dt)
        arrays[f"l{li}_w1"] = lay.w_1.astype(np_dt)
        arrays[f"l{li}_b1"] = lay.b_1.astype(np_dt)
        arrays[f"l{li}_w2"] = lay.w_2.astype(np_dt)
        arrays[f"l{li}_b2"] = lay.b_2.astype(np_dt)
    weights_path = out_bundle_dir / "model_weights.npz"
    np.savez(weights_path, **arrays)
    weights_sha = "sha256:" + hashlib.sha256(weights_path.read_bytes()).hexdigest()

    new_cfg = dict(orig_manifest["model_config"])
    new_cfg["d_ff"] = int(m.d_ff)
    new_cfg["storage_dtype"] = storage_dtype
    new_manifest: dict[str, Any] = {
        "schema": "nerune-tiny-chat-bundle-v1",
        "model_config": new_cfg,
        "tokenizer_digest_sha256": tok_doc["content_digest_sha256"],
        "weights_sha256": weights_sha,
    }
    if "training_metadata" in orig_manifest:
        new_manifest["training_metadata"] = orig_manifest["training_metadata"]
    if linked_skills:
        new_manifest["linked_skills"] = linked_skills
    if linked_phrases:
        new_manifest["linked_phrases"] = linked_phrases
    (out_bundle_dir / "manifest.json").write_text(
        json.dumps(new_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "tokenizer_digest_sha256": tok_doc["content_digest_sha256"],
        "weights_sha256": weights_sha,
    }


def _find_free_f32_dead_lanes(m: FastF32CausalLM, used_lanes: set[int]) -> list[int]:
    lay = m.layers[-1]
    free: list[int] = []
    for idx in range(lay.w_1.shape[1]):
        if idx in used_lanes:
            continue
        if (
            float(np.max(np.abs(lay.w_1[:, idx]))) == 0.0
            and float(np.max(np.abs(lay.w_2[idx, :]))) == 0.0
            and float(lay.b_1[idx]) <= 0.0
        ):
            free.append(idx)
    return free


def _expand_f32_dead_pool(m: FastF32CausalLM, extra_lanes: int) -> list[int]:
    """Appends `extra_lanes` canonical dead FFN lanes (`w1=0, b1=-50, w2=0`) across all layers."""
    if extra_lanes <= 0:
        return []
    start = m.d_ff
    for lay in m.layers:
        lay.w_1 = np.concatenate(
            [lay.w_1, np.zeros((m.d_model, extra_lanes), dtype=np.float32)], axis=1
        )
        lay.b_1 = np.concatenate(
            [lay.b_1, np.full((extra_lanes,), -50.0, dtype=np.float32)], axis=0
        )
        lay.w_2 = np.concatenate(
            [lay.w_2, np.zeros((extra_lanes, m.d_model), dtype=np.float32)], axis=0
        )
    m.d_ff += extra_lanes
    return list(range(start, start + extra_lanes))


def link_phrase_to_bundle(
    path: Path,
    symbol: str,
    trigger_prompt: str,
    reply_text: str,
    out_bundle_dir: Path,
    entry_threshold: float = 0.995,
    chain_threshold: float = 0.995,
    logit_boost: float = 45.0,
    align_pool_multiple: int = 64,
    add_eos: bool = True,
    strict_t68: bool = True,
) -> dict[str, Any]:
    """Links a complete multi-token response phrase (+ optional `<EOS>`) into final-layer
    reserved dead FFN lanes of a Transformer bundle using state-transition chain linking.

    Supports 2-stage thresholds (`entry_threshold` for step 0 paraphrase generalization,
    `chain_threshold` for steps 1..k), Theorem T68 Spherical Cauchy-Schwarz conflict checks,
    and 64-aligned dead-lane pool allocation so subsequent links keep `d_ff` fixed.
    """
    with open_bundle_dir(path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(orig_manifest.get("linked_phrases", []))
    if any(p["symbol"] == symbol for p in phrases) or any(s["symbol"] == symbol for s in skills):
        raise ValueError(f"Duplicate linked symbol: {symbol!r}")

    p_ids = m.tokenizer.encode(trigger_prompt, add_bos=True, add_eos=False)
    r_ids = m.tokenizer.encode(reply_text, add_bos=False, add_eos=add_eos)
    if not r_ids:
        raise ValueError("reply_text must encode to at least 1 token")
    if len(p_ids) + len(r_ids) > m.seq_len:
        raise ValueError(
            f"prompt ({len(p_ids)}) + reply ({len(r_ids)}) exceeds seq_len={m.seq_len}"
        )

    # Collect existing unit keys + thresholds for Theorem T68 spherical conflict checks
    existing_keys: list[tuple[str, float, np.ndarray]] = []
    for s in skills:
        existing_keys.append(
            (s["symbol"], float(s["cosine_threshold"]), np.asarray(s["trigger_unit_key"], dtype=np.float64))
        )
    for ph in phrases:
        for st in ph.get("steps", []):
            existing_keys.append(
                (ph["symbol"], float(st["threshold"]), np.asarray(st["unit_key"], dtype=np.float64))
            )

    # Capture exact step-by-step ln2 keys along `p_ids + r_ids[:step]`
    captured: list[tuple[int, float, np.ndarray, float]] = []
    max_cos_seen = -1.0
    for step, tid in enumerate(r_ids):
        tau = float(entry_threshold if step == 0 else chain_threshold)
        _, ln2 = _f32_forward_last_logits_and_ln2(m, p_ids + r_ids[:step])
        v64 = ln2.astype(np.float64)
        nrm = float(np.linalg.norm(v64))
        if nrm < 1e-12:
            raise ValueError(f"Degenerate zero ln2 norm at step {step}")
        u = v64 / nrm

        for ex_sym, ex_tau, ex_u in existing_keys:
            cos_val = float(np.dot(u, ex_u))
            max_cos_seen = max(max_cos_seen, cos_val)
            max_safe = _spherical_max_safe_cosine(ex_tau, tau)
            if strict_t68 and cos_val > max_safe:
                raise ValueError(
                    f"Spherical trigger conflict (Theorem T68) between {symbol!r} step {step} "
                    f"and {ex_sym!r}: cos={cos_val:.6f} > max_safe={max_safe:.6f}"
                )
        for prev_idx, (_, prev_tau, prev_u, _) in enumerate(captured):
            cos_val = float(np.dot(u, prev_u))
            max_cos_seen = max(max_cos_seen, cos_val)
            max_safe = _spherical_max_safe_cosine(prev_tau, tau)
            if strict_t68 and cos_val > max_safe:
                raise ValueError(
                    f"Intra-chain spherical conflict (Theorem T68) in {symbol!r} between steps "
                    f"{prev_idx} and {step}: cos={cos_val:.6f} > max_safe={max_safe:.6f}"
                )
        captured.append((int(tid), tau, u, nrm))

    # Allocate lanes (prefer existing free dead lanes; expand to 64-aligned pool if needed)
    used_lanes: set[int] = {int(s["lane_idx"]) for s in skills}
    for ph in phrases:
        used_lanes.update(int(l) for l in ph["lanes"])
    free_lanes = _find_free_f32_dead_lanes(m, used_lanes)
    expanded = False
    if len(free_lanes) < len(captured):
        deficit = len(captured) - len(free_lanes)
        if align_pool_multiple > 1:
            target_d_ff = ((m.d_ff + deficit + align_pool_multiple - 1) // align_pool_multiple) * align_pool_multiple
            extra = target_d_ff - m.d_ff
        else:
            extra = deficit
        free_lanes.extend(_expand_f32_dead_pool(m, extra))
        expanded = True

    chosen_lanes = free_lanes[: len(captured)]
    lay = m.layers[-1]
    step_records: list[dict[str, Any]] = []
    for (tid, tau, u, nrm), lane in zip(captured, chosen_lanes):
        lay.w_1[:, lane] = (u / nrm).astype(np.float32)
        lay.b_1[lane] = np.float32(-tau)
        w_col = m.w_lm[:, tid].astype(np.float64)
        w_sq = float(np.dot(w_col, w_col))
        if w_sq < 1e-12:
            raise ValueError(f"Degenerate zero w_lm column for token {tid}")
        lay.w_2[lane, :] = ((float(logit_boost) / (1.0 - tau)) * (w_col / w_sq)).astype(np.float32)
        step_records.append(
            {
                "lane_idx": int(lane),
                "target_token_id": int(tid),
                "threshold": float(tau),
                "unit_key": [float(x) for x in u.tolist()],
            }
        )

    # Verify live greedy generation reproduces the linked phrase cleanly!
    gen = m.generate_streaming(
        trigger_prompt, max_new_tokens=len(r_ids) + 4, strategy="greedy"
    )
    phrases.append(
        {
            "symbol": symbol,
            "lanes": [int(l) for l in chosen_lanes],
            "trigger_prompt": trigger_prompt,
            "reply_text": reply_text,
            "num_tokens": len(r_ids),
            "entry_threshold": float(entry_threshold),
            "chain_threshold": float(chain_threshold),
            "logit_boost": float(logit_boost),
            "steps": step_records,
        }
    )
    digests = _save_f32_bundle(m, orig_manifest, out_bundle_dir, skills, phrases)
    return {
        "symbol": symbol,
        "lanes_allocated": [int(l) for l in chosen_lanes],
        "num_tokens": len(r_ids),
        "expanded_d_ff": expanded,
        "new_d_ff": int(m.d_ff),
        "max_pairwise_cos": max_cos_seen,
        "verified_greedy_output": gen["decoded_text"],
        "verified_stop_reason": gen["stop_reason"],
        "exact_phrase_match": bool(gen["decoded_text"] == reply_text),
        "bundle_digests": digests,
    }


def unlink_phrase_from_bundle(
    path: Path,
    symbol: str,
    out_bundle_dir: Path,
) -> dict[str, Any]:
    """Deallocates a multi-token linked phrase by scrubbing all its owned FFN lanes back to
    canonical dead `(w1=0, b1=-50, w2=0)` (Theorem T65) so all lanes are reclaimed.
    """
    with open_bundle_dir(path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(orig_manifest.get("linked_phrases", []))
    match_idx = next((i for i, p in enumerate(phrases) if p["symbol"] == symbol), None)
    if match_idx is None:
        raise ValueError(f"Unresolved linked phrase symbol: {symbol!r}")

    removed = phrases.pop(match_idx)
    lay = m.layers[-1]
    reclaimed = [int(l) for l in removed["lanes"]]
    for lane in reclaimed:
        lay.w_1[:, lane] = 0.0
        lay.b_1[lane] = np.float32(-50.0)
        lay.w_2[lane, :] = 0.0

    digests = _save_f32_bundle(m, orig_manifest, out_bundle_dir, skills, phrases)
    return {
        "unlinked_symbol": symbol,
        "reclaimed_lanes": reclaimed,
        "remaining_linked_phrases": len(phrases),
        "bundle_digests": digests,
    }


def run_chat(
    path: Path,
    prompt: str | None,
    max_new_tokens: int,
    strategy: str,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    seed: int,
    fast_f32: bool = False,
    stream: bool = False,
) -> dict[str, Any] | None:
    with open_bundle_dir(path) as bdir:
        if fast_f32:
            f32 = FastF32CausalLM(bdir)
            if prompt is not None:
                cb = (lambda ch: print(ch, end="", flush=True)) if stream else None
                res = f32.generate_streaming(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    strategy=strategy,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    seed=seed,
                    on_text_chunk=cb,
                )
                if stream:
                    print(f"\n[{res['stop_reason']}, {res['tok_per_sec']:.1f} tok/s, f32]")
                return res

            history: list[tuple[str, str]] = []
            print("Nerune Local Fast-f32 Streaming Chat (type 'exit' or Ctrl-C to quit)")
            while True:
                try:
                    user_msg = input("you> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nbye.")
                    break
                if not user_msg or user_msg.lower() in {"exit", "quit"}:
                    break
                lines = [f"{r}: {m}\n" for r, m in history]
                lines.append(f"user: {user_msg}\nassistant: ")
                full_prompt = "".join(lines)
                print("nerune> ", end="", flush=True)
                res = f32.generate_streaming(
                    prompt=full_prompt,
                    max_new_tokens=max_new_tokens,
                    strategy=strategy,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    seed=seed,
                    on_text_chunk=lambda ch: print(ch, end="", flush=True),
                )
                print(f"\n  [{res['stop_reason']}, {res['tok_per_sec']:.1f} tok/s, f32]")
                history.append(("user", user_msg))
                history.append(("assistant", res["decoded_text"].strip()))
            return None

        # Exact float64 mode
        model, tok = load_tiny_chat_bundle(bdir)
        if prompt is not None:
            res = generate_with_kv_cache(
                model,
                tok,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                strategy=strategy,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            )
            return {
                "prompt": prompt,
                "decoded_text": res.decoded_text,
                "stop_reason": res.stop_reason,
                "dtype": "float64",
                "prefill_ms": res.prefill_ms,
                "decode_ms": res.decode_ms,
                "kv_memory_bytes": res.kv_memory_bytes,
            }

        session = TinyChatSession(model, tok, max_new_tokens=max_new_tokens)
        print("Nerune Local Tiny Chat [exact f64] (type 'exit' or Ctrl-C to quit)")
        while True:
            try:
                user_msg = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nbye.")
                break
            if not user_msg or user_msg.lower() in {"exit", "quit"}:
                break
            res = session.send(
                user_msg,
                strategy=strategy,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            )
            print(f"nerune> {res.decoded_text}  [{res.stop_reason}, {res.prefill_ms + res.decode_ms:.1f}ms]")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Nerune Local Bundle CLI (Inspect / Audit / Scan / Patch / Chat)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Verify SHA-256, dead lane, KV-Cache parity & fast-f32 diff")
    p_ins.add_argument("bundle", type=Path)

    p_aud = sub.add_parser("audit", help="Run unseen-entity CE12 shortcut & attention audit")
    p_aud.add_argument("bundle", type=Path)

    p_scan = sub.add_parser("scan-heads", help="Rank all attention heads by prev-token, induction & BOS-sink roles")
    p_scan.add_argument("bundle", type=Path)

    p_pat = sub.add_parser("patch-dead-lane", help="Gradient-free rank-1 edit on reserved dead FFN lane")
    p_pat.add_argument("bundle", type=Path)
    p_pat.add_argument("--trigger-prompt", type=str, required=True)
    p_pat.add_argument("--target-text", type=str, required=True)
    p_pat.add_argument("--out-bundle", type=Path, required=True)
    p_pat.add_argument("--cosine-threshold", type=float, default=0.995)
    p_pat.add_argument("--logit-boost", type=float, default=40.0)

    p_link = sub.add_parser("link-skill", help="Link a named skill into final-layer reserved dead lane (Theorem T68 guarded)")
    p_link.add_argument("bundle", type=Path)
    p_link.add_argument("--symbol", type=str, required=True)
    p_link.add_argument("--trigger-prompt", type=str, required=True)
    p_link.add_argument("--target-text", type=str, required=True)
    p_link.add_argument("--out-bundle", type=Path, required=True)
    p_link.add_argument("--cosine-threshold", type=float, default=0.995)
    p_link.add_argument("--logit-boost", type=float, default=40.0)
    p_link.add_argument("--no-auto-reserve", action="store_true", help="Fail closed if no free dead lane exists")

    p_unlink = sub.add_parser("unlink-skill", help="Unlink (deallocate) a linked skill and reclaim its dead FFN lane (Theorem T65)")
    p_unlink.add_argument("bundle", type=Path)
    p_unlink.add_argument("--symbol", type=str, required=True)
    p_unlink.add_argument("--out-bundle", type=Path, required=True)

    p_list = sub.add_parser("list-skills", help="List linked skills and free reserved dead FFN lanes in a bundle")
    p_list.add_argument("bundle", type=Path)

    p_lph = sub.add_parser("link-phrase", help="Link a multi-token phrase + <EOS> into reserved dead FFN lanes")
    p_lph.add_argument("bundle", type=Path)
    p_lph.add_argument("--symbol", type=str, required=True)
    p_lph.add_argument("--trigger-prompt", type=str, required=True)
    p_lph.add_argument("--reply-text", type=str, required=True)
    p_lph.add_argument("--out-bundle", type=Path, required=True)
    p_lph.add_argument("--entry-threshold", type=float, default=0.995)
    p_lph.add_argument("--chain-threshold", type=float, default=0.995)
    p_lph.add_argument("--logit-boost", type=float, default=45.0)
    p_lph.add_argument("--align-pool", type=int, default=64)
    p_lph.add_argument("--relaxed-t68", action="store_true", help="Allow lower entry thresholds for paraphrase generalization")

    p_uph = sub.add_parser("unlink-phrase", help="Unlink a multi-token phrase and reclaim all its dead FFN lanes")
    p_uph.add_argument("bundle", type=Path)
    p_uph.add_argument("--symbol", type=str, required=True)
    p_uph.add_argument("--out-bundle", type=Path, required=True)

    p_chat = sub.add_parser("chat", help="Run one-shot or interactive local chat")
    p_chat.add_argument("bundle", type=Path)
    p_chat.add_argument("--prompt", type=str, default=None)
    p_chat.add_argument("--max-new-tokens", type=int, default=64)
    p_chat.add_argument("--strategy", choices=("greedy", "temperature", "top_k", "top_p"), default="greedy")
    p_chat.add_argument("--temperature", type=float, default=0.8)
    p_chat.add_argument("--top-k", type=int, default=None)
    p_chat.add_argument("--top-p", type=float, default=None)
    p_chat.add_argument("--seed", type=int, default=42)
    p_chat.add_argument("--fast-f32", action="store_true", help="Use fast float32 KV-Cache engine (recommended for 45M/125M)")
    p_chat.add_argument("--stream", action="store_true", help="Stream decoded UTF-8 tokens live")

    args = parser.parse_args()
    if args.cmd == "inspect":
        print(json.dumps(inspect_bundle(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "audit":
        print(json.dumps(audit_bundle_ce12(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "scan-heads":
        print(json.dumps(scan_attention_heads(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "patch-dead-lane":
        res = patch_reserved_dead_lane(
            args.bundle,
            trigger_prompt=args.trigger_prompt,
            target_text=args.target_text,
            out_bundle_dir=args.out_bundle,
            cosine_threshold=args.cosine_threshold,
            logit_boost=args.logit_boost,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "link-skill":
        res = link_skill_to_bundle(
            args.bundle,
            symbol=args.symbol,
            trigger_prompt=args.trigger_prompt,
            target_text=args.target_text,
            out_bundle_dir=args.out_bundle,
            cosine_threshold=args.cosine_threshold,
            logit_boost=args.logit_boost,
            auto_reserve_lane=(not args.no_auto_reserve),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "unlink-skill":
        res = unlink_skill_from_bundle(
            args.bundle,
            symbol=args.symbol,
            out_bundle_dir=args.out_bundle,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "list-skills":
        print(json.dumps(list_linked_skills(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "link-phrase":
        res = link_phrase_to_bundle(
            args.bundle,
            symbol=args.symbol,
            trigger_prompt=args.trigger_prompt,
            reply_text=args.reply_text,
            out_bundle_dir=args.out_bundle,
            entry_threshold=args.entry_threshold,
            chain_threshold=args.chain_threshold,
            logit_boost=args.logit_boost,
            align_pool_multiple=args.align_pool,
            strict_t68=(not args.relaxed_t68),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "unlink-phrase":
        res = unlink_phrase_from_bundle(
            args.bundle,
            symbol=args.symbol,
            out_bundle_dir=args.out_bundle,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "chat":
        out = run_chat(
            args.bundle,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            strategy=args.strategy,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
            fast_f32=args.fast_f32,
            stream=args.stream,
        )
        if out is not None and not args.stream:
            print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
