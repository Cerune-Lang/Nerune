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
        self.layer_d_ff: list[int] = [int(lay.w_1.shape[1]) for lay in self.layers]
        self.layer_n_heads: list[int] = [int(lay.w_q.shape[0]) for lay in self.layers]
        self.d_ff = int(self.layer_d_ff[-1])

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
            n_h_lay = int(lay.w_q.shape[0])
            k_buf = np.zeros((n_h_lay, self.seq_len, self.d_head), dtype=np.float32)
            v_buf = np.zeros((n_h_lay, self.seq_len, self.d_head), dtype=np.float32)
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
    """Lists all linked Transformer skills, phrases, pipelines, and free dead-lane capacity."""
    with open_bundle_dir(path) as bdir:
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)
    skills: list[dict[str, Any]] = list(manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(manifest.get("linked_phrases", []))
    pipelines: list[dict[str, Any]] = list(manifest.get("linked_pipelines", []))
    used_by_layer: dict[int, set[int]] = {li: set() for li in range(m.n_layers)}
    final_li = m.n_layers - 1
    for s in skills:
        used_by_layer[final_li].add(int(s["lane_idx"]))
    for ph in phrases:
        used_by_layer[final_li].update(int(l) for l in ph["lanes"])
    for pp in pipelines:
        det_li = int(pp["detector_layer"])
        gen_li = int(pp["generator_layer"])
        used_by_layer[det_li].update(int(l) for l in pp["detector_lanes"])
        used_by_layer[gen_li].update(int(l) for l in pp["generator_lanes"])

    free_final = _find_free_f32_dead_lanes(m, used_by_layer[final_li], layer_idx=final_li)
    free_by_pipeline_det_layers = {
        str(det_li): len(_find_free_f32_dead_lanes(m, used_by_layer[det_li], layer_idx=det_li))
        for det_li in sorted({int(pp["detector_layer"]) for pp in pipelines})
    }
    return {
        "d_ff": m.d_ff,
        "layer_d_ff": list(m.layer_d_ff),
        "n_layers": m.n_layers,
        "linked_skill_count": len(skills),
        "linked_phrase_count": len(phrases),
        "linked_pipeline_count": len(pipelines),
        "free_reserved_dead_lanes": free_final,
        "free_reserved_dead_lanes_count": len(free_final),
        "free_detector_layer_lanes_count": free_by_pipeline_det_layers,
        "skill_manifest_meta": manifest.get("skill_manifest_meta"),
        "linked_skills": [
            {k: v for k, v in s.items() if k != "trigger_unit_key"}
            for s in skills
        ],
        "linked_phrases": [
            {k: v for k, v in ph.items() if k != "steps"}
            for ph in phrases
        ],
        "linked_pipelines": [
            {k: v for k, v in pp.items() if k not in ("detector_steps", "generator_steps", "bus_unit_vec")}
            for pp in pipelines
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


def _f32_forward_last_logits_and_layer_ln2(
    m: FastF32CausalLM,
    token_ids: list[int],
    capture_layers: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    t = len(token_ids)
    h = (m.tok_emb[token_ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
    causal_mask = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
    want = set(capture_layers) if capture_layers is not None else {m.n_layers - 1}
    captured: dict[int, np.ndarray] = {}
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
        if li in want:
            captured[li] = ln2[-1].copy()
        ff_act = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
        h = h1 + (ff_act @ lay.w_2 + lay.b_2)
    return (h[-1] @ m.w_lm + m.b_lm).astype(np.float32), captured


def _f32_forward_last_logits_and_ln2(
    m: FastF32CausalLM, token_ids: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    logits, cap = _f32_forward_last_logits_and_layer_ln2(m, token_ids, (m.n_layers - 1,))
    return logits, cap[m.n_layers - 1]


def _save_f32_bundle(
    m: FastF32CausalLM,
    orig_manifest: dict[str, Any],
    out_bundle_dir: Path,
    linked_skills: list[dict[str, Any]],
    linked_phrases: list[dict[str, Any]],
    linked_pipelines: list[dict[str, Any]] | None = None,
    skill_manifest_meta: dict[str, Any] | None = None,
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
    layer_d_ffs = [int(lay.w_1.shape[1]) for lay in m.layers]
    layer_n_heads = [int(lay.w_q.shape[0]) for lay in m.layers]
    m.layer_d_ff = layer_d_ffs
    m.layer_n_heads = layer_n_heads
    m.d_ff = int(layer_d_ffs[-1])
    new_cfg["d_ff"] = int(layer_d_ffs[-1])
    if len(set(layer_d_ffs)) > 1:
        new_cfg["layer_d_ff"] = layer_d_ffs
    else:
        new_cfg.pop("layer_d_ff", None)
    if len(set(layer_n_heads)) > 1:
        new_cfg["layer_n_heads"] = layer_n_heads
    else:
        new_cfg.pop("layer_n_heads", None)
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
    pipelines_to_save = (
        linked_pipelines
        if linked_pipelines is not None
        else list(orig_manifest.get("linked_pipelines", []))
    )
    if pipelines_to_save:
        new_manifest["linked_pipelines"] = pipelines_to_save
    meta_to_save = (
        skill_manifest_meta
        if skill_manifest_meta is not None
        else orig_manifest.get("skill_manifest_meta")
    )
    if meta_to_save:
        new_manifest["skill_manifest_meta"] = meta_to_save
    (out_bundle_dir / "manifest.json").write_text(
        json.dumps(new_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "tokenizer_digest_sha256": tok_doc["content_digest_sha256"],
        "weights_sha256": weights_sha,
    }


def _find_free_f32_dead_lanes(
    m: FastF32CausalLM, used_lanes: set[int], layer_idx: int = -1
) -> list[int]:
    lay = m.layers[layer_idx]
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


def _expand_f32_dead_pool_layer(
    m: FastF32CausalLM, layer_idx: int, extra_lanes: int
) -> list[int]:
    """Appends `extra_lanes` canonical dead FFN lanes (`w1=0, b1=-50, w2=0`) to ONE layer only.

    Leaving untouched layers at their original `d_ff` cuts memory and FLOP overhead by ~6x-10x
    at 50-100 skills while keeping `0.0` exact contribution on every added lane.
    """
    if extra_lanes <= 0:
        return []
    li = layer_idx if layer_idx >= 0 else (m.n_layers + layer_idx)
    lay = m.layers[li]
    start = int(lay.w_1.shape[1])
    lay.w_1 = np.concatenate(
        [lay.w_1, np.zeros((m.d_model, extra_lanes), dtype=np.float32)], axis=1
    )
    lay.b_1 = np.concatenate(
        [lay.b_1, np.full((extra_lanes,), -50.0, dtype=np.float32)], axis=0
    )
    lay.w_2 = np.concatenate(
        [lay.w_2, np.zeros((extra_lanes, m.d_model), dtype=np.float32)], axis=0
    )
    m.layer_d_ff[li] = start + extra_lanes
    m.d_ff = int(m.layer_d_ff[-1])
    return list(range(start, start + extra_lanes))


def _expand_f32_dead_pool(m: FastF32CausalLM, extra_lanes: int) -> list[int]:
    """Appends `extra_lanes` canonical dead FFN lanes (`w1=0, b1=-50, w2=0`) across all layers."""
    if extra_lanes <= 0:
        return []
    out: list[int] = []
    for li in range(m.n_layers):
        out = _expand_f32_dead_pool_layer(m, li, extra_lanes)
    return out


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
    pipelines: list[dict[str, Any]] = list(orig_manifest.get("linked_pipelines", []))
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

    digests = _save_f32_bundle(m, orig_manifest, out_bundle_dir, skills, phrases, pipelines)
    return {
        "unlinked_symbol": symbol,
        "reclaimed_lanes": reclaimed,
        "remaining_linked_phrases": len(phrases),
        "bundle_digests": digests,
    }


# ---------------------------------------------------------------------------
# Multi-Prototype Shared-Trunk Phrase Linker, Multi-Layer Serial Pipeline
# Linker (Theorem T69), and Declarative Skill Manifest Batch Linker
# ---------------------------------------------------------------------------


def _compute_quiet_bus_basis(m: FastF32CausalLM) -> tuple[np.ndarray, np.ndarray]:
    """Computes orthonormal eigenvectors of `w_lm @ w_lm.T` ordered from quietest to loudest.

    The smallest-eigenvalue directions form a low-interference residual bus inside `R^{d_model}`
    with minimal direct projection onto vocabulary logits `w_lm` and exact pairwise orthogonality.
    """
    w64 = m.w_lm.astype(np.float64)
    gram = w64 @ w64.T
    evals, evecs = np.linalg.eigh(gram)
    # Deterministic sign canonicalization: largest-magnitude coordinate is positive
    for k in range(evecs.shape[1]):
        col = evecs[:, k]
        pivot = int(np.argmax(np.abs(col)))
        if col[pivot] < 0.0:
            evecs[:, k] = -col
    return evals, evecs


def _install_nabi_bus_latch_head(
    m: FastF32CausalLM,
    latch_layer: int,
    src_layer: int,
    dst_layer: int,
    num_payload_slots: int,
    latch_ratio: float = 1.05,
    calibration_prompts: list[str] | None = None,
) -> dict[str, Any]:
    """Appends ONE BOS-Sink Persistent Bus Latch Attention Head onto `m.layers[latch_layer]`.

    Uses pure standard Causal Softmax Attention (zero custom ops, zero base weight changes):
      - Position 0 (`<BOS>`) has constant `ln1[0]` (`u_bos`), anchored at score `+bos_weight`
        with exact zero value (`u_bos @ W_V = 0`).
      - All payload registers `e_0..e_{M-1}` and trigger beacon `e_beacon` are drawn from the
        True NABI Free Register Space (`G_NABI = QKV + FFN + W_lm` on `[src_layer+1..dst_layer]`),
        strictly orthogonalized against `u_bos`.
      - On EVERY non-linked input: softmax puts weight `1.0` on `<BOS>` (`< 1e-10` elsewhere),
        so `Attn_latch = 1.0 * 0.0 = 0.0` (bit-exact zero leakage!).
      - When `src_layer` injects `bus_strength * (e_beacon + e_k)` at `pos_prompt`: softmax snaps
        with weight `1.0` onto `pos_prompt` at EVERY future decode step `0..K`, broadcasting
        `latch_strength * e_k` (`latch_ratio * median||h||`, ~50/50 latch-to-context power split)
        into `h1[latch_layer]` across the entire multi-token generation!
    """
    if not (0 <= src_layer < latch_layer <= dst_layer < m.n_layers):
        raise ValueError(
            f"Require 0 <= src_layer ({src_layer}) < latch_layer ({latch_layer}) <= dst_layer ({dst_layer}) < n_layers ({m.n_layers})"
        )
    if num_payload_slots < 1 or num_payload_slots > m.d_model - 8:
        raise ValueError(
            f"NABI Latch Head(s) support 1..{m.d_model - 8} payload slots, got {num_payload_slots}"
        )

    d = m.d_model
    d_h = m.d_head
    sqrt_d = math.sqrt(float(d))

    # 1. Calibrate invariant `u_bos`, max-margin positive query direction `u_q`, and median ||h||
    cal_prompts = calibration_prompts or [
        "user: こんにちは！\nassistant: ",
        "user: 今日の天気はどうですか？\nassistant: ",
        "user: プログラミングとは何ですか？\nassistant: ",
        "user: 美味しいカレーの作り方を教えて。\nassistant: ",
        "user: Hello, how are you today?\nassistant: ",
        "日本の四季は春、夏、秋、冬の四つに分かれています。",
        "図書館は地域の知識の拠点です。幅広い資料を閲覧できます。",
        "user: 歴史が好きです。\nassistant: 歴史は面白いですね。\nuser: 平安時代は？\nassistant: ",
    ]
    ln1_non_bos: list[np.ndarray] = []
    h_norms: list[float] = []
    u_bos: np.ndarray | None = None
    for p_str in cal_prompts:
        ids = m.tokenizer.encode(p_str, add_bos=True, add_eos=False)[: m.seq_len]
        if len(ids) < 2:
            continue
        t = len(ids)
        h = (m.tok_emb[ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
        cm = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
        for li, lay in enumerate(m.layers):
            ln1 = m._ln(h, m.eps)
            if li == latch_layer:
                if u_bos is None:
                    b0 = ln1[0].astype(np.float64)
                    u_bos = b0 / max(float(np.linalg.norm(b0)), 1e-12)
                ln1_non_bos.append(ln1[1:].astype(np.float64))
                h_norms.extend(np.linalg.norm(h[1:].astype(np.float64), axis=1).tolist())
                break
            q = np.einsum("td,hdk->htk", ln1, lay.w_q)
            k = np.einsum("td,hdk->htk", ln1, lay.w_k)
            v = np.einsum("td,hdk->htk", ln1, lay.w_v)
            sc = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + cm
            sc = sc - np.max(sc, axis=-1, keepdims=True)
            w = np.exp(sc)
            w = w / np.sum(w, axis=-1, keepdims=True)
            h1 = h + np.einsum("htk,hkd->td", np.matmul(w, v), lay.w_o)
            ln2 = m._ln(h1, m.eps)
            h = h1 + (np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0)) @ lay.w_2 + lay.b_2)
    assert u_bos is not None and ln1_non_bos

    x_mat = np.concatenate(ln1_non_bos, axis=0)
    x_unit = x_mat / np.maximum(np.linalg.norm(x_mat, axis=1, keepdims=True), 1e-12)
    median_h_norm = float(np.median(h_norms))
    max_bos_nonlinked = float(np.max(x_unit @ u_bos))

    # Max-margin positive query cone `u_q` maximizing `min(x_unit @ u_q)`
    u_q = np.mean(x_unit, axis=0)
    u_q = u_q / max(float(np.linalg.norm(u_q)), 1e-12)
    for it in range(400):
        dots = x_unit @ u_q
        idx_min = int(np.argmin(dots))
        u_q = u_q + (0.05 / (1.0 + 0.02 * it)) * x_unit[idx_min]
        u_q = u_q / max(float(np.linalg.norm(u_q)), 1e-12)
    min_q_cos = float(np.min(x_unit @ u_q))

    # 2. Extract True NABI Free Registers across `[src_layer+1 .. dst_layer]` orthogonal to `u_bos`
    def _norm_gram(mat: np.ndarray) -> np.ndarray:
        m64 = mat.astype(np.float64)
        return (m64 @ m64.T) / (float(np.sum(m64 * m64)) + 1e-30)

    g_attn = np.zeros((d, d), dtype=np.float64)
    g_ffn = np.zeros((d, d), dtype=np.float64)
    n_blk = max(1, dst_layer - src_layer)
    for li in range(src_layer + 1, dst_layer + 1):
        lay = m.layers[li]
        wq_a = np.transpose(lay.w_q, (1, 0, 2)).reshape(d, -1)
        wk_a = np.transpose(lay.w_k, (1, 0, 2)).reshape(d, -1)
        wv_a = np.transpose(lay.w_v, (1, 0, 2)).reshape(d, -1)
        g_attn += (_norm_gram(wq_a) + _norm_gram(wk_a) + _norm_gram(wv_a)) / (3.0 * n_blk)
        g_ffn += _norm_gram(lay.w_1) / float(n_blk)
    g_lm = _norm_gram(m.w_lm)
    g_nabi = (g_attn + g_ffn + g_lm) / 3.0

    # Project out `u_bos` and push `u_bos` to top eigenvalue so bottom eigenvectors satisfy `e_j . u_bos == 0`
    p_orth = np.eye(d, dtype=np.float64) - np.outer(u_bos, u_bos)
    g_proj = p_orth @ g_nabi @ p_orth + 10.0 * np.outer(u_bos, u_bos)
    evals, evecs = np.linalg.eigh(0.5 * (g_proj + g_proj.T))
    for k in range(1 + num_payload_slots):
        piv = int(np.argmax(np.abs(evecs[:, k])))
        if evecs[piv, k] < 0.0:
            evecs[:, k] = -evecs[:, k]

    e_beacon = evecs[:, 0]
    e_payloads = [evecs[:, 1 + s] for s in range(num_payload_slots)]
    payload_evals = [float(evals[1 + s]) for s in range(num_payload_slots)]
    max_beacon_nonlinked = float(np.max(np.abs(x_unit @ e_beacon)))

    # 3. Symmetric BOS-Sink Comparator threshold & auto-scaled sharp softmax gain
    bos_weight = min(0.54, max(0.45, max_bos_nonlinked + 0.12))
    nonlinked_key_ub = bos_weight * max_bos_nonlinked + max_beacon_nonlinked
    safety_margin = max(0.08, min(bos_weight - nonlinked_key_ub, 0.68 - bos_weight))
    # Ensure worst-case `score_gap = (gain / sqrt(d_h)) * min_q_cos * safety_margin >= 28.0` -> exp(-28) < 1e-12
    eff_min_q = max(min_q_cos, 0.05)
    gain = max(3500.0, (28.0 * math.sqrt(float(d_h))) / (eff_min_q * safety_margin))
    gain = min(gain, 25000.0)
    latch_strength = float(latch_ratio) * median_h_norm

    n_latch_heads = max(1, (num_payload_slots + d_h - 1) // d_h)
    wq_h = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wk_h = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wv_h = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wo_h = np.zeros((n_latch_heads, d_h, d), dtype=np.float32)

    q_vec_h = ((gain / sqrt_d) * u_q).astype(np.float32)
    k_vec_h = ((1.0 / sqrt_d) * (bos_weight * u_bos + e_beacon)).astype(np.float32)
    for hg in range(n_latch_heads):
        wq_h[hg, :, 0] = q_vec_h
        wk_h[hg, :, 0] = k_vec_h
    # When src_layer injects `bus_strength * (e_beacon + e_k)` (`||bus|| >> ||h_base||`),
    # `ln1[pos_prompt] @ ((1/sqrt_d) * e_k) ≈ 1/sqrt(2) ≈ 0.7071`.
    for s in range(num_payload_slots):
        hg, col = divmod(s, d_h)
        wv_h[hg, :, col] = ((1.0 / sqrt_d) * e_payloads[s]).astype(np.float32)
        wo_h[hg, col, :] = ((latch_strength / 0.7071) * e_payloads[s]).astype(np.float32)

    lay = m.layers[latch_layer]
    head_idx = int(lay.w_q.shape[0])
    lay.w_q = np.concatenate([lay.w_q, wq_h], axis=0)
    lay.w_k = np.concatenate([lay.w_k, wk_h], axis=0)
    lay.w_v = np.concatenate([lay.w_v, wv_h], axis=0)
    lay.w_o = np.concatenate([lay.w_o, wo_h], axis=0)
    m.layer_n_heads[latch_layer] = head_idx + n_latch_heads

    return {
        "latch_layer": int(latch_layer),
        "head_idx": int(head_idx),
        "head_indices": [int(head_idx + g) for g in range(n_latch_heads)],
        "n_latch_heads": int(n_latch_heads),
        "src_layer": int(src_layer),
        "dst_layer": int(dst_layer),
        "num_payload_slots": int(num_payload_slots),
        "median_h_norm": round(median_h_norm, 3),
        "latch_ratio": float(latch_ratio),
        "latch_strength": round(latch_strength, 3),
        "bos_weight": round(bos_weight, 4),
        "max_bos_nonlinked": round(max_bos_nonlinked, 4),
        "max_beacon_nonlinked": round(max_beacon_nonlinked, 4),
        "min_q_cos": round(min_q_cos, 4),
        "query_gain": round(gain, 1),
        "e_beacon": e_beacon,
        "e_payloads": e_payloads,
        "payload_evals": payload_evals,
        "next_slot": 0,
    }


def _install_nabi_sr_latch_pair(
    m: FastF32CausalLM,
    src_layer: int,
    watch_layer: int,
    latch_layer: int,
    dst_layer: int,
    num_payload_slots: int,
    used_watch_lanes: set[int],
    latch_ratio: float = 1.05,
    active_ratio: float = 1.05,
    reset_threshold: float = 0.875,
    reset_sat_gap: float = 0.015,
    reset_strength: float = 140.0,
    align_pool_multiple: int = 64,
) -> dict[str, Any]:
    """Installs a 2-Head + 2-Lane Multi-Turn SR-Latch (Set-Reset Flip-Flop) across
    `src_layer -> watch_layer -> latch_layer -> dst_layer` using ONLY standard Transformer ops:

      1. `watch_layer` Head `H_watch` (BOS-Sink Watch):
         - Non-linked chats: snaps `1.0` to `<BOS>` (`V=0`) -> exact `0.0`.
         - After Turn-1 SET (`e_set` at `src_layer`): broadcasts `active_strength * e_active`.
      2. `watch_layer` FFN Reset Gate (2 dead lanes, rail-to-rail clamp):
         - Fires ONLY when BOTH `e_active` AND a Turn-2 `\\nuser:` boundary are present!
         - Writes `+reset_strength * e_reset` at `pos_u2` (exact `0.0` on all non-linked chats
           AND during Turn-1 reply tokens!).
      3. `latch_layer` Head `H_latch` (BOS-Sink SR-Latch, Theorem T71):
         - Priority ordering `e_reset (+1.38, V=0) > e_set (+0.69, V=e_k) > <BOS> (+0.48, V=0) > noise`.
         - Turn 1: latches `e_k` across all steps `0..K`.
         - Turn 2 (after `\\nuser:`): snaps `1.0` onto `pos_u2` (`V=0`) -> UNLATCHES to exact `0.0`!
    """
    if not (0 <= src_layer < watch_layer < latch_layer <= dst_layer < m.n_layers):
        raise ValueError(
            f"Require 0 <= src ({src_layer}) < watch ({watch_layer}) < latch ({latch_layer}) <= dst ({dst_layer}) < n_layers ({m.n_layers})"
        )
    if num_payload_slots < 1 or num_payload_slots > m.d_model - 10:
        raise ValueError(f"SR-Latch supports 1..{m.d_model - 10} payload slots, got {num_payload_slots}")

    d = m.d_model
    d_h = m.d_head
    sqrt_d = math.sqrt(float(d))

    # 1. Calibrate u_bos, max-margin positive query cones, and median ||h|| at BOTH watch_layer & latch_layer
    cal_prompts = [
        "user: こんにちは！\nassistant: ",
        "user: 今日の天気はどうですか？\nassistant: ",
        "user: プログラミングとは何ですか？\nassistant: ",
        "user: 美味しいカレーの作り方を教えて。\nassistant: ",
        "user: Hello, how are you today?\nassistant: ",
        "日本の四季は春、夏、秋、冬の四つに分かれています。",
        "user: 歴史が好きです。\nassistant: 歴史は面白いですね。\nuser: 平安時代は？\nassistant: ",
        "user: テストです。\nassistant: 了解しました。\nuser: 次の質問です。\nassistant: ",
    ]
    ln1_w_list: list[np.ndarray] = []
    ln1_l_list: list[np.ndarray] = []
    h_w_norms: list[float] = []
    h_l_norms: list[float] = []
    u_bos_w: np.ndarray | None = None
    u_bos_l: np.ndarray | None = None

    for p_str in cal_prompts:
        ids = m.tokenizer.encode(p_str, add_bos=True, add_eos=False)[: m.seq_len]
        if len(ids) < 2:
            continue
        t = len(ids)
        h = (m.tok_emb[ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
        cm = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
        for li, lay in enumerate(m.layers):
            ln1 = m._ln(h, m.eps)
            if li == watch_layer:
                if u_bos_w is None:
                    b0 = ln1[0].astype(np.float64)
                    u_bos_w = b0 / max(float(np.linalg.norm(b0)), 1e-12)
                ln1_w_list.append(ln1[1:].astype(np.float64))
                h_w_norms.extend(np.linalg.norm(h[1:].astype(np.float64), axis=1).tolist())
            if li == latch_layer:
                if u_bos_l is None:
                    b0 = ln1[0].astype(np.float64)
                    u_bos_l = b0 / max(float(np.linalg.norm(b0)), 1e-12)
                ln1_l_list.append(ln1[1:].astype(np.float64))
                h_l_norms.extend(np.linalg.norm(h[1:].astype(np.float64), axis=1).tolist())
                break
            q = np.einsum("td,hdk->htk", ln1, lay.w_q)
            k = np.einsum("td,hdk->htk", ln1, lay.w_k)
            v = np.einsum("td,hdk->htk", ln1, lay.w_v)
            sc = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + cm
            sc = sc - np.max(sc, axis=-1, keepdims=True)
            w = np.exp(sc)
            w = w / np.sum(w, axis=-1, keepdims=True)
            h1 = h + np.einsum("htk,hkd->td", np.matmul(w, v), lay.w_o)
            ln2 = m._ln(h1, m.eps)
            h = h1 + (np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0)) @ lay.w_2 + lay.b_2)
    assert u_bos_w is not None and u_bos_l is not None

    def _fit_query_cone(mats: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
        xm = np.concatenate(mats, axis=0)
        xu = xm / np.maximum(np.linalg.norm(xm, axis=1, keepdims=True), 1e-12)
        uq = np.mean(xu, axis=0)
        uq = uq / max(float(np.linalg.norm(uq)), 1e-12)
        for it in range(400):
            idx_m = int(np.argmin(xu @ uq))
            uq = uq + (0.05 / (1.0 + 0.02 * it)) * xu[idx_m]
            uq = uq / max(float(np.linalg.norm(uq)), 1e-12)
        return xu, uq, float(np.min(xu @ uq))

    xw_unit, uq_w, min_q_w = _fit_query_cone(ln1_w_list)
    xl_unit, uq_l, min_q_l = _fit_query_cone(ln1_l_list)
    med_h_w = float(np.median(h_w_norms))
    med_h_l = float(np.median(h_l_norms))

    # 2. Extract 3 + num_payload_slots orthonormal True NABI Free Registers orthogonal to BOTH u_bos_w & u_bos_l
    def _norm_gram(mat: np.ndarray) -> np.ndarray:
        m64 = mat.astype(np.float64)
        return (m64 @ m64.T) / (float(np.sum(m64 * m64)) + 1e-30)

    g_attn = np.zeros((d, d), dtype=np.float64)
    g_ffn = np.zeros((d, d), dtype=np.float64)
    n_blk = max(1, dst_layer - src_layer)
    for li in range(src_layer + 1, dst_layer + 1):
        lay = m.layers[li]
        wq_a = np.transpose(lay.w_q, (1, 0, 2)).reshape(d, -1)
        wk_a = np.transpose(lay.w_k, (1, 0, 2)).reshape(d, -1)
        wv_a = np.transpose(lay.w_v, (1, 0, 2)).reshape(d, -1)
        g_attn += (_norm_gram(wq_a) + _norm_gram(wk_a) + _norm_gram(wv_a)) / (3.0 * n_blk)
        g_ffn += _norm_gram(lay.w_1) / float(n_blk)
    g_nabi = (g_attn + g_ffn + _norm_gram(m.w_lm)) / 3.0

    # Orthonormal basis for span(u_bos_w, u_bos_l)
    q_bos, _ = np.linalg.qr(np.column_stack([u_bos_w, u_bos_l]))
    p_orth = np.eye(d, dtype=np.float64) - q_bos @ q_bos.T
    g_proj = p_orth @ g_nabi @ p_orth + 10.0 * (q_bos @ q_bos.T)
    evals, evecs = np.linalg.eigh(0.5 * (g_proj + g_proj.T))
    total_regs = 3 + num_payload_slots
    for k in range(total_regs):
        piv = int(np.argmax(np.abs(evecs[:, k])))
        if evecs[piv, k] < 0.0:
            evecs[:, k] = -evecs[:, k]

    e_set = evecs[:, 0]
    e_active = evecs[:, 1]
    e_reset = evecs[:, 2]
    e_payloads = [evecs[:, 3 + s] for s in range(num_payload_slots)]
    payload_evals = [float(evals[3 + s]) for s in range(num_payload_slots)]

    # 3. Install Watch Head `H_watch` on `watch_layer` (detects e_set -> broadcasts e_active)
    max_bos_w = float(np.max(xw_unit @ u_bos_w))
    max_set_w = float(np.max(np.abs(xw_unit @ e_set)))
    bos_w_watch = min(0.54, max(0.45, max_bos_w + 0.12))
    margin_w = max(0.08, min(bos_w_watch - (bos_w_watch * max_bos_w + max_set_w), 0.68 - bos_w_watch))
    gain_w = min(25000.0, max(3500.0, (28.0 * math.sqrt(float(d_h))) / (max(min_q_w, 0.05) * margin_w)))
    active_strength = float(active_ratio) * med_h_w

    wq_w = np.zeros((1, d, d_h), dtype=np.float32)
    wk_w = np.zeros((1, d, d_h), dtype=np.float32)
    wv_w = np.zeros((1, d, d_h), dtype=np.float32)
    wo_w = np.zeros((1, d_h, d), dtype=np.float32)
    wq_w[0, :, 0] = ((gain_w / sqrt_d) * uq_w).astype(np.float32)
    wk_w[0, :, 0] = ((1.0 / sqrt_d) * (bos_w_watch * u_bos_w + e_set)).astype(np.float32)
    wv_w[0, :, 0] = ((1.0 / sqrt_d) * e_set).astype(np.float32)
    wo_w[0, 0, :] = ((active_strength / 0.7071) * e_active).astype(np.float32)

    w_lay = m.layers[watch_layer]
    watch_head_idx = int(w_lay.w_q.shape[0])
    w_lay.w_q = np.concatenate([w_lay.w_q, wq_w], axis=0)
    w_lay.w_k = np.concatenate([w_lay.w_k, wk_w], axis=0)
    w_lay.w_v = np.concatenate([w_lay.w_v, wv_w], axis=0)
    w_lay.w_o = np.concatenate([w_lay.w_o, wo_w], axis=0)
    m.layer_n_heads[watch_layer] = watch_head_idx + 1

    # 4. Calibrate & install 2-lane Reset Gate on `watch_layer` FFN (triggers ONLY on `e_active` + Turn-2 `\nuser:`)
    # Run neutral 2-turn templates spanning short/medium/long Turn-1 replies so Turn-2 `\nuser:` stays invariant across lengths.
    reset_cal_2turn = [
        ("user: テスト質問です。\nassistant: ", "了解しました。回答を終了します。\nuser:", " 次の質問。\nassistant: "),
        (
            "user: 最初の質問を教えてください。\nassistant: ",
            "これは一ターン目の応答です。背景や特徴についても簡単に説明します。\nuser:",
            " 別の話題です。\nassistant: ",
        ),
        (
            "user: 概要を教えてください。\nassistant: ",
            "これは歴史や文化、科学の分野における基本的な仕組みをわかりやすく解説した回答です。さらに詳しい内容も続けて確認できます。\nuser:",
            " こんにちは！\nassistant: ",
        ),
        (
            "user: 最初の質問。\nassistant: ",
            "一ターン目の短い回答です。\nuser: 二つ目の質問。\nassistant: 二ターン目の回答です。\nuser:",
            " 三ターン目。\nassistant: ",
        ),
    ]
    reset_vecs: list[tuple[np.ndarray, float]] = []

    def _collect_reset_cal(templates: list[tuple[str, str, str]]) -> None:
        for t1_p, mid_to_u2, t2_rest in templates:
            ids_t1 = m.tokenizer.encode(t1_p, add_bos=True, add_eos=False)
            ids_mid = m.tokenizer.encode(mid_to_u2, add_bos=False, add_eos=False)
            ids_rest = m.tokenizer.encode(t2_rest, add_bos=False, add_eos=False)
            full_ids = (ids_t1 + ids_mid + ids_rest)[: m.seq_len]
            pos_p1 = len(ids_t1) - 1
            pos_u2 = len(ids_t1) + len(ids_mid) - 1
            if pos_u2 >= len(full_ids):
                continue
            t = len(full_ids)
            h = (m.tok_emb[full_ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
            cm = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
            for li in range(watch_layer + 1):
                lay = m.layers[li]
                ln1 = m._ln(h, m.eps)
                q = np.einsum("td,hdk->htk", ln1, lay.w_q)
                k = np.einsum("td,hdk->htk", ln1, lay.w_k)
                v = np.einsum("td,hdk->htk", ln1, lay.w_v)
                sc = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + cm
                sc = sc - np.max(sc, axis=-1, keepdims=True)
                w = np.exp(sc)
                w = w / np.sum(w, axis=-1, keepdims=True)
                h1 = h + np.einsum("htk,hkd->td", np.matmul(w, v), lay.w_o)
                ln2 = m._ln(h1, m.eps)
                if li == watch_layer:
                    v64 = ln2[pos_u2].astype(np.float64)
                    nrm = float(np.linalg.norm(v64))
                    reset_vecs.append((v64 / nrm, nrm))
                    break
                h = h1 + (np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0)) @ lay.w_2 + lay.b_2)
                if li == src_layer:
                    h[pos_p1] = h[pos_p1] + (100.0 * (e_set + e_payloads[0])).astype(np.float32)

    _collect_reset_cal(reset_cal_2turn)
    if not reset_vecs:
        _collect_reset_cal(
            [
                ("user: a\nassistant: ", "ok.\nuser:", " b"),
                ("user: x\nassistant: ", "hi\nuser:", " y"),
            ]
        )

    u_reset_key = np.sum([u for u, _ in reset_vecs], axis=0)
    u_reset_key = u_reset_key / max(float(np.linalg.norm(u_reset_key)), 1e-12)
    reset_nrm = float(np.mean([n for _, n in reset_vecs]))

    reset_lanes, _ = _ensure_free_lanes_on_layer(
        m, used_watch_lanes, 2, watch_layer, align_pool_multiple
    )
    used_watch_lanes.update(reset_lanes)
    tau_r_lo = float(reset_threshold)
    tau_r_hi = min(0.995, tau_r_lo + float(reset_sat_gap))
    slope_r = float(reset_strength) / (tau_r_hi - tau_r_lo)
    la_r, lb_r = reset_lanes[0], reset_lanes[1]
    w1_r = (u_reset_key / reset_nrm).astype(np.float32)
    w2_r = (slope_r * e_reset).astype(np.float32)
    w_lay.w_1[:, la_r] = w1_r
    w_lay.b_1[la_r] = np.float32(-tau_r_lo)
    w_lay.w_2[la_r, :] = w2_r
    w_lay.w_1[:, lb_r] = w1_r
    w_lay.b_1[lb_r] = np.float32(-tau_r_hi)
    w_lay.w_2[lb_r, :] = -w2_r

    # 5. Install SR-Latch Head `H_latch` on `latch_layer` (priority: e_reset > e_set > <BOS> > noise)
    max_bos_l = float(np.max(xl_unit @ u_bos_l))
    max_set_l = float(np.max(np.abs(xl_unit @ e_set)))
    max_rst_l = float(np.max(np.abs(xl_unit @ e_reset)))
    reset_key_weight = 1.50
    nonlinked_no_bos = max_set_l + reset_key_weight * max_rst_l
    bos_w_latch = min(0.55, max(0.47, (nonlinked_no_bos + 0.16) / max(1.0 - max_bos_l, 0.3)))
    nonlinked_ub = bos_w_latch * max_bos_l + nonlinked_no_bos
    margin_l = max(0.08, min(bos_w_latch - nonlinked_ub, 0.68 - bos_w_latch))
    gain_l = min(25000.0, max(4000.0, (28.0 * math.sqrt(float(d_h))) / (max(min_q_l, 0.05) * margin_l)))
    latch_strength = float(latch_ratio) * med_h_l

    n_latch_heads = max(1, (num_payload_slots + d_h - 1) // d_h)
    wq_l = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wk_l = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wv_l = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wo_l = np.zeros((n_latch_heads, d_h, d), dtype=np.float32)
    q_vec_l = ((gain_l / sqrt_d) * uq_l).astype(np.float32)
    k_vec_l = (
        (1.0 / sqrt_d) * (bos_w_latch * u_bos_l + 1.0 * e_set + reset_key_weight * e_reset)
    ).astype(np.float32)
    for hg in range(n_latch_heads):
        wq_l[hg, :, 0] = q_vec_l
        wk_l[hg, :, 0] = k_vec_l
    for s in range(num_payload_slots):
        hg, col = divmod(s, d_h)
        wv_l[hg, :, col] = ((1.0 / sqrt_d) * e_payloads[s]).astype(np.float32)
        wo_l[hg, col, :] = ((latch_strength / 0.7071) * e_payloads[s]).astype(np.float32)

    l_lay = m.layers[latch_layer]
    latch_head_idx = int(l_lay.w_q.shape[0])
    l_lay.w_q = np.concatenate([l_lay.w_q, wq_l], axis=0)
    l_lay.w_k = np.concatenate([l_lay.w_k, wk_l], axis=0)
    l_lay.w_v = np.concatenate([l_lay.w_v, wv_l], axis=0)
    l_lay.w_o = np.concatenate([l_lay.w_o, wo_l], axis=0)
    m.layer_n_heads[latch_layer] = latch_head_idx + n_latch_heads

    return {
        "mode": "sr_latch_multiturn",
        "src_layer": int(src_layer),
        "watch_layer": int(watch_layer),
        "watch_head_idx": int(watch_head_idx),
        "reset_lanes": [int(la_r), int(lb_r)],
        "reset_threshold": tau_r_lo,
        "reset_sat_high": tau_r_hi,
        "latch_layer": int(latch_layer),
        "head_idx": int(latch_head_idx),
        "head_indices": [int(latch_head_idx + g) for g in range(n_latch_heads)],
        "n_latch_heads": int(n_latch_heads),
        "dst_layer": int(dst_layer),
        "num_payload_slots": int(num_payload_slots),
        "active_strength": round(active_strength, 3),
        "latch_strength": round(latch_strength, 3),
        "bos_weight_watch": round(bos_w_watch, 4),
        "bos_weight_latch": round(bos_w_latch, 4),
        "reset_key_weight": reset_key_weight,
        "query_gain_watch": round(gain_w, 1),
        "query_gain_latch": round(gain_l, 1),
        "e_beacon": e_set,
        "e_active": e_active,
        "e_reset": e_reset,
        "e_payloads": e_payloads,
        "payload_evals": payload_evals,
        "next_slot": 0,
    }


def _install_nabi_recency_sr_latch(
    m: FastF32CausalLM,
    src_layer: int,
    watch_layer: int,
    clock_layer: int,
    latch_layer: int,
    dst_layer: int,
    num_payload_slots: int,
    used_watch_lanes: set[int],
    used_clock_lanes: set[int],
    latch_ratio: float = 1.05,
    active_ratio: float = 1.05,
    reset_threshold: float = 0.875,
    reset_sat_gap: float = 0.015,
    clock_strength: float = 30.0,
    align_pool_multiple: int = 64,
) -> dict[str, Any]:
    """Installs a 5-Stage Recency-Aware Multi-Turn NABI SR-Latch with a Pure Uniform Causal
    BOS-Clock and Stack-Allocated Scratch Register (`PUSH e_clock_in @ watch -> READ @ clock ->
    POP -e_clock_in @ clock FFN`) using ONLY standard Causal Softmax Attention & ReLU FFN:

      1. `watch_layer` Head `H_watch` (+1 head): BOS-Sink Watch detecting `e_set` -> broadcasts
         `e_active` for all `j >= p1` (exact `0.0` on non-linked prompts).
      2. `watch_layer` FFN (4 lanes):
         - `reset_lanes` (2 lanes): fires ONLY on `(e_active + \\nuser:)`, writing `+141.421 * e_reset`
           (norm-matched to `100.0 * (e_set + e_k)` so SET and RESET have identical base score).
         - `active_gate_lanes` (2 lanes, **NABI Stack PUSH**): fires ONLY when `e_active` is present,
           writing `+200.0 * e_clock_in` (`0.0` on all non-linked prompts).
      3. `clock_layer` Head `H_clock` (+1 head, **Pure Uniform Causal BOS-Clock**, `W_Q = 0, W_K = 0`):
         - Uniform causal weights `w[i, j] = 1 / (i + 1)` over `0..i`.
         - Reads `e_clock_in + 0.7071 * e_set + 0.50 * e_reset` (exact anti-dip compensation so
           event value `1.087 > 0.976` non-event value, guaranteeing strict monotonicity forever!).
         - Writes `clock(i) * clock_strength * e_clock` where `clock(i) ≈ 1 - p1 / (i + 1)` is
           **strictly increasing** across arbitrary turns `p1 < u2 < p2 < u3 < p3 < ...` (Theorem T72).
      4. `clock_layer` FFN `clock_cancel_lanes` (2 lanes, **NABI Stack POP / Deallocation**):
         - Fires ONLY when `e_clock_in` is present, writing `-200.0 * e_clock_in` to erase the
           scratch register back to `0.0` before `latch_layer` and `dst_layer`!
      5. `latch_layer` Head(s) `H_latch` (`ceil(num_payload_slots / d_head)` heads):
         - `W_K = bos_w * u_bos + 1.80 * e_set + (1.80/sqrt(2)) * e_reset + 1.30 * e_clock`.
         - Selects the **most recent** event among `{p1 (SET A), u2 (RESET), p2 (SET B), u3 (RESET), ...}`:
           Idle -> `0`, Turn 1 -> `e_A`, Turn 2 Reset -> `0`, Turn 2 Re-Latch -> `e_B`, Turn 3 Reset -> `0`!
    """
    if not (0 <= src_layer < watch_layer < clock_layer < latch_layer <= dst_layer < m.n_layers):
        raise ValueError(
            f"Require 0 <= src ({src_layer}) < watch ({watch_layer}) < clock ({clock_layer}) "
            f"< latch ({latch_layer}) <= dst ({dst_layer}) < n_layers ({m.n_layers})"
        )
    if num_payload_slots < 1 or num_payload_slots > m.d_model - 12:
        raise ValueError(
            f"Recency SR-Latch supports 1..{m.d_model - 12} payload slots, got {num_payload_slots}"
        )

    d = m.d_model
    d_h = m.d_head
    sqrt_d = math.sqrt(float(d))

    # 1. Calibrate u_bos, query cones, non-linked ln1 covariance, and median ||h|| at watch/clock/latch
    cal_prompts = [
        "user: こんにちは！\nassistant: ",
        "user: 今日の天気はどうですか？\nassistant: ",
        "user: プログラミングとは何ですか？\nassistant: ",
        "user: 美味しいカレーの作り方を教えて。\nassistant: ",
        "user: Hello, how are you today?\nassistant: ",
        "日本の四季は春、夏、秋、冬の四つに分かれています。",
        "user: 歴史が好きです。\nassistant: 歴史は面白いですね。\nuser: 平安時代は？\nassistant: ",
        "user: テストです。\nassistant: 了解しました。\nuser: 次の質問です。\nassistant: ",
    ]
    u_bos_map: dict[int, np.ndarray | None] = {watch_layer: None, clock_layer: None, latch_layer: None}
    ln1_nb_map: dict[int, list[np.ndarray]] = {watch_layer: [], clock_layer: [], latch_layer: []}
    h_norms_map: dict[int, list[float]] = {watch_layer: [], clock_layer: [], latch_layer: []}

    for p_str in cal_prompts:
        ids = m.tokenizer.encode(p_str, add_bos=True, add_eos=False)[: m.seq_len]
        if len(ids) < 2:
            continue
        t = len(ids)
        h = (m.tok_emb[ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
        cm = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
        for li in range(latch_layer + 1):
            lay = m.layers[li]
            ln1 = m._ln(h, m.eps)
            if li in u_bos_map:
                if u_bos_map[li] is None:
                    b0 = ln1[0].astype(np.float64)
                    u_bos_map[li] = b0 / max(float(np.linalg.norm(b0)), 1e-12)
                ln1_nb_map[li].append(ln1[1:].astype(np.float64))
                h_norms_map[li].extend(np.linalg.norm(h[1:].astype(np.float64), axis=1).tolist())
            if li == latch_layer:
                break
            q = np.einsum("td,hdk->htk", ln1, lay.w_q)
            k = np.einsum("td,hdk->htk", ln1, lay.w_k)
            v = np.einsum("td,hdk->htk", ln1, lay.w_v)
            sc = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + cm
            sc = sc - np.max(sc, axis=-1, keepdims=True)
            w = np.exp(sc)
            w = w / np.sum(w, axis=-1, keepdims=True)
            h1 = h + np.einsum("htk,hkd->td", np.matmul(w, v), lay.w_o)
            ln2 = m._ln(h1, m.eps)
            h = h1 + (np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0)) @ lay.w_2 + lay.b_2)

    u_bos_w = u_bos_map[watch_layer]
    u_bos_c = u_bos_map[clock_layer]
    u_bos_l = u_bos_map[latch_layer]
    assert u_bos_w is not None and u_bos_c is not None and u_bos_l is not None

    def _fit_query_cone(ln1_list: list[np.ndarray]) -> tuple[np.ndarray, float, np.ndarray]:
        x_all = np.vstack(ln1_list)
        x_unit = x_all / np.maximum(np.linalg.norm(x_all, axis=1, keepdims=True), 1e-12)
        uq = np.mean(x_unit, axis=0)
        uq = uq / max(float(np.linalg.norm(uq)), 1e-12)
        for _ in range(300):
            dots = x_unit @ uq
            worst = int(np.argmin(dots))
            if float(dots[worst]) >= 0.25:
                break
            uq = uq + 0.15 * x_unit[worst]
            uq = uq / max(float(np.linalg.norm(uq)), 1e-12)
        return uq, float(np.min(x_unit @ uq)), x_unit

    uq_w, min_q_w, xw_unit = _fit_query_cone(ln1_nb_map[watch_layer])
    _, _, xc_unit = _fit_query_cone(ln1_nb_map[clock_layer])
    uq_l, min_q_l, xl_unit = _fit_query_cone(ln1_nb_map[latch_layer])
    med_h_w = float(np.median(h_norms_map[watch_layer]))
    med_h_l = float(np.median(h_norms_map[latch_layer]))

    # 2. Allocate 5 control registers (`e_set, e_active, e_reset, e_clock_in, e_clock`) + `num_payload_slots`
    #    from True NABI Free Register Space doubly orthogonalized against `u_bos_{w,c,l}` AND
    #    empirical non-linked `ln1_clock` covariance (so `H_clock` has near-zero noise on non-linked inputs!).
    def _norm_gram(mat: np.ndarray) -> np.ndarray:
        g = mat.astype(np.float64) @ mat.astype(np.float64).T
        tr = float(np.trace(g))
        return g / tr if tr > 1e-12 else g

    g_attn = np.zeros((d, d), dtype=np.float64)
    g_ffn = np.zeros((d, d), dtype=np.float64)
    n_blk = max(1, dst_layer - src_layer)
    for li in range(src_layer + 1, dst_layer + 1):
        lay = m.layers[li]
        wq_a = np.transpose(lay.w_q, (1, 0, 2)).reshape(d, -1)
        wk_a = np.transpose(lay.w_k, (1, 0, 2)).reshape(d, -1)
        wv_a = np.transpose(lay.w_v, (1, 0, 2)).reshape(d, -1)
        g_attn += (_norm_gram(wq_a) + _norm_gram(wk_a) + _norm_gram(wv_a)) / (3.0 * n_blk)
        g_ffn += _norm_gram(lay.w_1) / float(n_blk)
    g_cov_c = _norm_gram(xc_unit.T)
    g_nabi = (g_attn + g_ffn + _norm_gram(m.w_lm) + 0.5 * g_cov_c) / 3.5

    q_bos, _ = np.linalg.qr(np.column_stack([u_bos_w, u_bos_c, u_bos_l]))
    p_orth = np.eye(d, dtype=np.float64) - q_bos @ q_bos.T
    g_proj = p_orth @ g_nabi @ p_orth + 10.0 * (q_bos @ q_bos.T)
    evals, evecs = np.linalg.eigh(0.5 * (g_proj + g_proj.T))
    total_regs = 5 + num_payload_slots
    for k in range(total_regs):
        piv = int(np.argmax(np.abs(evecs[:, k])))
        if evecs[piv, k] < 0.0:
            evecs[:, k] = -evecs[:, k]

    e_clock_in = evecs[:, 0]  # Smallest combined G_nabi + non-linked ln1_clock projection!
    e_clock = evecs[:, 1]
    e_set = evecs[:, 2]
    e_active = evecs[:, 3]
    e_reset = evecs[:, 4]
    e_payloads = [evecs[:, 5 + s] for s in range(num_payload_slots)]
    payload_evals = [float(evals[5 + s]) for s in range(num_payload_slots)]

    # 3. Install Watch Head `H_watch` on `watch_layer` (detects e_set -> broadcasts e_active)
    max_bos_w = float(np.max(xw_unit @ u_bos_w))
    max_set_w = float(np.max(np.abs(xw_unit @ e_set)))
    bos_w_watch = min(0.54, max(0.45, max_bos_w + 0.12))
    margin_w = max(0.08, min(bos_w_watch - (bos_w_watch * max_bos_w + max_set_w), 0.68 - bos_w_watch))
    gain_w = min(25000.0, max(3500.0, (28.0 * math.sqrt(float(d_h))) / (max(min_q_w, 0.05) * margin_w)))
    active_strength = float(active_ratio) * med_h_w

    wq_w = np.zeros((1, d, d_h), dtype=np.float32)
    wk_w = np.zeros((1, d, d_h), dtype=np.float32)
    wv_w = np.zeros((1, d, d_h), dtype=np.float32)
    wo_w = np.zeros((1, d_h, d), dtype=np.float32)
    wq_w[0, :, 0] = ((gain_w / sqrt_d) * uq_w).astype(np.float32)
    wk_w[0, :, 0] = ((1.0 / sqrt_d) * (bos_w_watch * u_bos_w + e_set)).astype(np.float32)
    wv_w[0, :, 0] = ((1.0 / sqrt_d) * e_set).astype(np.float32)
    wo_w[0, 0, :] = ((active_strength / 0.7071) * e_active).astype(np.float32)

    w_lay = m.layers[watch_layer]
    watch_head_idx = int(w_lay.w_q.shape[0])
    w_lay.w_q = np.concatenate([w_lay.w_q, wq_w], axis=0)
    w_lay.w_k = np.concatenate([w_lay.w_k, wk_w], axis=0)
    w_lay.w_v = np.concatenate([w_lay.w_v, wv_w], axis=0)
    w_lay.w_o = np.concatenate([w_lay.w_o, wo_w], axis=0)
    m.layer_n_heads[watch_layer] = watch_head_idx + 1

    # 4. Calibrate & install 2-lane Reset Gate (norm-matched to `100*sqrt(2) = 141.421`)
    #    AND 2-lane NABI Stack PUSH Gate (`+200.0 * e_clock_in`) on `watch_layer` FFN
    reset_cal_2turn = [
        ("user: テスト質問です。\nassistant: ", "了解しました。回答を終了します。\nuser:", " 次の質問。\nassistant: "),
        (
            "user: 最初の質問を教えてください。\nassistant: ",
            "これは一ターン目の応答です。背景や特徴についても簡単に説明します。\nuser:",
            " 別の話題です。\nassistant: ",
        ),
        (
            "user: 概要を教えてください。\nassistant: ",
            "これは歴史や文化、科学の分野における基本的な仕組みをわかりやすく解説した回答です。さらに詳しい内容も続けて確認できます。\nuser:",
            " こんにちは！\nassistant: ",
        ),
        (
            "user: 最初の質問。\nassistant: ",
            "一ターン目の短い回答です。\nuser: 二つ目の質問。\nassistant: 二ターン目の回答です。\nuser:",
            " 三ターン目。\nassistant: ",
        ),
    ]
    reset_vecs: list[tuple[np.ndarray, float]] = []

    def _collect_reset_cal(templates: list[tuple[str, str, str]]) -> None:
        for t1_p, mid_to_u2, t2_rest in templates:
            ids_t1 = m.tokenizer.encode(t1_p, add_bos=True, add_eos=False)
            ids_mid = m.tokenizer.encode(mid_to_u2, add_bos=False, add_eos=False)
            ids_rest = m.tokenizer.encode(t2_rest, add_bos=False, add_eos=False)
            full_ids = (ids_t1 + ids_mid + ids_rest)[: m.seq_len]
            pos_p1 = len(ids_t1) - 1
            pos_u2 = len(ids_t1) + len(ids_mid) - 1
            if pos_u2 >= len(full_ids):
                continue
            t = len(full_ids)
            h = (m.tok_emb[full_ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
            cm = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
            for li in range(watch_layer + 1):
                lay = m.layers[li]
                ln1 = m._ln(h, m.eps)
                q = np.einsum("td,hdk->htk", ln1, lay.w_q)
                k = np.einsum("td,hdk->htk", ln1, lay.w_k)
                v = np.einsum("td,hdk->htk", ln1, lay.w_v)
                sc = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + cm
                sc = sc - np.max(sc, axis=-1, keepdims=True)
                w = np.exp(sc)
                w = w / np.sum(w, axis=-1, keepdims=True)
                h1 = h + np.einsum("htk,hkd->td", np.matmul(w, v), lay.w_o)
                ln2 = m._ln(h1, m.eps)
                if li == watch_layer:
                    v64 = ln2[pos_u2].astype(np.float64)
                    nrm = float(np.linalg.norm(v64))
                    reset_vecs.append((v64 / nrm, nrm))
                    break
                h = h1 + (np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0)) @ lay.w_2 + lay.b_2)
                if li == src_layer:
                    h[pos_p1] = h[pos_p1] + (100.0 * (e_set + e_payloads[0])).astype(np.float32)

    _collect_reset_cal(reset_cal_2turn)
    if not reset_vecs:
        _collect_reset_cal(
            [
                ("user: a\nassistant: ", "ok.\nuser:", " b"),
                ("user: x\nassistant: ", "hi\nuser:", " y"),
            ]
        )

    u_reset_key = np.sum([u for u, _ in reset_vecs], axis=0)
    u_reset_key = u_reset_key / max(float(np.linalg.norm(u_reset_key)), 1e-12)
    reset_nrm = float(np.mean([n for _, n in reset_vecs]))

    watch_4_lanes, _ = _ensure_free_lanes_on_layer(
        m, used_watch_lanes, 4, watch_layer, align_pool_multiple
    )
    used_watch_lanes.update(watch_4_lanes)
    la_r, lb_r, la_a, lb_a = watch_4_lanes

    # Reset Gate (`141.421 * e_reset`, norm-matched to `100 * (e_set + e_k)`)
    reset_strength_matched = 100.0 * math.sqrt(2.0)
    tau_r_lo = float(reset_threshold)
    tau_r_hi = min(0.995, tau_r_lo + float(reset_sat_gap))
    slope_r = reset_strength_matched / (tau_r_hi - tau_r_lo)
    w1_r = (u_reset_key / reset_nrm).astype(np.float32)
    w2_r = (slope_r * e_reset).astype(np.float32)
    w_lay.w_1[:, la_r] = w1_r
    w_lay.b_1[la_r] = np.float32(-tau_r_lo)
    w_lay.w_2[la_r, :] = w2_r
    w_lay.w_1[:, lb_r] = w1_r
    w_lay.b_1[lb_r] = np.float32(-tau_r_hi)
    w_lay.w_2[lb_r, :] = -w2_r

    # Active Gate / NABI Stack PUSH (`+200.0 * e_clock_in` ONLY when `e_active` is present)
    clock_in_strength = 200.0
    tau_a_lo, tau_a_hi = 0.35, 0.45
    slope_a = clock_in_strength / (tau_a_hi - tau_a_lo)
    w1_a = (e_active / sqrt_d).astype(np.float32)
    w2_a = (slope_a * e_clock_in).astype(np.float32)
    w_lay.w_1[:, la_a] = w1_a
    w_lay.b_1[la_a] = np.float32(-tau_a_lo)
    w_lay.w_2[la_a, :] = w2_a
    w_lay.w_1[:, lb_a] = w1_a
    w_lay.b_1[lb_a] = np.float32(-tau_a_hi)
    w_lay.w_2[lb_a, :] = -w2_a

    # 5. Install Uniform Causal BOS-Clock Head `H_clock` on `clock_layer` (`W_Q = 0, W_K = 0`)
    #    + 2-lane NABI Stack POP Gate (`-200.0 * e_clock_in`) on `clock_layer` FFN
    wq_c = np.zeros((1, d, d_h), dtype=np.float32)
    wk_c = np.zeros((1, d, d_h), dtype=np.float32)
    wv_c = np.zeros((1, d, d_h), dtype=np.float32)
    wo_c = np.zeros((1, d_h, d), dtype=np.float32)
    # Anti-dip exact compensation: non-event `200/205 = 0.976`, SET/RESET event `(200+70.7)/249 = 1.087 > 0.976`
    wv_c[0, :, 0] = (
        (1.0 / sqrt_d) * (e_clock_in + 0.70710678 * e_set + 0.50 * e_reset)
    ).astype(np.float32)
    wo_c[0, 0, :] = ((float(clock_strength) / 0.976) * e_clock).astype(np.float32)

    c_lay = m.layers[clock_layer]
    clock_head_idx = int(c_lay.w_q.shape[0])
    c_lay.w_q = np.concatenate([c_lay.w_q, wq_c], axis=0)
    c_lay.w_k = np.concatenate([c_lay.w_k, wk_c], axis=0)
    c_lay.w_v = np.concatenate([c_lay.w_v, wv_c], axis=0)
    c_lay.w_o = np.concatenate([c_lay.w_o, wo_c], axis=0)
    m.layer_n_heads[clock_layer] = clock_head_idx + 1

    clock_cancel_lanes, _ = _ensure_free_lanes_on_layer(
        m, used_clock_lanes, 2, clock_layer, align_pool_multiple
    )
    used_clock_lanes.update(clock_cancel_lanes)
    la_c, lb_c = clock_cancel_lanes
    # Stack POP: when `e_clock_in` is present (`cos > 0.35`, saturates at `0.45`), write `-200.0 * e_clock_in`!
    w1_c = (e_clock_in / sqrt_d).astype(np.float32)
    w2_c = (-slope_a * e_clock_in).astype(np.float32)
    c_lay.w_1[:, la_c] = w1_c
    c_lay.b_1[la_c] = np.float32(-tau_a_lo)
    c_lay.w_2[la_c, :] = w2_c
    c_lay.w_1[:, lb_c] = w1_c
    c_lay.b_1[lb_c] = np.float32(-tau_a_hi)
    c_lay.w_2[lb_c, :] = -w2_c

    # 6. Install Recency-Aware SR-Latch Head(s) `H_latch` on `latch_layer`
    #    Priority: MOST RECENT event (`1.80*e_set + 1.2728*e_reset + 1.30*e_clock`) > `<BOS>` > non-event!
    max_bos_l = float(np.max(xl_unit @ u_bos_l))
    max_set_l = float(np.max(np.abs(xl_unit @ e_set)))
    max_rst_l = float(np.max(np.abs(xl_unit @ e_reset)))
    max_clk_l = float(np.max(np.abs(xl_unit @ e_clock)))
    set_key_weight = 1.80
    reset_key_weight = set_key_weight / math.sqrt(2.0)
    clock_key_weight = 1.30
    nonlinked_no_bos = set_key_weight * max_set_l + reset_key_weight * max_rst_l + clock_key_weight * max_clk_l
    bos_w_latch = min(0.56, max(0.48, (nonlinked_no_bos + 0.16) / max(1.0 - max_bos_l, 0.3)))
    gain_l = min(25000.0, max(10000.0, (16.0 * math.sqrt(float(d_h))) / (max(min_q_l, 0.05) * 0.012)))
    latch_strength = float(latch_ratio) * med_h_l

    n_latch_heads = max(1, (num_payload_slots + d_h - 1) // d_h)
    wq_l = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wk_l = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wv_l = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wo_l = np.zeros((n_latch_heads, d_h, d), dtype=np.float32)
    q_vec_l = ((gain_l / sqrt_d) * uq_l).astype(np.float32)
    k_vec_l = (
        (1.0 / sqrt_d)
        * (
            bos_w_latch * u_bos_l
            + set_key_weight * e_set
            + reset_key_weight * e_reset
            + clock_key_weight * e_clock
        )
    ).astype(np.float32)
    for hg in range(n_latch_heads):
        wq_l[hg, :, 0] = q_vec_l
        wk_l[hg, :, 0] = k_vec_l
    for s in range(num_payload_slots):
        hg, col = divmod(s, d_h)
        wv_l[hg, :, col] = ((1.0 / sqrt_d) * e_payloads[s]).astype(np.float32)
        wo_l[hg, col, :] = ((latch_strength / 0.667) * e_payloads[s]).astype(np.float32)

    l_lay = m.layers[latch_layer]
    latch_head_idx = int(l_lay.w_q.shape[0])
    l_lay.w_q = np.concatenate([l_lay.w_q, wq_l], axis=0)
    l_lay.w_k = np.concatenate([l_lay.w_k, wk_l], axis=0)
    l_lay.w_v = np.concatenate([l_lay.w_v, wv_l], axis=0)
    l_lay.w_o = np.concatenate([l_lay.w_o, wo_l], axis=0)
    m.layer_n_heads[latch_layer] = latch_head_idx + n_latch_heads

    return {
        "mode": "recency_sr_latch_multiturn",
        "src_layer": int(src_layer),
        "watch_layer": int(watch_layer),
        "watch_head_idx": int(watch_head_idx),
        "reset_lanes": [int(la_r), int(lb_r)],
        "active_gate_lanes": [int(la_a), int(lb_a)],
        "reset_threshold": tau_r_lo,
        "reset_sat_high": tau_r_hi,
        "clock_layer": int(clock_layer),
        "clock_head_idx": int(clock_head_idx),
        "clock_cancel_lanes": [int(la_c), int(lb_c)],
        "clock_strength": float(clock_strength),
        "latch_layer": int(latch_layer),
        "head_idx": int(latch_head_idx),
        "head_indices": [int(latch_head_idx + g) for g in range(n_latch_heads)],
        "n_latch_heads": int(n_latch_heads),
        "dst_layer": int(dst_layer),
        "num_payload_slots": int(num_payload_slots),
        "active_strength": round(active_strength, 3),
        "latch_strength": round(latch_strength, 3),
        "bos_weight_watch": round(bos_w_watch, 4),
        "bos_weight_latch": round(bos_w_latch, 4),
        "set_key_weight": set_key_weight,
        "reset_key_weight": round(reset_key_weight, 4),
        "clock_key_weight": clock_key_weight,
        "query_gain_watch": round(gain_w, 1),
        "query_gain_latch": round(gain_l, 1),
        "e_beacon": e_set,
        "e_active": e_active,
        "e_reset": e_reset,
        "e_clock_in": e_clock_in,
        "e_clock": e_clock,
        "e_payloads": e_payloads,
        "payload_evals": payload_evals,
        "next_slot": 0,
    }


def _collect_used_lanes_by_layer(
    m: FastF32CausalLM,
    skills: list[dict[str, Any]],
    phrases: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
) -> dict[int, set[int]]:
    used: dict[int, set[int]] = {li: set() for li in range(m.n_layers)}
    final_li = m.n_layers - 1
    for s in skills:
        used[final_li].add(int(s["lane_idx"]))
    for ph in phrases:
        used[final_li].update(int(l) for l in ph["lanes"])
    for pp in pipelines:
        used[int(pp["detector_layer"])].update(int(l) for l in pp["detector_lanes"])
        used[int(pp["generator_layer"])].update(int(l) for l in pp["generator_lanes"])
        if pp.get("multiturn_detector_layer") is not None and pp.get("multiturn_detector_lanes"):
            used[int(pp["multiturn_detector_layer"])].update(int(l) for l in pp["multiturn_detector_lanes"])
    return used


def _ensure_free_lanes_on_layer(
    m: FastF32CausalLM,
    used_lanes: set[int],
    needed: int,
    layer_idx: int,
    align_pool_multiple: int = 64,
    per_layer: bool = True,
) -> tuple[list[int], bool]:
    li = layer_idx if layer_idx >= 0 else (m.n_layers + layer_idx)
    free = _find_free_f32_dead_lanes(m, used_lanes, layer_idx=li)
    expanded = False
    if len(free) < needed:
        deficit = needed - len(free)
        cur_dff = int(m.layer_d_ff[li])
        if align_pool_multiple > 1:
            target_d_ff = (
                (cur_dff + deficit + align_pool_multiple - 1) // align_pool_multiple
            ) * align_pool_multiple
            extra = target_d_ff - cur_dff
        else:
            extra = deficit
        if per_layer:
            free.extend(_expand_f32_dead_pool_layer(m, li, extra))
        else:
            free.extend(_expand_f32_dead_pool(m, extra))
        expanded = True
    return free[:needed], expanded


def _collect_existing_keys_on_layer(
    layer_idx: int,
    n_layers: int,
    skills: list[dict[str, Any]],
    phrases: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
) -> list[tuple[str, float, np.ndarray]]:
    keys: list[tuple[str, float, np.ndarray]] = []
    if layer_idx == n_layers - 1:
        for s in skills:
            keys.append(
                (s["symbol"], float(s["cosine_threshold"]), np.asarray(s["trigger_unit_key"], dtype=np.float64))
            )
        for ph in phrases:
            for st in ph.get("steps", []):
                keys.append(
                    (ph["symbol"], float(st["threshold"]), np.asarray(st["unit_key"], dtype=np.float64))
                )
    for pp in pipelines:
        if int(pp["detector_layer"]) == layer_idx:
            for st in pp.get("detector_steps", []):
                keys.append(
                    (pp["symbol"], float(st["tau_low"]), np.asarray(st["unit_key"], dtype=np.float64))
                )
        if int(pp["generator_layer"]) == layer_idx:
            for st in pp.get("generator_steps", []):
                keys.append(
                    (pp["symbol"], float(st["threshold"]), np.asarray(st["unit_key"], dtype=np.float64))
                )
    return keys


def _link_multi_prototype_phrase_inplace(
    m: FastF32CausalLM,
    skills: list[dict[str, Any]],
    phrases: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
    symbol: str,
    triggers: list[str],
    reply_text: str,
    version: str = "1.0.0",
    entry_threshold: float = 0.90,
    chain_threshold: float = 0.88,
    eos_threshold: float | None = None,
    no_merge_eos: bool = True,
    trunk_merge_margin: float = 0.03,
    logit_boost: float = 45.0,
    align_pool_multiple: int = 64,
    add_eos: bool = True,
    strict_t68: bool = True,
) -> dict[str, Any]:
    """Links a multi-prototype phrase with automatic shared-trunk lane compression into final layer."""
    if not triggers:
        raise ValueError(f"Skill {symbol!r} requires at least 1 trigger prompt")
    if (
        any(s["symbol"] == symbol for s in skills)
        or any(p["symbol"] == symbol for p in phrases)
        or any(pp["symbol"] == symbol for pp in pipelines)
    ):
        raise ValueError(f"Duplicate linked symbol: {symbol!r}")

    r_ids = m.tokenizer.encode(reply_text, add_bos=False, add_eos=add_eos)
    if not r_ids:
        raise ValueError("reply_text must encode to at least 1 token")
    p_ids_list: list[list[int]] = []
    for trig in triggers:
        p_ids = m.tokenizer.encode(trig, add_bos=True, add_eos=False)
        if len(p_ids) + len(r_ids) > m.seq_len:
            raise ValueError(
                f"prompt ({len(p_ids)}) + reply ({len(r_ids)}) exceeds seq_len={m.seq_len}"
            )
        p_ids_list.append(p_ids)

    final_li = m.n_layers - 1
    existing_keys = _collect_existing_keys_on_layer(final_li, m.n_layers, skills, phrases, pipelines)

    # Capture step-by-step keys with shared-trunk compression:
    # - Step 0: add 1 entry cone per trigger prototype (union-of-cones OR bank; skip near-duplicates cos>0.999)
    # - Steps 1..K-1: merge onto existing step-k lane of THIS skill whenever cos >= chain_threshold + trunk_merge_margin
    # - Final <EOS> step: uses dedicated `eos_threshold` and preserves per-prototype lanes when `no_merge_eos=True`
    captured: list[tuple[int, int, float, np.ndarray, float]] = []  # (step, tid, tau, u, nrm)
    step_groups: dict[int, list[np.ndarray]] = {s: [] for s in range(len(r_ids))}
    max_cross_cos = -1.0
    t68_violations = 0
    trunk_merges = 0
    last_step_idx = len(r_ids) - 1
    eff_eos_tau = float(eos_threshold if eos_threshold is not None else chain_threshold)

    for step, tid in enumerate(r_ids):
        is_eos_step = bool(add_eos and step == last_step_idx and tid == EOS_ID)
        if step == 0:
            tau = float(entry_threshold)
        elif is_eos_step:
            tau = eff_eos_tau
        else:
            tau = float(chain_threshold)
        for p_ids in p_ids_list:
            _, ln2 = _f32_forward_last_logits_and_ln2(m, p_ids + r_ids[:step])
            v64 = ln2.astype(np.float64)
            nrm = float(np.linalg.norm(v64))
            if nrm < 1e-12:
                raise ValueError(f"Degenerate zero ln2 norm at step {step}")
            u = v64 / nrm

            # Check if this prototype can merge onto an already-allocated lane at this SAME step
            if step == 0 or (is_eos_step and no_merge_eos):
                if any(float(np.dot(u, ex_u)) > 0.999 for ex_u in step_groups[step]):
                    trunk_merges += 1
                    continue
            else:
                if any(
                    float(np.dot(u, ex_u)) >= tau + trunk_merge_margin for ex_u in step_groups[step]
                ):
                    trunk_merges += 1
                    continue

            # Check T68 against all OTHER skills on final layer
            for ex_sym, ex_tau, ex_u in existing_keys:
                cos_val = float(np.dot(u, ex_u))
                max_cross_cos = max(max_cross_cos, cos_val)
                max_safe = _spherical_max_safe_cosine(ex_tau, tau)
                if cos_val > max_safe:
                    t68_violations += 1
                    if strict_t68:
                        raise ValueError(
                            f"Spherical trigger conflict (Theorem T68) between {symbol!r} step {step} "
                            f"and {ex_sym!r}: cos={cos_val:.6f} > max_safe={max_safe:.6f}"
                        )
            # Check T68 against DIFFERENT steps within this same skill (different target tokens)
            for prev_step, prev_tid, prev_tau, prev_u, _ in captured:
                if prev_step == step and prev_tid == tid:
                    continue
                cos_val = float(np.dot(u, prev_u))
                max_cross_cos = max(max_cross_cos, cos_val)
                max_safe = _spherical_max_safe_cosine(prev_tau, tau)
                if cos_val > max_safe:
                    t68_violations += 1
                    if strict_t68:
                        raise ValueError(
                            f"Intra-chain spherical conflict (Theorem T68) in {symbol!r} between steps "
                            f"{prev_step} and {step}: cos={cos_val:.6f} > max_safe={max_safe:.6f}"
                        )
            step_groups[step].append(u)
            captured.append((step, int(tid), tau, u, nrm))

    used_by_layer = _collect_used_lanes_by_layer(m, skills, phrases, pipelines)
    chosen_lanes, expanded = _ensure_free_lanes_on_layer(
        m, used_by_layer[final_li], len(captured), final_li, align_pool_multiple
    )

    lay = m.layers[final_li]
    step_records: list[dict[str, Any]] = []
    for (step, tid, tau, u, nrm), lane in zip(captured, chosen_lanes):
        lay.w_1[:, lane] = (u / nrm).astype(np.float32)
        lay.b_1[lane] = np.float32(-tau)
        w_col = m.w_lm[:, tid].astype(np.float64)
        w_sq = float(np.dot(w_col, w_col))
        if w_sq < 1e-12:
            raise ValueError(f"Degenerate zero w_lm column for token {tid}")
        lay.w_2[lane, :] = ((float(logit_boost) / (1.0 - tau)) * (w_col / w_sq)).astype(np.float32)
        step_records.append(
            {
                "step": int(step),
                "lane_idx": int(lane),
                "target_token_id": int(tid),
                "threshold": float(tau),
                "unit_key": [float(x) for x in u.tolist()],
            }
        )

    # Verify live greedy generation reproduces reply_text on EVERY prototype!
    trigger_checks: list[dict[str, Any]] = []
    for trig in triggers:
        gen = m.generate_streaming(trig, max_new_tokens=len(r_ids) + 4, strategy="greedy")
        trigger_checks.append(
            {
                "trigger": trig,
                "output": gen["decoded_text"],
                "stop_reason": gen["stop_reason"],
                "exact_match": bool(gen["decoded_text"] == reply_text),
            }
        )

    naive_lanes = len(triggers) * len(r_ids)
    rec = {
        "symbol": symbol,
        "version": version,
        "lanes": [int(l) for l in chosen_lanes],
        "trigger_prompt": triggers[0],
        "triggers": list(triggers),
        "reply_text": reply_text,
        "num_tokens": len(r_ids),
        "num_prototypes": len(triggers),
        "lanes_allocated": len(chosen_lanes),
        "naive_lanes_without_trunk_merge": naive_lanes,
        "trunk_merges": trunk_merges,
        "entry_threshold": float(entry_threshold),
        "chain_threshold": float(chain_threshold),
        "logit_boost": float(logit_boost),
        "t68_certified": bool(t68_violations == 0),
        "steps": step_records,
    }
    phrases.append(rec)
    return {
        "kind": "phrase",
        "symbol": symbol,
        "version": version,
        "num_prototypes": len(triggers),
        "num_tokens": len(r_ids),
        "lanes_allocated": [int(l) for l in chosen_lanes],
        "lanes_count": len(chosen_lanes),
        "naive_lanes_without_trunk_merge": naive_lanes,
        "trunk_merges": trunk_merges,
        "expanded_d_ff": expanded,
        "new_d_ff": int(m.d_ff),
        "max_cross_cos": max_cross_cos,
        "t68_certified": bool(t68_violations == 0),
        "all_triggers_exact_match": all(c["exact_match"] for c in trigger_checks),
        "trigger_checks": trigger_checks,
    }


def _link_pipeline_inplace(
    m: FastF32CausalLM,
    skills: list[dict[str, Any]],
    phrases: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
    symbol: str,
    triggers: list[str],
    reply_text: str,
    detector_layer: int = 6,
    generator_layer: int | None = None,
    version: str = "1.0.0",
    detector_threshold: float = 0.90,
    detector_saturation_gap: float = 0.04,
    bus_strength: float = 100.0,
    consumer_threshold: float = 0.65,
    chain_threshold: float = 0.88,
    eos_threshold: float | None = None,
    no_merge_eos: bool = True,
    trunk_merge_margin: float = 0.03,
    logit_boost: float = 70.0,
    align_pool_multiple: int = 64,
    add_eos: bool = True,
    strict_t68: bool = False,
    strict_t68_detector_and_bus: bool = False,
    quiet_bus_basis: tuple[np.ndarray, np.ndarray] | None = None,
    latch_ctx: dict[str, Any] | None = None,
    multiturn_triggers: list[str] | None = None,
    multiturn_detector_layer: int | None = None,
    multiturn_detector_threshold: float = 0.855,
    multiturn_detector_saturation_gap: float = 0.015,
) -> dict[str, Any]:
    """Links a 2-stage serial multi-layer pipeline (Lean Theorem T69) into a real Transformer:

      Stage 1 (Layer `detector_layer`):
        Multi-prototype ReLU rail-to-rail saturating clamp (`ReLU(cos - tau_low) - ReLU(cos - tau_high)`)
        that fires ONLY on the skill's intent triggers and writes a constant orthogonal bus vector
        `bus_strength * e_k` into the quietest spectral subspace of `w_lm`.
      Transport (Layers `detector_layer + 1 .. generator_layer`):
        Residual stream carries `e_k` through intermediate blocks into Layer `generator_layer`'s `ln2`,
        converging all diverse trigger phrasings onto ONE tight canonical bus basin (cos ~ 0.99).
      Stage 2 (Layer `generator_layer`):
        Single step-0 consumer lane listening for the Layer-`generator_layer` bus basin + shared-trunk
        chain lanes for steps 1..K (`+ <EOS>`). Verified by live causal ablation of Stage 1!
    """
    gen_li = (m.n_layers - 1) if generator_layer is None else int(generator_layer)
    det_li = int(detector_layer)
    if not (0 <= det_li < gen_li < m.n_layers):
        raise ValueError(
            f"Require 0 <= detector_layer ({det_li}) < generator_layer ({gen_li}) < n_layers ({m.n_layers})"
        )
    if not triggers:
        raise ValueError(f"Pipeline {symbol!r} requires at least 1 trigger prompt")
    if (
        any(s["symbol"] == symbol for s in skills)
        or any(p["symbol"] == symbol for p in phrases)
        or any(pp["symbol"] == symbol for pp in pipelines)
    ):
        raise ValueError(f"Duplicate linked symbol: {symbol!r}")

    tau_low = float(detector_threshold)
    tau_high = min(0.998, tau_low + float(detector_saturation_gap))
    if tau_high <= tau_low + 1e-4:
        raise ValueError(f"Invalid detector saturation range: [{tau_low}, {tau_high}]")

    r_ids = m.tokenizer.encode(reply_text, add_bos=False, add_eos=add_eos)
    if not r_ids:
        raise ValueError("reply_text must encode to at least 1 token")
    p_ids_list: list[list[int]] = []
    for trig in triggers:
        p_ids = m.tokenizer.encode(trig, add_bos=True, add_eos=False)
        if len(p_ids) + len(r_ids) > m.seq_len:
            raise ValueError(
                f"prompt ({len(p_ids)}) + reply ({len(r_ids)}) exceeds seq_len={m.seq_len}"
            )
        p_ids_list.append(p_ids)

    # 1. Allocate orthogonal bus channel:
    #    - Persistent Bus Latch mode: uses True NABI Free Register `e_beacon + e_payload[slot]`
    #      so the BOS-Sink Latch Head on `latch_layer` broadcasts `e_payload[slot]` across Steps 0..K!
    #    - Single-shot mode: uses smallest unused `w_lm @ w_lm.T` quiet eigenvector `e_k`.
    latch_slot: int | None = None
    if latch_ctx is not None:
        slot = int(latch_ctx["next_slot"])
        if slot >= int(latch_ctx["num_payload_slots"]):
            raise ValueError(
                f"NABI Latch Head payload slots exhausted ({slot}/{latch_ctx['num_payload_slots']})"
            )
        latch_ctx["next_slot"] = slot + 1
        latch_slot = slot
        bus_idx = slot
        e_bus = (latch_ctx["e_beacon"] + latch_ctx["e_payloads"][slot]).astype(np.float64)
        bus_eval = float(latch_ctx["payload_evals"][slot])
    else:
        evals, evecs = quiet_bus_basis if quiet_bus_basis is not None else _compute_quiet_bus_basis(m)
        used_bus = {int(pp["bus_channel_idx"]) for pp in pipelines}
        bus_idx = next(k for k in range(m.d_model) if k not in used_bus)
        e_bus = evecs[:, bus_idx].astype(np.float64)
        bus_eval = float(evals[bus_idx])

    # 2. Capture Stage 1 (detector_layer) unit keys BEFORE injecting Stage 1
    det_existing = _collect_existing_keys_on_layer(det_li, m.n_layers, skills, phrases, pipelines)
    det_captured: list[tuple[str, np.ndarray, float]] = []
    det_max_cross_cos = -1.0
    det_t68_violations = 0
    for trig, p_ids in zip(triggers, p_ids_list):
        _, cap = _f32_forward_last_logits_and_layer_ln2(m, p_ids, (det_li,))
        v64 = cap[det_li].astype(np.float64)
        nrm = float(np.linalg.norm(v64))
        if nrm < 1e-12:
            raise ValueError(f"Degenerate zero ln2 norm at detector_layer={det_li}")
        u = v64 / nrm
        if any(float(np.dot(u, prev_u)) > 0.999 for _, prev_u, _ in det_captured):
            continue
        for ex_sym, ex_tau, ex_u in det_existing:
            cos_val = float(np.dot(u, ex_u))
            det_max_cross_cos = max(det_max_cross_cos, cos_val)
            max_safe = _spherical_max_safe_cosine(ex_tau, tau_low)
            if cos_val > max_safe:
                det_t68_violations += 1
                if strict_t68 or strict_t68_detector_and_bus:
                    raise ValueError(
                        f"Detector Layer {det_li} T68 conflict between {symbol!r} and {ex_sym!r}: "
                        f"cos={cos_val:.6f} > max_safe={max_safe:.6f}"
                    )
        det_captured.append((trig, u, nrm))

    # Allocate 2 lanes per detector prototype (rail-to-rail saturating clamp) on `detector_layer`
    used_by_layer = _collect_used_lanes_by_layer(m, skills, phrases, pipelines)
    det_lanes, exp_det = _ensure_free_lanes_on_layer(
        m, used_by_layer[det_li], 2 * len(det_captured), det_li, align_pool_multiple
    )
    det_lay = m.layers[det_li]
    slope = float(bus_strength) / (tau_high - tau_low)
    det_steps: list[dict[str, Any]] = []
    for i, (trig, u, nrm) in enumerate(det_captured):
        la, lb = det_lanes[2 * i], det_lanes[2 * i + 1]
        w1_vec = (u / nrm).astype(np.float32)
        w2_pos = (slope * e_bus).astype(np.float32)
        det_lay.w_1[:, la] = w1_vec
        det_lay.b_1[la] = np.float32(-tau_low)
        det_lay.w_2[la, :] = w2_pos
        det_lay.w_1[:, lb] = w1_vec
        det_lay.b_1[lb] = np.float32(-tau_high)
        det_lay.w_2[lb, :] = -w2_pos
        det_steps.append(
            {
                "trigger": trig,
                "lane_ramp": int(la),
                "lane_clamp": int(lb),
                "tau_low": float(tau_low),
                "tau_high": float(tau_high),
                "unit_key": [float(x) for x in u.tolist()],
            }
        )

    # 2b. Optional Turn-2 Multi-Turn Re-Trigger Detectors (question-end prototypes on `mt_det_li`)
    mt_det_li: int | None = None
    mt_det_lanes: list[int] = []
    mt_prompt_ids_list: list[tuple[list[int], int]] = []
    if multiturn_triggers:
        mt_det_li = int(det_li if multiturn_detector_layer is None else multiturn_detector_layer)
        if not (0 <= mt_det_li < gen_li < m.n_layers):
            raise ValueError(
                f"Require 0 <= multiturn_detector_layer ({mt_det_li}) < generator_layer ({gen_li})"
            )
        mt_tau_lo = float(multiturn_detector_threshold)
        mt_tau_hi = min(0.998, mt_tau_lo + float(multiturn_detector_saturation_gap))
        mt_slope = float(bus_strength) / (mt_tau_hi - mt_tau_lo)
        mt_prefixes_ja = [
            "user: こんにちは！\nassistant: こんにちは。何かお手伝いできますか？\n",
            "user: テストです。\nassistant: 了解しました。回答を続けます。\n",
        ]
        mt_prefixes_short = ["user: a\nassistant: ok.\n", "user: x\nassistant: hi\n"]
        mt_captured: list[tuple[str, np.ndarray, float]] = []
        for mt_q in multiturn_triggers:
            mt_vecs: list[tuple[np.ndarray, float]] = []
            for pfx in mt_prefixes_ja:
                mt_ids = m.tokenizer.encode(pfx + mt_q, add_bos=True, add_eos=False)
                if len(mt_ids) + len(r_ids) + 8 > m.seq_len:
                    continue
                _, cap_mt = _f32_forward_last_logits_and_layer_ln2(m, mt_ids, (mt_det_li,))
                v64 = cap_mt[mt_det_li].astype(np.float64)
                nrm = float(np.linalg.norm(v64))
                if nrm >= 1e-12:
                    mt_vecs.append((v64 / nrm, nrm))
            if not mt_vecs:
                for pfx in mt_prefixes_short:
                    mt_ids = m.tokenizer.encode(pfx + mt_q, add_bos=True, add_eos=False)
                    if len(mt_ids) + len(r_ids) + 4 > m.seq_len:
                        continue
                    _, cap_mt = _f32_forward_last_logits_and_layer_ln2(m, mt_ids, (mt_det_li,))
                    v64 = cap_mt[mt_det_li].astype(np.float64)
                    nrm = float(np.linalg.norm(v64))
                    if nrm >= 1e-12:
                        mt_vecs.append((v64 / nrm, nrm))
            if not mt_vecs:
                continue
            u_mt = np.sum([u for u, _ in mt_vecs], axis=0)
            u_mt = u_mt / max(float(np.linalg.norm(u_mt)), 1e-12)
            nrm_mt = float(np.mean([n for _, n in mt_vecs]))
            mt_captured.append((mt_q, u_mt, nrm_mt))
            # Build Turn-2 generator calibration trace using the EXACT same prefix as `mt_prefixes_ja[1]`
            # so `mt_det` is guaranteed to saturate 100% rail-to-rail during Turn-2 calibration!
            t1_cal_q = "user: テストです。\nassistant: "
            t1_cal_a = "了解しました。回答を続けます。\n"
            ids_t1_q = m.tokenizer.encode(t1_cal_q, add_bos=True, add_eos=False)
            mt_full = m.tokenizer.encode(t1_cal_q + t1_cal_a + mt_q + "\nassistant: ", add_bos=True, add_eos=False)
            pos_t1_sim = len(ids_t1_q) - 1
            if len(mt_full) + len(r_ids) > m.seq_len:
                t1_s_q = "user: a\nassistant: "
                t1_s_a = "ok.\n"
                ids_t1_q = m.tokenizer.encode(t1_s_q, add_bos=True, add_eos=False)
                mt_full = m.tokenizer.encode(t1_s_q + t1_s_a + mt_q + "\nassistant: ", add_bos=True, add_eos=False)
                pos_t1_sim = len(ids_t1_q) - 1
            if len(mt_full) + len(r_ids) <= m.seq_len:
                mt_prompt_ids_list.append((mt_full, pos_t1_sim))

        if mt_captured:
            used_mt = _collect_used_lanes_by_layer(m, skills, phrases, pipelines)
            used_mt[det_li].update(det_lanes)
            if latch_ctx is not None:
                if "watch_layer" in latch_ctx:
                    used_mt[int(latch_ctx["watch_layer"])].update(int(x) for x in latch_ctx.get("reset_lanes", []))
                    used_mt[int(latch_ctx["watch_layer"])].update(int(x) for x in latch_ctx.get("active_gate_lanes", []))
                if "clock_layer" in latch_ctx:
                    used_mt[int(latch_ctx["clock_layer"])].update(int(x) for x in latch_ctx.get("clock_cancel_lanes", []))
            mt_det_lanes, _ = _ensure_free_lanes_on_layer(
                m, used_mt[mt_det_li], 2 * len(mt_captured), mt_det_li, align_pool_multiple
            )
            mt_lay = m.layers[mt_det_li]
            for i_mt, (_, u_mt, nrm_mt) in enumerate(mt_captured):
                la_m, lb_m = mt_det_lanes[2 * i_mt], mt_det_lanes[2 * i_mt + 1]
                w1_m = (u_mt / nrm_mt).astype(np.float32)
                w2_m = (mt_slope * e_bus).astype(np.float32)
                mt_lay.w_1[:, la_m] = w1_m
                mt_lay.b_1[la_m] = np.float32(-mt_tau_lo)
                mt_lay.w_2[la_m, :] = w2_m
                mt_lay.w_1[:, lb_m] = w1_m
                mt_lay.b_1[lb_m] = np.float32(-mt_tau_hi)
                mt_lay.w_2[lb_m, :] = -w2_m

    def _forward_ln2_recency_t2(ids_seq: list[int], pos_t1_inj: int) -> np.ndarray:
        """Captures `gen_li` ln2 under an authentic Turn-1 latched -> Turn-2 Reset -> Turn-2 Re-Latch trace."""
        if latch_ctx is None or latch_ctx.get("mode") != "recency_sr_latch_multiturn":
            _, cap_r = _f32_forward_last_logits_and_layer_ln2(m, ids_seq, (gen_li,))
            return cap_r[gen_li].astype(np.float64)
        src_li_r = int(latch_ctx["src_layer"])
        e_dummy = (latch_ctx["e_beacon"] + latch_ctx["e_payloads"][0]).astype(np.float32)
        t_seq = len(ids_seq)
        h_r = (m.tok_emb[ids_seq] + m.pos_emb[:t_seq]).astype(np.float32, copy=True)
        cm_r = np.triu(np.full((t_seq, t_seq), np.float32(-1e30), dtype=np.float32), k=1)
        for li_r in range(gen_li + 1):
            lay_r = m.layers[li_r]
            ln1_r = m._ln(h_r, m.eps)
            q_r = np.einsum("td,hdk->htk", ln1_r, lay_r.w_q)
            k_r = np.einsum("td,hdk->htk", ln1_r, lay_r.w_k)
            v_r = np.einsum("td,hdk->htk", ln1_r, lay_r.w_v)
            sc_r = np.matmul(q_r, np.swapaxes(k_r, -1, -2)) * m.scale + cm_r
            sc_r = sc_r - np.max(sc_r, axis=-1, keepdims=True)
            w_r = np.exp(sc_r)
            w_r = w_r / np.sum(w_r, axis=-1, keepdims=True)
            h1_r = h_r + np.einsum("htk,hkd->td", np.matmul(w_r, v_r), lay_r.w_o)
            ln2_r = m._ln(h1_r, m.eps)
            if li_r == gen_li:
                return ln2_r[-1].astype(np.float64)
            h_r = h1_r + (np.maximum(ln2_r @ lay_r.w_1 + lay_r.b_1, np.float32(0.0)) @ lay_r.w_2 + lay_r.b_2)
            if li_r == src_li_r and 0 <= pos_t1_inj < t_seq:
                h_r[pos_t1_inj] = h_r[pos_t1_inj] + np.float32(bus_strength) * e_dummy
        raise AssertionError

    # 3. Capture Stage 2 (generator_layer) step-0 bus basin WITH Stage 1 ACTIVE!
    gen_existing = _collect_existing_keys_on_layer(gen_li, m.n_layers, skills, phrases, pipelines)
    step0_vecs: list[tuple[np.ndarray, float]] = []
    for p_ids in p_ids_list:
        _, cap = _f32_forward_last_logits_and_layer_ln2(m, p_ids, (gen_li,))
        v64 = cap[gen_li].astype(np.float64)
        nrm = float(np.linalg.norm(v64))
        step0_vecs.append((v64 / nrm, nrm))
    mt_step0_vecs: list[tuple[np.ndarray, float]] = []
    for mt_p_ids, pos_t1_sim in mt_prompt_ids_list:
        v64 = _forward_ln2_recency_t2(mt_p_ids, pos_t1_sim)
        nrm = float(np.linalg.norm(v64))
        mt_step0_vecs.append((v64 / nrm, nrm))

    # Mean unit bus signature at Layer `gen_li` (all phrasings converge onto this 1 vector!)
    mean_dir = np.sum([u for u, _ in step0_vecs], axis=0)
    mean_dir = mean_dir / float(np.linalg.norm(mean_dir))
    mean_nrm = float(np.mean([nrm for _, nrm in step0_vecs]))
    step0_basin_cosines = [float(np.dot(u, mean_dir)) for u, _ in step0_vecs]

    # Build Stage 2 keys: step 0 uses 1 converged consumer lane (+ backup only if needed),
    # steps 1..K-1 use shared-trunk chain compression WITH Stage 1 active, and final <EOS>
    # step uses dedicated `eos_threshold` + optional `no_merge_eos` protection!
    gen_captured: list[tuple[int, int, float, np.ndarray, float]] = []
    gen_max_cross_cos = -1.0
    step0_max_cross_cos = -1.0
    step0_t68_violations = 0
    chain_t68_violations = 0

    def _check_gen_key(step_idx: int, tid_val: int, tau_val: float, u_val: np.ndarray) -> None:
        nonlocal gen_max_cross_cos, step0_max_cross_cos, step0_t68_violations, chain_t68_violations
        enforce_here = strict_t68 or (strict_t68_detector_and_bus and step_idx == 0)
        for ex_sym, ex_tau, ex_u in gen_existing:
            cv = float(np.dot(u_val, ex_u))
            gen_max_cross_cos = max(gen_max_cross_cos, cv)
            if step_idx == 0:
                step0_max_cross_cos = max(step0_max_cross_cos, cv)
            ms = _spherical_max_safe_cosine(ex_tau, tau_val)
            if cv > ms:
                if step_idx == 0:
                    step0_t68_violations += 1
                else:
                    chain_t68_violations += 1
                if enforce_here:
                    raise ValueError(
                        f"Generator Layer {gen_li} T68 conflict between {symbol!r} step {step_idx} "
                        f"and {ex_sym!r}: cos={cv:.6f} > max_safe={ms:.6f}"
                    )
        for p_step, p_tid, p_tau, p_u, _ in gen_captured:
            if p_step == step_idx and p_tid == tid_val:
                continue
            cv = float(np.dot(u_val, p_u))
            gen_max_cross_cos = max(gen_max_cross_cos, cv)
            if step_idx == 0:
                step0_max_cross_cos = max(step0_max_cross_cos, cv)
            ms = _spherical_max_safe_cosine(p_tau, tau_val)
            if cv > ms:
                if step_idx == 0:
                    step0_t68_violations += 1
                else:
                    chain_t68_violations += 1
                if enforce_here:
                    raise ValueError(
                        f"Generator Layer {gen_li} intra-chain T68 conflict in {symbol!r} "
                        f"steps {p_step} vs {step_idx}: cos={cv:.6f} > max_safe={ms:.6f}"
                    )

    # Step 0 consumer lane(s)
    _check_gen_key(0, int(r_ids[0]), float(consumer_threshold), mean_dir)
    gen_captured.append((0, int(r_ids[0]), float(consumer_threshold), mean_dir, mean_nrm))
    step0_group = [mean_dir]
    for u_s0, nrm_s0 in step0_vecs + mt_step0_vecs:
        if not any(float(np.dot(u_s0, g)) >= float(consumer_threshold) + 0.05 for g in step0_group):
            _check_gen_key(0, int(r_ids[0]), float(consumer_threshold), u_s0)
            step0_group.append(u_s0)
            gen_captured.append((0, int(r_ids[0]), float(consumer_threshold), u_s0, nrm_s0))

    # Steps 1..K shared-trunk chain lanes (captured with Stage 1 active in `det_li`!)
    trunk_merges = 0
    last_step_idx = len(r_ids) - 1
    eff_eos_tau = float(eos_threshold if eos_threshold is not None else chain_threshold)
    all_gen_prompt_specs: list[tuple[list[int], int | None]] = [
        (p_ids, None) for p_ids in p_ids_list
    ] + [(mt_p_ids, pos_t1_sim) for mt_p_ids, pos_t1_sim in mt_prompt_ids_list]
    for step in range(1, len(r_ids)):
        tid = int(r_ids[step])
        is_eos_step = bool(add_eos and step == last_step_idx and tid == EOS_ID)
        tau = eff_eos_tau if is_eos_step else float(chain_threshold)
        step_group: list[np.ndarray] = []
        for p_ids, pos_t1_sim in all_gen_prompt_specs:
            if pos_t1_sim is None:
                _, cap = _f32_forward_last_logits_and_layer_ln2(m, p_ids + r_ids[:step], (gen_li,))
                v64 = cap[gen_li].astype(np.float64)
            else:
                v64 = _forward_ln2_recency_t2(p_ids + r_ids[:step], pos_t1_sim)
            nrm = float(np.linalg.norm(v64))
            u = v64 / nrm
            if is_eos_step and no_merge_eos:
                if any(float(np.dot(u, g)) > 0.999 for g in step_group):
                    trunk_merges += 1
                    continue
            else:
                if any(float(np.dot(u, g)) >= tau + trunk_merge_margin for g in step_group):
                    trunk_merges += 1
                    continue
            _check_gen_key(step, tid, tau, u)
            step_group.append(u)
            gen_captured.append((step, tid, tau, u, nrm))

    used_by_layer = _collect_used_lanes_by_layer(m, skills, phrases, pipelines)
    used_by_layer[det_li].update(det_lanes)
    gen_lanes, exp_gen = _ensure_free_lanes_on_layer(
        m, used_by_layer[gen_li], len(gen_captured), gen_li, align_pool_multiple
    )

    gen_lay = m.layers[gen_li]
    gen_steps: list[dict[str, Any]] = []
    for (step, tid, tau, u, nrm), lane in zip(gen_captured, gen_lanes):
        gen_lay.w_1[:, lane] = (u / nrm).astype(np.float32)
        gen_lay.b_1[lane] = np.float32(-tau)
        w_col = m.w_lm[:, tid].astype(np.float64)
        w_sq = float(np.dot(w_col, w_col))
        if w_sq < 1e-12:
            raise ValueError(f"Degenerate zero w_lm column for token {tid}")
        gen_lay.w_2[lane, :] = ((float(logit_boost) / (1.0 - tau)) * (w_col / w_sq)).astype(np.float32)
        gen_steps.append(
            {
                "step": int(step),
                "lane_idx": int(lane),
                "target_token_id": int(tid),
                "threshold": float(tau),
                "unit_key": [float(x) for x in u.tolist()],
            }
        )

    # 4. Verify live end-to-end greedy generation on EVERY trigger!
    trigger_checks: list[dict[str, Any]] = []
    for trig in triggers:
        gen = m.generate_streaming(trig, max_new_tokens=len(r_ids) + 4, strategy="greedy")
        trigger_checks.append(
            {
                "trigger": trig,
                "output": gen["decoded_text"],
                "stop_reason": gen["stop_reason"],
                "exact_match": bool(gen["decoded_text"] == reply_text),
            }
        )

    # 5. Live Causal Ablation Proof (Theorem T69):
    # Temporarily zero Stage 1 (`det_lanes` + optional `mt_det_lanes`) and verify Stage 2 step-0 consumer activation is EXACTLY 0.0!
    step0_consumer_lanes = [st["lane_idx"] for st in gen_steps if st["step"] == 0]
    saved_det_w2 = {l: det_lay.w_2[l, :].copy() for l in det_lanes}
    saved_mt_w2 = (
        {l: m.layers[mt_det_li].w_2[l, :].copy() for l in mt_det_lanes}
        if mt_det_li is not None and mt_det_lanes
        else {}
    )
    for l in det_lanes:
        det_lay.w_2[l, :] = 0.0
    if mt_det_li is not None:
        for l in mt_det_lanes:
            m.layers[mt_det_li].w_2[l, :] = 0.0
    ablation_max_act = 0.0
    ablation_max_cos = -1.0
    try:
        for p_ids in p_ids_list:
            _, cap = _f32_forward_last_logits_and_layer_ln2(m, p_ids, (gen_li,))
            ln2_ab = cap[gen_li]
            for cl in step0_consumer_lanes:
                pre = float(np.dot(ln2_ab, gen_lay.w_1[:, cl]) + gen_lay.b_1[cl])
                ablation_max_act = max(ablation_max_act, max(0.0, pre))
                ablation_max_cos = max(ablation_max_cos, pre + float(consumer_threshold))
    finally:
        for l, orig_w2 in saved_det_w2.items():
            det_lay.w_2[l, :] = orig_w2
        if mt_det_li is not None:
            for l, orig_w2 in saved_mt_w2.items():
                m.layers[mt_det_li].w_2[l, :] = orig_w2

    rec = {
        "symbol": symbol,
        "version": version,
        "detector_layer": det_li,
        "multiturn_detector_layer": mt_det_li,
        "multiturn_detector_lanes": [int(l) for l in mt_det_lanes],
        "generator_layer": gen_li,
        "persistent_latch": bool(latch_ctx is not None),
        "latch_layer": (None if latch_ctx is None else int(latch_ctx["latch_layer"])),
        "latch_head_idx": (None if latch_ctx is None else int(latch_ctx["head_idx"])),
        "latch_slot": latch_slot,
        "bus_channel_idx": int(bus_idx),
        "bus_wlm_gram_eigenvalue": bus_eval,
        "bus_strength": float(bus_strength),
        "bus_unit_vec": [float(x) for x in e_bus.tolist()],
        "detector_lanes": [int(l) for l in det_lanes],
        "generator_lanes": [int(l) for l in gen_lanes],
        "step0_consumer_lanes": step0_consumer_lanes,
        "triggers": list(triggers),
        "reply_text": reply_text,
        "num_tokens": len(r_ids),
        "detector_threshold": tau_low,
        "detector_saturation_high": tau_high,
        "consumer_threshold": float(consumer_threshold),
        "chain_threshold": float(chain_threshold),
        "eos_threshold": float(eff_eos_tau),
        "no_merge_eos": bool(no_merge_eos),
        "logit_boost": float(logit_boost),
        "step0_basin_min_cos": min(step0_basin_cosines),
        "causal_ablation_consumer_max_act": ablation_max_act,
        "causal_ablation_max_cos_without_detector": ablation_max_cos,
        "causal_ablation_exact_zero": bool(ablation_max_act == 0.0),
        "detector_t68_certified": bool(det_t68_violations == 0),
        "step0_consumer_t68_certified": bool(step0_t68_violations == 0),
        "generator_chain_t68_certified": bool(chain_t68_violations == 0),
        "generator_t68_certified": bool(step0_t68_violations == 0 and chain_t68_violations == 0),
        "full_t68_certified": bool(
            det_t68_violations == 0 and step0_t68_violations == 0 and chain_t68_violations == 0
        ),
        "detector_steps": det_steps,
        "generator_steps": gen_steps,
    }
    pipelines.append(rec)
    return {
        "kind": "pipeline",
        "symbol": symbol,
        "version": version,
        "detector_layer": det_li,
        "generator_layer": gen_li,
        "persistent_latch": bool(latch_ctx is not None),
        "latch_layer": (None if latch_ctx is None else int(latch_ctx["latch_layer"])),
        "latch_head_idx": (None if latch_ctx is None else int(latch_ctx["head_idx"])),
        "latch_slot": latch_slot,
        "bus_channel_idx": int(bus_idx),
        "bus_wlm_gram_eigenvalue": bus_eval,
        "detector_lanes": [int(l) for l in det_lanes],
        "generator_lanes": [int(l) for l in gen_lanes],
        "step0_consumer_lane_count": len(step0_consumer_lanes),
        "step0_basin_min_cos": min(step0_basin_cosines),
        "trunk_merges": trunk_merges,
        "expanded_d_ff": bool(exp_det or exp_gen),
        "new_d_ff": int(m.d_ff),
        "layer_d_ff": list(m.layer_d_ff),
        "detector_max_cross_cos": det_max_cross_cos,
        "step0_max_cross_cos": step0_max_cross_cos,
        "generator_max_cross_cos": gen_max_cross_cos,
        "detector_t68_certified": bool(det_t68_violations == 0),
        "step0_consumer_t68_certified": bool(step0_t68_violations == 0),
        "generator_chain_t68_certified": bool(chain_t68_violations == 0),
        "generator_t68_certified": bool(step0_t68_violations == 0 and chain_t68_violations == 0),
        "full_t68_certified": bool(
            det_t68_violations == 0 and step0_t68_violations == 0 and chain_t68_violations == 0
        ),
        "causal_ablation_consumer_max_act": ablation_max_act,
        "causal_ablation_max_cos_without_detector": ablation_max_cos,
        "causal_ablation_exact_zero": bool(ablation_max_act == 0.0),
        "all_triggers_exact_match": all(c["exact_match"] for c in trigger_checks),
        "trigger_checks": trigger_checks,
    }


def link_pipeline_to_bundle(
    path: Path,
    symbol: str,
    triggers: list[str],
    reply_text: str,
    out_bundle_dir: Path,
    detector_layer: int = 6,
    generator_layer: int | None = None,
    version: str = "1.0.0",
    detector_threshold: float = 0.90,
    detector_saturation_gap: float = 0.04,
    bus_strength: float = 100.0,
    consumer_threshold: float = 0.65,
    chain_threshold: float = 0.88,
    logit_boost: float = 70.0,
    align_pool_multiple: int = 64,
    add_eos: bool = True,
    strict_t68: bool = False,
) -> dict[str, Any]:
    """Links a 2-stage serial multi-layer pipeline (Theorem T69) into a bundle and saves it."""
    with open_bundle_dir(path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(orig_manifest.get("linked_phrases", []))
    pipelines: list[dict[str, Any]] = list(orig_manifest.get("linked_pipelines", []))
    report = _link_pipeline_inplace(
        m=m,
        skills=skills,
        phrases=phrases,
        pipelines=pipelines,
        symbol=symbol,
        triggers=triggers,
        reply_text=reply_text,
        detector_layer=detector_layer,
        generator_layer=generator_layer,
        version=version,
        detector_threshold=detector_threshold,
        detector_saturation_gap=detector_saturation_gap,
        bus_strength=bus_strength,
        consumer_threshold=consumer_threshold,
        chain_threshold=chain_threshold,
        logit_boost=logit_boost,
        align_pool_multiple=align_pool_multiple,
        add_eos=add_eos,
        strict_t68=strict_t68,
    )
    digests = _save_f32_bundle(m, orig_manifest, out_bundle_dir, skills, phrases, pipelines)
    report["bundle_digests"] = digests
    return report


def unlink_pipeline_from_bundle(
    path: Path,
    symbol: str,
    out_bundle_dir: Path,
) -> dict[str, Any]:
    """Deallocates a multi-layer pipeline, scrubbing BOTH detector and generator lanes to dead."""
    with open_bundle_dir(path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(orig_manifest.get("linked_phrases", []))
    pipelines: list[dict[str, Any]] = list(orig_manifest.get("linked_pipelines", []))
    match_idx = next((i for i, p in enumerate(pipelines) if p["symbol"] == symbol), None)
    if match_idx is None:
        raise ValueError(f"Unresolved linked pipeline symbol: {symbol!r}")

    removed = pipelines.pop(match_idx)
    det_li = int(removed["detector_layer"])
    gen_li = int(removed["generator_layer"])
    det_lanes = [int(l) for l in removed["detector_lanes"]]
    gen_lanes = [int(l) for l in removed["generator_lanes"]]
    for lane in det_lanes:
        m.layers[det_li].w_1[:, lane] = 0.0
        m.layers[det_li].b_1[lane] = np.float32(-50.0)
        m.layers[det_li].w_2[lane, :] = 0.0
    for lane in gen_lanes:
        m.layers[gen_li].w_1[:, lane] = 0.0
        m.layers[gen_li].b_1[lane] = np.float32(-50.0)
        m.layers[gen_li].w_2[lane, :] = 0.0

    digests = _save_f32_bundle(m, orig_manifest, out_bundle_dir, skills, phrases, pipelines)
    return {
        "unlinked_symbol": symbol,
        "detector_layer": det_li,
        "reclaimed_detector_lanes": det_lanes,
        "generator_layer": gen_li,
        "reclaimed_generator_lanes": gen_lanes,
        "reclaimed_bus_channel_idx": int(removed["bus_channel_idx"]),
        "remaining_linked_pipelines": len(pipelines),
        "bundle_digests": digests,
    }


def _check_skill_cross_isolation(
    m: FastF32CausalLM,
    phrases: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verifies no pipeline detector fires on ANY other skill/pipeline's triggers."""
    all_entries: list[tuple[str, list[str]]] = []
    for ph in phrases:
        all_entries.append((ph["symbol"], list(ph.get("triggers", [ph["trigger_prompt"]]))))
    for pp in pipelines:
        all_entries.append((pp["symbol"], list(pp["triggers"])))

    max_cross_det_act = 0.0
    cross_fires: list[dict[str, Any]] = []
    for pp in pipelines:
        det_li = int(pp["detector_layer"])
        det_lay = m.layers[det_li]
        det_lanes = [int(l) for l in pp["detector_lanes"]]
        for other_sym, other_trigs in all_entries:
            if other_sym == pp["symbol"]:
                continue
            for trig in other_trigs:
                ids = m.tokenizer.encode(trig, add_bos=True, add_eos=False)
                _, cap = _f32_forward_last_logits_and_layer_ln2(m, ids, (det_li,))
                ln2 = cap[det_li]
                for dl in det_lanes:
                    act = max(0.0, float(np.dot(ln2, det_lay.w_1[:, dl]) + det_lay.b_1[dl]))
                    if act > max_cross_det_act:
                        max_cross_det_act = act
                    if act > 0.0:
                        cross_fires.append(
                            {
                                "detector_symbol": pp["symbol"],
                                "foreign_symbol": other_sym,
                                "foreign_trigger": trig,
                                "lane": dl,
                                "activation": act,
                            }
                        )
    return {
        "max_cross_detector_activation": max_cross_det_act,
        "zero_cross_detector_fire": bool(max_cross_det_act == 0.0),
        "cross_fires": cross_fires,
    }


def link_manifest_to_bundle(
    bundle_path: Path,
    manifest_path: Path,
    out_bundle_dir: Path,
    min_pool_lanes_override: int | None = None,
) -> dict[str, Any]:
    """Batch-links a declarative `nerune-skill-manifest-v1` JSON file (mixed multi-prototype
    phrases + multi-layer serial pipelines) into a bundle with pre-aligned fixed dead-lane pool,
    automated cross-skill isolation, Theorem T69 causal ablation, unseen paraphrase tests,
    and bit-exact `0.0e+00` control zero-leakage verification.
    """
    spec_raw = Path(manifest_path).read_text(encoding="utf-8")
    spec = json.loads(spec_raw)
    if spec.get("schema") != "nerune-skill-manifest-v1":
        raise ValueError(f"Unsupported skill manifest schema: {spec.get('schema')!r}")
    spec_sha = "sha256:" + hashlib.sha256(spec_raw.encode("utf-8")).hexdigest()

    with open_bundle_dir(bundle_path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(orig_manifest.get("linked_phrases", []))
    pipelines: list[dict[str, Any]] = list(orig_manifest.get("linked_pipelines", []))

    align_mult = int(spec.get("align_pool_multiple", 64))
    min_pool = int(
        min_pool_lanes_override
        if min_pool_lanes_override is not None
        else spec.get("min_pool_lanes", 256)
    )
    control_prompts: list[str] = list(spec.get("control_prompts", []))

    # Capture original-d_ff control logits BEFORE pool expansion
    orig_ctrl_logits = {
        cp: _f32_forward_last_logits_and_ln2(
            m, m.tokenizer.encode(cp, add_bos=True, add_eos=False)
        )[0]
        for cp in control_prompts
    }

    # Pre-allocate per-layer 64-aligned fixed dead-lane pools ONCE so layer_d_ff never shifts mid-batch
    # while untouched intermediate layers stay at their original d_ff (6x-10x less memory & FLOPs)!
    skill_specs: list[dict[str, Any]] = list(spec.get("skills", []))
    used_by_layer = _collect_used_lanes_by_layer(m, skills, phrases, pipelines)
    final_li = m.n_layers - 1
    free_final = _find_free_f32_dead_lanes(m, used_by_layer[final_li], final_li)
    if len(free_final) < min_pool:
        deficit = min_pool - len(free_final)
        cur_dff = int(m.layer_d_ff[final_li])
        target_d_ff = ((cur_dff + deficit + align_mult - 1) // align_mult) * align_mult
        _expand_f32_dead_pool_layer(m, final_li, target_d_ff - cur_dff)

    min_det_pool = int(spec.get("min_detector_pool_lanes", 64))
    det_layers_needed = sorted(
        {
            int(s.get("detector_layer", 6))
            for s in skill_specs
            if s.get("kind") == "pipeline"
        }
        | {
            int(s["multiturn_detector_layer"])
            for s in skill_specs
            if s.get("kind") == "pipeline" and s.get("multiturn_triggers") and s.get("multiturn_detector_layer") is not None
        }
    )
    for det_li in det_layers_needed:
        free_det = _find_free_f32_dead_lanes(m, used_by_layer[det_li], det_li)
        if len(free_det) < min_det_pool:
            deficit = min_det_pool - len(free_det)
            cur_dff = int(m.layer_d_ff[det_li])
            target_d_ff = ((cur_dff + deficit + align_mult - 1) // align_mult) * align_mult
            _expand_f32_dead_pool_layer(m, det_li, target_d_ff - cur_dff)

    # Compute quiet bus basis and install BOS-Sink NABI Latch / Multi-Turn SR-Latch / Recency SR-Latch Head(s)
    has_pipelines = any(s.get("kind") == "pipeline" for s in skill_specs)
    quiet_basis = _compute_quiet_bus_basis(m) if has_pipelines else None
    manifest_persistent_latch = bool(spec.get("persistent_latch", False))
    manifest_unlatch_on_turn = bool(spec.get("unlatch_on_turn", False))
    manifest_recency_clock = bool(spec.get("recency_clock", False))
    manifest_latch_ratio = float(spec.get("latch_ratio", 1.05))
    manifest_active_ratio = float(spec.get("active_ratio", 1.05))
    manifest_reset_threshold = float(spec.get("reset_threshold", 0.875))
    manifest_clock_strength = float(spec.get("clock_strength", 30.0))
    latch_groups: dict[tuple[int, int, int, int, int, str], int] = {}
    for s in skill_specs:
        if s.get("kind") == "pipeline" and bool(s.get("persistent_latch", manifest_persistent_latch)):
            use_sr = bool(s.get("unlatch_on_turn", manifest_unlatch_on_turn))
            use_recency = bool(s.get("recency_clock", manifest_recency_clock)) if use_sr else False
            mode_s = "recency_sr" if use_recency else ("sr" if use_sr else "latch")
            det_li_s = int(s.get("detector_layer", 7 if use_recency else (8 if use_sr else 9)))
            gen_li_s = m.n_layers - 1 if s.get("generator_layer") is None else int(s["generator_layer"])
            watch_li_s = int(s.get("watch_layer", det_li_s + 1)) if use_sr else -1
            clock_li_s = int(s.get("clock_layer", watch_li_s + 1)) if use_recency else -1
            latch_li_s = int(
                s.get(
                    "latch_layer",
                    (clock_li_s + 1) if use_recency else ((watch_li_s + 1) if use_sr else (det_li_s + 1)),
                )
            )
            key = (det_li_s, watch_li_s, clock_li_s, latch_li_s, gen_li_s, mode_s)
            latch_groups[key] = latch_groups.get(key, 0) + 1

    # Ensure watch and clock layers have 64-aligned pools if SR-Latch / Recency SR-Latch is requested
    for (_, watch_li_s, clock_li_s, _, _, mode_s) in sorted(latch_groups.keys()):
        if mode_s in ("sr", "recency_sr") and watch_li_s >= 0:
            free_w = _find_free_f32_dead_lanes(m, used_by_layer[watch_li_s], watch_li_s)
            if len(free_w) < 8:
                cur_dff = int(m.layer_d_ff[watch_li_s])
                target_d_ff = ((cur_dff + (8 - len(free_w)) + align_mult - 1) // align_mult) * align_mult
                _expand_f32_dead_pool_layer(m, watch_li_s, target_d_ff - cur_dff)
        if mode_s == "recency_sr" and clock_li_s >= 0:
            free_c = _find_free_f32_dead_lanes(m, used_by_layer[clock_li_s], clock_li_s)
            if len(free_c) < 8:
                cur_dff = int(m.layer_d_ff[clock_li_s])
                target_d_ff = ((cur_dff + (8 - len(free_c)) + align_mult - 1) // align_mult) * align_mult
                _expand_f32_dead_pool_layer(m, clock_li_s, target_d_ff - cur_dff)

    latch_ctxs: dict[tuple[int, int, int, int, int, str], dict[str, Any]] = {}
    for (det_li_s, watch_li_s, clock_li_s, latch_li_s, gen_li_s, mode_s), count_s in sorted(latch_groups.items()):
        if mode_s == "recency_sr":
            latch_ctxs[(det_li_s, watch_li_s, clock_li_s, latch_li_s, gen_li_s, mode_s)] = (
                _install_nabi_recency_sr_latch(
                    m=m,
                    src_layer=det_li_s,
                    watch_layer=watch_li_s,
                    clock_layer=clock_li_s,
                    latch_layer=latch_li_s,
                    dst_layer=gen_li_s,
                    num_payload_slots=count_s,
                    used_watch_lanes=used_by_layer[watch_li_s],
                    used_clock_lanes=used_by_layer[clock_li_s],
                    latch_ratio=manifest_latch_ratio,
                    active_ratio=manifest_active_ratio,
                    reset_threshold=manifest_reset_threshold,
                    clock_strength=manifest_clock_strength,
                    align_pool_multiple=align_mult,
                )
            )
        elif mode_s == "sr":
            latch_ctxs[(det_li_s, watch_li_s, -1, latch_li_s, gen_li_s, mode_s)] = _install_nabi_sr_latch_pair(
                m=m,
                src_layer=det_li_s,
                watch_layer=watch_li_s,
                latch_layer=latch_li_s,
                dst_layer=gen_li_s,
                num_payload_slots=count_s,
                used_watch_lanes=used_by_layer[watch_li_s],
                latch_ratio=manifest_latch_ratio,
                active_ratio=manifest_active_ratio,
                reset_threshold=manifest_reset_threshold,
                align_pool_multiple=align_mult,
            )
        else:
            latch_ctxs[(det_li_s, -1, -1, latch_li_s, gen_li_s, mode_s)] = _install_nabi_bus_latch_head(
                m=m,
                latch_layer=latch_li_s,
                src_layer=det_li_s,
                dst_layer=gen_li_s,
                num_payload_slots=count_s,
                latch_ratio=manifest_latch_ratio,
            )

    # Capture fixed-pool (+ installed BOS-Sink Latch Head) baseline control logits BEFORE linking skills
    pool_ctrl_logits = {
        cp: _f32_forward_last_logits_and_ln2(
            m, m.tokenizer.encode(cp, add_bos=True, add_eos=False)
        )[0]
        for cp in control_prompts
    }

    skill_reports: list[dict[str, Any]] = []
    paraphrase_reports: list[dict[str, Any]] = []

    for entry in skill_specs:
        kind = entry.get("kind", "phrase")
        symbol = str(entry["symbol"])
        version = str(entry.get("version", "1.0.0"))
        triggers = list(entry.get("triggers", []))
        if not triggers and "trigger_prompt" in entry:
            triggers = [str(entry["trigger_prompt"])]
        reply_text = str(entry["reply"])
        add_eos = bool(entry.get("add_eos", True))
        eos_tau = None if entry.get("eos_threshold") is None else float(entry["eos_threshold"])
        no_merge_eos = bool(entry.get("no_merge_eos", True))

        if kind == "phrase":
            rep = _link_multi_prototype_phrase_inplace(
                m=m,
                skills=skills,
                phrases=phrases,
                pipelines=pipelines,
                symbol=symbol,
                triggers=triggers,
                reply_text=reply_text,
                version=version,
                entry_threshold=float(entry.get("entry_threshold", 0.90)),
                chain_threshold=float(entry.get("chain_threshold", 0.88)),
                eos_threshold=eos_tau,
                no_merge_eos=no_merge_eos,
                trunk_merge_margin=float(entry.get("trunk_merge_margin", 0.03)),
                logit_boost=float(entry.get("logit_boost", 45.0)),
                align_pool_multiple=align_mult,
                add_eos=add_eos,
                strict_t68=bool(entry.get("strict_t68", False)),
            )
        elif kind == "pipeline":
            use_latch = bool(entry.get("persistent_latch", manifest_persistent_latch))
            use_sr = bool(entry.get("unlatch_on_turn", manifest_unlatch_on_turn)) if use_latch else False
            use_recency = bool(entry.get("recency_clock", manifest_recency_clock)) if use_sr else False
            mode_e = "recency_sr" if use_recency else ("sr" if use_sr else "latch")
            det_li_e = int(entry.get("detector_layer", 7 if use_recency else (8 if use_sr else 6)))
            gen_li_e = (
                m.n_layers - 1
                if entry.get("generator_layer") is None
                else int(entry["generator_layer"])
            )
            watch_li_e = int(entry.get("watch_layer", det_li_e + 1)) if use_sr else -1
            clock_li_e = int(entry.get("clock_layer", watch_li_e + 1)) if use_recency else -1
            latch_li_e = int(
                entry.get(
                    "latch_layer",
                    (clock_li_e + 1) if use_recency else ((watch_li_e + 1) if use_sr else (det_li_e + 1)),
                )
            )
            lctx = (
                latch_ctxs.get((det_li_e, watch_li_e, clock_li_e, latch_li_e, gen_li_e, mode_e))
                if use_latch
                else None
            )
            mt_det_li_e = (
                None
                if entry.get("multiturn_detector_layer") is None
                else int(entry["multiturn_detector_layer"])
            )
            rep = _link_pipeline_inplace(
                m=m,
                skills=skills,
                phrases=phrases,
                pipelines=pipelines,
                symbol=symbol,
                triggers=triggers,
                reply_text=reply_text,
                detector_layer=det_li_e,
                generator_layer=gen_li_e,
                version=version,
                detector_threshold=float(entry.get("detector_threshold", 0.90)),
                detector_saturation_gap=float(entry.get("detector_saturation_gap", 0.04)),
                bus_strength=float(entry.get("bus_strength", 100.0)),
                consumer_threshold=float(entry.get("consumer_threshold", 0.65)),
                chain_threshold=float(entry.get("chain_threshold", 0.88)),
                eos_threshold=eos_tau,
                no_merge_eos=no_merge_eos,
                trunk_merge_margin=float(entry.get("trunk_merge_margin", 0.03)),
                logit_boost=float(entry.get("logit_boost", 70.0)),
                align_pool_multiple=align_mult,
                add_eos=add_eos,
                strict_t68=bool(entry.get("strict_t68", False)),
                strict_t68_detector_and_bus=bool(entry.get("strict_t68_detector_and_bus", False)),
                quiet_bus_basis=quiet_basis,
                latch_ctx=lctx,
                multiturn_triggers=list(entry.get("multiturn_triggers", [])) or None,
                multiturn_detector_layer=mt_det_li_e,
                multiturn_detector_threshold=float(entry.get("multiturn_detector_threshold", 0.855)),
                multiturn_detector_saturation_gap=float(entry.get("multiturn_detector_saturation_gap", 0.015)),
            )
        else:
            raise ValueError(f"Unknown skill kind {kind!r} for symbol {symbol!r}")
        skill_reports.append(rep)

    # Re-verify ALL linked triggers after the entire batch is linked (catches any retroactive interference)
    post_batch_trigger_checks: list[dict[str, Any]] = []
    for entry in skill_specs:
        symbol = str(entry["symbol"])
        reply_text = str(entry["reply"])
        triggers = list(entry.get("triggers", []))
        if not triggers and "trigger_prompt" in entry:
            triggers = [str(entry["trigger_prompt"])]
        r_len = len(m.tokenizer.encode(reply_text, add_bos=False, add_eos=bool(entry.get("add_eos", True))))
        for trig in triggers:
            gen = m.generate_streaming(trig, max_new_tokens=r_len + 4, strategy="greedy")
            post_batch_trigger_checks.append(
                {
                    "symbol": symbol,
                    "trigger": trig,
                    "output": gen["decoded_text"],
                    "stop_reason": gen["stop_reason"],
                    "exact_match": bool(gen["decoded_text"] == reply_text),
                }
            )
        for para in entry.get("test_paraphrases", []):
            gen = m.generate_streaming(str(para), max_new_tokens=r_len + 4, strategy="greedy")
            paraphrase_reports.append(
                {
                    "symbol": symbol,
                    "paraphrase": str(para),
                    "expected": reply_text,
                    "output": gen["decoded_text"],
                    "stop_reason": gen["stop_reason"],
                    "exact_match": bool(gen["decoded_text"] == reply_text),
                }
            )

    # Automated cross-detector isolation check
    cross_iso = _check_skill_cross_isolation(m, phrases, pipelines)
    if not cross_iso["zero_cross_detector_fire"]:
        raise ValueError(
            f"Cross-skill detector fire detected! {cross_iso['cross_fires'][:3]}"
        )

    # Automated control zero-leakage check (both vs fixed-pool baseline AND vs original bundle)
    control_checks: list[dict[str, Any]] = []
    max_diff_vs_pool = 0.0
    max_diff_vs_orig = 0.0
    for cp in control_prompts:
        after_logits, _ = _f32_forward_last_logits_and_ln2(
            m, m.tokenizer.encode(cp, add_bos=True, add_eos=False)
        )
        diff_pool = float(np.max(np.abs(after_logits - pool_ctrl_logits[cp])))
        diff_orig = float(np.max(np.abs(after_logits - orig_ctrl_logits[cp])))
        max_diff_vs_pool = max(max_diff_vs_pool, diff_pool)
        max_diff_vs_orig = max(max_diff_vs_orig, diff_orig)
        control_checks.append(
            {
                "prompt": cp,
                "max_abs_diff_vs_pool": diff_pool,
                "max_abs_diff_vs_orig": diff_orig,
                "bit_exact_zero_vs_pool": bool(diff_pool == 0.0),
                "bit_exact_zero_vs_orig": bool(diff_orig == 0.0),
            }
        )
    if max_diff_vs_pool > 0.0:
        raise ValueError(
            f"Control prompt leakage detected (max_abs_diff_vs_pool={max_diff_vs_pool:.3e}): "
            f"{control_checks}"
        )

    nabi_latch_summary = [
        {
            k: v
            for k, v in lc.items()
            if k not in ("e_beacon", "e_active", "e_reset", "e_clock_in", "e_clock", "e_payloads")
        }
        for lc in latch_ctxs.values()
    ]
    manifest_meta = {
        "schema": "nerune-skill-manifest-v1",
        "name": spec.get("name", Path(manifest_path).stem),
        "manifest_version": spec.get("manifest_version", "1.0.0"),
        "manifest_sha256": spec_sha,
        "skills_count": len(skill_specs),
        "nabi_latch_heads": nabi_latch_summary,
    }
    digests = _save_f32_bundle(
        m,
        orig_manifest,
        out_bundle_dir,
        skills,
        phrases,
        pipelines,
        skill_manifest_meta=manifest_meta,
    )
    used_after = _collect_used_lanes_by_layer(m, skills, phrases, pipelines)
    free_final_after = len(_find_free_f32_dead_lanes(m, used_after[m.n_layers - 1], m.n_layers - 1))
    pipe_reps = [r for r in skill_reports if r["kind"] == "pipeline"]
    t68_summary = {
        "pipeline_detector_t68_pass": sum(1 for r in pipe_reps if r["detector_t68_certified"]),
        "pipeline_step0_consumer_t68_pass": sum(
            1 for r in pipe_reps if r["step0_consumer_t68_certified"]
        ),
        "pipeline_full_t68_pass": sum(1 for r in pipe_reps if r["full_t68_certified"]),
        "pipeline_total": len(pipe_reps),
    }
    return {
        "manifest_meta": manifest_meta,
        "out_bundle_dir": str(out_bundle_dir),
        "final_d_ff": int(m.d_ff),
        "layer_d_ff": list(m.layer_d_ff),
        "layer_n_heads": list(m.layer_n_heads),
        "nabi_latch_heads": nabi_latch_summary,
        "free_final_layer_lanes_remaining": free_final_after,
        "linked_phrase_count": len(phrases),
        "linked_pipeline_count": len(pipelines),
        "t68_summary": t68_summary,
        "all_post_batch_triggers_exact_match": all(c["exact_match"] for c in post_batch_trigger_checks),
        "post_batch_trigger_pass_count": sum(1 for c in post_batch_trigger_checks if c["exact_match"]),
        "post_batch_trigger_total": len(post_batch_trigger_checks),
        "unseen_paraphrase_pass_count": sum(1 for c in paraphrase_reports if c["exact_match"]),
        "unseen_paraphrase_total": len(paraphrase_reports),
        "cross_detector_isolation": cross_iso,
        "control_max_abs_diff_vs_pool": max_diff_vs_pool,
        "control_max_abs_diff_vs_orig": max_diff_vs_orig,
        "control_bit_exact_zero_vs_pool": bool(max_diff_vs_pool == 0.0),
        "control_bit_exact_zero_vs_orig": bool(max_diff_vs_orig == 0.0),
        "control_checks": control_checks,
        "skill_reports": skill_reports,
        "paraphrase_reports": paraphrase_reports,
        "bundle_digests": digests,
    }


def verify_linked_bundle(
    bundle_path: Path,
    base_bundle_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Reloads a linked bundle from disk and verifies SHA-256 integrity, all linked skills/phrases/
    pipelines, Theorem T69 causal ablation, cross-detector isolation, optional unseen paraphrases,
    and optional control-prompt diff against a base bundle.
    """
    with open_bundle_dir(bundle_path) as bdir:
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    phrases: list[dict[str, Any]] = list(manifest.get("linked_phrases", []))
    pipelines: list[dict[str, Any]] = list(manifest.get("linked_pipelines", []))

    # 1. Verify all linked phrases & pipelines reproduce exact replies
    trigger_results: list[dict[str, Any]] = []
    for ph in phrases:
        trigs = list(ph.get("triggers", [ph["trigger_prompt"]]))
        reply = ph["reply_text"]
        for trig in trigs:
            gen = m.generate_streaming(trig, max_new_tokens=int(ph["num_tokens"]) + 4, strategy="greedy")
            trigger_results.append(
                {
                    "kind": "phrase",
                    "symbol": ph["symbol"],
                    "trigger": trig,
                    "output": gen["decoded_text"],
                    "stop_reason": gen["stop_reason"],
                    "exact_match": bool(gen["decoded_text"] == reply),
                }
            )
    for pp in pipelines:
        reply = pp["reply_text"]
        for trig in pp["triggers"]:
            gen = m.generate_streaming(trig, max_new_tokens=int(pp["num_tokens"]) + 4, strategy="greedy")
            trigger_results.append(
                {
                    "kind": "pipeline",
                    "symbol": pp["symbol"],
                    "trigger": trig,
                    "output": gen["decoded_text"],
                    "stop_reason": gen["stop_reason"],
                    "exact_match": bool(gen["decoded_text"] == reply),
                }
            )

    # 2. Live Theorem T69 causal ablation for EVERY linked pipeline
    ablation_results: list[dict[str, Any]] = []
    for pp in pipelines:
        det_li = int(pp["detector_layer"])
        gen_li = int(pp["generator_layer"])
        det_lay = m.layers[det_li]
        gen_lay = m.layers[gen_li]
        det_lanes = [int(l) for l in pp["detector_lanes"]]
        step0_lanes = [int(l) for l in pp["step0_consumer_lanes"]]
        saved = {l: det_lay.w_2[l, :].copy() for l in det_lanes}
        for l in det_lanes:
            det_lay.w_2[l, :] = 0.0
        max_act = 0.0
        try:
            for trig in pp["triggers"]:
                ids = m.tokenizer.encode(trig, add_bos=True, add_eos=False)
                _, cap = _f32_forward_last_logits_and_layer_ln2(m, ids, (gen_li,))
                ln2 = cap[gen_li]
                for cl in step0_lanes:
                    pre = float(np.dot(ln2, gen_lay.w_1[:, cl]) + gen_lay.b_1[cl])
                    max_act = max(max_act, max(0.0, pre))
        finally:
            for l, w2 in saved.items():
                det_lay.w_2[l, :] = w2
        ablation_results.append(
            {
                "symbol": pp["symbol"],
                "detector_layer": det_li,
                "generator_layer": gen_li,
                "ablation_consumer_max_act": max_act,
                "causal_ablation_exact_zero": bool(max_act == 0.0),
            }
        )

    # 3. Cross-detector isolation
    cross_iso = _check_skill_cross_isolation(m, phrases, pipelines)

    # 4. Optional manifest unseen paraphrases & control diff vs base bundle
    paraphrase_results: list[dict[str, Any]] = []
    control_prompts: list[str] = []
    if manifest_path is not None:
        spec = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        control_prompts = list(spec.get("control_prompts", []))
        for entry in spec.get("skills", []):
            reply = str(entry["reply"])
            r_len = len(m.tokenizer.encode(reply, add_bos=False, add_eos=bool(entry.get("add_eos", True))))
            for para in entry.get("test_paraphrases", []):
                gen = m.generate_streaming(str(para), max_new_tokens=r_len + 4, strategy="greedy")
                paraphrase_results.append(
                    {
                        "symbol": str(entry["symbol"]),
                        "paraphrase": str(para),
                        "expected": reply,
                        "output": gen["decoded_text"],
                        "stop_reason": gen["stop_reason"],
                        "exact_match": bool(gen["decoded_text"] == reply),
                    }
                )

    control_diff_vs_base: dict[str, Any] | None = None
    if base_bundle_path is not None:
        if not control_prompts:
            control_prompts = [
                "user: こんにちは！\nassistant: ",
                "user: 東京の人口は？\nassistant: ",
                "user: プログラミングとは何ですか？\nassistant: ",
                "user: 富士山の標高は？\nassistant: ",
            ]
        with open_bundle_dir(base_bundle_path) as base_dir:
            m_base = FastF32CausalLM(base_dir)
        diffs: list[dict[str, Any]] = []
        max_d = 0.0
        for cp in control_prompts:
            ids = m.tokenizer.encode(cp, add_bos=True, add_eos=False)
            l_cur, _ = _f32_forward_last_logits_and_ln2(m, ids)
            l_base, _ = _f32_forward_last_logits_and_ln2(m_base, ids)
            d = float(np.max(np.abs(l_cur - l_base)))
            max_d = max(max_d, d)
            diffs.append({"prompt": cp, "max_abs_logit_diff": d, "bit_exact_zero": bool(d == 0.0)})
        control_diff_vs_base = {
            "base_bundle": str(base_bundle_path),
            "max_abs_logit_diff": max_d,
            "bit_exact_zero": bool(max_d == 0.0),
            "controls": diffs,
        }

    return {
        "bundle": str(bundle_path),
        "sha256_verified": True,
        "d_ff": int(m.d_ff),
        "n_layers": int(m.n_layers),
        "linked_phrase_count": len(phrases),
        "linked_pipeline_count": len(pipelines),
        "all_triggers_exact_match": all(r["exact_match"] for r in trigger_results),
        "trigger_pass_count": sum(1 for r in trigger_results if r["exact_match"]),
        "trigger_total": len(trigger_results),
        "all_pipelines_causal_ablation_zero": all(
            r["causal_ablation_exact_zero"] for r in ablation_results
        ),
        "ablation_results": ablation_results,
        "cross_detector_isolation": cross_iso,
        "unseen_paraphrase_pass_count": sum(1 for r in paraphrase_results if r["exact_match"]),
        "unseen_paraphrase_total": len(paraphrase_results),
        "paraphrase_results": paraphrase_results,
        "control_diff_vs_base": control_diff_vs_base,
        "trigger_results": trigger_results,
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

    p_cmap = sub.add_parser("comm-map", help="Extract Neural ABI (NABI) Communication Map, RW-PCA used subspaces & Free Registers")
    p_cmap.add_argument("bundle", type=Path)
    p_cmap.add_argument("--src-layer", type=int, default=6)
    p_cmap.add_argument("--skip-ablations", action="store_true")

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

    p_lpp = sub.add_parser("link-pipeline", help="Link a 2-stage multi-layer serial pipeline (Theorem T69: L_det -> bus -> L_gen)")
    p_lpp.add_argument("bundle", type=Path)
    p_lpp.add_argument("--symbol", type=str, required=True)
    p_lpp.add_argument("--trigger-prompt", type=str, action="append", required=True, help="Trigger prompt (repeatable for multi-prototype intent detection)")
    p_lpp.add_argument("--reply-text", type=str, required=True)
    p_lpp.add_argument("--out-bundle", type=Path, required=True)
    p_lpp.add_argument("--detector-layer", type=int, default=6)
    p_lpp.add_argument("--generator-layer", type=int, default=None)
    p_lpp.add_argument("--detector-threshold", type=float, default=0.90)
    p_lpp.add_argument("--detector-sat-gap", type=float, default=0.04)
    p_lpp.add_argument("--bus-strength", type=float, default=100.0)
    p_lpp.add_argument("--consumer-threshold", type=float, default=0.65)
    p_lpp.add_argument("--chain-threshold", type=float, default=0.88)
    p_lpp.add_argument("--logit-boost", type=float, default=70.0)
    p_lpp.add_argument("--align-pool", type=int, default=64)
    p_lpp.add_argument("--strict-t68", action="store_true")

    p_upp = sub.add_parser("unlink-pipeline", help="Unlink a multi-layer serial pipeline and reclaim BOTH detector and generator lanes")
    p_upp.add_argument("bundle", type=Path)
    p_upp.add_argument("--symbol", type=str, required=True)
    p_upp.add_argument("--out-bundle", type=Path, required=True)

    p_lm = sub.add_parser("link-manifest", help="Batch-link a declarative nerune-skill-manifest-v1 JSON file with automated conflict & control verification")
    p_lm.add_argument("bundle", type=Path)
    p_lm.add_argument("--manifest", type=Path, required=True)
    p_lm.add_argument("--out-bundle", type=Path, required=True)
    p_lm.add_argument("--min-pool-lanes", type=int, default=None)

    p_ver = sub.add_parser("verify-skills", help="Reload and verify all linked skills, T69 causal ablation, paraphrases, and control zero-leakage")
    p_ver.add_argument("bundle", type=Path)
    p_ver.add_argument("--base-bundle", type=Path, default=None)
    p_ver.add_argument("--manifest", type=Path, default=None)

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

    p_ui = sub.add_parser("serve-ui", help="Start the local interactive Nerune NABI Chat & X-Ray Web UI")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--models-dir", type=Path, default=None)
    p_ui.add_argument("--bundle", type=Path, action="append", default=[])
    p_ui.add_argument("--max-loaded", type=int, default=2)
    p_ui.add_argument("--open", action="store_true")

    args = parser.parse_args()
    if args.cmd == "inspect":
        print(json.dumps(inspect_bundle(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "audit":
        print(json.dumps(audit_bundle_ce12(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "scan-heads":
        print(json.dumps(scan_attention_heads(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "comm-map":
        from nabi_comm_map import analyze_bundle_nabi

        res = analyze_bundle_nabi(
            args.bundle,
            src_layer=args.src_layer,
            run_ablations=(not args.skip_ablations),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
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
    elif args.cmd == "link-pipeline":
        res = link_pipeline_to_bundle(
            args.bundle,
            symbol=args.symbol,
            triggers=args.trigger_prompt,
            reply_text=args.reply_text,
            out_bundle_dir=args.out_bundle,
            detector_layer=args.detector_layer,
            generator_layer=args.generator_layer,
            detector_threshold=args.detector_threshold,
            detector_saturation_gap=args.detector_sat_gap,
            bus_strength=args.bus_strength,
            consumer_threshold=args.consumer_threshold,
            chain_threshold=args.chain_threshold,
            logit_boost=args.logit_boost,
            align_pool_multiple=args.align_pool,
            strict_t68=args.strict_t68,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "unlink-pipeline":
        res = unlink_pipeline_from_bundle(
            args.bundle,
            symbol=args.symbol,
            out_bundle_dir=args.out_bundle,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "link-manifest":
        res = link_manifest_to_bundle(
            args.bundle,
            manifest_path=args.manifest,
            out_bundle_dir=args.out_bundle,
            min_pool_lanes_override=args.min_pool_lanes,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "verify-skills":
        res = verify_linked_bundle(
            args.bundle,
            base_bundle_path=args.base_bundle,
            manifest_path=args.manifest,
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
    elif args.cmd == "serve-ui":
        from nerune_chat_ui import serve_chat_ui

        serve_chat_ui(
            host=args.host,
            port=args.port,
            models_dir=args.models_dir,
            extra_bundles=args.bundle,
            max_loaded_models=args.max_loaded,
            open_browser=args.open,
        )


if __name__ == "__main__":
    main()
