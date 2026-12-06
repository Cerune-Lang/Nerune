"""Bundle I/O, reserved FFN slot verification, FastF32 KV-Cache inference engine, and local chat loop.

Pure NumPy (zero PyTorch dependency). Handles reading/writing `nerune-tiny-chat-bundle-v1`
directories and `.zip` archives with SHA-256 verification.
"""

from __future__ import annotations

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
    select_next_token,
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
