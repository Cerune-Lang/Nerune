"""Pure-NumPy read-only adapters for heterogeneous modern Causal Transformer architectures:
  1. Pythia160MAdapter (`gpt_neox`): Parallel Residual + Partial RoPE + erf-GELU + Untied Unembedding + Affine LN
  2. LlamaSwiGLUAdapter (`llama` / `qwen2`): RMSNorm + SwiGLU (silu(gate) * up) + Full RoPE + GQA + optional QKV biases

Zero PyTorch / zero transformers dependency in core runtime. All loaded base weights are
strictly marked read-only (`arr.setflags(write=False)`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import mmap
from pathlib import Path
import re
import struct
import unicodedata
from typing import Any

import numpy as np
from scipy.special import erf as scipy_erf

from gpt2_third_party_audit import AddedFFNSlots, _bytes_to_unicode, layer_norm_f32


# ---------------------------------------------------------------------------
# Extended Safetensors Loader (F32, F16, BF16 -> F32, U8, I32, I64; Read-Only)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _bf16_bytes_to_f32(raw: Any, offset: int, count: int) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16, offset=offset, count=count)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def load_safetensors_numpy_ext(path: Path, *, upcast_to_f32: bool = True) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Loads single-file `.safetensors` into read-only NumPy arrays via mmap (supports F32/F16/BF16/U8/I32/I64)."""
    dtype_map = {
        "F32": (np.float32, 4),
        "F64": (np.float64, 8),
        "F16": (np.float16, 2),
        "I64": (np.int64, 8),
        "I32": (np.int32, 4),
        "U8": (np.uint8, 1),
        "BOOL": (np.bool_, 1),
    }
    tensors: dict[str, np.ndarray] = {}
    with path.open("rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw:
            header_len = struct.unpack("<Q", raw[:8])[0]
            header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
            data_base = 8 + header_len

            for name, info in header.items():
                if name == "__metadata__":
                    continue
                dt_str = info["dtype"]
                start, end = info["data_offsets"]
                shape = info["shape"]
                if dt_str == "BF16":
                    count = (end - start) // 2
                    arr = _bf16_bytes_to_f32(raw, data_base + start, count).reshape(shape).copy()
                else:
                    dt, itemsize = dtype_map[dt_str]
                    count = (end - start) // itemsize
                    arr = np.frombuffer(raw, dtype=dt, offset=data_base + start, count=count).reshape(shape)
                    if upcast_to_f32 and dt == np.float16:
                        arr = arr.astype(np.float32, copy=True)
                    else:
                        arr = np.array(arr, copy=True)
                arr.setflags(write=False)
                tensors[name] = arr
    return tensors, header


# ---------------------------------------------------------------------------
# Pure-Python Hugging Face `tokenizer.json` Byte-Level BPE Reader
# ---------------------------------------------------------------------------


class HFTokenizerJsonBPE:
    """Pure-Python Byte-Level BPE reader for HF `tokenizer.json` (Pythia, SmolLM2, Qwen2.5)."""

    # Standard GPT-2 / Llama3 / Qwen2 regex patterns
    _PAT_GPT2 = re.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
    )
    # Broad Unicode-friendly fallback for Qwen2/SmolLM2 (handles ASCII, digits 1-by-1 if needed, CJK)
    _PAT_LLAMA3 = re.compile(
        r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]{1,3}| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )
    _PAT_QWEN2 = re.compile(
        r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\u0030-\u0039A-Za-z\u3040-\u30ff\u4e00-\u9fff]?[A-Za-z\u3040-\u30ff\u4e00-\u9fff]+|[0-9]| ?[^\sA-Za-z0-9\u3040-\u30ff\u4e00-\u9fff]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )

    def __init__(self, tokenizer_json_path: Path, *, family: str = "gpt2") -> None:
        doc = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        self.family = family
        self.normalizer = doc.get("normalizer") or {}
        model = doc["model"]
        self.encoder: dict[str, int] = {str(k): int(v) for k, v in model["vocab"].items()}
        for at in doc.get("added_tokens", []):
            self.encoder[str(at["content"])] = int(at["id"])
        self.decoder: dict[int, str] = {v: k for k, v in self.encoder.items()}
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}

        merges_raw = model.get("merges", [])
        pairs: list[tuple[str, str]] = []
        for m in merges_raw:
            if isinstance(m, str):
                parts = m.split(" ")
                if len(parts) == 2:
                    pairs.append((parts[0], parts[1]))
            elif isinstance(m, list) and len(m) == 2:
                pairs.append((str(m[0]), str(m[1])))
        self.bpe_ranks: dict[tuple[str, str], int] = {p: i for i, p in enumerate(pairs)}
        self._cache: dict[str, list[str]] = {}
        self.special_tokens: set[str] = {
            str(at["content"]) for at in doc.get("added_tokens", []) if at.get("special")
        }
        if family == "qwen2":
            self._pat = self._PAT_QWEN2
        elif family == "llama3":
            self._pat = self._PAT_LLAMA3
        else:
            self._pat = self._PAT_GPT2

    def _bpe(self, token: str) -> list[str]:
        if token in self._cache:
            return self._cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return list(word)
        while True:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**12))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        res = list(word)
        self._cache[token] = res
        return res

    def encode(self, text: str) -> list[int]:
        if self.normalizer.get("type") == "NFC":
            text = unicodedata.normalize("NFC", text)
        ids: list[int] = []
        for match in self._pat.findall(text):
            tok_str = "".join(self.byte_encoder[b] for b in match.encode("utf-8"))
            for piece in self._bpe(tok_str):
                ids.append(self.encoder[piece])
        return ids

    def decode(self, ids: list[int]) -> str:
        pieces: list[str] = []
        raw = bytearray()
        for tid in ids:
            tok = self.decoder[int(tid)]
            if tok in self.special_tokens:
                if raw:
                    pieces.append(bytes(raw).decode("utf-8", errors="replace"))
                    raw.clear()
                pieces.append(tok)
            else:
                for ch in tok:
                    raw.append(self.byte_decoder[ch])
        if raw:
            pieces.append(bytes(raw).decode("utf-8", errors="replace"))
        return "".join(pieces)


# ---------------------------------------------------------------------------
# Exact Activations, RMSNorm, and RoPE Helpers (float32)
# ---------------------------------------------------------------------------


def gelu_erf_f32(x: np.ndarray) -> np.ndarray:
    """Exact erf-based GELU `0.5 * x * (1 + erf(x / sqrt(2)))` in float32."""
    x32 = np.asarray(x, dtype=np.float32)
    inv_sqrt2 = np.float32(1.0 / math.sqrt(2.0))
    return np.float32(0.5) * x32 * (np.float32(1.0) + scipy_erf(x32 * inv_sqrt2).astype(np.float32))


def silu_f32(x: np.ndarray) -> np.ndarray:
    """SiLU / Swish `x * sigmoid(x)` in float32 (numerically stable)."""
    x32 = np.asarray(x, dtype=np.float32)
    # Use float64 exp internally for overflow safety then cast back to float32 matching PyTorch
    neg = np.clip(-x32.astype(np.float64), -80.0, 88.0)
    sig = (1.0 / (1.0 + np.exp(neg))).astype(np.float32)
    # Match exact f32 underflow for very negative x (exp(x) underflows around x <= -88.7)
    out = x32 * sig
    return np.where(x32 < np.float32(-95.0), np.float32(0.0), out).astype(np.float32)


def rms_norm_f32(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float32)
    var = np.mean(x64 * x64, axis=-1, keepdims=True)
    return (x64 / np.sqrt(var + np.float32(eps))) * weight


def _rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rope_f32(
    q: np.ndarray,
    k: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    rotary_ndims: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Applies RoPE to the first `rotary_ndims` of Q, K (`[H, T, d_head]`)."""
    if rotary_ndims == q.shape[-1]:
        q_rot = (q * cos[None, :, :]) + (_rotate_half(q) * sin[None, :, :])
        k_rot = (k * cos[None, :, :]) + (_rotate_half(k) * sin[None, :, :])
        return q_rot.astype(np.float32), k_rot.astype(np.float32)
    q_r, q_p = q[..., :rotary_ndims], q[..., rotary_ndims:]
    k_r, k_p = k[..., :rotary_ndims], k[..., rotary_ndims:]
    q_r = (q_r * cos[None, :, :]) + (_rotate_half(q_r) * sin[None, :, :])
    k_r = (k_r * cos[None, :, :]) + (_rotate_half(k_r) * sin[None, :, :])
    return (
        np.concatenate([q_r, q_p], axis=-1).astype(np.float32),
        np.concatenate([k_r, k_p], axis=-1).astype(np.float32),
    )


@dataclass
class AddedSwiGLUSlots:
    """Appended SwiGLU FFN units kept strictly separate from read-only base weights.

    Computes `down(silu(x @ w_gate + b_gate) * (x @ w_up + b_up))`.
    Set `b_gate = None, b_up = None` for strictly native bias-free SwiGLU.
    """

    w_gate: np.ndarray  # [d_model, k]
    w_up: np.ndarray  # [d_model, k]
    w_down: np.ndarray  # [k, d_model]
    b_gate: np.ndarray | None = None  # [k] or None
    b_up: np.ndarray | None = None  # [k] or None


# ---------------------------------------------------------------------------
# Adapter #3: EleutherAI/pythia-160m (GPT-NeoX: Parallel Residual + Partial RoPE + erf-GELU)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PythiaLayerWeights:
    ln1_w: np.ndarray
    ln1_b: np.ndarray
    ln2_w: np.ndarray
    ln2_b: np.ndarray
    qkv_w_t: np.ndarray  # [d, 3*d] (transposed from [3*d, d])
    qkv_b: np.ndarray  # [3*d]
    dense_w_t: np.ndarray  # [d, d]
    dense_b: np.ndarray
    fc_in_w_t: np.ndarray  # [d, d_ff]
    fc_in_b: np.ndarray
    fc_out_w_t: np.ndarray  # [d_ff, d]
    fc_out_b: np.ndarray


class Pythia160MAdapter:
    """Read-only pure-NumPy engine for EleutherAI/pythia-160m (`gpt_neox`)."""

    def __init__(self, model_dir: Path, model_id: str = "EleutherAI/pythia-160m") -> None:
        self.model_dir = Path(model_dir)
        self.model_id = model_id
        self.model_family = "gpt_neox_parallel_rope_gelu_erf"
        self.activation_kind = "gelu_erf"
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = HFTokenizerJsonBPE(self.model_dir / "tokenizer.json", family="gpt2")
        self.tensors, _ = load_safetensors_numpy_ext(self.model_dir / "model.safetensors", upcast_to_f32=True)

        rev_p = self.model_dir / "source_revision.json"
        self.revision = json.loads(rev_p.read_text(encoding="utf-8")).get("revision", "unknown") if rev_p.exists() else "unknown"
        self.weights_sha256 = _sha256_file(self.model_dir / "model.safetensors")

        self.n_layers = int(self.config["num_hidden_layers"])
        self.d_model = int(self.config["hidden_size"])
        self.n_heads = int(self.config["num_attention_heads"])
        self.d_head = self.d_model // self.n_heads
        self.d_ff = int(self.config["intermediate_size"])
        self.vocab_size = int(self.config["vocab_size"])
        self.max_seq_len = int(self.config["max_position_embeddings"])
        self.eps = float(self.config["layer_norm_eps"])
        self.rotary_pct = float(self.config.get("rotary_pct", 0.25))
        self.rotary_ndims = int(self.d_head * self.rotary_pct)
        self.rotary_base = float(self.config.get("rotary_emb_base", 10000.0))
        self.use_parallel_residual = bool(self.config.get("use_parallel_residual", True))
        self.eos_id = int(self.config.get("eos_token_id", 0))

        self.embed_in = self.tensors["gpt_neox.embed_in.weight"]  # [V, d]
        self.embed_out_t = np.ascontiguousarray(self.tensors["embed_out.weight"].T)  # [d, V]
        self.embed_out_t.setflags(write=False)
        self.ln_f_w = self.tensors["gpt_neox.final_layer_norm.weight"]
        self.ln_f_b = self.tensors["gpt_neox.final_layer_norm.bias"]

        # Exact RoPE inv_freq in f32 (matches HF GPTNeoXRotaryEmbedding)
        inv_freq = 1.0 / (
            self.rotary_base ** (np.arange(0, self.rotary_ndims, 2, dtype=np.float32) / np.float32(self.rotary_ndims))
        )
        self.inv_freq = inv_freq

        self.layers: list[PythiaLayerWeights] = []
        for i in range(self.n_layers):
            b = f"gpt_neox.layers.{i}."
            qkv_t = np.ascontiguousarray(self.tensors[f"{b}attention.query_key_value.weight"].T)
            den_t = np.ascontiguousarray(self.tensors[f"{b}attention.dense.weight"].T)
            fci_t = np.ascontiguousarray(self.tensors[f"{b}mlp.dense_h_to_4h.weight"].T)
            fco_t = np.ascontiguousarray(self.tensors[f"{b}mlp.dense_4h_to_h.weight"].T)
            for m in (qkv_t, den_t, fci_t, fco_t):
                m.setflags(write=False)
            self.layers.append(
                PythiaLayerWeights(
                    ln1_w=self.tensors[f"{b}input_layernorm.weight"],
                    ln1_b=self.tensors[f"{b}input_layernorm.bias"],
                    ln2_w=self.tensors[f"{b}post_attention_layernorm.weight"],
                    ln2_b=self.tensors[f"{b}post_attention_layernorm.bias"],
                    qkv_w_t=qkv_t,
                    qkv_b=self.tensors[f"{b}attention.query_key_value.bias"],
                    dense_w_t=den_t,
                    dense_b=self.tensors[f"{b}attention.dense.bias"],
                    fc_in_w_t=fci_t,
                    fc_in_b=self.tensors[f"{b}mlp.dense_h_to_4h.bias"],
                    fc_out_w_t=fco_t,
                    fc_out_b=self.tensors[f"{b}mlp.dense_4h_to_h.bias"],
                )
            )
        # Exclude static causal mask U8 buffers from trainable param count
        self.base_param_count = int(
            sum(arr.size for k, arr in self.tensors.items() if "attention.bias" not in k and "masked_bias" not in k and "inv_freq" not in k)
        )
        self._base_cache: dict[tuple[Any, ...], tuple[np.ndarray, dict[str, Any]]] = {}

    def verify_base_weights_read_only(self) -> bool:
        return all(not arr.flags.writeable for arr in self.tensors.values())

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

    def unembed_vector(self, token_id: int) -> np.ndarray:
        return np.array(self.tensors["embed_out.weight"][int(token_id)], dtype=np.float32, copy=True)

    def _rope_cos_sin(self, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
        pos = np.arange(seq_len, dtype=np.float32)
        freqs = np.outer(pos, self.inv_freq)  # [T, rotary/2]
        emb = np.concatenate([freqs, freqs], axis=-1)  # [T, rotary]
        return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)

    def forward(
        self,
        token_ids: list[int],
        *,
        extra_ffn: dict[int, AddedFFNSlots] | None = None,
        ablate_basis: np.ndarray | None = None,
        capture_layers: tuple[int, ...] = (),
        capture_ln_f_stats: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        cache_key = None
        if extra_ffn is None and ablate_basis is None:
            cache_key = (tuple(token_ids), tuple(capture_layers), bool(capture_ln_f_stats))
            if cache_key in self._base_cache:
                return self._base_cache[cache_key]

        t = len(token_ids)
        ids = np.asarray(token_ids, dtype=np.int64)
        h = self.embed_in[ids].astype(np.float32, copy=True)
        cos, sin = self._rope_cos_sin(t)
        mask = np.triu(np.full((t, t), np.float32(-1e9), dtype=np.float32), k=1)
        inv_sqrt_dh = np.float32(1.0 / math.sqrt(float(self.d_head)))

        proj_mat = None
        if ablate_basis is not None and ablate_basis.size > 0:
            u = ablate_basis.astype(np.float32)
            proj_mat = u @ u.T

        aux: dict[str, Any] = {"ln2": {}, "resid_after": {}, "extra_act_max": {}}

        for li, lay in enumerate(self.layers):
            ln1 = layer_norm_f32(h, lay.ln1_w, lay.ln1_b, self.eps)
            # GPT-NeoX head-interleaved QKV: [T, 3*d] -> [T, H, 3*d_h] -> split along last axis
            qkv = (ln1 @ lay.qkv_w_t + lay.qkv_b).reshape(t, self.n_heads, 3 * self.d_head)
            q = qkv[:, :, : self.d_head].transpose(1, 0, 2)
            k = qkv[:, :, self.d_head : 2 * self.d_head].transpose(1, 0, 2)
            v = qkv[:, :, 2 * self.d_head :].transpose(1, 0, 2)

            q, k = apply_rope_f32(q, k, cos, sin, self.rotary_ndims)
            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt_dh + mask[None, :, :]
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / probs.sum(axis=-1, keepdims=True)
            ctx = np.matmul(probs, v).transpose(1, 0, 2).reshape(t, self.d_model)
            attn_out = ctx @ lay.dense_w_t + lay.dense_b

            # Parallel residual: MLP reads post_attention_layernorm(h) (NOT h + attn_out)!
            mlp_in_h = h if self.use_parallel_residual else (h + attn_out)
            ln2 = layer_norm_f32(mlp_in_h, lay.ln2_w, lay.ln2_b, self.eps)
            if li in capture_layers:
                aux["ln2"][li] = ln2.copy()

            ff_hidden = gelu_erf_f32(ln2 @ lay.fc_in_w_t + lay.fc_in_b)
            ff_out = ff_hidden @ lay.fc_out_w_t + lay.fc_out_b

            if extra_ffn and li in extra_ffn:
                slots = extra_ffn[li]
                ex_pre = ln2 @ slots.w1 + slots.b1
                ex_act = gelu_erf_f32(ex_pre)
                aux["extra_act_max"][li] = float(np.max(np.abs(ex_act)))
                ff_out = ff_out + (ex_act @ slots.w2)

            h = (h + attn_out + ff_out) if self.use_parallel_residual else (mlp_in_h + ff_out)
            if proj_mat is not None:
                h = h - (h @ proj_mat)
            if li in capture_layers:
                aux["resid_after"][li] = h.copy()

        if capture_ln_f_stats:
            last = h[-1]
            mu = float(np.mean(last))
            sigma = float(np.sqrt(np.mean((last - mu) ** 2) + self.eps))
            aux["final_resid_last_mean"] = mu
            aux["final_resid_last_std"] = sigma

        h_f = layer_norm_f32(h, self.ln_f_w, self.ln_f_b, self.eps)
        logits = h_f @ self.embed_out_t
        if cache_key is not None:
            self._base_cache[cache_key] = (logits, aux)
        return logits, aux


# ---------------------------------------------------------------------------
# Adapters #4 & #5: Llama / SmolLM2 / Qwen2.5 (RMSNorm + SwiGLU + Full RoPE + GQA)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AddedRoPEBusHead:
    """One native RoPE Causal Self-Attention head appended to a single layer (zero base mutation)."""

    w_q: np.ndarray  # [d_model, d_head]
    b_q: np.ndarray  # [d_head]
    w_k: np.ndarray  # [d_model, d_head]
    b_k: np.ndarray  # [d_head]
    w_v: np.ndarray  # [d_model, d_head]
    w_o: np.ndarray  # [d_head, d_model]


class StatefulOverlaySlots(dict):
    """Backward-compatible dict[int, AddedSwiGLUSlots] carrying optional added bus-copy attention heads."""

    def __init__(self, ffn_map: dict[int, Any], extra_attn: dict[int, AddedRoPEBusHead] | None = None) -> None:
        super().__init__(ffn_map)
        self.extra_attn: dict[int, AddedRoPEBusHead] = dict(extra_attn or {})


@dataclass(frozen=True)
class LlamaSwiGLULayerWeights:
    ln1_w: np.ndarray
    ln2_w: np.ndarray
    q_w_t: np.ndarray  # [d, H_q * d_h]
    k_w_t: np.ndarray  # [d, H_kv * d_h]
    v_w_t: np.ndarray  # [d, H_kv * d_h]
    o_w_t: np.ndarray  # [H_q * d_h, d]
    q_b: np.ndarray | None
    k_b: np.ndarray | None
    v_b: np.ndarray | None
    gate_w_t: np.ndarray  # [d, d_ff]
    up_w_t: np.ndarray  # [d, d_ff]
    down_w_t: np.ndarray  # [d_ff, d]


class LlamaSwiGLUAdapter:
    """Read-only pure-NumPy engine for Llama/SmolLM2/Qwen2.5 (RMSNorm + SwiGLU + RoPE + GQA)."""

    def __init__(self, model_dir: Path, model_id: str, *, tok_family: str = "llama3") -> None:
        self.model_dir = Path(model_dir)
        self.model_id = model_id
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.model_type = str(self.config.get("model_type", "llama"))
        self.model_family = f"{self.model_type}_rmsnorm_swiglu_rope_gqa"
        self.activation_kind = "swiglu_silu"
        self.tokenizer = HFTokenizerJsonBPE(self.model_dir / "tokenizer.json", family=tok_family)
        self.tensors, _ = load_safetensors_numpy_ext(self.model_dir / "model.safetensors", upcast_to_f32=True)

        rev_p = self.model_dir / "source_revision.json"
        self.revision = json.loads(rev_p.read_text(encoding="utf-8")).get("revision", "unknown") if rev_p.exists() else "unknown"
        self.weights_sha256 = _sha256_file(self.model_dir / "model.safetensors")

        self.n_layers = int(self.config["num_hidden_layers"])
        self.d_model = int(self.config["hidden_size"])
        self.n_heads = int(self.config["num_attention_heads"])
        self.n_kv_heads = int(self.config.get("num_key_value_heads", self.n_heads))
        self.n_rep = self.n_heads // self.n_kv_heads
        self.d_head = self.d_model // self.n_heads
        self.d_ff = int(self.config["intermediate_size"])
        self.vocab_size = int(self.config["vocab_size"])
        self.max_seq_len = int(self.config.get("max_position_embeddings", 2048))
        self.eps = float(self.config["rms_norm_eps"])
        self.rotary_base = float(self.config.get("rope_theta", 10000.0))
        self.eos_id = int(self.config.get("eos_token_id", 0))
        self.tied_embeddings = bool(self.config.get("tie_word_embeddings", True))

        self.embed_tokens = self.tensors["model.embed_tokens.weight"]  # [V, d]
        if "lm_head.weight" in self.tensors:
            self.lm_head = self.tensors["lm_head.weight"]
        else:
            self.lm_head = self.embed_tokens
        self.lm_head_t = np.ascontiguousarray(self.lm_head.T)
        self.lm_head_t.setflags(write=False)
        self.norm_f_w = self.tensors["model.norm.weight"]

        self.inv_freq = 1.0 / (
            self.rotary_base ** (np.arange(0, self.d_head, 2, dtype=np.float32) / np.float32(self.d_head))
        )

        self.has_qkv_bias = False
        self.layers: list[LlamaSwiGLULayerWeights] = []
        for i in range(self.n_layers):
            b = f"model.layers.{i}."
            proj_keys = (
                f"{b}self_attn.q_proj.weight",
                f"{b}self_attn.k_proj.weight",
                f"{b}self_attn.v_proj.weight",
                f"{b}self_attn.o_proj.weight",
                f"{b}mlp.gate_proj.weight",
                f"{b}mlp.up_proj.weight",
                f"{b}mlp.down_proj.weight",
            )
            transposed: list[np.ndarray] = []
            for pk in proj_keys:
                mt = np.ascontiguousarray(self.tensors[pk].T)
                mt.setflags(write=False)
                # Share read-only zero-copy transposed view to avoid duplicating multi-GB layer weights in RAM
                self.tensors[pk] = mt.T
                transposed.append(mt)
            qt, kt, vt, ot, gt, ut, dt = transposed
            qb = self.tensors.get(f"{b}self_attn.q_proj.bias")
            kb = self.tensors.get(f"{b}self_attn.k_proj.bias")
            vb = self.tensors.get(f"{b}self_attn.v_proj.bias")
            if qb is not None:
                self.has_qkv_bias = True
            self.layers.append(
                LlamaSwiGLULayerWeights(
                    ln1_w=self.tensors[f"{b}input_layernorm.weight"],
                    ln2_w=self.tensors[f"{b}post_attention_layernorm.weight"],
                    q_w_t=qt,
                    k_w_t=kt,
                    v_w_t=vt,
                    o_w_t=ot,
                    q_b=qb,
                    k_b=kb,
                    v_b=vb,
                    gate_w_t=gt,
                    up_w_t=ut,
                    down_w_t=dt,
                )
            )
        self.base_param_count = int(sum(arr.size for arr in self.tensors.values()))
        self._base_cache: dict[tuple[Any, ...], tuple[np.ndarray, dict[str, Any]]] = {}

    def verify_base_weights_read_only(self) -> bool:
        return all(not arr.flags.writeable for arr in self.tensors.values())

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def encode_continuation(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

    def base_param_count_val(self) -> int:
        return self.base_param_count

    def unembed_vector(self, token_id: int) -> np.ndarray:
        return np.array(self.lm_head[int(token_id)], dtype=np.float32, copy=True)

    def _rope_cos_sin(self, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
        pos = np.arange(seq_len, dtype=np.float32)
        freqs = np.outer(pos, self.inv_freq)
        emb = np.concatenate([freqs, freqs], axis=-1)
        return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)

    def forward(
        self,
        token_ids: list[int],
        *,
        extra_swiglu: dict[int, AddedSwiGLUSlots] | None = None,
        extra_attn: dict[int, AddedRoPEBusHead] | None = None,
        override_extra_delta: dict[int, np.ndarray] | None = None,
        override_zero_extra_attn: bool = False,
        ablate_basis: np.ndarray | None = None,
        capture_layers: tuple[int, ...] = (),
        capture_ln_f_stats: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        eff_attn: dict[int, AddedRoPEBusHead] | None = extra_attn
        if eff_attn is None and extra_swiglu is not None:
            attached = getattr(extra_swiglu, "extra_attn", None)
            if attached:
                eff_attn = attached
        if override_zero_extra_attn:
            eff_attn = None

        cache_key = None
        if extra_swiglu is None and eff_attn is None and override_extra_delta is None and ablate_basis is None:
            cache_key = (tuple(token_ids), tuple(capture_layers), bool(capture_ln_f_stats))
            if cache_key in self._base_cache:
                return self._base_cache[cache_key]

        t = len(token_ids)
        ids = np.asarray(token_ids, dtype=np.int64)
        h = self.embed_tokens[ids].astype(np.float32, copy=True)
        cos, sin = self._rope_cos_sin(t)
        mask = np.triu(np.full((t, t), np.float32(-1e9), dtype=np.float32), k=1)
        inv_sqrt_dh = np.float32(1.0 / math.sqrt(float(self.d_head)))

        proj_mat = None
        if ablate_basis is not None and ablate_basis.size > 0:
            u = ablate_basis.astype(np.float32)
            proj_mat = u @ u.T

        aux: dict[str, Any] = {
            "ln1": {},
            "ln2": {},
            "resid_after": {},
            "extra_act_max": {},
            "extra_delta_last": {},
        }

        for li, lay in enumerate(self.layers):
            ln1 = rms_norm_f32(h, lay.ln1_w, self.eps)
            if li in capture_layers:
                aux["ln1"][li] = ln1.copy()
            q_lin = ln1 @ lay.q_w_t + (lay.q_b if lay.q_b is not None else np.float32(0.0))
            k_lin = ln1 @ lay.k_w_t + (lay.k_b if lay.k_b is not None else np.float32(0.0))
            v_lin = ln1 @ lay.v_w_t + (lay.v_b if lay.v_b is not None else np.float32(0.0))

            q = q_lin.reshape(t, self.n_heads, self.d_head).transpose(1, 0, 2)
            k = k_lin.reshape(t, self.n_kv_heads, self.d_head).transpose(1, 0, 2)
            v = v_lin.reshape(t, self.n_kv_heads, self.d_head).transpose(1, 0, 2)

            q, k = apply_rope_f32(q, k, cos, sin, self.d_head)
            if self.n_rep > 1:
                k = np.repeat(k, self.n_rep, axis=0)
                v = np.repeat(v, self.n_rep, axis=0)

            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt_dh + mask[None, :, :]
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / probs.sum(axis=-1, keepdims=True)
            ctx = np.matmul(probs, v).transpose(1, 0, 2).reshape(t, self.d_model)
            attn_out = ctx @ lay.o_w_t
            if eff_attn and li in eff_attn:
                bh = eff_attn[li]
                bq = (ln1 @ bh.w_q + bh.b_q)[None, :, :]
                bk = (ln1 @ bh.w_k + bh.b_k)[None, :, :]
                bv = (ln1 @ bh.w_v)[None, :, :]
                bq, bk = apply_rope_f32(bq, bk, cos, sin, self.d_head)
                b_sc = np.matmul(bq, np.swapaxes(bk, -1, -2)) * inv_sqrt_dh + mask[None, :, :]
                b_sc = b_sc - b_sc.max(axis=-1, keepdims=True)
                b_pr = np.exp(b_sc)
                b_pr = b_pr / b_pr.sum(axis=-1, keepdims=True)
                attn_out = attn_out + (np.matmul(b_pr, bv)[0] @ bh.w_o)
            h = h + attn_out

            ln2 = rms_norm_f32(h, lay.ln2_w, self.eps)
            if li in capture_layers:
                aux["ln2"][li] = ln2.copy()

            ff_hidden = silu_f32(ln2 @ lay.gate_w_t) * (ln2 @ lay.up_w_t)
            ff_out = ff_hidden @ lay.down_w_t

            if override_extra_delta and li in override_extra_delta:
                delta_last = override_extra_delta[li].astype(np.float32)
                ff_out = ff_out.copy()
                ff_out[-1] = ff_out[-1] + delta_last
                aux["extra_delta_last"][li] = delta_last.copy()
                aux["extra_act_max"][li] = float(np.max(np.abs(delta_last)))
            elif extra_swiglu and li in extra_swiglu:
                sl = extra_swiglu[li]
                g_pre = ln2 @ sl.w_gate + (sl.b_gate if sl.b_gate is not None else np.float32(0.0))
                u_pre = ln2 @ sl.w_up + (sl.b_up if sl.b_up is not None else np.float32(0.0))
                ex_act = silu_f32(g_pre) * u_pre
                ex_delta = ex_act @ sl.w_down
                aux["extra_act_max"][li] = float(np.max(np.abs(ex_act[-1])))
                aux["extra_delta_last"][li] = ex_delta[-1].copy()
                ff_out = ff_out + ex_delta

            h = h + ff_out
            if proj_mat is not None:
                h = h - (h @ proj_mat)
            if li in capture_layers:
                aux["resid_after"][li] = h.copy()

        if capture_ln_f_stats:
            last = h[-1]
            rms = float(np.sqrt(np.mean(last * last) + self.eps))
            aux["final_resid_last_rms"] = rms
            aux["final_resid_last_std"] = rms

        h_f = rms_norm_f32(h, self.norm_f_w, self.eps)
        logits = h_f @ self.lm_head_t
        if cache_key is not None:
            self._base_cache[cache_key] = (logits, aux)
        return logits, aux

    def forward_extended(
        self,
        token_ids: list[int],
        *,
        extra_ffn: dict[int, Any] | None = None,
        extra_attn: dict[int, AddedRoPEBusHead] | None = None,
        override_extra_delta: dict[int, np.ndarray] | None = None,
        override_zero_extra_attn: bool = False,
        capture_layers: tuple[int, ...] = (),
        capture_ln_f_stats: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        return self.forward(
            token_ids,
            extra_swiglu=extra_ffn,
            extra_attn=extra_attn,
            override_extra_delta=override_extra_delta,
            override_zero_extra_attn=override_zero_extra_attn,
            capture_layers=capture_layers,
            capture_ln_f_stats=capture_ln_f_stats,
        )

    def greedy_generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 8,
        extra_ffn: dict[int, Any] | None = None,
        stop_on_eos: bool = True,
    ) -> dict[str, Any]:
        ids = list(self.encode(prompt))
        gen: list[int] = []
        stopped_by_eos = False
        for _ in range(max_new_tokens):
            logits, _ = self.forward_extended(ids, extra_ffn=extra_ffn)
            nxt = int(np.argmax(logits[-1]))
            if stop_on_eos and self.eos_id is not None and nxt == self.eos_id:
                stopped_by_eos = True
                break
            gen.append(nxt)
            ids.append(nxt)
            if len(ids) >= self.max_seq_len:
                break
        return {
            "generated_ids": gen,
            "generated_text": self.decode(gen),
            "first_token_id": gen[0] if gen else -1,
            "first_token_text": self.decode([gen[0]]) if gen else "",
            "stopped_by_eos": stopped_by_eos,
        }

    def eval_prose_ppl(
        self,
        passages: list[str],
        extra_ffn: dict[int, Any] | None = None,
    ) -> dict[str, Any]:
        total_nll = 0.0
        total_pos = 0
        for text in passages:
            ids = self.encode(text)
            if len(ids) < 2:
                continue
            logits, _ = self.forward_extended(ids, extra_ffn=extra_ffn)
            pred = logits[:-1].astype(np.float64)
            targets = np.asarray(ids[1:], dtype=np.int64)
            pred = pred - np.max(pred, axis=-1, keepdims=True)
            lse = np.log(np.sum(np.exp(pred), axis=-1))
            nll = -(pred[np.arange(len(targets)), targets] - lse)
            total_nll += float(np.sum(nll))
            total_pos += int(len(targets))
        return {"ppl": float(math.exp(total_nll / max(total_pos, 1))), "positions": total_pos}
