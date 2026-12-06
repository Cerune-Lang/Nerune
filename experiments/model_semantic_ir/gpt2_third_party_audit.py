"""Third-party pretrained model audit: testing Nerune's methods on openai-community/gpt2 (GPT-2 Small).

Zero PyTorch / zero transformers dependency (pure Python + NumPy + SciPy).
Strict rules enforced by design:
  - Never retrains or mutates any base GPT-2 weight tensor (base arrays are marked read-only).
  - Evaluates against a frozen protocol (`gpt2_protocol_frozen.json`) defined before running experiments.
  - Records architecture differences, successes, failures, parameter/memory/latency overhead, and side effects.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import struct
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
DEFAULT_GPT2_DIR = REPO_ROOT / "artifacts" / "models" / "gpt2-small"
DEFAULT_PROTOCOL_PATH = THIS_DIR / "gpt2_protocol_frozen.json"
DEFAULT_OUTPUT_JSON = THIS_DIR / "observations_gpt2_small_audit.json"


# ---------------------------------------------------------------------------
# Pure-Python GPT-2 Byte-Level BPE Tokenizer
# ---------------------------------------------------------------------------


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class GPT2ByteBPE:
    """Official GPT-2 byte-level BPE tokenizer implemented with Python stdlib."""

    # ASCII-compatible pre-tokenization pattern matching GPT-2 for English/code/punctuation inputs
    _PAT = re.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
    )

    def __init__(self, vocab_path: Path, merges_path: Path) -> None:
        self.encoder: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.decoder: dict[int, str] = {v: k for k, v in self.encoder.items()}
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        merges_lines = merges_path.read_text(encoding="utf-8").splitlines()
        pairs = [tuple(line.split()) for line in merges_lines[1:] if line.strip()]
        self.bpe_ranks: dict[tuple[str, str], int] = {pair: i for i, pair in enumerate(pairs)}
        self._cache: dict[str, list[str]] = {"<|endoftext|>": ["<|endoftext|>"]}
        self.eos_id: int = self.encoder["<|endoftext|>"]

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
        ids: list[int] = []
        for match in self._PAT.findall(text):
            tok_str = "".join(self.byte_encoder[b] for b in match.encode("utf-8"))
            for piece in self._bpe(tok_str):
                ids.append(self.encoder[piece])
        return ids

    def decode(self, ids: list[int]) -> str:
        text = "".join(self.decoder[int(i)] for i in ids)
        raw = bytes(self.byte_decoder[ch] for ch in text)
        return raw.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Pure-NumPy Safetensors Loader & Read-Only GPT-2 Small Engine
# ---------------------------------------------------------------------------


def load_safetensors_numpy(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Loads a Hugging Face `.safetensors` file into NumPy arrays without external packages."""
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_base = 8 + header_len
    dtype_map = {
        "F32": np.float32,
        "F64": np.float64,
        "F16": np.float16,
        "I64": np.int64,
        "I32": np.int32,
    }
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dt = dtype_map[info["dtype"]]
        start, end = info["data_offsets"]
        arr = np.frombuffer(raw, dtype=dt, offset=data_base + start, count=(end - start) // np.dtype(dt).itemsize)
        arr = np.array(arr.reshape(info["shape"]), copy=True)
        arr.setflags(write=False)
        tensors[name] = arr
    return tensors, header


def gelu_new_f32(x: np.ndarray) -> np.ndarray:
    """Official GPT-2 tanh-approximation GELU (`gelu_new`) in float32."""
    c = np.float32(math.sqrt(2.0 / math.pi))
    return np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c * (x + np.float32(0.044715) * (x * x * x))))


def layer_norm_f32(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + np.float32(eps))) * weight + bias


@dataclass
class AddedFFNSlots:
    """Appended FFN units kept strictly separate from read-only base GPT-2 weights."""

    w1: np.ndarray  # [d_model, k_extra]
    b1: np.ndarray  # [k_extra]
    w2: np.ndarray  # [k_extra, d_model]
    b2_zero_invariant: bool = True  # Output bias is never mutated


@dataclass(frozen=True)
class GPT2LayerWeights:
    ln1_w: np.ndarray  # [768]
    ln1_b: np.ndarray  # [768]
    c_attn_w: np.ndarray  # [768, 2304] (Conv1D layout: [in, out])
    c_attn_b: np.ndarray  # [2304]
    c_proj_w: np.ndarray  # [768, 768]
    c_proj_b: np.ndarray  # [768]
    ln2_w: np.ndarray  # [768]
    ln2_b: np.ndarray  # [768]
    mlp_fc_w: np.ndarray  # [768, 3072]
    mlp_fc_b: np.ndarray  # [3072]
    mlp_proj_w: np.ndarray  # [3072, 768]
    mlp_proj_b: np.ndarray  # [768]


class GPT2SmallNumPy:
    """Read-only base GPT-2 Small engine with optional non-destructive appended FFN slots."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = GPT2ByteBPE(self.model_dir / "vocab.json", self.model_dir / "merges.txt")
        self.tensors, self.safetensors_header = load_safetensors_numpy(self.model_dir / "model.safetensors")

        self.n_layers = int(self.config["n_layer"])
        self.d_model = int(self.config["n_embd"])
        self.n_heads = int(self.config["n_head"])
        self.d_head = self.d_model // self.n_heads
        self.d_ff = 4 * self.d_model
        self.vocab_size = int(self.config["vocab_size"])
        self.eps = float(self.config["layer_norm_epsilon"])

        # Handle both `wte.weight` and `transformer.wte.weight` prefixes cleanly
        pfx = "transformer." if "transformer.wte.weight" in self.tensors else ""
        self.prefix = pfx
        self.wte = self.tensors[f"{pfx}wte.weight"]  # [50257, 768]
        self.wpe = self.tensors[f"{pfx}wpe.weight"]  # [1024, 768]
        self.ln_f_w = self.tensors[f"{pfx}ln_f.weight"]  # [768]
        self.ln_f_b = self.tensors[f"{pfx}ln_f.bias"]  # [768]

        self.layers: list[GPT2LayerWeights] = []
        for i in range(self.n_layers):
            b = f"{pfx}h.{i}."
            self.layers.append(
                GPT2LayerWeights(
                    ln1_w=self.tensors[f"{b}ln_1.weight"],
                    ln1_b=self.tensors[f"{b}ln_1.bias"],
                    c_attn_w=self.tensors[f"{b}attn.c_attn.weight"],
                    c_attn_b=self.tensors[f"{b}attn.c_attn.bias"],
                    c_proj_w=self.tensors[f"{b}attn.c_proj.weight"],
                    c_proj_b=self.tensors[f"{b}attn.c_proj.bias"],
                    ln2_w=self.tensors[f"{b}ln_2.weight"],
                    ln2_b=self.tensors[f"{b}ln_2.bias"],
                    mlp_fc_w=self.tensors[f"{b}mlp.c_fc.weight"],
                    mlp_fc_b=self.tensors[f"{b}mlp.c_fc.bias"],
                    mlp_proj_w=self.tensors[f"{b}mlp.c_proj.weight"],
                    mlp_proj_b=self.tensors[f"{b}mlp.c_proj.bias"],
                )
            )
        self.base_param_count = int(sum(arr.size for arr in self.tensors.values()))

    def forward(
        self,
        token_ids: list[int],
        *,
        extra_ffn: dict[int, AddedFFNSlots] | None = None,
        ablate_basis: np.ndarray | None = None,
        capture_layers: tuple[int, ...] = (),
        capture_ln_f_stats: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Runs exact GPT-2 Small forward pass without mutating base weights.

        `ablate_basis`: optional orthonormal matrix [d_model, k] projected out of the
        residual stream after each transformer block for causal subspace ablation.
        """
        t = len(token_ids)
        ids = np.asarray(token_ids, dtype=np.int64)
        h = (self.wte[ids] + self.wpe[:t]).astype(np.float32, copy=True)

        mask = np.triu(np.full((t, t), np.float32(-1e9), dtype=np.float32), k=1)
        inv_sqrt_dh = np.float32(1.0 / math.sqrt(float(self.d_head)))
        proj_mat = None
        if ablate_basis is not None and ablate_basis.size > 0:
            u = ablate_basis.astype(np.float32)
            proj_mat = u @ u.T

        aux: dict[str, Any] = {"ln2": {}, "resid_after": {}, "extra_act_max": {}}

        for li, lay in enumerate(self.layers):
            ln1 = layer_norm_f32(h, lay.ln1_w, lay.ln1_b, self.eps)
            qkv = ln1 @ lay.c_attn_w + lay.c_attn_b  # [t, 2304]
            q = qkv[:, : self.d_model].reshape(t, self.n_heads, self.d_head).transpose(1, 0, 2)
            k = qkv[:, self.d_model : 2 * self.d_model].reshape(t, self.n_heads, self.d_head).transpose(1, 0, 2)
            v = qkv[:, 2 * self.d_model :].reshape(t, self.n_heads, self.d_head).transpose(1, 0, 2)

            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt_dh + mask[None, :, :]
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / probs.sum(axis=-1, keepdims=True)
            ctx = np.matmul(probs, v).transpose(1, 0, 2).reshape(t, self.d_model)
            h = h + (ctx @ lay.c_proj_w + lay.c_proj_b)

            ln2 = layer_norm_f32(h, lay.ln2_w, lay.ln2_b, self.eps)
            if li in capture_layers:
                aux["ln2"][li] = ln2.copy()

            ff_hidden = gelu_new_f32(ln2 @ lay.mlp_fc_w + lay.mlp_fc_b)
            ff_out = ff_hidden @ lay.mlp_proj_w + lay.mlp_proj_b

            if extra_ffn and li in extra_ffn:
                slots = extra_ffn[li]
                ex_pre = ln2 @ slots.w1 + slots.b1
                ex_act = gelu_new_f32(ex_pre)
                aux["extra_act_max"][li] = float(np.max(np.abs(ex_act)))
                ff_out = ff_out + (ex_act @ slots.w2)

            h = h + ff_out
            if proj_mat is not None:
                h = h - (h @ proj_mat)
            if li in capture_layers:
                aux["resid_after"][li] = h.copy()

        if capture_ln_f_stats:
            last = h[-1]
            mu = float(np.mean(last))
            sigma = float(np.sqrt(np.mean((last - mu) ** 2) + self.eps))
            aux["ln_f_last_mean"] = mu
            aux["ln_f_last_std"] = sigma

        h_f = layer_norm_f32(h, self.ln_f_w, self.ln_f_b, self.eps)
        logits = h_f @ self.wte.T  # [t, 50257]
        return logits, aux

    def greedy_generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 8,
        extra_ffn: dict[int, AddedFFNSlots] | None = None,
    ) -> dict[str, Any]:
        ids = self.tokenizer.encode(prompt)
        gen: list[int] = []
        t0 = time.perf_counter()
        for _ in range(max_new_tokens):
            logits, _ = self.forward(ids, extra_ffn=extra_ffn)
            nxt = int(np.argmax(logits[-1]))
            if nxt == self.tokenizer.eos_id:
                break
            ids.append(nxt)
            gen.append(nxt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "prompt": prompt,
            "generated_ids": gen,
            "generated_text": self.tokenizer.decode(gen),
            "elapsed_ms": round(elapsed_ms, 2),
        }


# ---------------------------------------------------------------------------
# Gate 0: Architecture & Implementation Audit (GPT-2 Small vs Nerune 89M)
# ---------------------------------------------------------------------------


def audit_architecture_differences(model: GPT2SmallNumPy) -> dict[str, Any]:
    ln_f_w = model.ln_f_w.astype(np.float64)
    ln1_gammas = np.stack([lay.ln1_w.astype(np.float64) for lay in model.layers], axis=0)
    ln2_gammas = np.stack([lay.ln2_w.astype(np.float64) for lay in model.layers], axis=0)
    ff_bias_norms = [float(np.linalg.norm(lay.mlp_fc_b.astype(np.float64))) for lay in model.layers]
    return {
        "gpt2_small": {
            "n_layers": model.n_layers,
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "d_head": model.d_head,
            "d_ff": model.d_ff,
            "vocab_size": model.vocab_size,
            "base_param_count": model.base_param_count,
            "activation": model.config["activation_function"],
            "has_final_layernorm_ln_f": True,
            "ln_f_weight_min_median_max": [
                round(float(np.min(ln_f_w)), 4),
                round(float(np.median(ln_f_w)), 4),
                round(float(np.max(ln_f_w)), 4),
            ],
            "ln1_weight_min_max": [round(float(np.min(ln1_gammas)), 4), round(float(np.max(ln1_gammas)), 4)],
            "ln2_weight_min_max": [round(float(np.min(ln2_gammas)), 4), round(float(np.max(ln2_gammas)), 4)],
            "has_attention_and_ffn_biases": True,
            "ffn_fc_bias_l2_min_max": [round(min(ff_bias_norms), 3), round(max(ff_bias_norms), 3)],
            "weight_layout": "Conv1D [in_dim, out_dim] with fused c_attn [768, 2304]",
            "tokenizer": "Byte-level BPE (vocab=50257, single <|endoftext|>=50256, no mandatory BOS prefix)",
            "reserved_unused_ffn_slots": 0,
        },
        "nerune_89m_reference": {
            "n_layers": 12,
            "d_model": 768,
            "n_heads": 12,
            "d_head": 64,
            "d_ff": 3072,
            "vocab_size": 4356,
            "activation": "relu",
            "has_final_layernorm_ln_f": False,
            "has_attention_and_ffn_biases": False,
            "weight_layout": "Standard split W_Q/W_K/W_V/W_O [H, d, d_h] and W1/W2",
            "tokenizer": "Nerune deterministic BPE (vocab=4356, explicit <BOS>=1, <EOS>=2)",
            "reserved_unused_ffn_slots": 1,
        },
        "key_structural_gaps": [
            "Activation: tanh-GELU has non-zero negative tail and non-monotonic minimum (approx -0.170 at z=-0.752), breaking strict ReLU zero-gating without sharpness scaling.",
            "Final LayerNorm (ln_f): GPT-2 applies learned (gamma, beta) LayerNorm before unembedding, creating cross-vocab coupling when final-layer FFN outputs large deltas.",
            "LayerNorm affine parameters: All 24 block LayerNorms have non-unit gamma weights (up to >5x), so weight-only coupling must account for effective scaled weights diag(gamma) @ W.",
            "Biases & Tokenizer: All linear projections include biases, and prompts lack an explicit separate <BOS> token id (50256 is shared with EOS and omitted on standard prompts).",
        ],
    }


# ---------------------------------------------------------------------------
# Gate 1: Weight Geometry, Inter-Head Communication & Low-Reader-Energy Subspace
# ---------------------------------------------------------------------------


def compute_gpt2_weight_geometry(
    model: GPT2SmallNumPy,
    *,
    src_layer: int = 6,
    dst_layer: int = 11,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    d = model.d_model
    n_l = model.n_layers
    n_h = model.n_heads
    dh = model.d_head

    # Extract per-head W_O [dh, d] and effective LN1-scaled W_Q/W_K/W_V [d, dh]
    wo_raw: list[list[np.ndarray]] = []
    wq_eff: list[list[np.ndarray]] = []
    wk_eff: list[list[np.ndarray]] = []
    wv_eff: list[list[np.ndarray]] = []
    wq_raw: list[list[np.ndarray]] = []
    wk_raw: list[list[np.ndarray]] = []
    wv_raw: list[list[np.ndarray]] = []

    for li, lay in enumerate(model.layers):
        # c_proj_w is [768, 768] = [n_heads * d_head, d_model]
        wo_l = [lay.c_proj_w[hi * dh : (hi + 1) * dh, :].astype(np.float64) for hi in range(n_h)]
        # c_attn_w is [768, 2304] -> split into Q, K, V [768, 768]
        wq_all = lay.c_attn_w[:, :d].astype(np.float64)
        wk_all = lay.c_attn_w[:, d : 2 * d].astype(np.float64)
        wv_all = lay.c_attn_w[:, 2 * d :].astype(np.float64)
        g1 = lay.ln1_w.astype(np.float64)[:, None]

        wo_raw.append(wo_l)
        wq_raw.append([wq_all[:, hi * dh : (hi + 1) * dh] for hi in range(n_h)])
        wk_raw.append([wk_all[:, hi * dh : (hi + 1) * dh] for hi in range(n_h)])
        wv_raw.append([wv_all[:, hi * dh : (hi + 1) * dh] for hi in range(n_h)])
        wq_eff.append([g1 * wq_all[:, hi * dh : (hi + 1) * dh] for hi in range(n_h)])
        wk_eff.append([g1 * wk_all[:, hi * dh : (hi + 1) * dh] for hi in range(n_h)])
        wv_eff.append([g1 * wv_all[:, hi * dh : (hi + 1) * dh] for hi in range(n_h)])

    # Random orthogonal-Gaussian null baseline (matching nabi_comm_map.py)
    rng = np.random.default_rng(42)
    null_samples = []
    for _ in range(200):
        a = rng.standard_normal((dh, d))
        b = rng.standard_normal((d, dh))
        a /= np.linalg.norm(a, "fro")
        b /= np.linalg.norm(b, "fro")
        null_samples.append(float(np.linalg.norm(a @ b, "fro")))
    null_mean = float(np.mean(null_samples))
    null_std = float(np.std(null_samples))
    thresh_3sigma = null_mean + 3.0 * null_std

    def _scan_couplings(wq_s, wk_s, wv_s, *, compute_gram: bool = False):
        above = {"Q": 0, "K": 0, "V": 0, "any": 0}
        total = 0
        edges: dict[str, list[dict[str, Any]]] = {"Q": [], "K": [], "V": []}
        gram_rw_all = np.zeros((d, d), dtype=np.float64)

        # Stack per-layer unit-Frobenius head matrices for fast BLAS layer-to-layer matmuls
        wo_stack = [
            np.vstack([m / max(float(np.linalg.norm(m, "fro")), 1e-12) for m in row])
            for row in wo_raw
        ]  # each [d, d]
        r_stacks = {}
        for tag, bank in (("Q", wq_s), ("K", wk_s), ("V", wv_s)):
            r_stacks[tag] = [
                np.hstack([m / max(float(np.linalg.norm(m, "fro")), 1e-12) for m in row])
                for row in bank
            ]  # each [d, d]

        wo_head_w = np.zeros((n_l, n_h), dtype=np.float64)
        r_head_w = {tag: np.zeros((n_l, n_h), dtype=np.float64) for tag in ("Q", "K", "V")}

        for l1 in range(n_l):
            a_all = wo_stack[l1]  # [n_h*dh, d]
            for l2 in range(l1 + 1, n_l):
                c_mats = {}
                for tag in ("Q", "K", "V"):
                    prod = a_all @ r_stacks[tag][l2]  # [n_h*dh, n_h*dh]
                    blocks = prod.reshape(n_h, dh, n_h, dh)
                    c_mats[tag] = np.sqrt(np.sum(blocks * blocks, axis=(1, 3)))  # [n_h, n_h]
                total += n_h * n_h
                any_mask = np.zeros((n_h, n_h), dtype=bool)
                for tag in ("Q", "K", "V"):
                    cm = c_mats[tag]
                    hit = cm > thresh_3sigma
                    above[tag] += int(np.sum(hit))
                    any_mask |= hit
                    if compute_gram:
                        cm2 = cm * cm
                        wo_head_w[l1] += np.sum(cm2, axis=1)
                        r_head_w[tag][l2] += np.sum(cm2, axis=0)
                    strong = np.argwhere(cm > thresh_3sigma * 1.35)
                    for h1, h2 in strong:
                        edges[tag].append(
                            {"src": [l1, int(h1)], "dst": [l2, int(h2)], "coupling": round(float(cm[h1, h2]), 5)}
                        )
                above["any"] += int(np.sum(any_mask))

        if compute_gram:
            # Coupling-weighted reader-writer Gram matrix (matching Wang 2026 / nabi_comm_map.py)
            for l1 in range(n_l):
                for h1 in range(n_h):
                    w = wo_head_w[l1, h1]
                    if w > 0.0:
                        a = wo_stack[l1][h1 * dh : (h1 + 1) * dh, :]
                        gram_rw_all += w * (a.T @ a)
            for tag in ("Q", "K", "V"):
                for l2 in range(n_l):
                    for h2 in range(n_h):
                        w = r_head_w[tag][l2, h2]
                        if w > 0.0:
                            b = r_stacks[tag][l2][:, h2 * dh : (h2 + 1) * dh]
                            gram_rw_all += w * (b @ b.T)
            gram_rw_all = 0.5 * (gram_rw_all + gram_rw_all.T)

        top_edges = {}
        for tag in ("Q", "K", "V"):
            edges[tag].sort(key=lambda x: x["coupling"], reverse=True)
            top_edges[tag] = edges[tag][:5]
        return {
            "total_pairs": total,
            "pairs_above_3sigma_pct": {
                k: round(100.0 * v / max(total, 1), 1) for k, v in above.items()
            },
            "top_edges": top_edges,
        }, gram_rw_all

    eff_summary, gram_rw_eff = _scan_couplings(wq_eff, wk_eff, wv_eff, compute_gram=True)
    raw_summary, _ = _scan_couplings(wq_raw, wk_raw, wv_raw, compute_gram=False)

    # RW-PCA top used subspace (largest absolute eigenvalues / positive energy of coupled reader-writer)
    rw_evals, rw_evecs = np.linalg.eigh(gram_rw_eff)
    order_desc = np.argsort(rw_evals)[::-1]
    rw_evals_desc = rw_evals[order_desc]
    rw_evecs_desc = rw_evecs[:, order_desc]
    pos_rw = np.maximum(rw_evals_desc, 0.0)
    rw_total_pos = float(np.sum(pos_rw)) + 1e-12
    rw_top8_energy_pct = round(100.0 * float(np.sum(pos_rw[:8])) / rw_total_pos, 2)

    # Downstream combined Reader Gram matrix G across (src_layer+1 .. dst_layer) + ln_f * W_te
    # Accounts for GPT-2 LayerNorm gamma scaling on every reader projection.
    def _norm_gram(mat_d_by_k: np.ndarray) -> np.ndarray:
        g = mat_d_by_k @ mat_d_by_k.T
        tr = float(np.trace(g))
        return g / max(tr, 1e-12)

    g_attn_sum = np.zeros((d, d), dtype=np.float64)
    g_ffn_sum = np.zeros((d, d), dtype=np.float64)
    span_layers = list(range(src_layer + 1, dst_layer + 1))
    for li in span_layers:
        lay = model.layers[li]
        g1 = lay.ln1_w.astype(np.float64)[:, None]
        g2 = lay.ln2_w.astype(np.float64)[:, None]
        g_attn_sum += _norm_gram(g1 * lay.c_attn_w.astype(np.float64))
        g_ffn_sum += _norm_gram(g2 * lay.mlp_fc_w.astype(np.float64))

    g_attn_mean = g_attn_sum / len(span_layers)
    g_ffn_mean = g_ffn_sum / len(span_layers)
    gf = model.ln_f_w.astype(np.float64)[:, None]
    g_lm = _norm_gram(gf * model.wte.T.astype(np.float64))

    g_combined = (g_attn_mean + g_ffn_mean + g_lm) / 3.0
    g_evals, g_evecs = np.linalg.eigh(g_combined)  # ascending
    iso = 1.0 / float(d)
    below_iso = int(np.sum(g_evals < iso))

    rng_orth = np.random.default_rng(2026)
    rand_q, _ = np.linalg.qr(rng_orth.standard_normal((d, 16)))

    report = {
        "null_baseline": {
            "analytic_1_over_sqrt_d": round(1.0 / math.sqrt(float(d)), 5),
            "empirical_mean": round(null_mean, 5),
            "empirical_3sigma": round(thresh_3sigma, 5),
        },
        "coupling_ln1_scaled_effective": eff_summary,
        "coupling_raw_unscaled": raw_summary,
        "rw_pca_top8_pos_energy_pct": rw_top8_energy_pct,
        "low_reader_energy_subspace": {
            "src_layer": src_layer,
            "dst_layer": dst_layer,
            "isotropic_baseline": round(iso, 6),
            "min_eigenvalue": round(float(g_evals[0]), 6),
            "ch15_eigenvalue": round(float(g_evals[15]), 6),
            "median_eigenvalue": round(float(np.median(g_evals)), 6),
            "max_eigenvalue": round(float(g_evals[-1]), 6),
            "max_to_min_energy_ratio": round(float(g_evals[-1] / max(g_evals[0], 1e-12)), 2),
            "channels_below_isotropic": below_iso,
            "strict_zero_nullspace_dims_below_1e_9": int(np.sum(g_evals < 1e-9)),
        },
    }
    bases = {
        "rw_pca_used": rw_evecs_desc[:, :16],
        "low_reader_energy": g_evecs[:, :16],
        "high_reader_energy": g_evecs[:, -16:][:, ::-1],
        "random_orthogonal": rand_q[:, :16],
    }
    return report, bases


def evaluate_prose_and_induction(
    model: GPT2SmallNumPy,
    prose_passages: list[str],
    induction_probes: list[str],
    *,
    ablate_basis: np.ndarray | None = None,
    extra_ffn: dict[int, AddedFFNSlots] | None = None,
) -> dict[str, Any]:
    total_nll = 0.0
    total_pos = 0
    for text in prose_passages:
        ids = model.tokenizer.encode(text)
        logits, _ = model.forward(ids, ablate_basis=ablate_basis, extra_ffn=extra_ffn)
        # Next-token NLL over positions 0 .. T-2 predicting ids[1 .. T-1]
        shift_logits = logits[:-1].astype(np.float64)
        targets = np.asarray(ids[1:], dtype=np.int64)
        lse = shift_logits.max(axis=-1) + np.log(
            np.sum(np.exp(shift_logits - shift_logits.max(axis=-1, keepdims=True)), axis=-1)
        )
        nlls = lse - shift_logits[np.arange(len(targets)), targets]
        total_nll += float(np.sum(nlls))
        total_pos += len(targets)

    mean_nll = total_nll / max(total_pos, 1)
    ppl = math.exp(min(mean_nll, 50.0))

    ind_hits = 0
    ind_nll_sum = 0.0
    for probe in induction_probes:
        # e.g., "alpha beta gamma delta alpha beta gamma" -> expected next token is " delta"
        words = probe.split()
        expected_word = " " + words[3]
        expected_ids = model.tokenizer.encode(expected_word)
        exp_tid = expected_ids[0]
        ids = model.tokenizer.encode(probe)
        logits, _ = model.forward(ids, ablate_basis=ablate_basis, extra_ffn=extra_ffn)
        last = logits[-1].astype(np.float64)
        pred = int(np.argmax(last))
        if pred == exp_tid:
            ind_hits += 1
        lse = float(last.max() + np.log(np.sum(np.exp(last - last.max()))))
        ind_nll_sum += lse - float(last[exp_tid])

    return {
        "prose_positions": total_pos,
        "prose_mean_nll": round(mean_nll, 6),
        "prose_perplexity": round(ppl, 4),
        "induction_hits": ind_hits,
        "induction_total": len(induction_probes),
        "induction_acc_pct": round(100.0 * ind_hits / max(len(induction_probes), 1), 2),
        "induction_mean_nll": round(ind_nll_sum / max(len(induction_probes), 1), 4),
    }


def run_gate1_ablations(
    model: GPT2SmallNumPy,
    protocol: dict[str, Any],
    bases: dict[str, np.ndarray],
) -> dict[str, Any]:
    prose = protocol["evaluation_sets"]["prose_passages_6"]
    ind = protocol["evaluation_sets"]["induction_copy_probes_12"]
    baseline = evaluate_prose_and_induction(model, prose, ind)

    # Diagnose activation energy captured by each 2D subspace on live L6/L11 residuals
    # (explains why weight-only minimum-eigenvalue directions can still carry massive outlier activations)
    sample_resids = []
    for text in prose:
        _, aux = model.forward(model.tokenizer.encode(text), capture_layers=(6, 11))
        sample_resids.append(aux["resid_after"][6].astype(np.float64))
        sample_resids.append(aux["resid_after"][11].astype(np.float64))
    all_h = np.vstack(sample_resids)  # [N, 768]
    total_act_energy = float(np.sum(all_h * all_h)) + 1e-12
    subspace_act_energy_pct = {}
    for name in ("rw_pca_used", "high_reader_energy", "random_orthogonal", "low_reader_energy"):
        u2 = bases[name][:, :2]
        proj = all_h @ u2
        subspace_act_energy_pct[name] = round(100.0 * float(np.sum(proj * proj)) / total_act_energy, 3)

    rows = []
    for k in (2, 4, 8, 16):
        entry: dict[str, Any] = {"ablation_dims": k}
        for name in ("rw_pca_used", "high_reader_energy", "random_orthogonal", "low_reader_energy"):
            entry[name] = evaluate_prose_and_induction(model, prose, ind, ablate_basis=bases[name][:, :k])
        rows.append(entry)
    return {
        "baseline": baseline,
        "live_residual_activation_energy_pct_top2": subspace_act_energy_pct,
        "ablations": rows,
    }


# ---------------------------------------------------------------------------
# Gate 2: Unused FFN Unit Addition Equivalence & GELU Tail Leakage Curve
# ---------------------------------------------------------------------------


def run_gate2_unused_unit_equivalence(
    model: GPT2SmallNumPy,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    prompts = (
        protocol["evaluation_sets"]["general_control_prompts_16"]
        + protocol["evaluation_sets"]["hard_negative_prompts_12"]
    )
    base_logits: list[np.ndarray] = []
    t0 = time.perf_counter()
    for p in prompts:
        lg, _ = model.forward(model.tokenizer.encode(p))
        base_logits.append(lg[-1])
    base_ms = (time.perf_counter() - t0) * 1000.0

    # Zero-initialized 64 unused slots on Layer 11
    k_extra = 64
    zero_slots = {
        11: AddedFFNSlots(
            w1=np.zeros((model.d_model, k_extra), dtype=np.float32),
            b1=np.zeros((k_extra,), dtype=np.float32),
            w2=np.zeros((k_extra, model.d_model), dtype=np.float32),
        )
    }
    max_diff_zero = 0.0
    t1 = time.perf_counter()
    for p, bl in zip(prompts, base_logits):
        lg, _ = model.forward(model.tokenizer.encode(p), extra_ffn=zero_slots)
        diff = float(np.max(np.abs(lg[-1] - bl)))
        if diff > max_diff_zero:
            max_diff_zero = diff
    zero_ms = (time.perf_counter() - t1) * 1000.0

    # GELU negative tail leakage curve with unit-norm output vector w2 and zero w1
    unit_w2 = np.zeros((1, model.d_model), dtype=np.float32)
    unit_w2[0, 0] = 1.0
    sample_ids = model.tokenizer.encode(prompts[0])
    sample_base = base_logits[0]
    tail_curve = []
    for b1_val in (-1.0, -2.0, -4.0, -6.0, -8.0, -10.0, -20.0):
        slot = {
            11: AddedFFNSlots(
                w1=np.zeros((model.d_model, 1), dtype=np.float32),
                b1=np.array([b1_val], dtype=np.float32),
                w2=unit_w2,
            )
        }
        lg, aux = model.forward(sample_ids, extra_ffn=slot)
        tail_curve.append(
            {
                "b1": b1_val,
                "gelu_abs_activation": float(aux["extra_act_max"][11]),
                "max_abs_logit_diff": float(np.max(np.abs(lg[-1] - sample_base))),
            }
        )

    extra_params = k_extra * (2 * model.d_model + 1)
    return {
        "prompts_checked": len(prompts),
        "appended_slots": k_extra,
        "zero_init_max_abs_logit_diff": max_diff_zero,
        "zero_init_exact_equivalence_pass": max_diff_zero <= 1e-6,
        "added_params": extra_params,
        "added_params_pct": round(100.0 * extra_params / model.base_param_count, 4),
        "base_eval_ms": round(base_ms, 2),
        "expanded_eval_ms": round(zero_ms, 2),
        "gelu_negative_tail_leakage_curve": tail_curve,
    }


# ---------------------------------------------------------------------------
# Gate 3: Single-Layer Artificial Circuit (Naive ReLU Failure vs Sharp GELU)
# ---------------------------------------------------------------------------


def _make_gelu_target_direction(model: GPT2SmallNumPy, target_tid: int) -> np.ndarray:
    """Computes a zero-mean unit vector aligned with ln_f.weight * wte[target_tid]."""
    v = (model.ln_f_w.astype(np.float64) * model.wte[target_tid].astype(np.float64))
    v = v - np.mean(v)
    return (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float32)


def _eval_unlinked_suite(
    model: GPT2SmallNumPy,
    protocol: dict[str, Any],
    base_next_tokens: list[int],
    base_logits_list: list[np.ndarray],
    extra_ffn: dict[int, AddedFFNSlots],
) -> dict[str, Any]:
    gen_prompts = protocol["evaluation_sets"]["general_control_prompts_16"]
    hn_prompts = protocol["evaluation_sets"]["hard_negative_prompts_12"]
    all_prompts = gen_prompts + hn_prompts

    gen_matches = 0
    hn_matches = 0
    max_logit_diff_gen = 0.0
    max_logit_diff_hn = 0.0
    max_extra_act = 0.0
    mismatches = []

    for idx, (p, b_tid, b_lg) in enumerate(zip(all_prompts, base_next_tokens, base_logits_list)):
        lg, aux = model.forward(model.tokenizer.encode(p), extra_ffn=extra_ffn)
        pred = int(np.argmax(lg[-1]))
        diff = float(np.max(np.abs(lg[-1] - b_lg)))
        for v in aux["extra_act_max"].values():
            if v > max_extra_act:
                max_extra_act = v
        is_gen = idx < len(gen_prompts)
        if is_gen:
            max_logit_diff_gen = max(max_logit_diff_gen, diff)
            if pred == b_tid:
                gen_matches += 1
            else:
                mismatches.append(
                    {
                        "group": "general",
                        "prompt": p,
                        "base_tok": model.tokenizer.decode([b_tid]),
                        "linked_tok": model.tokenizer.decode([pred]),
                        "max_abs_logit_diff": round(diff, 6),
                    }
                )
        else:
            max_logit_diff_hn = max(max_logit_diff_hn, diff)
            if pred == b_tid:
                hn_matches += 1
            else:
                mismatches.append(
                    {
                        "group": "hard_negative",
                        "prompt": p,
                        "base_tok": model.tokenizer.decode([b_tid]),
                        "linked_tok": model.tokenizer.decode([pred]),
                        "max_abs_logit_diff": round(diff, 6),
                    }
                )

    prose_res = evaluate_prose_and_induction(
        model,
        protocol["evaluation_sets"]["prose_passages_6"],
        protocol["evaluation_sets"]["induction_copy_probes_12"],
        extra_ffn=extra_ffn,
    )
    return {
        "general_next_token_match": f"{gen_matches}/{len(gen_prompts)}",
        "hard_negative_next_token_match": f"{hn_matches}/{len(hn_prompts)}",
        "total_unlinked_match_pct": round(100.0 * (gen_matches + hn_matches) / len(all_prompts), 2),
        "max_abs_logit_diff_general": round(max_logit_diff_gen, 6),
        "max_abs_logit_diff_hard_negative": round(max_logit_diff_hn, 6),
        "max_abs_extra_unit_activation": round(max_extra_act, 6),
        "prose_perplexity": prose_res["prose_perplexity"],
        "induction_acc_pct": prose_res["induction_acc_pct"],
        "mismatches_preview": mismatches[:5],
    }


def run_gate3_single_layer_circuits(
    model: GPT2SmallNumPy,
    protocol: dict[str, Any],
    base_prose_ppl: float,
) -> dict[str, Any]:
    trig = protocol["evaluation_sets"]["synthetic_circuit_targets"]["single_token_skill"]["trigger"]
    target_text = protocol["evaluation_sets"]["synthetic_circuit_targets"]["single_token_skill"]["target_token_text"]
    reply_text = protocol["evaluation_sets"]["synthetic_circuit_targets"]["short_phrase_skill"]["reply_text"]

    target_tid = model.tokenizer.encode(target_text)[0]
    trig_ids = model.tokenizer.encode(trig)

    # Precompute base reference on all 28 unlinked prompts + trigger
    all_prompts = (
        protocol["evaluation_sets"]["general_control_prompts_16"]
        + protocol["evaluation_sets"]["hard_negative_prompts_12"]
    )
    base_next_tokens: list[int] = []
    base_logits_list: list[np.ndarray] = []
    for p in all_prompts:
        lg, _ = model.forward(model.tokenizer.encode(p))
        base_logits_list.append(lg[-1])
        base_next_tokens.append(int(np.argmax(lg[-1])))

    trig_base_logits, trig_base_aux = model.forward(trig_ids, capture_layers=(11,), capture_ln_f_stats=True)
    base_trig_pred = model.tokenizer.decode([int(np.argmax(trig_base_logits[-1]))])
    ln2_trig = trig_base_aux["ln2"][11][-1].astype(np.float64)
    k_unit = ln2_trig / max(float(np.linalg.norm(ln2_trig)), 1e-12)
    k_norm = float(np.linalg.norm(ln2_trig))

    # Measure maximum cosine similarity of trigger LN2 key against all 28 unlinked prompts
    max_unlinked_cos = -1.0
    worst_prompt = ""
    for p in all_prompts:
        _, aux_p = model.forward(model.tokenizer.encode(p), capture_layers=(11,))
        v = aux_p["ln2"][11][-1].astype(np.float64)
        c = float(np.dot(k_unit, v) / max(float(np.linalg.norm(v)), 1e-12))
        if c > max_unlinked_cos:
            max_unlinked_cos = c
            worst_prompt = p

    # Direction to boost target token through final ln_f
    out_dir = _make_gelu_target_direction(model, target_tid)

    # --- 3a: Naive ReLU-style porting (sharpness = 1.0, tau = 0.96, large output weight) ---
    # Demonstrates WHY naive ReLU formulas fail on tanh-GELU due to the negative dip (-0.170 at z=-0.752)!
    tau_naive = 0.96
    w1_naive = (k_unit / k_norm).astype(np.float32)[:, None]
    b1_naive = np.array([-tau_naive], dtype=np.float32)
    # At trigger, pre = 1.0 - 0.96 = +0.04, gelu(0.04) ~ 0.0206; scale w2 to push ~40 residual units
    alpha_naive = 40.0 / float(gelu_new_f32(np.array([1.0 - tau_naive], dtype=np.float32))[0])
    w2_naive = (alpha_naive * out_dir)[None, :]
    slots_naive = {11: AddedFFNSlots(w1=w1_naive, b1=b1_naive, w2=w2_naive)}

    trig_naive_lg, trig_naive_aux = model.forward(trig_ids, extra_ffn=slots_naive, capture_ln_f_stats=True)
    naive_eval = _eval_unlinked_suite(model, protocol, base_next_tokens, base_logits_list, slots_naive)

    # --- 3b: Sharpness-scaled GELU single-token skill with residual amplitude sweep ---
    # Records both insufficient amplitude (40.0, fails due to ~500-norm GPT-2 residual & ln_f)
    # and higher amplitudes (150, 400, 800) to locate exact steering threshold vs ln_f distortion.
    tau_safe = min(0.992, max(0.985, 0.5 * (1.0 + max_unlinked_cos)))
    gamma_sharp = 300.0
    w1_sharp = (gamma_sharp * k_unit / k_norm).astype(np.float32)[:, None]
    b1_sharp = np.array([-gamma_sharp * tau_safe], dtype=np.float32)
    act_at_trig = float(gelu_new_f32(np.array([gamma_sharp * (1.0 - tau_safe)], dtype=np.float32))[0])
    non_target_mask = np.ones(model.vocab_size, dtype=bool)
    non_target_mask[target_tid] = False

    amp_sweep_3b = []
    best_3b = None
    best_amp_for_phrase = 400.0
    for resid_amp in (40.0, 150.0, 400.0, 800.0):
        w2_s = ((resid_amp / act_at_trig) * out_dir)[None, :]
        slots_s = {11: AddedFFNSlots(w1=w1_sharp, b1=b1_sharp, w2=w2_s)}
        lg_s, aux_s = model.forward(trig_ids, extra_ffn=slots_s, capture_ln_f_stats=True)
        hit = int(np.argmax(lg_s[-1])) == target_tid
        rec = {
            "resid_amp": resid_amp,
            "trigger_pred_token": model.tokenizer.decode([int(np.argmax(lg_s[-1]))]),
            "trigger_hit": hit,
            "ln_f_cross_vocab_coupling_while_firing": {
                "base_ln_f_std": round(trig_base_aux["ln_f_last_std"], 4),
                "linked_ln_f_std_while_firing": round(aux_s["ln_f_last_std"], 4),
                "std_ratio_while_firing": round(
                    aux_s["ln_f_last_std"] / max(trig_base_aux["ln_f_last_std"], 1e-12), 4
                ),
                "target_logit_before": round(float(trig_base_logits[-1, target_tid]), 4),
                "target_logit_after": round(float(lg_s[-1, target_tid]), 4),
                "non_target_max_abs_logit_shift_while_firing": round(
                    float(np.max(np.abs(lg_s[-1, non_target_mask] - trig_base_logits[-1, non_target_mask]))), 4
                ),
                "non_target_mean_abs_logit_shift_while_firing": round(
                    float(np.mean(np.abs(lg_s[-1, non_target_mask] - trig_base_logits[-1, non_target_mask]))), 4
                ),
            },
        }
        if hit and best_3b is None:
            rec["unlinked_audit"] = _eval_unlinked_suite(
                model, protocol, base_next_tokens, base_logits_list, slots_s
            )
            rec["delta_prose_ppl"] = round(rec["unlinked_audit"]["prose_perplexity"] - base_prose_ppl, 4)
            best_3b = rec
            best_amp_for_phrase = resid_amp
        amp_sweep_3b.append(rec)

    if best_3b is None:
        w2_s = ((800.0 / act_at_trig) * out_dir)[None, :]
        slots_s = {11: AddedFFNSlots(w1=w1_sharp, b1=b1_sharp, w2=w2_s)}
        amp_sweep_3b[-1]["unlinked_audit"] = _eval_unlinked_suite(
            model, protocol, base_next_tokens, base_logits_list, slots_s
        )
        amp_sweep_3b[-1]["delta_prose_ppl"] = round(
            amp_sweep_3b[-1]["unlinked_audit"]["prose_perplexity"] - base_prose_ppl, 4
        )
        best_3b = amp_sweep_3b[-1]

    # --- 3c: Short multi-token phrase (" Olympus City.") via chained sharpness-scaled GELU units ---
    reply_ids = model.tokenizer.encode(reply_text)
    chain_w1_cols = []
    chain_b1_vals = []
    chain_w2_rows = []
    cur_ids = list(trig_ids)
    for step_idx, next_tid in enumerate(reply_ids):
        _, cap_aux = model.forward(cur_ids, capture_layers=(11,))
        v = cap_aux["ln2"][11][-1].astype(np.float64)
        vn = float(np.linalg.norm(v))
        vu = v / max(vn, 1e-12)
        tau_s = 0.992
        g_s = 300.0
        act_s = float(gelu_new_f32(np.array([g_s * (1.0 - tau_s)], dtype=np.float32))[0])
        dir_s = _make_gelu_target_direction(model, next_tid)
        chain_w1_cols.append((g_s * vu / vn).astype(np.float32))
        chain_b1_vals.append(np.float32(-g_s * tau_s))
        chain_w2_rows.append(((best_amp_for_phrase / act_s) * dir_s).astype(np.float32))
        cur_ids.append(next_tid)

    slots_phrase = {
        11: AddedFFNSlots(
            w1=np.stack(chain_w1_cols, axis=1),
            b1=np.array(chain_b1_vals, dtype=np.float32),
            w2=np.stack(chain_w2_rows, axis=0),
        )
    }
    phrase_gen = model.greedy_generate(trig, max_new_tokens=len(reply_ids), extra_ffn=slots_phrase)
    phrase_eval = _eval_unlinked_suite(model, protocol, base_next_tokens, base_logits_list, slots_phrase)

    # Unlink reversibility check (removing extra_ffn restores bit-exact base logits)
    unlink_lg, _ = model.forward(trig_ids, extra_ffn=None)
    unlink_max_diff = float(np.max(np.abs(unlink_lg[-1] - trig_base_logits[-1])))

    return {
        "trigger_prompt": trig,
        "base_next_token_on_trigger": base_trig_pred,
        "target_token_text": target_text,
        "max_cosine_trigger_vs_28_unlinked_L11": round(max_unlinked_cos, 6),
        "closest_unlinked_prompt_L11": worst_prompt,
        "experiment_3a_naive_relu_port_failure_case": {
            "gamma_sharp": 1.0,
            "tau": tau_naive,
            "trigger_pred_token": model.tokenizer.decode([int(np.argmax(trig_naive_lg[-1]))]),
            "trigger_hit": int(np.argmax(trig_naive_lg[-1])) == target_tid,
            "unlinked_audit": naive_eval,
            "delta_prose_ppl": round(naive_eval["prose_perplexity"] - base_prose_ppl, 4),
        },
        "experiment_3b_sharp_gelu_single_token": {
            "gamma_sharp": gamma_sharp,
            "tau": round(tau_safe, 6),
            "added_units": 1,
            "added_params": 2 * model.d_model + 1,
            "amplitude_sweep": amp_sweep_3b,
            "selected_resid_amp": best_3b["resid_amp"],
            "trigger_pred_token": best_3b["trigger_pred_token"],
            "trigger_hit": best_3b["trigger_hit"],
            "unlinked_audit": best_3b["unlinked_audit"],
            "delta_prose_ppl": best_3b["delta_prose_ppl"],
            "ln_f_cross_vocab_coupling_while_firing": best_3b["ln_f_cross_vocab_coupling_while_firing"],
        },
        "experiment_3c_sharp_gelu_short_phrase": {
            "expected_reply": reply_text,
            "reply_token_count": len(reply_ids),
            "resid_amp_used": best_amp_for_phrase,
            "added_units": len(reply_ids),
            "added_params": len(reply_ids) * (2 * model.d_model + 1),
            "generated_text": phrase_gen["generated_text"],
            "exact_match": phrase_gen["generated_text"] == reply_text,
            "unlinked_audit": phrase_eval,
            "delta_prose_ppl": round(phrase_eval["prose_perplexity"] - base_prose_ppl, 4),
        },
        "unlink_reversibility_max_abs_logit_diff": unlink_max_diff,
    }


# ---------------------------------------------------------------------------
# Gate 4: Cross-Layer Pipeline (Layer 6 Detector -> Low-Energy Bus -> Layer 11)
# ---------------------------------------------------------------------------


def run_gate4_cross_layer_pipeline(
    model: GPT2SmallNumPy,
    protocol: dict[str, Any],
    low_energy_basis: np.ndarray,
    base_prose_ppl: float,
) -> dict[str, Any]:
    trig = protocol["evaluation_sets"]["synthetic_circuit_targets"]["pipeline_skill"]["trigger"]
    target_text = protocol["evaluation_sets"]["synthetic_circuit_targets"]["pipeline_skill"]["target_token_text"]
    target_tid = model.tokenizer.encode(target_text)[0]
    trig_ids = model.tokenizer.encode(trig)

    all_prompts = (
        protocol["evaluation_sets"]["general_control_prompts_16"]
        + protocol["evaluation_sets"]["hard_negative_prompts_12"]
    )
    base_next_tokens: list[int] = []
    base_logits_list: list[np.ndarray] = []
    max_unlinked_cos_l6 = -1.0
    _, trig_aux0 = model.forward(trig_ids, capture_layers=(6, 11))
    v6 = trig_aux0["ln2"][6][-1].astype(np.float64)
    v6_norm = float(np.linalg.norm(v6))
    v6_u = v6 / max(v6_norm, 1e-12)

    for p in all_prompts:
        lg, aux_p = model.forward(model.tokenizer.encode(p), capture_layers=(6,))
        base_logits_list.append(lg[-1])
        base_next_tokens.append(int(np.argmax(lg[-1])))
        vp = aux_p["ln2"][6][-1].astype(np.float64)
        c = float(np.dot(v6_u, vp) / max(float(np.linalg.norm(vp)), 1e-12))
        if c > max_unlinked_cos_l6:
            max_unlinked_cos_l6 = c

    # Layer 6 sharpness-scaled GELU detector writing along the lowest-reader-energy basis vector e0
    bus_e0 = low_energy_basis[:, 0].astype(np.float32)
    bus_e0 = bus_e0 / np.linalg.norm(bus_e0)
    tau6 = min(0.992, max(0.985, 0.5 * (1.0 + max_unlinked_cos_l6)))
    gamma6 = 300.0
    act6 = float(gelu_new_f32(np.array([gamma6 * (1.0 - tau6)], dtype=np.float32))[0])
    bus_amp = 80.0
    # Sweep bus amplitudes to record both failure at insufficient amplitude and threshold where L6->L11 separates
    sweep_reports = []
    chosen_report = None
    for bus_amp in (80.0, 250.0, 600.0):
        det_slot = AddedFFNSlots(
            w1=(gamma6 * v6_u / v6_norm).astype(np.float32)[:, None],
            b1=np.array([-gamma6 * tau6], dtype=np.float32),
            w2=((bus_amp / act6) * bus_e0)[None, :],
        )

        _, aux_base = model.forward(trig_ids, capture_layers=(6, 11))
        _, aux_det = model.forward(trig_ids, extra_ffn={6: det_slot}, capture_layers=(6, 11))
        delta_l6 = (aux_det["resid_after"][6][-1] - aux_base["resid_after"][6][-1]).astype(np.float64)
        base_l6_norm = float(np.linalg.norm(aux_base["resid_after"][6][-1].astype(np.float64)))
        delta_l11_ln2 = (aux_det["ln2"][11][-1] - aux_base["ln2"][11][-1]).astype(np.float64)
        e0_l11_expected = model.layers[11].ln2_w.astype(np.float64) * bus_e0.astype(np.float64)
        e0_l11_expected /= max(float(np.linalg.norm(e0_l11_expected)), 1e-12)
        bus_survival_cos = float(
            np.dot(delta_l11_ln2, e0_l11_expected) / max(float(np.linalg.norm(delta_l11_ln2)), 1e-12)
        )

        ln2_with_det = aux_det["ln2"][11][-1].astype(np.float64)
        ln2_no_det = aux_base["ln2"][11][-1].astype(np.float64)
        cos_with_vs_without = float(
            np.dot(ln2_with_det, ln2_no_det)
            / max(float(np.linalg.norm(ln2_with_det)) * float(np.linalg.norm(ln2_no_det)), 1e-12)
        )

        d_norm = float(np.linalg.norm(delta_l11_ln2))
        d_unit = delta_l11_ln2 / max(d_norm, 1e-12)
        proj_with = float(np.dot(d_unit, ln2_with_det))
        proj_without = float(np.dot(d_unit, ln2_no_det))
        max_unlinked_proj = proj_without
        for p in all_prompts:
            _, ap = model.forward(model.tokenizer.encode(p), extra_ffn={6: det_slot}, capture_layers=(11,))
            pv = float(np.dot(d_unit, ap["ln2"][11][-1].astype(np.float64)))
            if pv > max_unlinked_proj:
                max_unlinked_proj = pv

        sep_gap = proj_with - max_unlinked_proj
        entry: dict[str, Any] = {
            "bus_amp": bus_amp,
            "base_l6_resid_norm": round(base_l6_norm, 4),
            "bus_delta_l6_l2_norm": round(float(np.linalg.norm(delta_l6)), 4),
            "bus_survival_cos_L6_to_L11_ln2": round(bus_survival_cos, 5),
            "ln2_L11_cos_with_vs_without_L6_detector": round(cos_with_vs_without, 5),
            "consumer_proj_with_L6": round(proj_with, 4),
            "consumer_proj_without_L6": round(proj_without, 4),
            "consumer_max_unlinked_proj": round(max_unlinked_proj, 4),
            "separation_gap": round(sep_gap, 4),
            "separated": sep_gap > 0.05,
        }

        if sep_gap > 0.05:
            mid_thresh = max_unlinked_proj + 0.5 * sep_gap
            half_gap = 0.5 * sep_gap
            gamma11 = 14.0 / half_gap
            act11 = float(gelu_new_f32(np.array([gamma11 * (proj_with - mid_thresh)], dtype=np.float32))[0])
            out_dir = _make_gelu_target_direction(model, target_tid)
            gen_slot = AddedFFNSlots(
                w1=(gamma11 * d_unit).astype(np.float32)[:, None],
                b1=np.array([-gamma11 * mid_thresh], dtype=np.float32),
                w2=((45.0 / act11) * out_dir)[None, :],
            )
            pipe_slots = {6: det_slot, 11: gen_slot}
            lg_full, aux_full = model.forward(trig_ids, extra_ffn=pipe_slots, capture_ln_f_stats=True)
            lg_ablated, aux_ablated = model.forward(trig_ids, extra_ffn={11: gen_slot}, capture_ln_f_stats=True)
            lg_base, _ = model.forward(trig_ids)
            pipe_eval = _eval_unlinked_suite(model, protocol, base_next_tokens, base_logits_list, pipe_slots)
            entry.update(
                {
                    "full_pipeline_pred_token": model.tokenizer.decode([int(np.argmax(lg_full[-1]))]),
                    "full_pipeline_hit": int(np.argmax(lg_full[-1])) == target_tid,
                    "causal_ablation_without_L6_pred_token": model.tokenizer.decode([int(np.argmax(lg_ablated[-1]))]),
                    "causal_ablation_reverts_to_base": int(np.argmax(lg_ablated[-1])) == int(np.argmax(lg_base[-1])),
                    "causal_ablation_L11_max_act": round(float(aux_ablated["extra_act_max"].get(11, 0.0)), 8),
                    "causal_ablation_max_abs_logit_diff_vs_base": round(
                        float(np.max(np.abs(lg_ablated[-1] - lg_base[-1]))), 8
                    ),
                    "unlinked_audit": pipe_eval,
                    "delta_prose_ppl": round(pipe_eval["prose_perplexity"] - base_prose_ppl, 4),
                }
            )
            if chosen_report is None:
                chosen_report = entry
        else:
            entry.update(
                {
                    "full_pipeline_hit": False,
                    "causal_ablation_reverts_to_base": None,
                    "failure_reason": "L6 bus signal did not linearly separate above max unlinked L11 LN2 projection at this amplitude.",
                }
            )
        sweep_reports.append(entry)

    best = chosen_report if chosen_report is not None else sweep_reports[-1]
    return {
        "detector_layer": 6,
        "generator_layer": 11,
        "added_units_total": 2,
        "added_params_total": 2 * (2 * model.d_model + 1),
        "max_cosine_trigger_vs_28_unlinked_L6": round(max_unlinked_cos_l6, 6),
        "amplitude_sweep": sweep_reports,
        "full_pipeline_hit": best["full_pipeline_hit"],
        "causal_ablation_reverts_to_base": best["causal_ablation_reverts_to_base"],
    }


# ---------------------------------------------------------------------------
# Main Audit Driver
# ---------------------------------------------------------------------------


def run_full_gpt2_audit(
    model_dir: Path = DEFAULT_GPT2_DIR,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    out_json: Path = DEFAULT_OUTPUT_JSON,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    source_rev_path = model_dir / "source_revision.json"
    source_rev = json.loads(source_rev_path.read_text(encoding="utf-8")) if source_rev_path.exists() else {}

    model = GPT2SmallNumPy(model_dir)

    # Sanity check base GPT-2 forward on 4 canonical English prompts
    sanity_prompts = [
        "The capital of France is",
        "The quick brown fox jumps over the lazy",
        "Two plus two equals",
        "alpha beta gamma delta alpha beta gamma",
    ]
    sanity_checks = []
    for p in sanity_prompts:
        lg, _ = model.forward(model.tokenizer.encode(p))
        top1 = int(np.argmax(lg[-1]))
        sanity_checks.append({"prompt": p, "top1_next_token": model.tokenizer.decode([top1])})

    arch_audit = audit_architecture_differences(model)
    geom_report, bases = compute_gpt2_weight_geometry(model, src_layer=6, dst_layer=11)
    gate1_ablations = run_gate1_ablations(model, protocol, bases)
    gate2 = run_gate2_unused_unit_equivalence(model, protocol)
    base_ppl = gate1_ablations["baseline"]["prose_perplexity"]
    gate3 = run_gate3_single_layer_circuits(model, protocol, base_ppl)
    gate4 = run_gate4_cross_layer_pipeline(model, protocol, bases["low_reader_energy"], base_ppl)

    result = {
        "schema": "nerune-gpt2-third-party-audit-v1",
        "source_revision": source_rev,
        "protocol_file": str(protocol_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "base_weights_read_only_verified": all(not arr.flags.writeable for arr in model.tensors.values()),
        "sanity_checks": sanity_checks,
        "architecture_audit": arch_audit,
        "gate1_weight_geometry": geom_report,
        "gate1_causal_subspace_ablation": gate1_ablations,
        "gate2_unused_unit_equivalence": gate2,
        "gate3_single_layer_circuits": gate3,
        "gate4_cross_layer_pipeline": gate4,
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_full_gpt2_audit()
    print(json.dumps({
        "revision": res["source_revision"].get("revision"),
        "base_weights_read_only": res["base_weights_read_only_verified"],
        "sanity_checks": res["sanity_checks"],
        "gate1_low_energy_dims": res["gate1_weight_geometry"]["low_reader_energy_subspace"]["channels_below_isotropic"],
        "gate1_baseline_ppl": res["gate1_causal_subspace_ablation"]["baseline"]["prose_perplexity"],
        "gate2_zero_diff": res["gate2_unused_unit_equivalence"]["zero_init_max_abs_logit_diff"],
        "gate3a_naive_unlinked_match": res["gate3_single_layer_circuits"]["experiment_3a_naive_relu_port_failure_case"]["unlinked_audit"]["total_unlinked_match_pct"],
        "gate3b_sharp_hit": res["gate3_single_layer_circuits"]["experiment_3b_sharp_gelu_single_token"]["trigger_hit"],
        "gate3b_sharp_unlinked_match": res["gate3_single_layer_circuits"]["experiment_3b_sharp_gelu_single_token"]["unlinked_audit"]["total_unlinked_match_pct"],
        "gate3c_phrase_exact": res["gate3_single_layer_circuits"]["experiment_3c_sharp_gelu_short_phrase"]["exact_match"],
        "gate4_pipe_hit": res["gate4_cross_layer_pipeline"]["full_pipeline_hit"],
        "gate4_ablation_reverts": res["gate4_cross_layer_pipeline"]["causal_ablation_reverts_to_base"],
        "elapsed_s": res["total_elapsed_seconds"],
    }, indent=2, ensure_ascii=False))
