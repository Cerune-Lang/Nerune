"""Read-only target adapters unifying Nerune 89M and GPT-2 Small under Common Model Semantic IR.

Enforces:
  - Base weight arrays are strictly marked read-only (`arr.setflags(write=False)`).
  - Appended FFN circuits are evaluated additively without mutating base tensors.
  - Supports counterfactual activation-patching interchange interventions (`override_extra_delta`).
  - Exposes exact S0 TargetModelProfile and S0/S1 computation graph reconstruction.
"""

from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from bundle_runtime import FastF32CausalLM, open_bundle_dir
from common_semantic_ir import (
    COMMON_IR_SCHEMA_V1,
    SemanticsLayer,
    TOOL_VERSION,
    sign_common_ir_document,
)
from gpt2_third_party_audit import (
    AddedFFNSlots,
    GPT2SmallNumPy,
    gelu_new_f32,
    layer_norm_f32,
)


def _sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _prose_ppl_from_adapter(
    adapter: "CausalLMTargetAdapter",
    passages: list[str],
    extra_ffn: dict[int, AddedFFNSlots] | None = None,
) -> dict[str, Any]:
    total_nll = 0.0
    total_pos = 0
    for text in passages:
        ids = adapter.encode(text)
        if len(ids) < 2:
            continue
        logits, _ = adapter.forward_extended(ids, extra_ffn=extra_ffn)
        pred = logits[:-1].astype(np.float64)
        targets = np.asarray(ids[1:], dtype=np.int64)
        pred = pred - np.max(pred, axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(pred), axis=-1))
        nll = -(pred[np.arange(len(targets)), targets] - lse)
        total_nll += float(np.sum(nll))
        total_pos += int(len(targets))
    ppl = float(math.exp(total_nll / max(total_pos, 1)))
    return {"ppl": ppl, "positions": total_pos}


class CausalLMTargetAdapter(ABC):
    """Common read-only interface for heterogeneous Causal Transformer models."""

    model_id: str
    model_family: str
    n_layers: int
    d_model: int
    n_heads: int
    d_head: int
    d_ff: int
    vocab_size: int
    max_seq_len: int
    eps: float
    weights_sha256: str
    activation_kind: str
    eos_id: int | None = None

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    @abstractmethod
    def encode_continuation(self, text: str) -> list[int]:
        raise NotImplementedError

    @abstractmethod
    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError

    @abstractmethod
    def verify_base_weights_read_only(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def base_param_count(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def unembed_vector(self, token_id: int) -> np.ndarray:
        """Returns the unembedding column vector `[d_model]` for `token_id`."""
        raise NotImplementedError

    @abstractmethod
    def forward_extended(
        self,
        token_ids: list[int],
        *,
        extra_ffn: dict[int, AddedFFNSlots] | None = None,
        override_extra_delta: dict[int, np.ndarray] | None = None,
        capture_layers: tuple[int, ...] = (),
        capture_ln_f_stats: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def compute_reader_gram_and_bus(
        self,
        probe_prompts: list[str],
        layer_from: int = 6,
        k_low: int = 2,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def build_target_profile(self, probe_prompts: list[str]) -> tuple[dict[str, Any], str]:
        raise NotImplementedError

    @abstractmethod
    def reconstruct_computation_graph(self) -> tuple[dict[str, Any], str]:
        raise NotImplementedError

    def eval_prose_ppl(
        self,
        passages: list[str],
        extra_ffn: dict[int, AddedFFNSlots] | None = None,
    ) -> dict[str, Any]:
        return _prose_ppl_from_adapter(self, passages, extra_ffn=extra_ffn)

    def greedy_generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 6,
        extra_ffn: dict[int, AddedFFNSlots] | None = None,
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


class Nerune89MTargetAdapter(CausalLMTargetAdapter):
    """Read-only adapter for Nerune 89M (`nerune-tiny-chat-bundle-v1`, ReLU, no affine/final LN)."""

    def __init__(self, bundle_path: Path, model_id: str = "Nerune-89M-JA-Multi-Turn-v0.1.0") -> None:
        self.bundle_path = Path(bundle_path)
        self.model_id = model_id
        self.model_family = "nerune_causal_transformer_relu"
        self.activation_kind = "relu"

        with open_bundle_dir(self.bundle_path) as bdir:
            self.manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
            self.engine = FastF32CausalLM(bdir)
            self.weights_sha256 = str(self.manifest["weights_sha256"])
            self.tokenizer_digest_sha256 = str(self.manifest["tokenizer_digest_sha256"])

        self.n_layers = self.engine.n_layers
        self.d_model = self.engine.d_model
        self.n_heads = self.engine.n_heads
        self.d_head = self.engine.d_head
        self.d_ff = self.engine.d_ff
        self.vocab_size = self.engine.vocab_size
        self.max_seq_len = self.engine.seq_len
        self.eps = float(self.engine.eps)
        self.eos_id = 2

        # Enforce strict read-only base weights + precompute BLAS 2D views for fast CPU matmul
        self._base_arrays: list[np.ndarray] = [
            self.engine.tok_emb,
            self.engine.pos_emb,
            self.engine.w_lm,
            self.engine.b_lm,
        ]
        self._wq_2d: list[np.ndarray] = []
        self._wk_2d: list[np.ndarray] = []
        self._wv_2d: list[np.ndarray] = []
        self._wo_2d: list[np.ndarray] = []
        for lay in self.engine.layers:
            self._base_arrays.extend(
                [lay.w_q, lay.w_k, lay.w_v, lay.w_o, lay.w_1, lay.b_1, lay.w_2, lay.b_2]
            )
            # lay.w_q: [H, d, d_h] -> [d, H * d_h]; lay.w_o: [H, d_h, d] -> [H * d_h, d]
            wq = np.ascontiguousarray(lay.w_q.transpose(1, 0, 2).reshape(self.d_model, self.d_model))
            wk = np.ascontiguousarray(lay.w_k.transpose(1, 0, 2).reshape(self.d_model, self.d_model))
            wv = np.ascontiguousarray(lay.w_v.transpose(1, 0, 2).reshape(self.d_model, self.d_model))
            wo = np.ascontiguousarray(lay.w_o.reshape(self.d_model, self.d_model))
            for m in (wq, wk, wv, wo):
                m.setflags(write=False)
            self._wq_2d.append(wq)
            self._wk_2d.append(wk)
            self._wv_2d.append(wv)
            self._wo_2d.append(wo)
        for arr in self._base_arrays:
            arr.setflags(write=False)
        self._base_cache: dict[tuple[Any, ...], tuple[np.ndarray, dict[str, Any]]] = {}

    def encode(self, text: str) -> list[int]:
        return self.engine.tokenizer.encode(text, add_bos=True, add_eos=False)

    def encode_continuation(self, text: str) -> list[int]:
        return self.engine.tokenizer.encode(text, add_bos=False, add_eos=False)

    def decode(self, ids: list[int]) -> str:
        try:
            return self.engine.tokenizer.decode(ids)
        except Exception:
            # Partial UTF-8 byte token (e.g., single subword of a multi-byte kanji)
            raw = bytearray()
            for tid in ids:
                if tid in (0, 1, 2):
                    continue
                if 0 <= int(tid) < len(self.engine.tokenizer._id_to_bytes):
                    raw.extend(self.engine.tokenizer._id_to_bytes[int(tid)])
            return bytes(raw).decode("utf-8", errors="replace")

    def verify_base_weights_read_only(self) -> bool:
        return all(not arr.flags.writeable for arr in self._base_arrays)

    def base_param_count(self) -> int:
        return int(sum(arr.size for arr in self._base_arrays))

    def unembed_vector(self, token_id: int) -> np.ndarray:
        return np.array(self.engine.w_lm[:, int(token_id)], dtype=np.float32, copy=True)

    def forward_extended(
        self,
        token_ids: list[int],
        *,
        extra_ffn: dict[int, AddedFFNSlots] | None = None,
        override_extra_delta: dict[int, np.ndarray] | None = None,
        capture_layers: tuple[int, ...] = (),
        capture_ln_f_stats: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        t = len(token_ids)
        if t < 1 or t > self.max_seq_len:
            raise ValueError(f"Prompt length {t} out of bounds [1, {self.max_seq_len}]")

        cache_key = None
        if extra_ffn is None and override_extra_delta is None:
            cache_key = (tuple(token_ids), tuple(capture_layers), bool(capture_ln_f_stats))
            if cache_key in self._base_cache:
                return self._base_cache[cache_key]

        h = (self.engine.tok_emb[token_ids] + self.engine.pos_emb[:t]).astype(np.float32, copy=True)
        causal_mask = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
        eps32 = np.float32(self.eps)
        scale32 = self.engine.scale

        aux: dict[str, Any] = {
            "ln2": {},
            "resid_after": {},
            "extra_act_max": {},
            "extra_delta_last": {},
        }

        for li, lay in enumerate(self.engine.layers):
            ln1 = self.engine._ln(h, eps32)
            q = (ln1 @ self._wq_2d[li]).reshape(t, self.n_heads, self.d_head).transpose(1, 0, 2)
            k = (ln1 @ self._wk_2d[li]).reshape(t, self.n_heads, self.d_head).transpose(1, 0, 2)
            v = (ln1 @ self._wv_2d[li]).reshape(t, self.n_heads, self.d_head).transpose(1, 0, 2)
            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale32 + causal_mask
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            exps = np.exp(scores)
            weights = exps / np.sum(exps, axis=-1, keepdims=True)
            ctx = np.matmul(weights, v).transpose(1, 0, 2).reshape(t, self.d_model)
            h1 = h + (ctx @ self._wo_2d[li])

            ln2 = self.engine._ln(h1, eps32)
            if li in capture_layers:
                aux["ln2"][li] = ln2.copy()

            ff = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
            ff_out = ff @ lay.w_2 + lay.b_2

            if override_extra_delta and li in override_extra_delta:
                delta_last = override_extra_delta[li].astype(np.float32)
                ff_out = ff_out.copy()
                ff_out[-1] = ff_out[-1] + delta_last
                aux["extra_delta_last"][li] = delta_last.copy()
                aux["extra_act_max"][li] = float(np.max(np.abs(delta_last)))
            elif extra_ffn and li in extra_ffn:
                slots = extra_ffn[li]
                ex_pre = ln2 @ slots.w1 + slots.b1
                ex_act = np.maximum(ex_pre, np.float32(0.0))
                ex_delta = ex_act @ slots.w2
                aux["extra_act_max"][li] = float(np.max(np.abs(ex_act)))
                aux["extra_delta_last"][li] = ex_delta[-1].copy()
                ff_out = ff_out + ex_delta

            h = h1 + ff_out
            if li in capture_layers:
                aux["resid_after"][li] = h.copy()

        if capture_ln_f_stats:
            last = h[-1]
            mu = float(np.mean(last))
            sigma = float(np.sqrt(np.mean((last - mu) ** 2) + self.eps))
            aux["final_resid_last_mean"] = mu
            aux["final_resid_last_std"] = sigma
            aux["final_resid_last_norm"] = float(np.linalg.norm(last))

        logits = (h @ self.engine.w_lm + self.engine.b_lm).astype(np.float32)
        if cache_key is not None:
            self._base_cache[cache_key] = (logits, aux)
        return logits, aux

    def compute_reader_gram_and_bus(
        self,
        probe_prompts: list[str],
        layer_from: int = 6,
        k_low: int = 2,
    ) -> dict[str, Any]:
        d = self.d_model
        gram = np.zeros((d, d), dtype=np.float64)
        for li in range(layer_from + 1, self.n_layers):
            lay = self.engine.layers[li]
            for mat in (lay.w_q, lay.w_k, lay.w_v):
                m2 = mat.transpose(1, 0, 2).reshape(d, -1).astype(np.float64)
                gram += m2 @ m2.T
            w1 = lay.w_1.astype(np.float64)
            gram += w1 @ w1.T
        wlm = self.engine.w_lm.astype(np.float64)
        gram += wlm @ wlm.T
        gram = 0.5 * (gram + gram.T)
        evals, evecs = np.linalg.eigh(gram)
        low_basis = evecs[:, :k_low].astype(np.float32)

        # Measure live activation energy on probe prompts & L6->L11 bus survival cosine
        tot_e = 0.0
        low_e = 0.0
        for p in probe_prompts:
            ids = self.encode(p)
            _, aux = self.forward_extended(ids, capture_layers=(layer_from, self.n_layers - 1))
            for li in (layer_from, self.n_layers - 1):
                h = aux["resid_after"][li].astype(np.float64)
                tot_e += float(np.sum(h * h))
                proj = h @ low_basis.astype(np.float64)
                low_e += float(np.sum(proj * proj))

        # Bus survival cosine test on first probe prompt
        e0 = low_basis[:, 0]
        p0_ids = self.encode(probe_prompts[0])
        _, aux_base = self.forward_extended(p0_ids, capture_layers=(self.n_layers - 1,))
        h_last_base = aux_base["resid_after"][self.n_layers - 1][-1].astype(np.float64)
        _, aux_push = self.forward_extended(
            p0_ids,
            override_extra_delta={layer_from: (e0 * np.float32(25.0))},
            capture_layers=(self.n_layers - 1,),
        )
        h_last_push = aux_push["resid_after"][self.n_layers - 1][-1].astype(np.float64)
        delta_l11 = h_last_push - h_last_base
        dn = float(np.linalg.norm(delta_l11))
        surv_cos = float(np.dot(delta_l11, e0.astype(np.float64)) / max(dn, 1e-12))

        ratio = float(low_e / max(tot_e, 1e-12))
        return {
            "layer_from": layer_from,
            "k_low": k_low,
            "gram_min_eig": float(evals[0]),
            "gram_max_eig": float(evals[-1]),
            "gram_cond_ratio": float(evals[-1] / max(evals[0], 1e-12)),
            "low_basis": low_basis,
            "low_k_activation_energy_ratio": ratio,
            "bus_survival_cosine_l6_to_l11": surv_cos,
            "weight_only_low_energy_safe": bool(ratio < 0.05 and surv_cos >= 0.70),
        }

    def build_target_profile(self, probe_prompts: list[str]) -> tuple[dict[str, Any], str]:
        geom = self.compute_reader_gram_and_bus(probe_prompts, layer_from=6, k_low=2)
        reserved_idx = self.manifest["model_config"].get("reserved_dead_ffn_idx")
        has_reserved = reserved_idx is not None
        doc: dict[str, Any] = {
            "schema": COMMON_IR_SCHEMA_V1,
            "artifact_kind": "target_model_profile",
            "semantics_layer": SemanticsLayer.S0_OPERATIONAL.value,
            "model_id": self.model_id,
            "model_family": self.model_family,
            "revision_or_digest": self.weights_sha256,
            "weights_sha256": self.weights_sha256,
            "base_param_count": self.base_param_count(),
            "execution_contract": {
                "precision": "ieee754_binary32",
                "accumulation_order": "blas_matmul_f32",
                "read_only_base_weights": self.verify_base_weights_read_only(),
                "kv_cache_supported": True,
            },
            "architecture": {
                "n_layers": self.n_layers,
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "d_head": self.d_head,
                "d_ff": self.d_ff,
                "max_seq_len": self.max_seq_len,
                "weight_layout": "split_qkv_row_major",
                "reserved_dead_ffn_slots": 1 if has_reserved else 0,
            },
            "norm_profile": {
                "block_norm_kind": "parameterless_layernorm",
                "final_norm_kind": "none",
                "eps": self.eps,
                "final_norm_couples_vocab_logits": False,
                "ln_f_weight_min": None,
                "ln_f_weight_max": None,
                "ln2_weight_min": None,
                "ln2_weight_max": None,
            },
            "bias_profile": {
                "attn_qkv_bias": False,
                "attn_out_bias": False,
                "ffn_up_bias": True,
                "ffn_down_bias": True,
                "lm_head_bias": True,
                "tied_embeddings": bool(self.manifest["model_config"].get("tie_weights", True)),
            },
            "activation_profile": {
                "kind": "relu",
                "strict_zero_for_nonpositive_real": True,
                "negative_min_value": 0.0,
                "f32_zero_cutoff_z": 0.0,
                "requires_sharpness_scaling": False,
            },
            "tokenizer_profile": {
                "kind": "deterministic_bpe",
                "vocab_size": self.vocab_size,
                "adds_bos_by_default": True,
                "bos_id": 1,
                "eos_id": 2,
                "pad_id": 0,
            },
            "residual_geometry_audit": {
                "layer_from": geom["layer_from"],
                "k_low": geom["k_low"],
                "gram_cond_ratio": geom["gram_cond_ratio"],
                "low_k_activation_energy_ratio": geom["low_k_activation_energy_ratio"],
                "bus_survival_cosine_l6_to_l11": geom["bus_survival_cosine_l6_to_l11"],
                "weight_only_low_energy_safe": geom["weight_only_low_energy_safe"],
            },
            "content_digest_sha256": "",
        }
        return sign_common_ir_document(doc)

    def reconstruct_computation_graph(self) -> tuple[dict[str, Any], str]:
        blocks: list[dict[str, Any]] = []
        for li, lay in enumerate(self.engine.layers):
            blocks.append(
                {
                    "layer_idx": li,
                    "ops": [
                        {"op": "parameterless_layernorm", "eps": self.eps, "out_shape": ["T", self.d_model]},
                        {
                            "op": "multi_head_causal_attention",
                            "n_heads": self.n_heads,
                            "d_head": self.d_head,
                            "weight_layout": "split_qkv",
                            "has_bias": False,
                            "out_shape": ["T", self.d_model],
                        },
                        {"op": "residual_add", "out_shape": ["T", self.d_model]},
                        {"op": "parameterless_layernorm", "eps": self.eps, "out_shape": ["T", self.d_model]},
                        {
                            "op": "ffn_block",
                            "d_ff": int(lay.w_1.shape[1]),
                            "activation": "relu",
                            "has_up_bias": True,
                            "has_down_bias": True,
                            "out_shape": ["T", self.d_model],
                        },
                        {"op": "residual_add", "out_shape": ["T", self.d_model]},
                    ],
                }
            )
        doc: dict[str, Any] = {
            "schema": COMMON_IR_SCHEMA_V1,
            "artifact_kind": "reverse_computation_graph",
            "semantics_layer": SemanticsLayer.S0_OPERATIONAL.value,
            "bidirectionality_level": "B1_computation_graph_reconstruction",
            "claims_high_level_s2_semantics": False,
            "model_id": self.model_id,
            "external_weights_sha256": self.weights_sha256,
            "input_contract": {"kind": "token_ids", "adds_bos_by_default": True, "max_seq_len": self.max_seq_len},
            "embedding": {"tok_emb_shape": [self.vocab_size, self.d_model], "pos_emb_shape": [self.max_seq_len, self.d_model]},
            "blocks": blocks,
            "final_norm": {"kind": "none"},
            "unembedding": {"shape": [self.d_model, self.vocab_size], "has_bias": True, "tied": True},
            "symmetry_quotient_note": (
                "Reconstructs exact S0 computation graph and external tensor bindings; "
                "raw weights remain subject to S_H permutation, R+ scaling, and GL(d_h) QK/OV gauge symmetries."
            ),
            "content_digest_sha256": "",
        }
        return sign_common_ir_document(doc)


class GPT2SmallTargetAdapter(CausalLMTargetAdapter):
    """Read-only adapter for openai-community/gpt2 (gelu_new, affine LN, final ln_f, Conv1D)."""

    def __init__(self, model_dir: Path, model_id: str = "openai-community/gpt2") -> None:
        self.model_dir = Path(model_dir)
        self.model_id = model_id
        self.model_family = "gpt2_causal_transformer_gelu_new"
        self.activation_kind = "gelu_new"
        self.engine = GPT2SmallNumPy(self.model_dir)

        rev_path = self.model_dir / "source_revision.json"
        if rev_path.exists():
            rev_info = json.loads(rev_path.read_text(encoding="utf-8"))
            self.revision = str(rev_info.get("revision", "unknown"))
        else:
            self.revision = "unknown"
        self.weights_sha256 = _sha256_file(self.model_dir / "model.safetensors")

        self.n_layers = self.engine.n_layers
        self.d_model = self.engine.d_model
        self.n_heads = self.engine.n_heads
        self.d_head = self.engine.d_head
        self.d_ff = self.engine.d_ff
        self.vocab_size = self.engine.vocab_size
        self.max_seq_len = int(self.engine.config.get("n_positions", 1024))
        self.eps = self.engine.eps
        self.eos_id = int(self.engine.tokenizer.eos_id)
        self._base_cache: dict[tuple[Any, ...], tuple[np.ndarray, dict[str, Any]]] = {}

    def encode(self, text: str) -> list[int]:
        return self.engine.tokenizer.encode(text)

    def encode_continuation(self, text: str) -> list[int]:
        return self.engine.tokenizer.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.engine.tokenizer.decode(ids)

    def verify_base_weights_read_only(self) -> bool:
        return all(not arr.flags.writeable for arr in self.engine.tensors.values())

    def base_param_count(self) -> int:
        return self.engine.base_param_count

    def unembed_vector(self, token_id: int) -> np.ndarray:
        return np.array(self.engine.wte[int(token_id)], dtype=np.float32, copy=True)

    def forward_extended(
        self,
        token_ids: list[int],
        *,
        extra_ffn: dict[int, AddedFFNSlots] | None = None,
        override_extra_delta: dict[int, np.ndarray] | None = None,
        capture_layers: tuple[int, ...] = (),
        capture_ln_f_stats: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        t = len(token_ids)
        cache_key = None
        if extra_ffn is None and override_extra_delta is None:
            cache_key = (tuple(token_ids), tuple(capture_layers), bool(capture_ln_f_stats))
            if cache_key in self._base_cache:
                return self._base_cache[cache_key]
        ids = np.asarray(token_ids, dtype=np.int64)
        h = (self.engine.wte[ids] + self.engine.wpe[:t]).astype(np.float32, copy=True)
        mask = np.triu(np.full((t, t), np.float32(-1e9), dtype=np.float32), k=1)
        inv_sqrt_dh = np.float32(1.0 / math.sqrt(float(self.d_head)))

        aux: dict[str, Any] = {
            "ln2": {},
            "resid_after": {},
            "extra_act_max": {},
            "extra_delta_last": {},
        }

        for li, lay in enumerate(self.engine.layers):
            ln1 = layer_norm_f32(h, lay.ln1_w, lay.ln1_b, self.eps)
            qkv = ln1 @ lay.c_attn_w + lay.c_attn_b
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

            if override_extra_delta and li in override_extra_delta:
                delta_last = override_extra_delta[li].astype(np.float32)
                ff_out = ff_out.copy()
                ff_out[-1] = ff_out[-1] + delta_last
                aux["extra_delta_last"][li] = delta_last.copy()
                aux["extra_act_max"][li] = float(np.max(np.abs(delta_last)))
            elif extra_ffn and li in extra_ffn:
                slots = extra_ffn[li]
                ex_pre = ln2 @ slots.w1 + slots.b1
                ex_act = gelu_new_f32(ex_pre)
                ex_delta = ex_act @ slots.w2
                aux["extra_act_max"][li] = float(np.max(np.abs(ex_act)))
                aux["extra_delta_last"][li] = ex_delta[-1].copy()
                ff_out = ff_out + ex_delta

            h = h + ff_out
            if li in capture_layers:
                aux["resid_after"][li] = h.copy()

        if capture_ln_f_stats:
            last = h[-1]
            mu = float(np.mean(last))
            sigma = float(np.sqrt(np.mean((last - mu) ** 2) + self.eps))
            aux["final_resid_last_mean"] = mu
            aux["final_resid_last_std"] = sigma
            aux["final_resid_last_norm"] = float(np.linalg.norm(last))

        h_f = layer_norm_f32(h, self.engine.ln_f_w, self.engine.ln_f_b, self.eps)
        logits = h_f @ self.engine.wte.T
        if cache_key is not None:
            self._base_cache[cache_key] = (logits, aux)
        return logits, aux

    def compute_reader_gram_and_bus(
        self,
        probe_prompts: list[str],
        layer_from: int = 6,
        k_low: int = 2,
    ) -> dict[str, Any]:
        d = self.d_model
        gram = np.zeros((d, d), dtype=np.float64)
        for li in range(layer_from + 1, self.n_layers):
            lay = self.engine.layers[li]
            a_eff = lay.ln1_w[:, None].astype(np.float64) * lay.c_attn_w.astype(np.float64)
            gram += a_eff @ a_eff.T
            f_eff = lay.ln2_w[:, None].astype(np.float64) * lay.mlp_fc_w.astype(np.float64)
            gram += f_eff @ f_eff.T
        u_eff = self.engine.ln_f_w[:, None].astype(np.float64) * self.engine.wte.T.astype(np.float64)
        gram += u_eff @ u_eff.T
        gram = 0.5 * (gram + gram.T)
        evals, evecs = np.linalg.eigh(gram)
        low_basis = evecs[:, :k_low].astype(np.float32)

        tot_e = 0.0
        low_e = 0.0
        for p in probe_prompts:
            ids = self.encode(p)
            _, aux = self.forward_extended(ids, capture_layers=(layer_from, self.n_layers - 1))
            for li in (layer_from, self.n_layers - 1):
                h = aux["resid_after"][li].astype(np.float64)
                tot_e += float(np.sum(h * h))
                proj = h @ low_basis.astype(np.float64)
                low_e += float(np.sum(proj * proj))

        e0 = low_basis[:, 0]
        p0_ids = self.encode(probe_prompts[0])
        _, aux_base = self.forward_extended(p0_ids, capture_layers=(self.n_layers - 1,))
        h_last_base = aux_base["resid_after"][self.n_layers - 1][-1].astype(np.float64)
        _, aux_push = self.forward_extended(
            p0_ids,
            override_extra_delta={layer_from: (e0 * np.float32(80.0))},
            capture_layers=(self.n_layers - 1,),
        )
        h_last_push = aux_push["resid_after"][self.n_layers - 1][-1].astype(np.float64)
        delta_l11 = h_last_push - h_last_base
        dn = float(np.linalg.norm(delta_l11))
        surv_cos = float(np.dot(delta_l11, e0.astype(np.float64)) / max(dn, 1e-12))

        ratio = float(low_e / max(tot_e, 1e-12))
        return {
            "layer_from": layer_from,
            "k_low": k_low,
            "gram_min_eig": float(evals[0]),
            "gram_max_eig": float(evals[-1]),
            "gram_cond_ratio": float(evals[-1] / max(evals[0], 1e-12)),
            "low_basis": low_basis,
            "low_k_activation_energy_ratio": ratio,
            "bus_survival_cosine_l6_to_l11": surv_cos,
            "weight_only_low_energy_safe": bool(ratio < 0.05 and surv_cos >= 0.70),
        }

    def build_target_profile(self, probe_prompts: list[str]) -> tuple[dict[str, Any], str]:
        geom = self.compute_reader_gram_and_bus(probe_prompts, layer_from=6, k_low=2)
        ln2_mins = [float(np.min(lay.ln2_w)) for lay in self.engine.layers]
        ln2_maxs = [float(np.max(lay.ln2_w)) for lay in self.engine.layers]
        doc: dict[str, Any] = {
            "schema": COMMON_IR_SCHEMA_V1,
            "artifact_kind": "target_model_profile",
            "semantics_layer": SemanticsLayer.S0_OPERATIONAL.value,
            "model_id": self.model_id,
            "model_family": self.model_family,
            "revision_or_digest": self.revision,
            "weights_sha256": self.weights_sha256,
            "base_param_count": self.base_param_count(),
            "execution_contract": {
                "precision": "ieee754_binary32",
                "accumulation_order": "blas_matmul_f32",
                "read_only_base_weights": self.verify_base_weights_read_only(),
                "kv_cache_supported": True,
            },
            "architecture": {
                "n_layers": self.n_layers,
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "d_head": self.d_head,
                "d_ff": self.d_ff,
                "max_seq_len": self.max_seq_len,
                "weight_layout": "fused_conv1d_in_out",
                "reserved_dead_ffn_slots": 0,
            },
            "norm_profile": {
                "block_norm_kind": "affine_layernorm",
                "final_norm_kind": "affine_layernorm",
                "eps": self.eps,
                "final_norm_couples_vocab_logits": True,
                "ln_f_weight_min": float(np.min(self.engine.ln_f_w)),
                "ln_f_weight_max": float(np.max(self.engine.ln_f_w)),
                "ln2_weight_min": float(min(ln2_mins)),
                "ln2_weight_max": float(max(ln2_maxs)),
            },
            "bias_profile": {
                "attn_qkv_bias": True,
                "attn_out_bias": True,
                "ffn_up_bias": True,
                "ffn_down_bias": True,
                "lm_head_bias": False,
                "tied_embeddings": True,
            },
            "activation_profile": {
                "kind": "gelu_new",
                "strict_zero_for_nonpositive_real": False,
                "negative_min_value": -0.17004065,
                "f32_zero_cutoff_z": -6.0,
                "requires_sharpness_scaling": True,
            },
            "tokenizer_profile": {
                "kind": "byte_level_bpe",
                "vocab_size": self.vocab_size,
                "adds_bos_by_default": False,
                "bos_id": None,
                "eos_id": int(self.engine.tokenizer.eos_id),
                "pad_id": None,
            },
            "residual_geometry_audit": {
                "layer_from": geom["layer_from"],
                "k_low": geom["k_low"],
                "gram_cond_ratio": geom["gram_cond_ratio"],
                "low_k_activation_energy_ratio": geom["low_k_activation_energy_ratio"],
                "bus_survival_cosine_l6_to_l11": geom["bus_survival_cosine_l6_to_l11"],
                "weight_only_low_energy_safe": geom["weight_only_low_energy_safe"],
            },
            "content_digest_sha256": "",
        }
        return sign_common_ir_document(doc)

    def reconstruct_computation_graph(self) -> tuple[dict[str, Any], str]:
        blocks: list[dict[str, Any]] = []
        for li in range(self.n_layers):
            blocks.append(
                {
                    "layer_idx": li,
                    "ops": [
                        {"op": "affine_layernorm", "eps": self.eps, "out_shape": ["T", self.d_model]},
                        {
                            "op": "multi_head_causal_attention",
                            "n_heads": self.n_heads,
                            "d_head": self.d_head,
                            "weight_layout": "fused_conv1d_c_attn_and_c_proj",
                            "has_bias": True,
                            "out_shape": ["T", self.d_model],
                        },
                        {"op": "residual_add", "out_shape": ["T", self.d_model]},
                        {"op": "affine_layernorm", "eps": self.eps, "out_shape": ["T", self.d_model]},
                        {
                            "op": "ffn_block",
                            "d_ff": self.d_ff,
                            "activation": "gelu_new",
                            "has_up_bias": True,
                            "has_down_bias": True,
                            "out_shape": ["T", self.d_model],
                        },
                        {"op": "residual_add", "out_shape": ["T", self.d_model]},
                    ],
                }
            )
        doc: dict[str, Any] = {
            "schema": COMMON_IR_SCHEMA_V1,
            "artifact_kind": "reverse_computation_graph",
            "semantics_layer": SemanticsLayer.S0_OPERATIONAL.value,
            "bidirectionality_level": "B1_computation_graph_reconstruction",
            "claims_high_level_s2_semantics": False,
            "model_id": self.model_id,
            "revision": self.revision,
            "external_weights_sha256": self.weights_sha256,
            "input_contract": {"kind": "token_ids", "adds_bos_by_default": False, "max_seq_len": self.max_seq_len},
            "embedding": {"tok_emb_shape": [self.vocab_size, self.d_model], "pos_emb_shape": [self.max_seq_len, self.d_model]},
            "blocks": blocks,
            "final_norm": {"kind": "affine_layernorm", "eps": self.eps},
            "unembedding": {"shape": [self.d_model, self.vocab_size], "has_bias": False, "tied": True},
            "symmetry_quotient_note": (
                "Reconstructs exact S0 computation graph and external safetensors bindings; "
                "does not claim high-level S2 semantics or unique base-weight attribution."
            ),
            "content_digest_sha256": "",
        }
        return sign_common_ir_document(doc)
