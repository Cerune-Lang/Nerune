"""Phase 10d: Neural HLS Forward Synthesizer — Compiling High-Level Algorithmic Specifications (S2)
into Exact Pre-Norm Causal Transformer Weights + Canonical NEIR v2 `tensor_graph` (Model A),
Guarded by Phase 10c Resource Budgets.

Supported High-Level Specifications (`AlgorithmicSpec`):
  1. `associative_recall(vocab_size, seq_len)` -> 2-layer Causal Transformer (Induction circuit)
  2. `first_token_copy(vocab_size, seq_len)`   -> 1-layer Causal Transformer (Pos-0 broadcast head)
  3. `prev_token_echo(vocab_size, seq_len)`    -> 1-layer Causal Transformer (Pos-(T-2) copy head)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from neir_io import NEIR_SCHEMA_V2, sign_neir_v2_canonical
from phase8b_multilayer_causal_lm import CausalTransformerLayer, MultiLayerCausalTransformerLM
from phase9a_causal_abstraction import find_match_slot, make_aligned_induction_head_lm
from phase10c_resource_cost_model import (
    ResourceBudget,
    SynthesisResourceCost,
    check_budget_feasibility,
    estimate_neir_v2_tensor_graph_cost,
)


class ResourceBudgetExceededError(ValueError):
    """Explicit Neural HLS refusal when required synthesis resources exceed the budget."""


@dataclass(frozen=True)
class AlgorithmicSpec:
    kind: str  # "associative_recall" | "first_token_copy" | "prev_token_echo"
    vocab_size: int
    seq_len: int

    def __post_init__(self) -> None:
        if self.kind not in ("associative_recall", "first_token_copy", "prev_token_echo"):
            raise ValueError(f"Unsupported AlgorithmicSpec kind `{self.kind}`")
        if self.vocab_size < 4 or self.seq_len < 4:
            raise ValueError(f"Requires vocab_size>=4 and seq_len>=4, got ({self.vocab_size}, {self.seq_len})")
        if self.kind == "associative_recall" and (self.seq_len < 6 or self.seq_len % 2 != 0):
            raise ValueError(f"associative_recall requires even seq_len>=6, got {self.seq_len}")

    def eval_spec(self, seq: np.ndarray) -> int:
        if self.kind == "associative_recall":
            slot = find_match_slot(seq)
            return int(seq[2 * slot + 1])
        if self.kind == "first_token_copy":
            return int(seq[0])
        if self.kind == "prev_token_echo":
            return int(seq[-2])
        raise ValueError(f"Unsupported kind {self.kind}")


def _make_single_layer_pos_copy_lm(
    vocab_size: int, seq_len: int, src_pos: int
) -> MultiLayerCausalTransformerLM:
    """Synthesizes a 1-layer Pre-Norm Causal Transformer copying token at `src_pos` to final pos."""
    v = vocab_size
    t = seq_len
    d_model = v + t
    d_ff = 2 * d_model
    tok_emb = np.zeros((v, d_model), dtype=np.float64)
    for i in range(v):
        tok_emb[i, i] = 1.0
    pos_emb = np.zeros((t, d_model), dtype=np.float64)
    for p in range(t):
        pos_emb[p, v + p] = 1.0

    beta = 30.0
    w_q = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_k = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_v = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_o = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_q[0, v + (t - 1), 0] = beta
    w_k[0, v + src_pos, 0] = beta
    for i in range(v):
        w_v[0, i, i] = 1.0
        w_o[0, i, i] = 10.0

    layer0 = CausalTransformerLayer(
        d_model=d_model,
        n_heads=1,
        d_ff=d_ff,
        eps=1.0e-5,
        reserved_dead_ffn_idx=None,
        w_q=w_q,
        w_k=w_k,
        w_v=w_v,
        w_o=w_o,
        w_1=np.zeros((d_model, d_ff), dtype=np.float64),
        b_1=np.full((d_ff,), -10.0, dtype=np.float64),
        w_2=np.zeros((d_ff, d_model), dtype=np.float64),
        b_2=np.zeros((d_model,), dtype=np.float64),
    )
    w_lm = np.zeros((d_model, v), dtype=np.float64)
    for i in range(v):
        w_lm[i, i] = 1.0

    return MultiLayerCausalTransformerLM(
        vocab_size=v,
        seq_len=t,
        d_model=d_model,
        n_heads=1,
        d_ff=d_ff,
        eps=1.0e-5,
        tok_emb=tok_emb,
        pos_emb=pos_emb,
        layers=[layer0],
        w_lm=w_lm,
        b_lm=np.zeros((v,), dtype=np.float64),
    )


def _clean_list(arr: np.ndarray) -> list[float]:
    return [0.0 if float(v) == 0.0 else float(v) for v in arr.reshape(-1)]


def export_synthesized_lm_to_neir_v2(
    model: MultiLayerCausalTransformerLM, fn_name: str
) -> tuple[dict[str, Any], str]:
    """Exports a single-head MultiLayerCausalTransformerLM (taking embedded [T, d_model] input)
    to a canonical signed NEIR v2 `tensor_graph` compatible with Rust `nerune-neir` CLI."""
    if model.n_heads != 1:
        raise ValueError("export_synthesized_lm_to_neir_v2 expects n_heads=1 synthesized circuit")
    t, d, ff, v = model.seq_len, model.d_model, model.d_ff, model.vocab_size
    nodes: list[dict[str, Any]] = [
        {"id": "x", "op": {"op": "input"}, "inputs": [], "shape": [t, d]},
    ]
    cur = "x"
    for li, lay in enumerate(model.layers):
        p = f"l{li}"
        b1_tiled = np.tile(lay.b_1[None, :], (t, 1))
        nodes.extend(
            [
                {"id": f"{p}_wq", "op": {"op": "constant", "values": _clean_list(lay.w_q[0])}, "inputs": [], "shape": [d, d]},
                {"id": f"{p}_wk", "op": {"op": "constant", "values": _clean_list(lay.w_k[0])}, "inputs": [], "shape": [d, d]},
                {"id": f"{p}_wv", "op": {"op": "constant", "values": _clean_list(lay.w_v[0])}, "inputs": [], "shape": [d, d]},
                {"id": f"{p}_wo", "op": {"op": "constant", "values": _clean_list(lay.w_o[0])}, "inputs": [], "shape": [d, d]},
                {"id": f"{p}_w1", "op": {"op": "constant", "values": _clean_list(lay.w_1)}, "inputs": [], "shape": [d, ff]},
                {"id": f"{p}_b1", "op": {"op": "constant", "values": _clean_list(b1_tiled)}, "inputs": [], "shape": [t, ff]},
                {"id": f"{p}_w2", "op": {"op": "constant", "values": _clean_list(lay.w_2)}, "inputs": [], "shape": [ff, d]},
                {"id": f"{p}_ln1", "op": {"op": "layer_norm", "eps": float(lay.eps)}, "inputs": [cur], "shape": [t, d]},
                {"id": f"{p}_q", "op": {"op": "mat_mul"}, "inputs": [f"{p}_ln1", f"{p}_wq"], "shape": [t, d]},
                {"id": f"{p}_k", "op": {"op": "mat_mul"}, "inputs": [f"{p}_ln1", f"{p}_wk"], "shape": [t, d]},
                {"id": f"{p}_v", "op": {"op": "mat_mul"}, "inputs": [f"{p}_ln1", f"{p}_wv"], "shape": [t, d]},
                {"id": f"{p}_ctx", "op": {"op": "causal_scaled_dot_product_attention"}, "inputs": [f"{p}_q", f"{p}_k", f"{p}_v"], "shape": [t, d]},
                {"id": f"{p}_attn", "op": {"op": "mat_mul"}, "inputs": [f"{p}_ctx", f"{p}_wo"], "shape": [t, d]},
                {"id": f"{p}_h1", "op": {"op": "add"}, "inputs": [cur, f"{p}_attn"], "shape": [t, d]},
                {"id": f"{p}_ln2", "op": {"op": "layer_norm", "eps": float(lay.eps)}, "inputs": [f"{p}_h1"], "shape": [t, d]},
                {"id": f"{p}_ff1", "op": {"op": "mat_mul"}, "inputs": [f"{p}_ln2", f"{p}_w1"], "shape": [t, ff]},
                {"id": f"{p}_ff1b", "op": {"op": "add"}, "inputs": [f"{p}_ff1", f"{p}_b1"], "shape": [t, ff]},
                {"id": f"{p}_act", "op": {"op": "activation", "activation": {"kind": "relu"}}, "inputs": [f"{p}_ff1b"], "shape": [t, ff]},
                {"id": f"{p}_ff2", "op": {"op": "mat_mul"}, "inputs": [f"{p}_act", f"{p}_w2"], "shape": [t, d]},
                {"id": f"{p}_h2", "op": {"op": "add"}, "inputs": [f"{p}_h1", f"{p}_ff2"], "shape": [t, d]},
            ]
        )
        cur = f"{p}_h2"

    nodes.append({"id": "w_lm", "op": {"op": "constant", "values": _clean_list(model.w_lm)}, "inputs": [], "shape": [d, v]})
    nodes.append({"id": "logits", "op": {"op": "mat_mul"}, "inputs": [cur, "w_lm"], "shape": [t, v]})
    exact_bytes = sum(int(np.prod(n["shape"])) * 8 for n in nodes)

    doc = {
        "schema": NEIR_SCHEMA_V2,
        "ir_kind": "tensor_graph",
        "function": {
            "name": fn_name,
            "input_dim": t * d,
            "output_dim": t * v,
            "param_names": [f"x{i}" for i in range(t * d)],
            "output_names": [f"y{i}" for i in range(t * v)],
        },
        "domain": {"kind": "l_inf_box", "dim": t * d, "radius": 2.0, "outside_status": "unknown"},
        "semantics": {
            "precision": "ieee754_binary64",
            "real_vs_float": "real_algebraic_spec_with_f64_interpreter",
            "accumulation_order": "bias_first_left_fold",
            "approx_error_bound": 0.0,
        },
        "body": {
            "kind": "tensor_graph",
            "nodes": nodes,
            "output_node": "logits",
            "memory_budget_bytes": exact_bytes,
        },
        "guarantees": {
            "claimed_level": "machine_precision",
            "domain_scope": "id_box_only",
            "outside_domain_guarantee": "none_unknown",
            "formal_proof_status": "unproven",
            "open_obligations": ["OPEN-3: FloatLib Binary 11 52 f64 rounding proof"],
        },
        "provenance": {
            "origin_kind": "edited_neir",
            "source_digest_sha256": None,
            "parent_neir_digest_sha256": None,
            "model_digest_sha256": None,
            "tool_version": "0.1.0",
            "cerune_rev": None,
            "history": [],
        },
        "diagnostics": [],
        "content_digest_sha256": "",
    }
    return sign_neir_v2_canonical(doc)


@dataclass
class SynthesisArtifact:
    spec: AlgorithmicSpec
    model: MultiLayerCausalTransformerLM
    neir_doc: dict[str, Any]
    neir_raw: str
    cost: SynthesisResourceCost


def synthesize_algorithm_to_transformer(
    spec: AlgorithmicSpec, budget: ResourceBudget | None = None
) -> SynthesisArtifact:
    """Budget-guarded Neural HLS forward synthesizer: S2 AlgorithmicSpec -> Transformer + NEIR v2."""
    if spec.kind == "associative_recall":
        model = make_aligned_induction_head_lm(vocab_size=spec.vocab_size, seq_len=spec.seq_len)
    elif spec.kind == "first_token_copy":
        model = _make_single_layer_pos_copy_lm(spec.vocab_size, spec.seq_len, src_pos=0)
    elif spec.kind == "prev_token_echo":
        model = _make_single_layer_pos_copy_lm(spec.vocab_size, spec.seq_len, src_pos=spec.seq_len - 2)
    else:
        raise ValueError(f"Unsupported spec kind {spec.kind}")

    neir_doc, neir_raw = export_synthesized_lm_to_neir_v2(model, fn_name=f"synth_{spec.kind}")
    cost = estimate_neir_v2_tensor_graph_cost(neir_doc)

    if budget is not None:
        feas = check_budget_feasibility(cost, budget)
        if not feas["feasible"]:
            raise ResourceBudgetExceededError(
                f"Synthesis of `{spec.kind}` rejected by resource budget: {feas['violations']}"
            )
    return SynthesisArtifact(spec=spec, model=model, neir_doc=neir_doc, neir_raw=neir_raw, cost=cost)
