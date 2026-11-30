"""Runner for Phase 10c: Neural HLS Resource Allocation & Cost Model Verification.
Generates frozen `observations_phase10c.json`."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from neir_io import NEIR_SCHEMA_V2, sign_neir_v2_canonical
from phase10c_resource_cost_model import (
    ResourceBudget,
    check_budget_feasibility,
    estimate_cpwl_mlp_synthesis_cost,
    estimate_neir_v2_tensor_graph_cost,
    plan_sequential_dead_lane_allocations,
)


def make_reference_causal_block_neir_v2(seq_len: int = 4, d_model: int = 8, d_ff: int = 16) -> dict:
    nodes = [
        {"id": "x", "op": {"op": "input"}, "inputs": [], "shape": [seq_len, d_model]},
        {"id": "wq", "op": {"op": "constant", "values": [0.1] * (d_model * d_model)}, "inputs": [], "shape": [d_model, d_model]},
        {"id": "wk", "op": {"op": "constant", "values": [0.1] * (d_model * d_model)}, "inputs": [], "shape": [d_model, d_model]},
        {"id": "wv", "op": {"op": "constant", "values": [0.1] * (d_model * d_model)}, "inputs": [], "shape": [d_model, d_model]},
        {"id": "wo", "op": {"op": "constant", "values": [0.1] * (d_model * d_model)}, "inputs": [], "shape": [d_model, d_model]},
        {"id": "w1", "op": {"op": "constant", "values": [0.1] * (d_model * d_ff)}, "inputs": [], "shape": [d_model, d_ff]},
        {"id": "w2", "op": {"op": "constant", "values": [0.1] * (d_ff * d_model)}, "inputs": [], "shape": [d_ff, d_model]},
        {"id": "ln1", "op": {"op": "layer_norm", "eps": 1.0e-5}, "inputs": ["x"], "shape": [seq_len, d_model]},
        {"id": "q", "op": {"op": "mat_mul"}, "inputs": ["ln1", "wq"], "shape": [seq_len, d_model]},
        {"id": "k", "op": {"op": "mat_mul"}, "inputs": ["ln1", "wk"], "shape": [seq_len, d_model]},
        {"id": "v", "op": {"op": "mat_mul"}, "inputs": ["ln1", "wv"], "shape": [seq_len, d_model]},
        {"id": "ctx", "op": {"op": "causal_scaled_dot_product_attention"}, "inputs": ["q", "k", "v"], "shape": [seq_len, d_model]},
        {"id": "attn", "op": {"op": "mat_mul"}, "inputs": ["ctx", "wo"], "shape": [seq_len, d_model]},
        {"id": "h1", "op": {"op": "add"}, "inputs": ["x", "attn"], "shape": [seq_len, d_model]},
        {"id": "ln2", "op": {"op": "layer_norm", "eps": 1.0e-5}, "inputs": ["h1"], "shape": [seq_len, d_model]},
        {"id": "ff1", "op": {"op": "mat_mul"}, "inputs": ["ln2", "w1"], "shape": [seq_len, d_ff]},
        {"id": "act", "op": {"op": "activation", "activation": {"kind": "relu"}}, "inputs": ["ff1"], "shape": [seq_len, d_ff]},
        {"id": "ff2", "op": {"op": "mat_mul"}, "inputs": ["act", "w2"], "shape": [seq_len, d_model]},
        {"id": "h2", "op": {"op": "add"}, "inputs": ["h1", "ff2"], "shape": [seq_len, d_model]},
    ]
    doc = {
        "schema": NEIR_SCHEMA_V2,
        "ir_kind": "tensor_graph",
        "function": {
            "name": "causal_block_cost_ref",
            "input_dim": seq_len * d_model,
            "output_dim": seq_len * d_model,
            "param_names": [f"x{i}" for i in range(seq_len * d_model)],
            "output_names": [f"y{i}" for i in range(seq_len * d_model)],
        },
        "domain": {"kind": "l_inf_box", "dim": seq_len * d_model, "radius": 2.0, "outside_status": "unknown"},
        "semantics": {
            "precision": "ieee754_binary64",
            "real_vs_float": "real_algebraic_spec_with_f64_interpreter",
            "accumulation_order": "bias_first_left_fold",
            "approx_error_bound": 0.0,
        },
        "body": {"kind": "tensor_graph", "nodes": nodes, "output_node": "h2", "memory_budget_bytes": 16384},
        "guarantees": {
            "claimed_level": "machine_precision",
            "domain_scope": "id_box_only",
            "outside_domain_guarantee": "none_unknown",
            "formal_proof_status": "unproven",
            "open_obligations": [],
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
    signed, _ = sign_neir_v2_canonical(doc)
    return signed


def run_phase10c() -> dict:
    # 1. CPWL MLP synthesis cost & budget checks
    cpwl_cost = estimate_cpwl_mlp_synthesis_cost(d_in=4, n_hinges=6, has_affine_base=True, reserved_dead_lanes=3)
    cpwl_ok = check_budget_feasibility(cpwl_cost, ResourceBudget(max_memory_bytes=1024, min_reserved_dead_lanes=2))
    cpwl_tight = check_budget_feasibility(cpwl_cost, ResourceBudget(max_memory_bytes=cpwl_cost.static_memory_bytes - 8))

    # 2. Transformer tensor_graph exact static cost (cross-checked 1:1 with Rust NeirV2ResourceCost!)
    tf_doc = make_reference_causal_block_neir_v2(seq_len=4, d_model=8, d_ff=16)
    tf_cost = estimate_neir_v2_tensor_graph_cost(tf_doc)
    tf_ok = check_budget_feasibility(tf_cost, ResourceBudget(max_memory_bytes=tf_cost.static_memory_bytes))
    tf_over = check_budget_feasibility(tf_cost, ResourceBudget(max_memory_bytes=tf_cost.static_memory_bytes - 8))

    # 3. Sequential partial re-synthesis dead-lane allocation & exhaustion prediction
    seq_plan = plan_sequential_dead_lane_allocations(
        initial_dead_lanes=2,
        edit_ops=[
            "direct_bundle_patch",
            "certified_dead_alloc",
            "direct_bundle_patch",
            "certified_dead_alloc",
            "certified_dead_alloc",  # 3rd alloc -> MUST exhaust!
        ],
    )
    return {
        "schema": "nerune-phase10c-observations-v1",
        "phase": "10c_neural_hls_resource_allocation_and_cost_model",
        "cpwl_synthesis": {
            "cost": asdict(cpwl_cost),
            "feasible_check": cpwl_ok,
            "tight_budget_rejection": cpwl_tight,
        },
        "transformer_tensor_graph_cost": {
            "cost": asdict(tf_cost),
            "exact_budget_check": tf_ok,
            "under_budget_rejection": tf_over,
        },
        "sequential_dead_lane_plan": seq_plan,
    }


def main() -> None:
    obs = run_phase10c()
    out_path = Path(__file__).resolve().parent / "observations_phase10c.json"
    out_path.write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(obs, indent=2))


if __name__ == "__main__":
    main()
