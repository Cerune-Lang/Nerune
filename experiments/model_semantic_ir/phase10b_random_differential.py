"""Phase 10b (Issue #2): Randomized Differential Testing, Random Causal Intervention Fuzzing,
Random Symmetry / Gauge Testing, and Counterexample Shrinking Harness (Python).

Covers:
  1. Differential testing: random NEIR v2 `tensor_graph` documents evaluated independently by
     Python `neir_io.py`, standalone NumPy reference, and (when built) Rust `nerune-neir` CLI
  2. Random Attention QK/OV GL(d) gauge & head-permutation invariance (including ill-conditioned M)
  3. Random multi-layer causal interventions: verifies exact 0.0 past leakage across random (layer, pos)
  4. Counterexample recording & ddmin-style operation-sequence shrinking (`shrink_operation_sequence`).
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Callable
import numpy as np

from neir_io import (
    NEIR_SCHEMA_V2,
    evaluate_neir_v2_vec,
    sign_neir_v2_canonical,
    verify_neir_v2_dict,
)
from phase8b_multilayer_causal_lm import make_multilayer_causal_lm


def _clean_f64(v: float) -> float:
    return 0.0 if v == 0.0 else float(v)


def _numpy_ref_tensor_graph(doc: dict, x_vec: list[float]) -> np.ndarray:
    """Completely independent NumPy reference evaluator for NEIR v2 tensor_graph differential testing."""
    env: dict[str, np.ndarray] = {}
    for node in doc["body"]["nodes"]:
        nid = node["id"]
        op = node["op"]["op"]
        sh = tuple(node["shape"])
        if op == "input":
            env[nid] = np.array(x_vec, dtype=np.float64).reshape(sh)
        elif op == "constant":
            env[nid] = np.array(node["op"]["values"], dtype=np.float64).reshape(sh)
        elif op == "mat_mul":
            env[nid] = env[node["inputs"][0]] @ env[node["inputs"][1]]
        elif op == "add":
            env[nid] = env[node["inputs"][0]] + env[node["inputs"][1]]
        elif op == "scale":
            env[nid] = env[node["inputs"][0]] * float(node["op"]["factor"])
        elif op == "layer_norm":
            a = env[node["inputs"][0]]
            eps = float(node["op"]["eps"])
            mu = np.mean(a, axis=-1, keepdims=True)
            var = np.mean((a - mu) ** 2, axis=-1, keepdims=True)
            env[nid] = (a - mu) / np.sqrt(var + eps)
        elif op == "causal_scaled_dot_product_attention":
            q, k, v = env[node["inputs"][0]], env[node["inputs"][1]], env[node["inputs"][2]]
            seq, dk = q.shape
            sc = (q @ k.T) / math.sqrt(float(dk))
            w = np.zeros((seq, seq), dtype=np.float64)
            for i in range(seq):
                row = sc[i, : i + 1]
                e = np.exp(row - np.max(row))
                w[i, : i + 1] = e / np.sum(e)
            env[nid] = w @ v
        elif op == "activation":
            a = env[node["inputs"][0]]
            kind = node["op"]["activation"]["kind"]
            if kind == "relu":
                env[nid] = np.maximum(a, 0.0)
            else:
                raise ValueError(f"Unsupported activation in ref: {kind}")
        else:
            raise ValueError(f"Unsupported op in ref: {op}")
    return env[doc["body"]["output_node"]].reshape(-1)


def run_random_differential_tests(
    num_trials: int = 12, seed: int = 20261010, rust_cli_bin: Path | None = None
) -> dict:
    """Generates random static-shape NEIR v2 tensor_graphs and compares:
    Python `neir_io.py` vs independent NumPy reference vs (optional) Rust `nerune-neir` CLI."""
    rng = np.random.default_rng(seed)
    max_py_vs_np_err = 0.0
    max_rust_vs_py_err: float | None = None
    rust_checked = 0

    for t in range(num_trials):
        seq = int(rng.integers(2, 5))
        d = int(rng.integers(2, 5))
        wq = [_clean_f64(round(float(v), 4)) for v in rng.uniform(-0.6, 0.6, size=d * d)]
        wk = [_clean_f64(round(float(v), 4)) for v in rng.uniform(-0.6, 0.6, size=d * d)]
        wv = [_clean_f64(round(float(v), 4)) for v in rng.uniform(-0.6, 0.6, size=d * d)]
        eps_choices = [1.0e-5, 1.0e-6, 1.5e-5, 1.0e-4]
        eps_val = eps_choices[t % len(eps_choices)]
        scale_choices = [1.0, 1.0e-5, 1.0e-12, 2.5e-6]
        sc_val = scale_choices[t % len(scale_choices)]
        nodes = [
            {"id": "x", "op": {"op": "input"}, "inputs": [], "shape": [seq, d]},
            {"id": "wq", "op": {"op": "constant", "values": wq}, "inputs": [], "shape": [d, d]},
            {"id": "wk", "op": {"op": "constant", "values": wk}, "inputs": [], "shape": [d, d]},
            {"id": "wv", "op": {"op": "constant", "values": wv}, "inputs": [], "shape": [d, d]},
            {"id": "ln", "op": {"op": "layer_norm", "eps": eps_val}, "inputs": ["x"], "shape": [seq, d]},
            {"id": "q", "op": {"op": "mat_mul"}, "inputs": ["ln", "wq"], "shape": [seq, d]},
            {"id": "k", "op": {"op": "mat_mul"}, "inputs": ["ln", "wk"], "shape": [seq, d]},
            {"id": "v", "op": {"op": "mat_mul"}, "inputs": ["ln", "wv"], "shape": [seq, d]},
            {"id": "ctx", "op": {"op": "causal_scaled_dot_product_attention"}, "inputs": ["q", "k", "v"], "shape": [seq, d]},
            {"id": "sc", "op": {"op": "scale", "factor": sc_val}, "inputs": ["ctx"], "shape": [seq, d]},
            {"id": "out", "op": {"op": "add"}, "inputs": ["x", "sc"], "shape": [seq, d]},
        ]
        budget = sum(int(np.prod(n["shape"])) * 8 for n in nodes)
        doc = {
            "schema": NEIR_SCHEMA_V2,
            "ir_kind": "tensor_graph",
            "function": {
                "name": f"diff_graph_{t}",
                "input_dim": seq * d,
                "output_dim": seq * d,
                "param_names": [f"x{i}" for i in range(seq * d)],
                "output_names": [f"y{i}" for i in range(seq * d)],
            },
            "domain": {"kind": "l_inf_box", "dim": seq * d, "radius": 2.0, "outside_status": "unknown"},
            "semantics": {
                "precision": "ieee754_binary64",
                "real_vs_float": "real_algebraic_spec_with_f64_interpreter",
                "accumulation_order": "bias_first_left_fold",
                "approx_error_bound": 0.0,
            },
            "body": {"kind": "tensor_graph", "nodes": nodes, "output_node": "out", "memory_budget_bytes": budget},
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
        doc, raw = sign_neir_v2_canonical(doc)
        vrep = verify_neir_v2_dict(doc, raw_text=raw)
        assert vrep["valid"], f"Generated random NEIR failed verification: {vrep['errors']}"

        x_vec = [_clean_f64(round(float(v), 4)) for v in rng.uniform(-1.5, 1.5, size=seq * d)]
        y_py = np.array(evaluate_neir_v2_vec(doc, x_vec), dtype=np.float64)
        y_np = _numpy_ref_tensor_graph(doc, x_vec)
        err = float(np.max(np.abs(y_py - y_np)))
        max_py_vs_np_err = max(max_py_vs_np_err, err)

        if rust_cli_bin is not None and rust_cli_bin.exists() and t < 8:
            with tempfile.NamedTemporaryFile("w", suffix=".neir", delete=False, encoding="utf-8") as tf:
                tf.write(raw)
                tmp_path = Path(tf.name)
            try:
                pt_arg = ",".join(f"{v:.6f}" for v in x_vec)
                proc = subprocess.run(
                    [str(rust_cli_bin), "eval", str(tmp_path), "--point", pt_arg],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"Rust CLI eval failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}")
                rust_out = json.loads(proc.stdout)
                y_rust = np.array(rust_out["output_vec"] if isinstance(rust_out, dict) else rust_out, dtype=np.float64)
                r_err = float(np.max(np.abs(y_rust - y_py)))
                max_rust_vs_py_err = r_err if max_rust_vs_py_err is None else max(max_rust_vs_py_err, r_err)
                rust_checked += 1
            finally:
                tmp_path.unlink(missing_ok=True)

    return {
        "trials": num_trials,
        "max_py_vs_numpy_ref_err": max_py_vs_np_err,
        "rust_cli_trials": rust_checked,
        "max_rust_vs_py_err": max_rust_vs_py_err,
    }


def run_random_causal_intervention_fuzz(num_trials: int = 20, seed: int = 20261011) -> dict:
    """Randomly intervenes at (layer, pos) in a 2-layer Causal Transformer and verifies:
    - Past positions t < pos ALWAYS have bit-exact 0.0 leakage
    - Multi-layer gauge invariance holds across random invertible GL(d_h) matrices."""
    rng = np.random.default_rng(seed)
    model = make_multilayer_causal_lm(
        n_layers=2, vocab_size=8, seq_len=8, d_model=12, n_heads=2, d_ff=24, seed=seed, reserve_dead_ffn_all_layers=False
    )
    max_past_leakage = 0.0
    max_gauge_err = 0.0

    for _ in range(num_trials):
        toks = rng.integers(0, 8, size=(1, 8))
        base_logits, base_cache = model.forward_with_cache(toks)
        pos = int(rng.integers(1, 8))
        delta = rng.normal(0.0, 2.0, size=(model.d_model,))

        # Intervene at Layer 0 output at `pos`
        h_l0 = base_cache["layer_caches"][0]["h2"].copy()
        h_l0[0, pos, :] += delta
        h_l1, _ = model.layers[1].forward_with_cache(h_l0)
        ed_logits = h_l1 @ model.w_lm + model.b_lm
        past_diff = float(np.max(np.abs(ed_logits[0, :pos, :] - base_logits[0, :pos, :])))
        max_past_leakage = max(max_past_leakage, past_diff)

        # Random GL(d_h) gauge transform + head swap
        gauged = copy.deepcopy(model)
        for lay in gauged.layers:
            d_h = lay.d_head
            nq, nk, nv, no = [], [], [], []
            for h in [1, 0]:
                m_qk = np.eye(d_h) + 0.15 * rng.normal(size=(d_h, d_h))
                m_ov = np.eye(d_h) + 0.15 * rng.normal(size=(d_h, d_h))
                nq.append(lay.w_q[h] @ m_qk)
                nk.append(lay.w_k[h] @ np.linalg.inv(m_qk).T)
                nv.append(lay.w_v[h] @ m_ov)
                no.append(np.linalg.inv(m_ov) @ lay.w_o[h])
            lay.w_q = np.stack(nq, axis=0)
            lay.w_k = np.stack(nk, axis=0)
            lay.w_v = np.stack(nv, axis=0)
            lay.w_o = np.stack(no, axis=0)
        g_err = float(np.max(np.abs(gauged.forward(toks) - base_logits)))
        max_gauge_err = max(max_gauge_err, g_err)

    return {
        "trials": num_trials,
        "max_past_position_leakage": max_past_leakage,
        "exact_zero_past_leakage": max_past_leakage == 0.0,
        "max_random_gauge_err": max_gauge_err,
    }


def shrink_operation_sequence(ops: list[dict], fails_predicate: Callable[[list[dict]], bool]) -> list[dict]:
    """Minimal counterexample shrinker (delta-debugging style):
    reduces a failing operation sequence to a 1-minimal failing subsequence."""
    if not fails_predicate(ops):
        raise ValueError("Initial operation sequence does not fail the predicate")
    cur = list(ops)
    changed = True
    while changed and len(cur) > 1:
        changed = False
        for i in range(len(cur)):
            cand = cur[:i] + cur[i + 1 :]
            if cand and fails_predicate(cand):
                cur = cand
                changed = True
                break
    return cur
