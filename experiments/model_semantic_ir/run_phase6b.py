"""Phase 6b runner: produces frozen `observations_phase6b.json` covering:
  1. RQ6b-1: Multi-Head Attention S_H head-permutation + per-head GL(d_k)xGL(d_v) gauge invariance
             and canonical circuit fingerprint matching
  2. RQ6b-2: Causal masking exact prefix invariance (0.0 future leakage) & incremental KV-cache parity
  3. CE6: Unmasked attention leaks future token edits into past positions
  4. RQ6b-3: Reserved dead head additive isolation (0.0 effect when W_O=0, clean additive delta when patched)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from phase6b_mha_causal import (
    AttentionHead,
    MultiHeadAttention,
    apply_mha_symmetry,
    make_demo_mha,
)

ROOT = Path(__file__).resolve().parent


def run_phase6b() -> dict:
    mha = make_demo_mha(seed=2026, d_model=4, d_head=2, n_active=2, n_dead=1)
    rng = np.random.default_rng(20261129)
    xs = [rng.uniform(-1.0, 1.0, size=(5, 4)) for _ in range(100)]

    # 1. S_H head permutation + per-head GL(2) x GL(2) gauge invariance
    perm = [2, 0, 1]
    m_list = [
        np.array([[1.3, 0.2], [-0.1, 0.9]]),
        np.array([[0.8, -0.3], [0.2, 1.4]]),
        np.eye(2),
    ]
    n_list = [
        np.array([[1.1, -0.2], [0.3, 0.8]]),
        np.array([[0.9, 0.4], [-0.2, 1.2]]),
        np.eye(2),
    ]
    mha_sym = apply_mha_symmetry(mha, perm, m_list, n_list)
    max_sym_out_diff = max(
        float(np.max(np.abs(mha.forward(x, causal=True) - mha_sym.forward(x, causal=True))))
        for x in xs
    )
    fp0 = mha.canonical_circuit_fingerprint()
    fp1 = mha_sym.canonical_circuit_fingerprint()
    max_canonical_circuit_diff = max(
        max(float(np.max(np.abs(a[0] - b[0]))), float(np.max(np.abs(a[1] - b[1]))))
        for a, b in zip(fp0, fp1)
    )

    # 2. Causal prefix invariance (modify future tokens t >= 3 -> positions t < 3 MUST have 0.0 diff)
    max_causal_future_leak = 0.0
    max_kv_cache_diff = 0.0
    max_unmasked_future_leak = 0.0
    for x in xs:
        x_fut = x.copy()
        x_fut[3:, :] += 2.5  # large future perturbation
        y_c0 = mha.forward(x, causal=True)
        y_c1 = mha.forward(x_fut, causal=True)
        max_causal_future_leak = max(max_causal_future_leak, float(np.max(np.abs(y_c0[:3] - y_c1[:3]))))

        y_kv = mha.forward_kv_cache(x)
        max_kv_cache_diff = max(max_kv_cache_diff, float(np.max(np.abs(y_c0 - y_kv))))

        # CE6: Unmasked attention leaks future edit into past tokens t < 3
        y_u0 = mha.forward(x, causal=False)
        y_u1 = mha.forward(x_fut, causal=False)
        max_unmasked_future_leak = max(max_unmasked_future_leak, float(np.max(np.abs(y_u0[:3] - y_u1[:3]))))

    # 3. Reserved dead-head additive isolation
    mha_no_dead = MultiHeadAttention(d_model=4, heads=mha.heads[:2])
    max_dead_head_idle_diff = max(
        float(np.max(np.abs(mha.forward(x, causal=True) - mha_no_dead.forward(x, causal=True))))
        for x in xs
    )
    # Patch dead head 2 with a clean additive head
    patched_head = AttentionHead(
        w_q=np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
        w_k=np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
        w_v=np.array([[0.5, 0.0], [0.0, -0.5], [0.0, 0.0], [0.0, 0.0]]),
        w_o=np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
    )
    mha_patched = MultiHeadAttention(d_model=4, heads=[mha.heads[0], mha.heads[1], patched_head])
    max_additive_delta_err = max(
        float(np.max(np.abs((mha_patched.forward(x, causal=True) - mha.forward(x, causal=True)) - patched_head.forward(x, causal=True))))
        for x in xs
    )

    obs = {
        "schema": "nerune-phase6b-observations-v1",
        "phase": "6b_multihead_causal_mask_kv_cache",
        "rq6b_1_mha_symmetry_and_canonicalization": {
            "num_heads": len(mha.heads),
            "permutation": perm,
            "max_output_diff": max_sym_out_diff,
            "max_canonical_circuit_diff": max_canonical_circuit_diff,
        },
        "rq6b_2_causal_prefix_and_kv_cache": {
            "max_causal_future_to_past_leakage": max_causal_future_leak,
            "exact_zero_future_leakage": max_causal_future_leak == 0.0,
            "max_kv_cache_vs_full_causal_diff": max_kv_cache_diff,
        },
        "ce6_unmasked_future_token_leakage": {
            "max_unmasked_future_to_past_leakage": max_unmasked_future_leak,
            "counterexample_triggered": max_unmasked_future_leak > 1.0e-2,
        },
        "rq6b_3_reserved_dead_head_isolation": {
            "max_idle_dead_head_diff": max_dead_head_idle_diff,
            "max_additive_patch_delta_err": max_additive_delta_err,
        },
    }
    out_path = ROOT / "observations_phase6b.json"
    out_path.write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")
    return obs


if __name__ == "__main__":
    print(json.dumps(run_phase6b(), indent=2))
