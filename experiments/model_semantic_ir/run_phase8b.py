"""Runner for Phase 8b: Multi-Layer Trained Causal Transformer (Associative Recall / Induction)
Verification & Multi-Layer Scaling Benchmark.
Generates frozen `observations_phase8b.json` and `observations_phase8b_perf.json`."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import numpy as np

from phase8b_multilayer_causal_lm import (
    benchmark_multilayer_scaling,
    certify_layer_ffn_dead_units,
    make_induction_recall_dataset,
    make_multilayer_causal_lm,
    train_induction_lm,
)


def run_phase8b() -> tuple[dict, dict]:
    xs, ys = make_induction_recall_dataset(num_seqs=96, seq_len=10, vocab_size=10, seed=2026)
    model = make_multilayer_causal_lm(
        n_layers=2,
        vocab_size=10,
        seq_len=10,
        d_model=16,
        n_heads=2,
        d_ff=32,
        seed=2026,
        reserve_dead_ffn_all_layers=True,
    )
    train_stats = train_induction_lm(model, xs, ys, steps=160, lr=0.025)

    # RQ8b-1a: Independent per-layer S_H x prod GL(d_h) x GL(d_h) gauge invariance across L=2
    rng = np.random.default_rng(777)
    eval_xs = xs[:12]
    base_logits, base_cache = model.forward_with_cache(eval_xs)
    gauged = copy.deepcopy(model)
    for li in range(len(gauged.layers)):
        lay = gauged.layers[li]
        d_h = lay.d_head
        nq, nk, nv, no = [], [], [], []
        for h in [1, 0]:  # head swap + independent invertible GL(d_h) per layer
            m_qk = np.eye(d_h) + 0.18 * rng.normal(size=(d_h, d_h))
            m_ov = np.eye(d_h) + 0.18 * rng.normal(size=(d_h, d_h))
            nq.append(lay.w_q[h] @ m_qk)
            nk.append(lay.w_k[h] @ np.linalg.inv(m_qk).T)
            nv.append(lay.w_v[h] @ m_ov)
            no.append(np.linalg.inv(m_ov) @ lay.w_o[h])
        lay.w_q = np.stack(nq, axis=0)
        lay.w_k = np.stack(nk, axis=0)
        lay.w_v = np.stack(nv, axis=0)
        lay.w_o = np.stack(no, axis=0)
    multilayer_gauge_err = float(np.max(np.abs(gauged.forward(eval_xs) - base_logits)))

    # RQ8b-1b: Multi-layer causal prefix invariance (exact 0.0) & multi-layer KV-cache parity
    xs_mut = eval_xs.copy()
    xs_mut[:, -1] = (xs_mut[:, -1] + 1) % 9
    mut_logits = model.forward(xs_mut)
    prefix_future_leakage = float(np.max(np.abs(mut_logits[:, :-1, :] - base_logits[:, :-1, :])))
    kv_logits = model.forward_kv_cache(eval_xs)
    kv_cache_err = float(np.max(np.abs(kv_logits - base_logits)))

    # RQ8b-2: Final-layer (L1) reserved dead-lane edit -> exact 0.0 leakage on I, exact delta on E
    l1_dead = certify_layer_ffn_dead_units(model.layers[1])
    assert len(l1_dead) >= 1
    l1_idx = l1_dead[0]
    l1_ln2 = base_cache["layer_caches"][1]["ln2"]  # [12, 10, 16]
    ed_l1 = copy.deepcopy(model)
    ed_l1.layers[1].w_1[:, l1_idx] = 0.0
    ed_l1.layers[1].w_1[0, l1_idx] = 1.0
    ed_l1.layers[1].b_1[l1_idx] = -0.5
    ed_l1.layers[1].w_2[l1_idx, :] = 0.0
    ed_l1.layers[1].w_2[l1_idx, 0] = 2.0

    ed_l1_logits = ed_l1.forward(eval_xs)
    mask_i = l1_ln2[:, :, 0] <= 0.5
    mask_e = l1_ln2[:, :, 0] > 0.5
    assert int(np.sum(mask_i)) > 0 and int(np.sum(mask_e)) > 0
    diff_l1 = ed_l1_logits - base_logits
    final_layer_i_leakage = float(np.max(np.abs(diff_l1[mask_i])))
    expected_e = (2.0 * (l1_ln2[mask_e, 0] - 0.5))[:, None] * model.w_lm[0:1, :]
    final_layer_e_err = float(np.max(np.abs(diff_l1[mask_e] - expected_e)))

    # CE11: Intermediate-layer (L0) localized edit propagates to FUTURE tokens via L1 Causal Attention!
    # Edit L0's reserved dead lane so it fires ONLY at a single sequence position (pos 2) by picking
    # a threshold strictly satisfied at pos 2 of seq 0 and unsatisfied at all other positions of seq 0.
    l0_dead = certify_layer_ffn_dead_units(model.layers[0])
    assert len(l0_dead) >= 1
    l0_idx = l0_dead[0]
    seq0 = eval_xs[0:1]  # [1, 10]
    base_seq0_logits, base_seq0_cache = model.forward_with_cache(seq0)
    l0_ln2_s0 = base_seq0_cache["layer_caches"][0]["ln2"][0]  # [10, 16]
    # Direction v = l0_ln2_s0[2] normalized; dot(l0_ln2_s0[t], v) is uniquely maximized at t=2
    v_dir = l0_ln2_s0[2] / np.linalg.norm(l0_ln2_s0[2])
    dots = l0_ln2_s0 @ v_dir
    max_other = float(np.max(np.delete(dots, 2)))
    thresh = 0.5 * (float(dots[2]) + max_other)
    assert float(dots[2]) > thresh > max_other, "Expected unique activation at position 2"

    ed_l0 = copy.deepcopy(model)
    ed_l0.layers[0].w_1[:, l0_idx] = v_dir
    ed_l0.layers[0].b_1[l0_idx] = -thresh
    ed_l0.layers[0].w_2[l0_idx, :] = 0.0
    ed_l0.layers[0].w_2[l0_idx, 0] = 3.0

    ed_l0_logits, ed_l0_cache = ed_l0.forward_with_cache(seq0)
    l0_h2_diff = np.abs(ed_l0_cache["layer_caches"][0]["h2"][0] - base_seq0_cache["layer_caches"][0]["h2"][0])
    l0_non_target_max_diff = float(np.max(np.delete(l0_h2_diff, 2, axis=0)))
    final_diff_s0 = np.abs(ed_l0_logits[0] - base_seq0_logits[0])
    # Past positions t < 2 MUST remain bit-exact 0.0 (causal protection)
    past_positions_max_leakage = float(np.max(final_diff_s0[:2]))
    # Future positions t > 2 were UNCHANGED at L0 (l0_non_target_max_diff == 0.0),
    # YET leak through L1 Causal Attention!
    future_positions_downstream_leakage = float(np.max(final_diff_s0[3:]))

    obs = {
        "schema": "nerune-phase8b-observations-v1",
        "phase": "8b_multilayer_causal_transformer_induction_and_ce11",
        "training": train_stats,
        "rq8b_1_multilayer_symmetry_and_causality": {
            "n_layers": 2,
            "multilayer_gauge_max_logit_err": multilayer_gauge_err,
            "causal_prefix_future_leakage": prefix_future_leakage,
            "exact_zero_future_leakage": prefix_future_leakage == 0.0,
            "kv_cache_max_logit_err": kv_cache_err,
        },
        "rq8b_2_final_layer_dead_lane_eib": {
            "certified_dead_units_l1": l1_dead,
            "num_i_tokens": int(np.sum(mask_i)),
            "num_e_tokens": int(np.sum(mask_e)),
            "i_region_max_logit_leakage": final_layer_i_leakage,
            "exact_zero_i_leakage": final_layer_i_leakage == 0.0,
            "e_region_max_logit_err": final_layer_e_err,
        },
        "ce11_intermediate_layer_downstream_causal_propagation": {
            "edited_position": 2,
            "l0_non_target_positions_max_diff": l0_non_target_max_diff,
            "past_positions_t_lt_2_max_leakage": past_positions_max_leakage,
            "exact_zero_past_leakage": past_positions_max_leakage == 0.0,
            "future_positions_t_gt_2_downstream_leakage": future_positions_downstream_leakage,
            "counterexample_triggered": (
                l0_non_target_max_diff == 0.0
                and past_positions_max_leakage == 0.0
                and future_positions_downstream_leakage > 1.0e-3
            ),
        },
    }

    perf_rows = benchmark_multilayer_scaling(repeats=3)
    perf_obs = {
        "schema": "nerune-phase8b-perf-v1",
        "phase": "8b_multilayer_causal_transformer_scaling",
        "backend": "python_numpy_cpu_f64",
        "scaling_rows": perf_rows,
    }
    return obs, perf_obs


def main() -> None:
    obs, perf = run_phase8b()
    out_dir = Path(__file__).resolve().parent
    (out_dir / "observations_phase8b.json").write_text(
        json.dumps(obs, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "observations_phase8b_perf.json").write_text(
        json.dumps(perf, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(obs, indent=2))
    print("\n--- Multi-Layer Scaling Benchmark (Python NumPy CPU f64) ---")
    for r in perf["scaling_rows"]:
        print(
            f"L={r['n_layers']}, T={r['seq_len']:3d}, d={r['d_model']:3d}: "
            f"{r['numpy_median_ms']:.3f} ms | FLOPs={r['flops_total']:,} | mem={r['est_neir_memory_bytes']:,} B"
        )


if __name__ == "__main__":
    main()
