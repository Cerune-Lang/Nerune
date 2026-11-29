"""Runner for Phase 8a: Trained Causal Transformer LM Verification & Scaling Benchmark.
Generates frozen `observations_phase8a.json` and `observations_phase8a_perf.json`."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import numpy as np

from phase8a_trained_causal_transformer import (
    benchmark_causal_transformer_scaling,
    certify_ffn_dead_units_post_ln,
    make_causal_transformer_lm,
    make_sequence_dataset,
    train_causal_transformer,
)


def run_phase8a() -> tuple[dict, dict]:
    xs, ys = make_sequence_dataset(num_seqs=64, seq_len=8, vocab_size=8, seed=2026)
    model = make_causal_transformer_lm(
        vocab_size=8,
        seq_len=8,
        d_model=16,
        n_heads=2,
        d_ff=32,
        seed=2026,
        use_final_ln=False,
        reserve_dead_ffn=True,
    )
    train_stats = train_causal_transformer(model, xs, ys, steps=120, lr=0.03)

    # RQ8a-1a: Trained Multi-Head S_H x prod GL(d_h) x GL(d_h) gauge invariance
    rng = np.random.default_rng(123)
    base_logits = model.forward(xs[:8])
    gauged = copy.deepcopy(model)
    # Swap heads 0 <-> 1 and apply invertible GL(d_h) transforms to each head
    d_h = model.d_head
    new_wq, new_wk, new_wv, new_wo = [], [], [], []
    for h in [1, 0]:
        m_qk = np.eye(d_h) + 0.2 * rng.normal(size=(d_h, d_h))
        m_ov = np.eye(d_h) + 0.2 * rng.normal(size=(d_h, d_h))
        new_wq.append(model.w_q[h] @ m_qk)
        new_wk.append(model.w_k[h] @ np.linalg.inv(m_qk).T)
        new_wv.append(model.w_v[h] @ m_ov)
        new_wo.append(np.linalg.inv(m_ov) @ model.w_o[h])
    gauged.w_q = np.stack(new_wq, axis=0)
    gauged.w_k = np.stack(new_wk, axis=0)
    gauged.w_v = np.stack(new_wv, axis=0)
    gauged.w_o = np.stack(new_wo, axis=0)
    gauge_max_err = float(np.max(np.abs(gauged.forward(xs[:8]) - base_logits)))

    # RQ8a-1b: Trained causal prefix invariance (exact 0.0 future leakage) + KV-cache parity
    xs_mut = xs[:8].copy()
    xs_mut[:, -1] = (xs_mut[:, -1] + 3) % 8  # alter last token only
    mut_logits = model.forward(xs_mut)
    prefix_future_leakage = float(np.max(np.abs(mut_logits[:, :-1, :] - base_logits[:, :-1, :])))
    kv_logits = model.forward_kv_cache(xs[:8])
    kv_cache_max_err = float(np.max(np.abs(kv_logits - base_logits)))

    # RQ8a-2: Trained-model FFN dead-lane certification (T8) & localized E/I edit
    dead_units = certify_ffn_dead_units_post_ln(model)
    assert len(dead_units) >= 1, "Expected reserved dead FFN lane to remain certified dead"
    dead_idx = dead_units[0]

    # Collect post-LN2 hidden activations on evaluation batch to pick a real split plane
    _, base_cache = model.forward_with_cache(xs[:16])
    ln2_acts = base_cache["block"]["ln2"]  # [16, 8, 16]
    # Gate on coordinate 0 of ln2 > 0.5 -> boosts residual coordinate 0 by +2.0 * ReLU(ln2[0] - 0.5)
    edited = copy.deepcopy(model)
    edited.w_1[:, dead_idx] = 0.0
    edited.w_1[0, dead_idx] = 1.0
    edited.b_1[dead_idx] = -0.5
    edited.w_2[dead_idx, :] = 0.0
    edited.w_2[dead_idx, 0] = 2.0

    base_logits_16 = model.forward(xs[:16])
    ed_logits = edited.forward(xs[:16])
    mask_i = ln2_acts[:, :, 0] <= 0.5
    mask_e = ln2_acts[:, :, 0] > 0.5
    assert int(np.sum(mask_i)) > 0 and int(np.sum(mask_e)) > 0, "Expected non-empty E and I token regions"
    diff_logits = ed_logits - base_logits_16
    i_max_leakage = float(np.max(np.abs(diff_logits[mask_i])))
    expected_delta_e = (2.0 * (ln2_acts[mask_e, 0] - 0.5))[:, None] * model.w_lm[0:1, :]
    e_max_err = float(np.max(np.abs(diff_logits[mask_e] - expected_delta_e)))

    # CE10: Contrast with use_final_ln=True (identity LM head -> vocab logits = final_ln(h2))
    # Editing residual coordinate 0 alone leaks into non-target vocab logits via final LayerNorm!
    ce10_base = copy.deepcopy(model)
    ce10_base.use_final_ln = True
    ce10_base.w_lm = np.eye(model.d_model, model.vocab_size, dtype=np.float64)
    ce10_base.b_lm = np.zeros(model.vocab_size, dtype=np.float64)
    ce10_ed = copy.deepcopy(edited)
    ce10_ed.use_final_ln = True
    ce10_ed.w_lm = np.eye(model.d_model, model.vocab_size, dtype=np.float64)
    ce10_ed.b_lm = np.zeros(model.vocab_size, dtype=np.float64)
    ce10_diff = ce10_ed.forward(xs[:16]) - ce10_base.forward(xs[:16])
    # Non-target vocab coordinates (1..V-1) on E region must leak (> 1e-2) when final LN is present!
    ce10_non_target_leakage = float(np.max(np.abs(ce10_diff[mask_e, 1:])))

    obs = {
        "schema": "nerune-phase8a-observations-v1",
        "phase": "8a_trained_causal_transformer_lm_verification",
        "training": train_stats,
        "rq8a_1_trained_symmetry_and_causality": {
            "mha_gauge_max_logit_err": gauge_max_err,
            "causal_prefix_future_leakage": prefix_future_leakage,
            "exact_zero_future_leakage": prefix_future_leakage == 0.0,
            "kv_cache_max_logit_err": kv_cache_max_err,
        },
        "rq8a_2_trained_ffn_dead_lane_eib": {
            "certified_dead_units": dead_units,
            "num_i_tokens": int(np.sum(mask_i)),
            "num_e_tokens": int(np.sum(mask_e)),
            "i_region_max_logit_leakage": i_max_leakage,
            "exact_zero_i_leakage": i_max_leakage == 0.0,
            "e_region_max_logit_err": e_max_err,
        },
        "ce10_final_layernorm_cross_vocab_coupling": {
            "non_target_vocab_max_leakage_on_e": ce10_non_target_leakage,
            "counterexample_triggered": ce10_non_target_leakage > 1.0e-2,
        },
    }

    perf_rows = benchmark_causal_transformer_scaling(
        configs=[(4, 8), (8, 16), (16, 32), (32, 64), (64, 64), (64, 128), (128, 128), (256, 128)],
        repeats=3,
    )
    perf_obs = {
        "schema": "nerune-phase8a-perf-v1",
        "phase": "8a_causal_transformer_scaling_benchmark",
        "backend": "python_numpy_cpu_f64",
        "scaling_rows": perf_rows,
    }
    return obs, perf_obs


def main() -> None:
    obs, perf = run_phase8a()
    out_dir = Path(__file__).resolve().parent
    (out_dir / "observations_phase8a.json").write_text(
        json.dumps(obs, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "observations_phase8a_perf.json").write_text(
        json.dumps(perf, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(obs, indent=2))
    print("\n--- Scaling Benchmark (Python NumPy CPU f64) ---")
    for r in perf["scaling_rows"]:
        print(
            f"T={r['seq_len']:2d}, d={r['d_model']:2d}: "
            f"{r['numpy_median_ms']:.3f} ms | "
            f"FLOPs={r['flops_total']:,} (attn={100*r['attn_flop_share']:.1f}%) | "
            f"mem={r['est_neir_memory_bytes']:,} B"
        )


if __name__ == "__main__":
    main()
