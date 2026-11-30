"""Runner for Phase 9b: Generalized Random-Init Induction LM + Distributed Alignment Search (DAS).
Generates frozen `observations_phase9b.json`."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from phase8b_multilayer_causal_lm import make_induction_recall_dataset
from phase9a_causal_abstraction import find_match_slot, run_layer0_slot_interchange_intervention
from phase9b_das_subspace_abstraction import (
    evaluate_subspace_interchange_iia,
    fit_axis_aligned_subspace,
    fit_das_orthogonal_subspace,
    make_cross_key_pairs,
    train_generalized_induction_lm,
)


def run_phase9b() -> dict:
    model, train_info = train_generalized_induction_lm(steps=700, lr=0.01, seed=42)

    # Disjoint train/test pools for DAS fitting vs held-out counterfactual evaluation
    das_tr_xs, das_tr_ys = make_induction_recall_dataset(num_seqs=120, seq_len=6, vocab_size=6, seed=70001)
    das_te_xs, das_te_ys = make_induction_recall_dataset(num_seqs=120, seq_len=6, vocab_size=6, seed=80002)
    train_pairs = make_cross_key_pairs(das_tr_xs, das_tr_ys, max_pairs=64)
    test_pairs = make_cross_key_pairs(das_te_xs, das_te_ys, max_pairs=64)

    # 1. Same-key full-slot IIA & control on held-out sequences
    same_hits, ctrl_hits = 0, 0
    n_same = 64
    for i in range(n_same):
        base = das_te_xs[i]
        slot = find_match_slot(base)
        v_base = int(das_te_ys[i, -1])
        v_new = (v_base + 1) % 5
        src_same = base.copy()
        src_same[2 * slot + 1] = v_new
        if run_layer0_slot_interchange_intervention(model, base, src_same, 2 * slot + 1, 2 * slot + 1) == v_new:
            same_hits += 1
        other = 1 - slot
        src_ctrl = base.copy()
        src_ctrl[2 * other + 1] = (int(base[2 * other + 1]) + 1) % 5
        if run_layer0_slot_interchange_intervention(model, base, src_ctrl, 2 * other + 1, 2 * other + 1) == v_base:
            ctrl_hits += 1

    # 2. Cross-key full-slot IIA (P = I, rank=d_model: overwrites bound key -> fails!)
    full_eye = np.eye(model.d_model, dtype=np.float64)
    cross_key_full_slot_iia = evaluate_subspace_interchange_iia(model, test_pairs, full_eye)

    # 3. Cross-key axis-aligned standard-basis baseline (P = diag(m), rank=6, greedy best coordinates)
    u_axis, axis_coords = fit_axis_aligned_subspace(model, train_pairs, rank=6)
    cross_key_axis_aligned_iia = evaluate_subspace_interchange_iia(model, test_pairs, u_axis)

    # 4. Cross-key DAS orthogonal rotated subspace IIA (P = U U^T, rank=6, preserving key+pos in I - P!)
    u_das, das_stats = fit_das_orthogonal_subspace(model, train_pairs, rank=6, steps=120, lr=0.08, seed=2026)
    cross_key_das_heldout_iia = evaluate_subspace_interchange_iia(model, test_pairs, u_das)

    return {
        "schema": "nerune-phase9b-observations-v1",
        "phase": "9b_trained_generalized_induction_and_das_subspace_abstraction",
        "training": train_info,
        "same_key_full_slot": {
            "trials": n_same,
            "same_key_iia": same_hits / float(n_same),
            "unmatched_slot_control_preservation": ctrl_hits / float(n_same),
        },
        "cross_key_das_comparison": {
            "train_pairs": len(train_pairs),
            "heldout_test_pairs": len(test_pairs),
            "full_slot_cross_key_iia_P_eq_I": cross_key_full_slot_iia,
            "axis_aligned_rank6_coords": axis_coords,
            "axis_aligned_rank6_cross_key_iia": cross_key_axis_aligned_iia,
            "das_fit_stats": das_stats,
            "das_rotated_rank6_heldout_cross_key_iia": cross_key_das_heldout_iia,
            "das_beats_full_slot_and_axis_aligned": (
                cross_key_das_heldout_iia >= 0.85
                and cross_key_das_heldout_iia > cross_key_full_slot_iia + 0.30
                and cross_key_das_heldout_iia > cross_key_axis_aligned_iia
            ),
        },
    }


def main() -> None:
    obs = run_phase9b()
    out_path = Path(__file__).resolve().parent / "observations_phase9b.json"
    out_path.write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(obs, indent=2))


if __name__ == "__main__":
    main()
