"""Runner for Phase 9a: Causal Abstraction & Human-Readable Algorithm Extraction.
Contrasts:
  1. Aligned Induction-Head 2-Layer Causal Transformer -> 100% held-out acc & 100% IIA
  2. Memorized 96-seq 2-Layer Causal Transformer -> 100% train acc YET fails Causal Abstraction (CE12)
Generates frozen `observations_phase9a.json`."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from phase8b_multilayer_causal_lm import (
    make_induction_recall_dataset,
    make_multilayer_causal_lm,
    train_induction_lm,
)
from phase9a_causal_abstraction import (
    discover_induction_head_roles,
    evaluate_causal_abstraction,
    format_human_readable_algorithm_report,
    make_aligned_induction_head_lm,
)


def run_phase9a() -> dict:
    # 1. Aligned Induction-Head 2-Layer Causal Transformer on unseen held-out sequences
    test_xs, test_ys = make_induction_recall_dataset(num_seqs=64, seq_len=8, vocab_size=8, seed=99999)
    aligned = make_aligned_induction_head_lm(vocab_size=8, seq_len=8)
    aligned_acc = float(np.mean(np.argmax(aligned.forward(test_xs)[:, -1, :], axis=-1) == test_ys[:, -1]))
    aligned_roles = discover_induction_head_roles(aligned, test_xs)
    aligned_ca = evaluate_causal_abstraction(aligned, test_xs, test_ys, max_pairs=48)
    aligned_report = format_human_readable_algorithm_report(aligned_roles, aligned_ca, "Aligned Induction-Head LM")

    # 2. Memorized 96-seq 2-Layer Causal Transformer (CE12 empirical contrast: 100% train acc != causal alignment)
    mem_xs, mem_ys = make_induction_recall_dataset(num_seqs=96, seq_len=8, vocab_size=8, seed=2026)
    memorized = make_multilayer_causal_lm(
        n_layers=2,
        vocab_size=8,
        seq_len=8,
        d_model=16,
        n_heads=2,
        d_ff=32,
        seed=2026,
        reserve_dead_ffn_all_layers=False,
    )
    mem_train = train_induction_lm(memorized, mem_xs, mem_ys, steps=160, lr=0.025)
    mem_heldout_acc = float(np.mean(np.argmax(memorized.forward(test_xs)[:, -1, :], axis=-1) == test_ys[:, -1]))
    mem_roles = discover_induction_head_roles(memorized, mem_xs[:32])
    mem_ca = evaluate_causal_abstraction(memorized, mem_xs, mem_ys, max_pairs=48)
    mem_report = format_human_readable_algorithm_report(mem_roles, mem_ca, "Memorized 96-seq LM (CE12)")

    return {
        "schema": "nerune-phase9a-observations-v1",
        "phase": "9a_causal_abstraction_human_readable_algorithm",
        "aligned_induction_lm": {
            "heldout_query_acc": aligned_acc,
            "head_role_discovery": aligned_roles,
            "causal_abstraction": aligned_ca,
            "certified_faithful": aligned_ca["matched_iia"] >= 0.95 and aligned_ca["control_preservation_rate"] >= 0.95,
            "human_readable_report": aligned_report,
        },
        "ce12_memorized_lm_unaligned_contrast": {
            "train_query_acc": mem_train["final_query_acc"],
            "heldout_query_acc": mem_heldout_acc,
            "head_role_discovery": mem_roles,
            "causal_abstraction": mem_ca,
            "counterexample_triggered": mem_train["final_query_acc"] >= 0.95 and mem_ca["matched_iia"] < 0.50,
            "human_readable_report": mem_report,
        },
    }


def main() -> None:
    obs = run_phase9a()
    out_path = Path(__file__).resolve().parent / "observations_phase9a.json"
    out_path.write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")
    print(obs["aligned_induction_lm"]["human_readable_report"])
    print(obs["ce12_memorized_lm_unaligned_contrast"]["human_readable_report"])


if __name__ == "__main__":
    main()
