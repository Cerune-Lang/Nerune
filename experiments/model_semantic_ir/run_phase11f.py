"""Run Phase 11f: Natural-Language Partial Re-Synthesis 4-Way Comparison & 4-Layer Preservation Contract.
Generates frozen `observations_phase11f.json`."""

from __future__ import annotations

import json
from pathlib import Path

from phase11a_tokenizer import NeruneTokenizer
from phase11e_text_semantic_extraction import (
    make_utf8_recall_batch,
    train_generalized_text_recall_lm,
)
from phase11f_text_partial_resynthesis import (
    evaluate_4layer_preservation_contract,
    make_utf8_aligned_recall_circuit,
    method1_resynth_dead_lane_patch,
    method2_direct_edit_on_trained_model,
    method3_finetune_on_edit_set,
    partition_frozen_eib_sets,
)


def main() -> None:
    tok = NeruneTokenizer.byte_tokenizer()

    # Pre-freeze held-out (E, I, B) BEFORE any edit!
    eval_all = make_utf8_recall_batch(200, tok, seed=116999)
    e_set, i_set, b_set = partition_frozen_eib_sets(eval_all, trigger_char="c")
    calib_set = make_utf8_recall_batch(160, tok, seed=116100)
    e_calib, _, _ = partition_frozen_eib_sets(calib_set, trigger_char="c")

    # Base models: Model A (reverse-synthesized exact UTF-8 circuit) & Model B (gradient-trained dense)
    model_a = make_utf8_aligned_recall_circuit(tok)
    model_b, train_b_info = train_generalized_text_recall_lm(tok, steps=850, batch_size=64, lr=0.01, seed=42)

    # Method 1: Reverse-synthesized Model A' + Final-layer dead FFN lane (0 grad, 0 extra params)
    m1_edited = method1_resynth_dead_lane_patch(model_a, trigger_char="c", target_char="e", lane_idx=0)
    rep1 = evaluate_4layer_preservation_contract(model_a, m1_edited, tok, e_set, i_set, b_set)

    # Method 2: Direct final-layer FFN edit on gradient-trained Model B (0 grad, 0 extra params)
    m2_edited = method2_direct_edit_on_trained_model(model_b, calib_set, tok, trigger_char="c", target_char="e")
    rep2 = evaluate_4layer_preservation_contract(model_b, m2_edited, tok, e_set, i_set, b_set)

    # Method 3: Gradient Fine-Tuning baseline on E only (40 Adam steps)
    m3_edited = method3_finetune_on_edit_set(model_b, e_calib, tok, target_char="e", steps=40, lr=0.01)
    rep3 = evaluate_4layer_preservation_contract(model_b, m3_edited, tok, e_set, i_set, b_set)

    # Method 4: External Rule-Based Post-Processor (outside weights)
    rep4 = evaluate_4layer_preservation_contract(
        model_b, model_b, tok, e_set, i_set, b_set, external_rule_override=True
    )

    obs = {
        "phase": "11f",
        "title": "Natural-Language Partial Re-Synthesis: 4-Layer Preservation & 4-Way Comparison",
        "frozen_eib_sizes": {"E": len(e_set), "I": len(i_set), "B": len(b_set)},
        "model_b_train_acc": train_b_info["heldout_utf8_text_acc"],
        "methods": {
            "method1_resynth_dead_lane": {
                "grad_steps": 0,
                "weights_modified": True,
                "metrics": rep1,
            },
            "method2_direct_edit_trained_model": {
                "grad_steps": 0,
                "weights_modified": True,
                "metrics": rep2,
            },
            "method3_finetune_on_E": {
                "grad_steps": 40,
                "weights_modified": True,
                "metrics": rep3,
            },
            "method4_external_rule_postproc": {
                "grad_steps": 0,
                "weights_modified": False,
                "metrics": rep4,
            },
        },
    }

    out_path = Path(__file__).resolve().parent / "observations_phase11f.json"
    out_path.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    for name, entry in obs["methods"].items():
        m = entry["metrics"]
        print(
            f"{name:34s}: E_str={m['layer1_string']['E_override_acc']:.3f}, "
            f"I_str={m['layer1_string']['I_preservation_acc']:.3f}, "
            f"B_str={m['layer1_string']['B_boundary_preservation_acc']:.3f}, "
            f"I_logit_diff={m['layer3_logit_max_abs_diff']['I_max_abs_diff']:.3e}, "
            f"gen_seq_I={m['layer4_autoregressive_seq_preservation_I']:.3f}"
        )


if __name__ == "__main__":
    main()
