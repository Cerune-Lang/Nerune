"""Run Phase 11e: Natural-Language Level Semantic Extraction (Generalized UTF-8 LM vs CE12 Memorizer).
Generates frozen `observations_phase11e.json`."""

from __future__ import annotations

import json
from pathlib import Path

from phase11a_tokenizer import NeruneTokenizer
from phase11e_text_semantic_extraction import (
    extract_text_s2_semantics,
    make_utf8_recall_batch,
    train_generalized_text_recall_lm,
    train_memorized_text_recall_lm,
)


def main() -> None:
    tok = NeruneTokenizer.byte_tokenizer()

    # 1. Generalized UTF-8 Real-Text Model (online-batch trained, weight-tied)
    model_gen, gen_train_info = train_generalized_text_recall_lm(tok, steps=850, batch_size=64, lr=0.01, seed=42)
    das_train = make_utf8_recall_batch(128, tok, seed=115801)
    eval_heldout = make_utf8_recall_batch(128, tok, seed=115802)
    rep_gen = extract_text_s2_semantics(model_gen, tok, das_train, eval_heldout, das_steps=120)

    # 2. Memorized UTF-8 Real-Text Model (fixed 48-string overfit -> Real-Text CE12)
    mem_train_set = make_utf8_recall_batch(48, tok, seed=115777)
    model_mem, mem_train_info = train_memorized_text_recall_lm(tok, mem_train_set, steps=220, lr=0.02, seed=777)
    # Evaluate on held-out AND on its OWN training set (where acc=100% and linear probe ~100%!)
    rep_mem_heldout = extract_text_s2_semantics(model_mem, tok, das_train, eval_heldout, das_steps=80)
    rep_mem_on_train = extract_text_s2_semantics(model_mem, tok, mem_train_set, mem_train_set, das_steps=80)

    obs = {
        "phase": "11e",
        "title": "Natural-Language Level Semantic Extraction (Correlation Probe vs Causal DAS IIA on UTF-8 Text)",
        "generalized_utf8_model": {
            "train_info": gen_train_info,
            "extraction": rep_gen,
        },
        "memorized_utf8_ce12_model": {
            "train_info": mem_train_info,
            "extraction_on_heldout": rep_mem_heldout,
            "extraction_on_own_train_set": rep_mem_on_train,
        },
    }

    out_path = Path(__file__).resolve().parent / "observations_phase11e.json"
    out_path.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Generalized UTF-8 LM: status={rep_gen['status']}, text_acc={rep_gen['utf8_text_acc']:.3f}, "
        f"probe_acc={rep_gen['correlational_linear_probe_acc']:.3f}, "
        f"slot_IIA={rep_gen['causal_intervention']['slot_causal_iia']:.3f}, "
        f"slot_ctrl={rep_gen['causal_intervention']['slot_non_matched_control_acc']:.3f}, "
        f"DAS_qpos_IIA={rep_gen['causal_intervention']['das_query_bottleneck_iia']:.3f}"
    )
    print(
        f"Memorized CE12 (on OWN train set): status={rep_mem_on_train['status']}, "
        f"text_acc={rep_mem_on_train['utf8_text_acc']:.3f}, "
        f"probe_acc={rep_mem_on_train['correlational_linear_probe_acc']:.3f}, "
        f"slot_IIA={rep_mem_on_train['causal_intervention']['slot_causal_iia']:.3f}, "
        f"slot_ctrl={rep_mem_on_train['causal_intervention']['slot_non_matched_control_acc']:.3f}"
    )


if __name__ == "__main__":
    main()
