"""Run Phase 11h: End-to-End Natural-Language Neural HLS Integrated Pipeline + Fail-Closed Controls.
Generates frozen `observations_phase11h.json`."""

from __future__ import annotations

import json
from pathlib import Path

from phase11a_tokenizer import NeruneTokenizer, TokenizerError
from phase11e_text_semantic_extraction import (
    make_utf8_recall_batch,
    train_generalized_text_recall_lm,
    train_memorized_text_recall_lm,
)
from phase11h_nl_hls_integrated import (
    NaturalLanguageHLSRefusalError,
    run_end_to_end_nl_hls_pipeline,
)


def main() -> None:
    tok = NeruneTokenizer.byte_tokenizer()
    das_train = make_utf8_recall_batch(128, tok, seed=118101)
    eval_heldout = make_utf8_recall_batch(160, tok, seed=118102)

    # 1. End-to-End Success on Generalized UTF-8 Model B
    model_gen, _ = train_generalized_text_recall_lm(tok, steps=850, batch_size=64, lr=0.01, seed=42)
    e2e_report = run_end_to_end_nl_hls_pipeline(
        model_gen, tok, das_train, eval_heldout, trigger_char="c", target_char="e", das_steps=100
    )

    # 2. Fail-Closed Control 1: CE12 Memorized UTF-8 Model rejected
    mem_set = make_utf8_recall_batch(48, tok, seed=115777)
    model_mem, _ = train_memorized_text_recall_lm(tok, mem_set, steps=220, lr=0.02, seed=777)
    ce12_rejected = False
    try:
        run_end_to_end_nl_hls_pipeline(model_mem, tok, mem_set, mem_set, das_steps=40, verify_rust_cli=False)
    except NaturalLanguageHLSRefusalError:
        ce12_rejected = True

    # 3. Fail-Closed Control 2: Invalid UTF-8 rejected at Tokenizer gate
    invalid_utf8_rejected = False
    try:
        tok.encode_bytes(b"\xED\xA0\x80")
    except TokenizerError:
        invalid_utf8_rejected = True

    obs = {
        "phase": "11h",
        "title": "End-to-End Natural-Language Neural HLS Integrated Pipeline & Critical Audit",
        "end_to_end_pipeline": e2e_report,
        "fail_closed_controls": {
            "ce12_memorized_source_rejected": ce12_rejected,
            "invalid_utf8_input_rejected": invalid_utf8_rejected,
        },
    }

    out_path = Path(__file__).resolve().parent / "observations_phase11h.json"
    out_path.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    fl = e2e_report["four_layer_preservation"]
    print(
        f"Phase 11h E2E: E_str={fl['layer1_string']['E_override_acc']:.3f}, "
        f"I_str={fl['layer1_string']['I_preservation_acc']:.3f}, "
        f"B_str={fl['layer1_string']['B_boundary_preservation_acc']:.3f}, "
        f"I_logit_diff={fl['layer3_logit_max_abs_diff']['I_max_abs_diff']:.3e}, "
        f"kv_diff={e2e_report['kv_cache_max_abs_logit_diff']:.3e}, "
        f"rust={e2e_report['neir_v2_rust_cli']}, "
        f"bundle_ok={e2e_report['bundle_save_restore']['reload_decoded_override_exact']}"
    )
    print(f"Fail-closed: CE12={ce12_rejected}, invalid_utf8={invalid_utf8_rejected}")


if __name__ == "__main__":
    main()
