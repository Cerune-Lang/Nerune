"""Run Phase 11g: Cross-Tokenizer String-Level SEC (Byte vs BPE), Boundary-Fusion Counterexample,
and 1.3M Osaka Model String-Level Forensics.
Generates frozen `observations_phase11g.json`."""

from __future__ import annotations

import json
from pathlib import Path

from phase11a_tokenizer import BYTE_OFFSET, MergeRule, NeruneTokenizer
from phase11g_cross_tokenizer_sec import (
    _make_prefix_aware_recall_lm,
    evaluate_string_level_sec,
    make_string_recall_items,
    run_osaka_model_string_sec_forensics,
)


def main() -> None:
    items = make_string_recall_items(num_items=128, seed=11701)

    # 1. Byte Tokenizer (V=260, "Q:" -> 2 tokens -> 8 tokens/prompt) vs
    #    Prefix-BPE Tokenizer (V=261, merges "Q"+":" -> 260 -> 7 tokens/prompt)
    #    AND different model architecture (L=2, d=20 vs L=3, d=24, rotated basis Q)!
    tok_byte = NeruneTokenizer.byte_tokenizer()
    tok_bpe_prefix = NeruneTokenizer(
        kind="bpe",
        merges=[MergeRule(left=BYTE_OFFSET + ord("Q"), right=BYTE_OFFSET + ord(":"), merged=260)],
    )
    model_byte = _make_prefix_aware_recall_lm(tok_byte, prefix_token_len=2, n_layers=2, d_model=20, d_ff=40)
    model_bpe = _make_prefix_aware_recall_lm(
        tok_bpe_prefix, prefix_token_len=1, n_layers=3, d_model=24, d_ff=48, rotate_seed=11707
    )
    sec_byte_vs_bpe = evaluate_string_level_sec(model_byte, tok_byte, model_bpe, tok_bpe_prefix, items)

    # 2. Boundary-Fusion Counterexample: BPE ALSO merges key+value ("a"+"b" -> 261),
    #    fusing a key-value pair into 1 token and breaking fixed-slot token transfer!
    tok_bpe_fused = NeruneTokenizer(
        kind="bpe",
        merges=[
            MergeRule(left=BYTE_OFFSET + ord("Q"), right=BYTE_OFFSET + ord(":"), merged=260),
            MergeRule(left=BYTE_OFFSET + ord("a"), right=BYTE_OFFSET + ord("b"), merged=261),
        ],
    )
    model_bpe_fused = _make_prefix_aware_recall_lm(
        tok_bpe_fused, prefix_token_len=1, n_layers=2, d_model=20, d_ff=40
    )
    # Test specifically on items containing the fused substring "ab"
    fused_items = [it for it in items if "ab" in it.prompt]
    sec_boundary_ce = evaluate_string_level_sec(
        model_byte, tok_byte, model_bpe_fused, tok_bpe_fused, fused_items
    )

    # 3. 1.3M Osaka Model String-Level SEC & Attention/Dead-Lane Forensics (if checkpoint present)
    osaka_ckpt = Path(__file__).resolve().parent / "checkpoints" / "phase11c_plus_overnight" / "latest"
    osaka_forensics = run_osaka_model_string_sec_forensics(osaka_ckpt)

    obs = {
        "phase": "11g",
        "title": "Cross-Tokenizer String-Level SEC (Byte vs BPE), Boundary-Fusion CE & 1.3M Osaka Forensics",
        "cross_tokenizer_sec_byte_vs_bpe": sec_byte_vs_bpe,
        "boundary_fusion_counterexample": {
            "fused_pair": "ab -> token_261",
            "affected_items_count": len(fused_items),
            "sec_result": sec_boundary_ce,
        },
        "osaka_1_3m_model_forensics": osaka_forensics,
    }

    out_path = Path(__file__).resolve().parent / "observations_phase11g.json"
    out_path.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Byte(V=260, len=8, L=2, d=20) vs BPE(V=261, len=7, L=3, d=24, rot Q): "
        f"equivalent={sec_byte_vs_bpe['equivalent']}, "
        f"str_agree={sec_byte_vs_bpe['string_io_agreement']:.3f}, "
        f"X_iia={sec_byte_vs_bpe['model_x']['string_span_iia']:.3f}, "
        f"Y_iia={sec_byte_vs_bpe['model_y']['string_span_iia']:.3f}"
    )
    print(
        f"Boundary-Fusion CE ('ab'->261, n={len(fused_items)}): "
        f"equivalent={sec_boundary_ce['equivalent']}, "
        f"Y_acc={sec_boundary_ce['model_y']['string_spec_acc']:.3f}, "
        f"Y_lens={sec_boundary_ce['model_y']['token_lengths_observed']}"
    )
    if osaka_forensics["status"] == "executed":
        print(
            f"Osaka 1.3M Forensics: verdict={osaka_forensics['string_sec_verdict']}, "
            f"train_cities={osaka_forensics['train_cities_span_swap']['exact_match_acc']:.3f}, "
            f"unseen_cities={osaka_forensics['unseen_cities_span_swap']['exact_match_acc']:.3f}, "
            f"max_attn_kanazawa={osaka_forensics['max_attention_on_kanazawa_all_16_heads']:.3e}, "
            f"dead_383_intact={osaka_forensics['reserved_dead_lane_383_integrity']['certified_dead_after_18000_steps']}"
        )


if __name__ == "__main__":
    main()
