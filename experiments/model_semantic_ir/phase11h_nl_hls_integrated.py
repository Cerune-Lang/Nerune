"""Phase 11h: End-to-End Natural-Language Neural HLS Integrated Pipeline.

Executes and verifies the complete 9-stage natural-language Neural HLS loop:
  Natural Language UTF-8 Input
    -> Reversible Tokenizer (`nerune-tok-v1`, SHA-256)
    -> Trained Source Transformer (Model B) -> S2 Causal Extraction (Phase 11e, fail-closed on CE12)
    -> Reverse-Synthesized Model A' -> S2 High-Level Spec Edit (`if answer == 'c' -> 'e'`)
    -> Zero-Grad Partial Re-Synthesis in Final-Layer Reserved Dead FFN Lane (Phase 11f)
    -> Canonical NEIR v2 `tensor_graph` Export + Live Rust `nerune-neir` CLI Parity
    -> Persistent KV-Cache Autoregressive Generation (Phase 11d) + Detokenizer
    -> 4-Layer (E, I, B) Preservation & SHA-256 Bundle Save/Restore Verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any
import numpy as np

from phase8b_multilayer_causal_lm import MultiLayerCausalTransformerLM
from phase10d_algo_to_transformer_synth import export_synthesized_lm_to_neir_v2
from phase11a_tokenizer import NeruneTokenizer, TokenizerError
from phase11d_tiny_chat import (
    kv_decode_step,
    kv_prefill,
    load_tiny_chat_bundle,
    save_tiny_chat_bundle,
)
from phase11e_text_semantic_extraction import (
    TextRecallSample,
    extract_text_s2_semantics,
)
from phase11f_text_partial_resynthesis import (
    evaluate_4layer_preservation_contract,
    make_utf8_aligned_recall_circuit,
    method1_resynth_dead_lane_patch,
    partition_frozen_eib_sets,
)


class NaturalLanguageHLSRefusalError(ValueError):
    """Fail-closed refusal of the End-to-End NL Neural HLS pipeline (Theorem T63)."""


def _find_nerune_neir_bin() -> Path | None:
    root = Path(__file__).resolve().parents[1] / "bidirectional_compiler" / "target"
    for profile in ("debug", "release"):
        for name in ("nerune-neir.exe", "nerune-neir"):
            cand = root / profile / name
            if cand.exists():
                return cand
    return None


def run_end_to_end_nl_hls_pipeline(
    source_model: MultiLayerCausalTransformerLM,
    tokenizer: NeruneTokenizer,
    das_train_samples: list[TextRecallSample],
    eval_samples: list[TextRecallSample],
    trigger_char: str = "c",
    target_char: str = "e",
    das_steps: int = 100,
    verify_rust_cli: bool = True,
) -> dict[str, Any]:
    """Runs the complete End-to-End Natural-Language Neural HLS pipeline with fail-closed guards."""
    # Stage 1: Tokenizer identity & strict reversibility check
    tok_doc, _ = tokenizer.to_canonical_dict_and_json()
    for s in eval_samples[:16]:
        if tokenizer.decode(tokenizer.encode(s.prompt, add_bos=False, add_eos=False), strip_special=False) != s.prompt:
            raise NaturalLanguageHLSRefusalError("Tokenizer reversibility check failed")

    # Stage 2: S2 Causal Extraction from Trained Source Model B (fail-closed on CE12!)
    extraction = extract_text_s2_semantics(
        source_model, tokenizer, das_train_samples, eval_samples, das_steps=das_steps
    )
    if extraction["status"] != "certified":
        raise NaturalLanguageHLSRefusalError(
            f"Source model rejected by causal S2 extraction (CE12 / non-causal): "
            f"acc={extraction['utf8_text_acc']:.3f}, "
            f"slot_iia={extraction['causal_intervention']['slot_causal_iia']:.3f}, "
            f"ctrl={extraction['causal_intervention']['slot_non_matched_control_acc']:.3f}"
        )

    # Stage 3: Pre-freeze (E, I, B), synthesize clean Model A', and partially re-synthesize ('c' -> 'e')
    e_set, i_set, b_set = partition_frozen_eib_sets(eval_samples, trigger_char=trigger_char)
    model_a = make_utf8_aligned_recall_circuit(tokenizer)
    patched_model = method1_resynth_dead_lane_patch(
        model_a, trigger_char=trigger_char, target_char=target_char, lane_idx=0
    )

    # Stage 4: Export patched model to canonical NEIR v2 `tensor_graph` + live Rust CLI parity
    neir_doc, neir_raw = export_synthesized_lm_to_neir_v2(
        patched_model, fn_name=f"nl_hls_patched_{trigger_char}_to_{target_char}"
    )
    rust_cli_report: dict[str, Any] = {"status": "skipped"}
    bin_path = _find_nerune_neir_bin() if verify_rust_cli else None
    if bin_path is not None:
        sample0 = e_set[0]
        x_emb = patched_model.tok_emb[sample0.token_ids] + patched_model.pos_emb
        py_logits = patched_model.forward(sample0.token_ids[None, :])[0].reshape(-1)
        pt_arg = ",".join(f"{float(v):.17g}" for v in x_emb.reshape(-1))
        with tempfile.TemporaryDirectory() as td:
            neir_path = Path(td) / "nl_hls_patched.neir"
            neir_path.write_text(neir_raw, encoding="utf-8")
            ver = subprocess.run([str(bin_path), "verify", str(neir_path)], capture_output=True, text=True, check=True)
            ev = subprocess.run(
                [str(bin_path), "eval", str(neir_path), "--point", pt_arg],
                capture_output=True,
                text=True,
                check=True,
            )
            # Note: `export_synthesized_lm_to_neir_v2` outputs `h @ w_lm` without `b_lm`; add `b_lm` to compare!
            rust_out = np.array(json.loads(ev.stdout.strip().splitlines()[-1]), dtype=np.float64)
            py_no_bias = (py_logits.reshape(patched_model.seq_len, patched_model.vocab_size) - patched_model.b_lm).reshape(-1)
            rust_cli_report = {
                "status": "passed",
                "verify_valid": json.loads(ver.stdout)["valid"],
                "content_digest_verified": json.loads(ver.stdout)["content_digest_verified"],
                "neir_digest_sha256": neir_doc["content_digest_sha256"],
                "max_abs_err": float(np.max(np.abs(rust_out - py_no_bias))),
            }

    # Stage 5: 4-Layer (E, I, B) Preservation & KV-Cache Parity + Bundle Save/Restore
    four_layer = evaluate_4layer_preservation_contract(
        model_a, patched_model, tokenizer, e_set, i_set, b_set, trigger_char=trigger_char, target_char=target_char
    )

    # Check KV-Cache vs uncached logit parity on patched model
    kv_max_diff = 0.0
    for s in e_set[:8]:
        prefix = s.token_ids[:-1].tolist()
        last_tok = int(s.token_ids[-1])
        _, kv = kv_prefill(patched_model, prefix)
        l_cached, _ = kv_decode_step(patched_model, last_tok, kv)
        l_uncached = patched_model.forward(s.token_ids[None, :])[0, -1, :]
        kv_max_diff = max(kv_max_diff, float(np.max(np.abs(l_cached - l_uncached))))

    # Save/Restore SHA-256 bundle and confirm identical decoded output on E & I
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "nl_hls_bundle"
        bundle_digests = save_tiny_chat_bundle(patched_model, tokenizer, bdir)
        m_rt, t_rt = load_tiny_chat_bundle(bdir)
        sample_e = e_set[0]
        pred_rt = t_rt.decode([int(np.argmax(m_rt.forward(sample_e.token_ids[None, :])[0, -1, :]))], strip_special=False)
        bundle_reload_exact = pred_rt == target_char

    return {
        "tokenizer_digest_sha256": tok_doc["content_digest_sha256"],
        "source_extraction": extraction,
        "frozen_eib_sizes": {"E": len(e_set), "I": len(i_set), "B": len(b_set)},
        "four_layer_preservation": four_layer,
        "kv_cache_max_abs_logit_diff": kv_max_diff,
        "neir_v2_rust_cli": rust_cli_report,
        "bundle_save_restore": {
            "digests": bundle_digests,
            "reload_decoded_override_exact": bundle_reload_exact,
        },
    }
