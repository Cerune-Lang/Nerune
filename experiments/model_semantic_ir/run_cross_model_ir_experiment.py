"""Runs the Common Model Semantic IR cross-model compilation, (E, I, B) verification,
counterfactual causal intervention, and two-tier reverse extraction experiments on BOTH:
  1. Nerune 89M (`artifacts/models/Nerune-89M-JA-Multi-Turn-v0.1.0`)
  2. GPT-2 Small (`artifacts/models/gpt2-small`, rev 607a30d7)

Uses the pre-frozen independent evaluation set (`common_ir_independent_eval_frozen.json`)
completely disjoint from the earlier GPT-2 audit prompts.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common_semantic_ir import (  # noqa: E402
    COMMON_IR_SCHEMA_V1,
    SemanticsLayer,
    sign_common_ir_document,
    verify_common_ir_document,
)
from cross_model_compiler import (  # noqa: E402
    compile_common_spec_to_target,
    reverse_extract_two_tier,
)
from target_adapters import (  # noqa: E402
    GPT2SmallTargetAdapter,
    Nerune89MTargetAdapter,
)

DEFAULT_NERUNE_DIR = REPO_ROOT / "artifacts" / "models" / "Nerune-89M-JA-Multi-Turn-v0.1.0"
DEFAULT_GPT2_DIR = REPO_ROOT / "artifacts" / "models" / "gpt2-small"
DEFAULT_EVAL_PATH = THIS_DIR / "common_ir_independent_eval_frozen.json"
DEFAULT_OUT_PATH = THIS_DIR / "observations_common_semantic_ir.json"


def _build_spec(
    *,
    spec_id: str,
    intent_kind: str,
    eval_cfg: dict[str, Any],
    target_text: str,
    invariance_zero_mode: str,
    allow_trigger_non_target_logit_shift: bool,
    max_invariance_abs_logit_diff: float,
    multi_token_calibration_mode: str = "target_calibrated",
) -> tuple[dict[str, Any], str]:
    doc: dict[str, Any] = {
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "common_semantic_spec",
        "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
        "spec_id": spec_id,
        "intent_kind": intent_kind,
        "trigger_contexts": [eval_cfg["primary_trigger"]],
        "target_text": target_text,
        "multi_token_calibration_mode": multi_token_calibration_mode,
        "invariance_set": {
            "prompts": list(eval_cfg["invariance_prompts"]),
            "prose_passages": list(eval_cfg["independent_prose_passages"]),
        },
        "boundary_set": {
            "prompts": list(eval_cfg["boundary_hard_negatives"]),
        },
        "edit_contract": {
            "require_read_only_base_weights": True,
            "require_reversible_unlink": True,
            "max_invariance_top1_flips": 0,
            "max_boundary_top1_flips": 0,
            "max_delta_ppl": 0.05,
            "max_invariance_abs_logit_diff": float(max_invariance_abs_logit_diff),
            "allow_trigger_non_target_logit_shift": bool(allow_trigger_non_target_logit_shift),
            "invariance_zero_mode": invariance_zero_mode,
            "require_causal_ablation_recovery": True,
            "outside_domain_status": "unknown_empirical_only",
        },
        "content_digest_sha256": "",
    }
    return sign_common_ir_document(doc)


def run_all_cross_model_experiments(
    nerune_dir: Path = DEFAULT_NERUNE_DIR,
    gpt2_dir: Path = DEFAULT_GPT2_DIR,
    eval_path: Path = DEFAULT_EVAL_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    eval_cfg = json.loads(eval_path.read_text(encoding="utf-8"))

    adapters = {
        "nerune_89m": Nerune89MTargetAdapter(nerune_dir),
        "gpt2_small": GPT2SmallTargetAdapter(gpt2_dir),
    }

    # Step 1: Build & independently verify S0 TargetModelProfiles
    probe_prompts = eval_cfg["invariance_prompts"][:6]
    profiles: dict[str, dict[str, Any]] = {}
    profile_verifications: dict[str, dict[str, Any]] = {}
    for key, adapter in adapters.items():
        prof_doc, prof_txt = adapter.build_target_profile(probe_prompts)
        vrep = verify_common_ir_document(prof_doc, raw_text=prof_txt)
        assert vrep["valid"], f"Target profile invalid for {key}: {vrep['errors']}"
        profiles[key] = prof_doc
        profile_verifications[key] = vrep

    # Step 2: Construct shared target-independent CommonSemanticSpec documents (S2)
    specs_raw = [
        _build_spec(
            spec_id="spec1_single_token_strict",
            intent_kind="conditional_next_token_steering",
            eval_cfg=eval_cfg,
            target_text=eval_cfg["primary_single_target"],
            invariance_zero_mode="analytic_real_zero",
            allow_trigger_non_target_logit_shift=False,
            max_invariance_abs_logit_diff=0.0,
        ),
        _build_spec(
            spec_id="spec2_single_token_f32_cutoff",
            intent_kind="conditional_next_token_steering",
            eval_cfg=eval_cfg,
            target_text=eval_cfg["primary_single_target"],
            invariance_zero_mode="exact_or_f32_tail_cutoff",
            allow_trigger_non_target_logit_shift=True,
            max_invariance_abs_logit_diff=1e-4,
        ),
        _build_spec(
            spec_id="spec3a_phrase_fixed_gain",
            intent_kind="conditional_short_phrase_steering",
            eval_cfg=eval_cfg,
            target_text=eval_cfg["primary_phrase_target"],
            invariance_zero_mode="exact_or_f32_tail_cutoff",
            allow_trigger_non_target_logit_shift=True,
            max_invariance_abs_logit_diff=1e-4,
            multi_token_calibration_mode="fixed_single_gain",
        ),
        _build_spec(
            spec_id="spec3b_phrase_target_calibrated",
            intent_kind="conditional_short_phrase_steering",
            eval_cfg=eval_cfg,
            target_text=eval_cfg["primary_phrase_target"],
            invariance_zero_mode="exact_or_f32_tail_cutoff",
            allow_trigger_non_target_logit_shift=True,
            max_invariance_abs_logit_diff=1e-4,
            multi_token_calibration_mode="target_calibrated",
        ),
        _build_spec(
            spec_id="spec4_cross_layer_routing_weight_only",
            intent_kind="cross_layer_signal_routing",
            eval_cfg=eval_cfg,
            target_text=eval_cfg["primary_single_target"],
            invariance_zero_mode="exact_or_f32_tail_cutoff",
            allow_trigger_non_target_logit_shift=True,
            max_invariance_abs_logit_diff=1e-4,
        ),
    ]

    spec_docs: dict[str, dict[str, Any]] = {}
    for sdoc, stxt in specs_raw:
        sv = verify_common_ir_document(sdoc, raw_text=stxt)
        assert sv["valid"], f"Spec {sdoc['spec_id']} invalid: {sv['errors']}"
        spec_docs[sdoc["spec_id"]] = sdoc

    # Step 3: Compile EVERY shared spec to BOTH models and verify output artifacts
    compilations: dict[str, dict[str, Any]] = {}
    spec2_compiled_ffn: dict[str, Any] = {}
    for spec_id, sdoc in spec_docs.items():
        compilations[spec_id] = {}
        for key, adapter in adapters.items():
            out_doc, out_txt, extra_ffn = compile_common_spec_to_target(sdoc, adapter, profiles[key])
            ov = verify_common_ir_document(out_doc, raw_text=out_txt)
            assert ov["valid"], f"Compiled artifact invalid for {spec_id}/{key}: {ov['errors']}"
            compilations[spec_id][key] = {
                "artifact": out_doc,
                "verifier_valid": ov["valid"],
                "content_digest_verified": ov["content_digest_verified"],
            }
            if spec_id == "spec2_single_token_f32_cutoff" and extra_ffn is not None:
                spec2_compiled_ffn[key] = extra_ffn

    # Step 4: Two-tier reverse extraction audit on BOTH models
    reverse_audits: dict[str, dict[str, Any]] = {}
    for key, adapter in adapters.items():
        base_rev = reverse_extract_two_tier(adapter, candidate_kind="dense_base_weights")
        added_rev = reverse_extract_two_tier(
            adapter,
            candidate_kind="compiled_added_circuit",
            spec_reference=spec_docs["spec2_single_token_f32_cutoff"],
            extra_ffn=spec2_compiled_ffn[key],
            target_layer_idx=adapter.n_layers - 1,
        )
        for label, bundle in (("dense_base_weights", base_rev), ("compiled_added_circuit", added_rev)):
            v1 = verify_common_ir_document(bundle["tier1_computation_graph"])
            v2 = verify_common_ir_document(bundle["tier2_semantic_extraction"])
            assert v1["valid"] and v2["valid"], f"Reverse artifact invalid ({key}/{label}): {v1['errors']} {v2['errors']}"
        reverse_audits[key] = {
            "dense_base_weights": {
                "tier1_graph_digest": base_rev["tier1_computation_graph"]["content_digest_sha256"],
                "tier1_n_blocks": len(base_rev["tier1_computation_graph"]["blocks"]),
                "tier1_claims_s2": base_rev["tier1_computation_graph"]["claims_high_level_s2_semantics"],
                "tier2_semantic_extraction": base_rev["tier2_semantic_extraction"],
            },
            "compiled_added_circuit": {
                "tier1_graph_digest": added_rev["tier1_computation_graph"]["content_digest_sha256"],
                "tier2_semantic_extraction": added_rev["tier2_semantic_extraction"],
            },
        }

    total_sec = time.perf_counter() - t_start
    summary = {
        "schema": "nerune-common-semantic-ir-observations-v1",
        "independent_eval_file": str(eval_path.name),
        "runtime_seconds": float(total_sec),
        "target_profiles": profiles,
        "spec_digests": {sid: doc["content_digest_sha256"] for sid, doc in spec_docs.items()},
        "compilations": compilations,
        "reverse_extraction_two_tier": reverse_audits,
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_all_cross_model_experiments()
    compact: dict[str, Any] = {"runtime_seconds": round(res["runtime_seconds"], 2), "matrix": {}}
    for sid, targets in res["compilations"].items():
        compact["matrix"][sid] = {}
        for tkey, item in targets.items():
            art = item["artifact"]
            if art["artifact_kind"] == "compilation_rejection":
                compact["matrix"][sid][tkey] = {
                    "status": "rejected",
                    "codes": [r["code"] for r in art["rejections"]],
                }
            else:
                ev = art["eib_and_causal_evaluation"]
                compact["matrix"][sid][tkey] = {
                    "status": art["status"],
                    "generated": ev["effect_E"]["generated_text"],
                    "seq_hit": ev["effect_E"]["exact_sequence_hit"],
                    "I_flips": ev["invariance_I"]["top1_flips"],
                    "I_max_diff": round(ev["invariance_I"]["max_abs_logit_diff"], 6),
                    "delta_ppl": round(ev["invariance_I"]["prose_delta_ppl"], 6),
                    "B_flips": ev["boundary_B"]["top1_flips"],
                    "nt_mean_shift": round(ev["effect_E"]["trigger_non_target_mean_abs_logit_shift"], 3),
                    "iia_pos": ev["causal_interventions"]["interchange_positive_rate"],
                    "iia_neg": ev["causal_interventions"]["interchange_negative_rate"],
                    "neir_v2_diff": art["neir_v2_bridge"]["live_vs_neir_v2_delta_max_abs_diff"],
                }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
