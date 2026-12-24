"""Common Model Semantic IR (v1) built on Nerune's S0 / S1 / S2 taxonomy and NEIR v2.

Separates:
  - S0 (Operational): TargetModelProfile (precision, affine/final LayerNorm, biases,
    weight layout, tokenizer, read-only external weight bindings).
  - S1 (Geometric / Circuit): LoweredCircuitIR (activation-specific lowering, residual
    geometry preconditions, NEIR v2 subgraph export, explicit guarantee bounds).
  - S2 (Causal / Functional): CommonSemanticSpec (target-independent intent + pre-frozen
    (E, I, B) edit contract + counterfactual causal intervention requirements).

Never hides ReLU vs GELU, final LayerNorm coupling, f32 tail cutoffs, or unidentifiable
reverse extractions. Overclaimed guarantees and unsupported lowerings are rejected explicitly.
"""

from __future__ import annotations

import json
import math
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from neir_io import (
    NEIR_SCHEMA_V2,
    dumps_canonical_neir_json,
    sha256_prefixed,
    sign_neir_v2_canonical,
    verify_neir_v2_dict,
)

COMMON_IR_SCHEMA_V1 = "nerune-common-semantic-ir-v1"
TOOL_VERSION = "nerune-common-semantic-ir/0.2.0"


class SemanticsLayer(str, Enum):
    S0_OPERATIONAL = "S0_operational"
    S1_GEOMETRIC_CIRCUIT = "S1_geometric_circuit"
    S2_CAUSAL_FUNCTIONAL = "S2_causal_functional"


class S2VariableKind(str, Enum):
    """Distinguishes finite-domain structural variables (H5-H7, O(1) low-rank subspace transfer)
    from open-vocabulary entity-valued bridges (H8, high-rank entity manifold requiring full-site swap).
    """

    FINITE_DOMAIN_SUBSPACE = "finite_domain_subspace"
    OPEN_VOCAB_ENTITY_BRIDGE = "open_vocab_entity_bridge"


class S2EquivalenceQuotient(str, Enum):
    """Output equivalence quotient for S2 semantics (H3).

    Under final LayerNorm/RMSNorm, raw logit vectors carry an arbitrary common-mode shift gauge;
    S2 invariance requires quotienting via shift-invariant probabilities or pairwise logit margins.
    """

    SHIFT_INVARIANT_PROB_DISTRIBUTION = "shift_invariant_prob_distribution"
    PAIRWISE_LOGIT_MARGIN = "pairwise_logit_margin"
    RAW_LOGIT_VECTOR = "raw_logit_vector"


class RejectionCode(str, Enum):
    UNSUPPORTED_ANALYTIC_STRICT_ZERO_ON_GELU = "UNSUPPORTED_ANALYTIC_STRICT_ZERO_ON_GELU"
    UNSUPPORTED_ZERO_NON_TARGET_SHIFT_UNDER_FINAL_LAYERNORM = (
        "UNSUPPORTED_ZERO_NON_TARGET_SHIFT_UNDER_FINAL_LAYERNORM"
    )
    UNSUPPORTED_WEIGHT_ONLY_SUBSPACE_OUTLIER_CONFLICT = (
        "UNSUPPORTED_WEIGHT_ONLY_SUBSPACE_OUTLIER_CONFLICT"
    )
    UNSUPPORTED_CROSS_LAYER_BUS_LOW_SURVIVAL = "UNSUPPORTED_CROSS_LAYER_BUS_LOW_SURVIVAL"
    INSUFFICIENT_SEPARATION_MARGIN_ON_BOUNDARY_SET = (
        "INSUFFICIENT_SEPARATION_MARGIN_ON_BOUNDARY_SET"
    )
    EMPTY_OR_UNENCODABLE_TARGET = "EMPTY_OR_UNENCODABLE_TARGET"
    TARGET_STEP_GAIN_UNSOLVABLE = "TARGET_STEP_GAIN_UNSOLVABLE"
    CONTRACT_VIOLATION_POST_LOWERING = "CONTRACT_VIOLATION_POST_LOWERING"
    REFUSE_S2_NON_IDENTIFIABLE_BASE_WEIGHTS = "REFUSE_S2_NON_IDENTIFIABLE_BASE_WEIGHTS"
    REFUSE_S2_CAUSAL_INTERVENTION_FAILED = "REFUSE_S2_CAUSAL_INTERVENTION_FAILED"
    OVERCLAIMED_GUARANTEE_LEVEL = "OVERCLAIMED_GUARANTEE_LEVEL"
    OVERCLAIMED_EXACT_S2_WITH_NONZERO_RESIDUAL = "OVERCLAIMED_EXACT_S2_WITH_NONZERO_RESIDUAL"
    OVERCLAIMED_EXACT_DISTRIBUTION_WITHOUT_VERIFICATION = (
        "OVERCLAIMED_EXACT_DISTRIBUTION_WITHOUT_VERIFICATION"
    )
    UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY = (
        "UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY"
    )
    UNSUPPORTED_RAW_LOGIT_S2_UNDER_FINAL_NORM = "UNSUPPORTED_RAW_LOGIT_S2_UNDER_FINAL_NORM"
    UNVERIFIED_PROBE_ONLY_S2_CLAIM = "UNVERIFIED_PROBE_ONLY_S2_CLAIM"
    OVERCLAIMED_EXACT_COMMUTATIVITY_FOR_OBLIQUE_SUBSPACES = (
        "OVERCLAIMED_EXACT_COMMUTATIVITY_FOR_OBLIQUE_SUBSPACES"
    )
    REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY = (
        "REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY"
    )


DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE = 0.70
DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT = 0.85


def _verify_blind_quality_gate(
    gate: Any,
    label: str,
    errors: list[str],
) -> None:
    """Label-free self-audit purity gate for blind S2 extraction specs.

    Rejects fail-closed with `REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY` whenever a
    blind extraction claims `claims_transfer_ready = true` while failing either label-free
    criterion (`causal_cut_score >= min_causal_cut_score` and
    `split_half_agreement >= min_split_half_agreement`).
    """
    if not isinstance(gate, dict):
        errors.append(f"{label} must be a JSON object")
        return
    cs = gate.get("causal_cut_score")
    sh = gate.get("split_half_agreement")
    min_cs = gate.get("min_causal_cut_score", DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE)
    min_sh = gate.get("min_split_half_agreement", DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT)

    valid_nums = True
    if not isinstance(cs, (int, float)) or isinstance(cs, bool) or not (-1.0 <= float(cs) <= 1.0):
        errors.append(f"{label}.causal_cut_score out of [-1, 1]: `{cs}`")
        valid_nums = False
    if not isinstance(sh, (int, float)) or isinstance(sh, bool) or not (0.0 <= float(sh) <= 1.0):
        errors.append(f"{label}.split_half_agreement out of [0, 1]: `{sh}`")
        valid_nums = False
    if not isinstance(min_cs, (int, float)) or isinstance(min_cs, bool) or not (0.0 < float(min_cs) <= 1.0):
        errors.append(f"{label}.min_causal_cut_score out of (0, 1]: `{min_cs}`")
        valid_nums = False
    if not isinstance(min_sh, (int, float)) or isinstance(min_sh, bool) or not (0.5 < float(min_sh) <= 1.0):
        errors.append(f"{label}.min_split_half_agreement out of (0.5, 1]: `{min_sh}`")
        valid_nums = False

    if not valid_nums:
        return

    actual_pass = (float(cs) >= float(min_cs) - 1e-12) and (float(sh) >= float(min_sh) - 1e-12)
    if "gate_passed" in gate and gate.get("gate_passed") is not actual_pass:
        errors.append(
            f"{label}.gate_passed={gate.get('gate_passed')} disagrees with label-free criteria "
            f"(causal_cut_score={float(cs):.4f} >= {float(min_cs):.4f}, "
            f"split_half_agreement={float(sh):.4f} >= {float(min_sh):.4f})"
        )
    if gate.get("claims_transfer_ready") is True and not actual_pass:
        errors.append(
            f"{RejectionCode.REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY.value}: "
            f"{label} claims_transfer_ready=true rejected because label-free self-audit failed "
            f"(causal_cut_score={float(cs):.4f} < {float(min_cs):.4f} or "
            f"split_half_agreement={float(sh):.4f} < {float(min_sh):.4f})"
        )


def _canonicalize_floats(obj: Any) -> Any:
    """Recursively rejects NaN/Inf and normalizes -0.0 to +0.0."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float rejected in Common Semantic IR: {fv}")
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _canonicalize_floats(obj.tolist())
    if isinstance(obj, list):
        return [_canonicalize_floats(v) for v in obj]
    if isinstance(obj, tuple):
        return [_canonicalize_floats(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _canonicalize_floats(v) for k, v in obj.items()}
    raise TypeError(f"Unsupported type in Common Semantic IR: {type(obj).__name__}")


def sign_common_ir_document(doc: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Canonicalizes floats and attaches FIPS-180-4 SHA-256 content digest."""
    clean = _canonicalize_floats(doc)
    clean["content_digest_sha256"] = ""
    blank_text = dumps_canonical_neir_json(clean)
    digest = sha256_prefixed(blank_text.encode("utf-8"))
    clean["content_digest_sha256"] = digest
    final_text = blank_text.replace(
        '"content_digest_sha256": ""',
        f'"content_digest_sha256": "{digest}"',
        1,
    )
    return clean, final_text


def verify_common_ir_document(
    doc: dict[str, Any],
    raw_text: str | None = None,
) -> dict[str, Any]:
    """Independent anti-overclaim and integrity verifier for Common Semantic IR v1 documents."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(doc, dict):
        return {"valid": False, "errors": ["Root must be a JSON object"], "warnings": []}

    if doc.get("schema") != COMMON_IR_SCHEMA_V1:
        errors.append(f"Unsupported schema `{doc.get('schema')}`")

    kind = doc.get("artifact_kind")
    valid_kinds = {
        "target_model_profile",
        "common_semantic_spec",
        "lowered_circuit_ir",
        "compilation_rejection",
        "reverse_computation_graph",
        "reverse_semantic_extraction",
        "s2_approx_abstraction_contract",
        "s2_composition_contract",
    }
    if kind not in valid_kinds:
        errors.append(f"Unsupported artifact_kind `{kind}`")

    layer = doc.get("semantics_layer")
    if layer not in {s.value for s in SemanticsLayer}:
        errors.append(f"Unsupported semantics_layer `{layer}`")

    # Numeric hygiene walk
    try:
        _canonicalize_floats(doc)
    except (ValueError, TypeError) as exc:
        errors.append(f"Numeric hygiene violation: {exc}")

    # Artifact-specific structural & anti-overclaim rules
    if kind == "target_model_profile":
        if layer != SemanticsLayer.S0_OPERATIONAL.value:
            errors.append("target_model_profile must declare semantics_layer = S0_operational")
        exec_c = doc.get("execution_contract", {})
        if exec_c.get("read_only_base_weights") is not True:
            errors.append("target_model_profile must enforce read_only_base_weights = true")
        if exec_c.get("precision") not in ("ieee754_binary32", "ieee754_binary64"):
            errors.append(f"Unsupported precision `{exec_c.get('precision')}`")
        act = doc.get("activation_profile", {})
        if act.get("kind") == "gelu_new" and act.get("strict_zero_for_nonpositive_real") is True:
            errors.append("gelu_new cannot claim strict_zero_for_nonpositive_real = true")
        norm = doc.get("norm_profile", {})
        if norm.get("final_norm_kind") != "none" and norm.get("final_norm_couples_vocab_logits") is not True:
            errors.append("Non-empty final_norm_kind must declare final_norm_couples_vocab_logits = true")

    elif kind == "common_semantic_spec":
        if layer != SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value:
            errors.append("common_semantic_spec must declare semantics_layer = S2_causal_functional")
        ec = doc.get("edit_contract", {})
        if ec.get("require_read_only_base_weights") is not True:
            errors.append("edit_contract must enforce require_read_only_base_weights = true")
        if ec.get("outside_domain_status") != "unknown_empirical_only":
            errors.append("edit_contract.outside_domain_status must be `unknown_empirical_only`")
        # Ensure target-independent spec does not hard-code activation/norm implementation hacks
        forbidden_target_keys = {"gamma", "sharpness_gamma", "ln_f_scale", "bus_strength", "relu_tau"}
        present_forbidden = forbidden_target_keys.intersection(doc.keys())
        if present_forbidden:
            errors.append(f"Target-specific keys leaked into CommonSemanticSpec: {sorted(present_forbidden)}")
        if "blind_quality_gate" in doc and doc["blind_quality_gate"] is not None:
            _verify_blind_quality_gate(doc["blind_quality_gate"], "blind_quality_gate", errors)
        if "variable_quality_gates" in doc and doc["variable_quality_gates"] is not None:
            vgates = doc["variable_quality_gates"]
            if not isinstance(vgates, list) or len(vgates) == 0:
                errors.append("variable_quality_gates must be a non-empty list when present")
            else:
                for idx, vg in enumerate(vgates):
                    vname = vg.get("variable_name", f"idx_{idx}") if isinstance(vg, dict) else f"idx_{idx}"
                    _verify_blind_quality_gate(vg, f"variable_quality_gates[{vname}]", errors)

    elif kind == "lowered_circuit_ir":
        if layer != SemanticsLayer.S1_GEOMETRIC_CIRCUIT.value:
            errors.append("lowered_circuit_ir must declare semantics_layer = S1_geometric_circuit")
        guar = doc.get("guarantees", {})
        claimed = guar.get("claimed_level")
        precision = doc.get("target_execution_precision")
        act_kind = doc.get("activation_lowering", {}).get("activation_kind")
        if claimed == "analytic_exact":
            if precision == "ieee754_binary32" or act_kind == "gelu_new":
                errors.append(
                    f"{RejectionCode.OVERCLAIMED_GUARANTEE_LEVEL.value}: "
                    f"analytic_exact forbidden for precision={precision}, activation={act_kind}"
                )
        if guar.get("outside_domain_guarantee") != "none_unknown":
            errors.append("lowered_circuit_ir must declare outside_domain_guarantee = none_unknown")
        # If an embedded NEIR v2 subgraph is present, verify it with neir_io directly
        neir_sub = doc.get("neir_v2_circuit_subgraph")
        if neir_sub is not None:
            sub_rep = verify_neir_v2_dict(neir_sub)
            # Standalone embedded dict has no raw_text; verify structural & anti-overclaim rules
            structural_errs = [
                e for e in sub_rep["errors"] if "content_digest_sha256" not in e
            ]
            if structural_errs:
                errors.append(f"Embedded NEIR v2 subgraph invalid: {'; '.join(structural_errs)}")

    elif kind == "compilation_rejection":
        reasons = doc.get("rejections", [])
        if not isinstance(reasons, list) or len(reasons) == 0:
            errors.append("compilation_rejection must contain at least one typed rejection diagnostic")
        valid_codes = {c.value for c in RejectionCode}
        for i, r in enumerate(reasons):
            if r.get("code") not in valid_codes:
                errors.append(f"rejections[{i}] has unknown code `{r.get('code')}`")

    elif kind == "reverse_computation_graph":
        if layer != SemanticsLayer.S0_OPERATIONAL.value:
            errors.append("reverse_computation_graph must declare semantics_layer = S0_operational")
        if doc.get("claims_high_level_s2_semantics") is not False:
            errors.append("reverse_computation_graph must set claims_high_level_s2_semantics = false")

    elif kind == "reverse_semantic_extraction":
        if layer != SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value:
            errors.append("reverse_semantic_extraction must declare semantics_layer = S2_causal_functional")
        status = doc.get("status")
        if status == "extracted_empirically":
            if doc.get("identification_scope") != "evaluated_EIB_corpus_only":
                errors.append("Extracted S2 semantics must bound identification_scope to `evaluated_EIB_corpus_only`")
            if not doc.get("causal_intervention_verified"):
                errors.append("Cannot claim extracted_empirically without causal_intervention_verified = true")
        elif status == "refused":
            if not doc.get("rejection_code"):
                errors.append("Refused S2 extraction must provide a typed rejection_code")
        else:
            errors.append(f"Invalid reverse_semantic_extraction status `{status}`")

    elif kind == "s2_approx_abstraction_contract":
        if layer != SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value:
            errors.append("s2_approx_abstraction_contract must declare semantics_layer = S2_causal_functional")
        if doc.get("outside_domain_status") != "unknown_empirical_only":
            errors.append("s2_approx_abstraction_contract must declare outside_domain_status = unknown_empirical_only")
        if doc.get("causal_intervention_verified") is not True:
            errors.append(
                f"{RejectionCode.UNVERIFIED_PROBE_ONLY_S2_CLAIM.value}: "
                "s2_approx_abstraction_contract requires causal_intervention_verified = true"
            )
        vkind = doc.get("variable_kind")
        if vkind not in {v.value for v in S2VariableKind}:
            errors.append(f"Unsupported variable_kind `{vkind}`")
        quot = doc.get("equivalence_quotient")
        if quot not in {q.value for q in S2EquivalenceQuotient}:
            errors.append(f"Unsupported equivalence_quotient `{quot}`")
        if (
            quot == S2EquivalenceQuotient.RAW_LOGIT_VECTOR.value
            and doc.get("final_norm_couples_vocab_logits") is True
        ):
            errors.append(
                f"{RejectionCode.UNSUPPORTED_RAW_LOGIT_S2_UNDER_FINAL_NORM.value}: "
                "raw_logit_vector S2 equivalence is forbidden when final_norm_couples_vocab_logits = true (H3)"
            )
        if (
            vkind == S2VariableKind.OPEN_VOCAB_ENTITY_BRIDGE.value
            and doc.get("intervention_kind") == "low_rank_subspace"
            and doc.get("claims_zero_shot_unseen_entity_transfer") is True
        ):
            errors.append(
                f"{RejectionCode.UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY.value}: "
                "open_vocab_entity_bridge cannot claim low-rank zero-shot unseen-entity transfer (H8)"
            )
        sites = doc.get("sites", [])
        if not isinstance(sites, list) or len(sites) == 0:
            errors.append("s2_approx_abstraction_contract must declare at least one causal site")
        else:
            for idx, st in enumerate(sites):
                if not isinstance(st, dict) or not isinstance(st.get("layer"), int) or not st.get("token_role"):
                    errors.append(f"sites[{idx}] must include integer `layer` and non-empty `token_role`")
        iia_pair = doc.get("iia_pair")
        iia_top1 = doc.get("iia_top1")
        rho = doc.get("unexplained_residual_rho")
        rho_top1 = doc.get("unexplained_residual_rho_top1")
        prob_dist_verified = doc.get("prob_distribution_verified") is True
        max_prob_l1 = doc.get("max_prob_l1_error")
        if not isinstance(iia_pair, (int, float)) or not (0.0 <= float(iia_pair) <= 1.0):
            errors.append(f"iia_pair out of [0, 1]: `{iia_pair}`")
        if not isinstance(iia_top1, (int, float)) or not (0.0 <= float(iia_top1) <= 1.0):
            errors.append(f"iia_top1 out of [0, 1]: `{iia_top1}`")
        if not isinstance(rho, (int, float)) or not (0.0 <= float(rho) <= 1.0):
            errors.append(f"unexplained_residual_rho out of [0, 1]: `{rho}`")
        if rho_top1 is not None:
            if not isinstance(rho_top1, (int, float)) or not (0.0 <= float(rho_top1) <= 1.0):
                errors.append(f"unexplained_residual_rho_top1 out of [0, 1]: `{rho_top1}`")
            elif isinstance(iia_top1, (int, float)) and abs(float(rho_top1) - (1.0 - float(iia_top1))) > 1e-6:
                errors.append(
                    f"Top-1 residual mismatch: unexplained_residual_rho_top1={rho_top1} != 1 - iia_top1={1.0 - float(iia_top1)}"
                )
        if max_prob_l1 is not None:
            if not isinstance(max_prob_l1, (int, float)) or not (0.0 <= float(max_prob_l1) <= 2.0):
                errors.append(f"max_prob_l1_error out of [0, 2]: `{max_prob_l1}`")
        if prob_dist_verified and max_prob_l1 is None:
            errors.append("prob_distribution_verified = true requires numeric max_prob_l1_error")
        if isinstance(iia_pair, (int, float)) and isinstance(rho, (int, float)):
            if abs(float(rho) - (1.0 - float(iia_pair))) > 1e-6:
                errors.append(
                    f"Residual mismatch: unexplained_residual_rho={rho} != 1 - iia_pair={1.0 - float(iia_pair)}"
                )
            if doc.get("strict_exact_equivalence") is True and float(rho) > 1e-6:
                errors.append(
                    f"{RejectionCode.OVERCLAIMED_EXACT_S2_WITH_NONZERO_RESIDUAL.value}: "
                    f"strict_exact_equivalence forbidden when unexplained_residual_rho={rho} > 0 (H6)"
                )
        if isinstance(iia_pair, (int, float)) and isinstance(iia_top1, (int, float)):
            if float(iia_top1) > float(iia_pair) + 1e-6:
                errors.append(
                    f"Monotonicity violation: iia_top1={iia_top1} exceeds iia_pair={iia_pair}"
                )
        if doc.get("strict_exact_equivalence") is True and quot in {
            S2EquivalenceQuotient.SHIFT_INVARIANT_PROB_DISTRIBUTION.value,
            S2EquivalenceQuotient.RAW_LOGIT_VECTOR.value,
        }:
            if isinstance(iia_top1, (int, float)) and float(iia_top1) < 1.0 - 1e-6:
                errors.append(
                    f"{RejectionCode.OVERCLAIMED_EXACT_S2_WITH_NONZERO_RESIDUAL.value}: "
                    f"strict_exact_equivalence under `{quot}` forbidden when iia_top1={iia_top1} < 1.0 "
                    "(binary pairwise match does not prove full-vocabulary equivalence)"
                )
            if not prob_dist_verified or max_prob_l1 is None:
                errors.append(
                    f"{RejectionCode.OVERCLAIMED_EXACT_DISTRIBUTION_WITHOUT_VERIFICATION.value}: "
                    f"strict_exact_equivalence under `{quot}` requires prob_distribution_verified = true "
                    "and max_prob_l1_error <= 1e-6 (pairwise/Top-1 agreement does not verify full distribution)"
                )
            elif isinstance(max_prob_l1, (int, float)) and float(max_prob_l1) > 1e-6:
                errors.append(
                    f"{RejectionCode.OVERCLAIMED_EXACT_S2_WITH_NONZERO_RESIDUAL.value}: "
                    f"strict_exact_equivalence under `{quot}` forbidden when max_prob_l1_error={max_prob_l1} > 0"
                )

    elif kind == "s2_composition_contract":
        if layer != SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value:
            errors.append("s2_composition_contract must declare semantics_layer = S2_causal_functional")
        if doc.get("outside_domain_status") != "unknown_empirical_only":
            errors.append("s2_composition_contract must declare outside_domain_status = unknown_empirical_only")
        ckind = doc.get("composition_kind")
        if ckind in ("parallel_2var", "parallel_3var"):
            comm_norm = float(doc.get("commutator_fro_norm", 0.0))
            if doc.get("claims_exact_commutativity") is True and comm_norm > 1e-6:
                errors.append(
                    f"{RejectionCode.OVERCLAIMED_EXACT_COMMUTATIVITY_FOR_OBLIQUE_SUBSPACES.value}: "
                    f"claims_exact_commutativity forbidden when commutator_fro_norm={comm_norm} > 0 (H7)"
                )
            if ckind == "parallel_2var":
                rho1 = doc.get("rho_1")
                rho2 = doc.get("rho_2")
                rho12 = doc.get("rho_12")
                if all(isinstance(v, (int, float)) for v in (rho1, rho2, rho12)):
                    actual_ok = float(rho12) <= float(rho1) + float(rho2) + 1e-9
                    if doc.get("satisfies_additive_bound") is not actual_ok:
                        errors.append("satisfies_additive_bound flag disagrees with rho_12 <= rho_1 + rho_2")
            else:
                rho1 = doc.get("rho_1")
                rho2 = doc.get("rho_2")
                rho3 = doc.get("rho_3")
                rho123 = doc.get("rho_123")
                if all(isinstance(v, (int, float)) for v in (rho1, rho2, rho3, rho123)):
                    actual_ok = float(rho123) <= float(rho1) + float(rho2) + float(rho3) + 1e-9
                    if doc.get("satisfies_additive_bound") is not actual_ok:
                        errors.append(
                            "satisfies_additive_bound flag disagrees with rho_123 <= rho_1 + rho_2 + rho_3"
                        )
        elif ckind == "serial_hybrid_natural_to_added":
            if doc.get("read_only_base_weights") is not True:
                errors.append("serial_hybrid_natural_to_added must enforce read_only_base_weights = true")
            if not isinstance(doc.get("hybrid_iia_pair"), (int, float)):
                errors.append("serial_hybrid_natural_to_added must report numeric hybrid_iia_pair")
        elif ckind == "serial_2hop_bridge":
            if doc.get("bridge_variable_kind") not in {v.value for v in S2VariableKind}:
                errors.append(f"Invalid bridge_variable_kind `{doc.get('bridge_variable_kind')}`")
            if (
                doc.get("bridge_variable_kind") == S2VariableKind.OPEN_VOCAB_ENTITY_BRIDGE.value
                and doc.get("claims_low_rank_unseen_transfer") is True
            ):
                errors.append(
                    f"{RejectionCode.UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY.value}: "
                    "open_vocab_entity_bridge serial_2hop_bridge cannot claim low-rank unseen transfer (H8)"
                )
        else:
            errors.append(f"Unsupported composition_kind `{ckind}`")

    # Digest verification
    digest_val = doc.get("content_digest_sha256", "")
    digest_ok = isinstance(digest_val, str) and digest_val.startswith("sha256:") and len(digest_val) == 71
    if not digest_ok:
        errors.append(f"Malformed content_digest_sha256 `{digest_val}`")
    elif raw_text is not None:
        marker = f'"content_digest_sha256": "{digest_val}"'
        if marker not in raw_text:
            errors.append("Non-canonical formatting: content_digest_sha256 marker not found")
            digest_ok = False
        else:
            blanked = raw_text.replace(marker, '"content_digest_sha256": ""', 1)
            recomputed = sha256_prefixed(blanked.encode("utf-8"))
            if recomputed != digest_val:
                errors.append(f"Digest mismatch: stored `{digest_val}` != recomputed `{recomputed}`")
                digest_ok = False
    else:
        # Recompute canonical digest from dict
        _, canonical_text = sign_common_ir_document(doc)
        marker = f'"content_digest_sha256": "'
        idx = canonical_text.find(marker)
        recomputed = canonical_text[idx + len(marker) : idx + len(marker) + 71]
        if recomputed != digest_val:
            errors.append(f"Digest mismatch: stored `{digest_val}` != recomputed `{recomputed}`")
            digest_ok = False

    return {
        "valid": len(errors) == 0,
        "content_digest_verified": digest_ok,
        "artifact_kind": kind,
        "semantics_layer": layer,
        "errors": errors,
        "warnings": warnings,
    }


def export_ffn_circuit_to_neir_v2(
    name: str,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    activation_kind: str,
    sharpness_gamma: float | None,
    model_digest_sha256: str,
    approx_error_bound: float,
    domain_radius: float = 10.0,
) -> tuple[dict[str, Any], str]:
    """Exports an added FFN circuit delta `x_ln2 -> act(x_ln2 @ w1 + b1) @ w2` to standard NEIR v2.

    Uses `cpwl_deep_dag` for ReLU and `smooth_hybrid` for `gelu_new` so existing
    `neir_io.verify_neir_v2_dict` and `evaluate_neir_v2_vec` can directly verify & execute it.
    """
    d_model, k_slots = int(w1.shape[0]), int(w1.shape[1])
    if w2.shape != (k_slots, d_model) or b1.shape != (k_slots,):
        raise ValueError(f"Shape mismatch: w1={w1.shape}, b1={b1.shape}, w2={w2.shape}")

    if activation_kind == "relu":
        ir_kind = "cpwl_deep_dag"
        act_obj: dict[str, Any] = {"kind": "relu"}
        origin_kind = "deep_relu_mlp_weights"
        claimed_level = "within_tolerance"
    elif activation_kind == "gelu_new":
        ir_kind = "smooth_hybrid"
        act_obj = {"kind": "gelu"}
        origin_kind = "smooth_mlp_weights"
        claimed_level = "within_tolerance"
    else:
        raise ValueError(f"Unsupported activation_kind for NEIR v2 export: {activation_kind}")

    # Affine weights in NEIR v2 DAG are row-major [out_dim * in_dim]
    w1_row_major = _canonicalize_floats(w1.astype(np.float64).T.reshape(-1).tolist())
    b1_list = _canonicalize_floats(b1.astype(np.float64).reshape(-1).tolist())
    w2_row_major = _canonicalize_floats(w2.astype(np.float64).T.reshape(-1).tolist())
    b2_zeros = [0.0] * d_model

    doc: dict[str, Any] = {
        "schema": NEIR_SCHEMA_V2,
        "ir_kind": ir_kind,
        "function": {
            "name": name,
            "input_dim": d_model,
            "output_dim": d_model,
            "param_names": [f"ln2_{i}" for i in range(d_model)],
            "output_names": [f"d_resid_{i}" for i in range(d_model)],
        },
        "domain": {
            "kind": "l_inf_box",
            "dim": d_model,
            "radius": float(domain_radius),
            "outside_status": "unknown",
        },
        "semantics": {
            "precision": "ieee754_binary64",
            "real_vs_float": "real_algebraic_spec_with_f64_interpreter",
            "accumulation_order": "bias_first_left_fold",
            "approx_error_bound": float(approx_error_bound),
        },
        "body": {
            "kind": ir_kind,
            "nodes": [
                {"id": "x_ln2", "op": {"op": "input"}, "inputs": [], "out_dim": d_model},
                {
                    "id": "ffn_pre",
                    "op": {
                        "op": "affine",
                        "in_dim": d_model,
                        "out_dim": k_slots,
                        "weight": w1_row_major,
                        "bias": b1_list,
                    },
                    "inputs": ["x_ln2"],
                    "out_dim": k_slots,
                },
                {
                    "id": "ffn_act",
                    "op": {"op": "activation", "activation": act_obj},
                    "inputs": ["ffn_pre"],
                    "out_dim": k_slots,
                },
                {
                    "id": "d_resid",
                    "op": {
                        "op": "affine",
                        "in_dim": k_slots,
                        "out_dim": d_model,
                        "weight": w2_row_major,
                        "bias": b2_zeros,
                    },
                    "inputs": ["ffn_act"],
                    "out_dim": d_model,
                },
            ],
            "output_node": "d_resid",
            "deep_dead_chains": [],
            "quasi_dead_units": list(range(k_slots)) if activation_kind == "gelu_new" else [],
            "sharpness_gamma": float(sharpness_gamma) if sharpness_gamma is not None else None,
        },
        "guarantees": {
            "claimed_level": claimed_level,
            "domain_scope": "id_box_only",
            "outside_domain_guarantee": "none_unknown",
            "formal_proof_status": "unproven",
            "open_obligations": [
                "OPEN-3: f32 vs f64 execution rounding contract on target runtime",
                "OPEN-6: Target residual stream distribution outside evaluated E/I/B prompts",
            ],
        },
        "provenance": {
            "origin_kind": origin_kind,
            "source_digest_sha256": None,
            "parent_neir_digest_sha256": None,
            "model_digest_sha256": model_digest_sha256,
            "tool_version": TOOL_VERSION,
            "cerune_rev": None,
            "history": [
                {
                    "step": 0,
                    "pass": "export_ffn_circuit_to_neir_v2",
                    "input_digests": [model_digest_sha256],
                    "notes": f"Exported {k_slots}-slot {activation_kind} FFN circuit delta to NEIR v2",
                }
            ],
        },
        "diagnostics": [],
        "content_digest_sha256": "",
    }
    return sign_neir_v2_canonical(doc)


def export_swiglu_circuit_to_neir_v2(
    name: str,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    model_digest_sha256: str,
    approx_error_bound: float = 1e-4,
    domain_radius: float = 10.0,
) -> tuple[dict[str, Any], str]:
    """Exports a native bias-free SwiGLU delta `(silu(x @ w_gate) * (x @ w_up)) @ w_down`
    directly into standard NEIR v2 `tensor_graph` (MatMul + SiLU + Mul + MatMul).
    """
    d_model, k_slots = int(w_gate.shape[0]), int(w_gate.shape[1])
    if w_up.shape != (d_model, k_slots) or w_down.shape != (k_slots, d_model):
        raise ValueError(f"SwiGLU shape mismatch: gate={w_gate.shape}, up={w_up.shape}, down={w_down.shape}")

    wg_flat = _canonicalize_floats(w_gate.astype(np.float64).reshape(-1).tolist())
    wu_flat = _canonicalize_floats(w_up.astype(np.float64).reshape(-1).tolist())
    wd_flat = _canonicalize_floats(w_down.astype(np.float64).reshape(-1).tolist())

    nodes = [
        {"id": "x_ln2", "op": {"op": "input"}, "inputs": [], "shape": [1, d_model]},
        {"id": "w_gate", "op": {"op": "constant", "values": wg_flat}, "inputs": [], "shape": [d_model, k_slots]},
        {"id": "w_up", "op": {"op": "constant", "values": wu_flat}, "inputs": [], "shape": [d_model, k_slots]},
        {"id": "w_down", "op": {"op": "constant", "values": wd_flat}, "inputs": [], "shape": [k_slots, d_model]},
        {"id": "gate_pre", "op": {"op": "mat_mul"}, "inputs": ["x_ln2", "w_gate"], "shape": [1, k_slots]},
        {"id": "gate_act", "op": {"op": "activation", "activation": {"kind": "silu"}}, "inputs": ["gate_pre"], "shape": [1, k_slots]},
        {"id": "up_lin", "op": {"op": "mat_mul"}, "inputs": ["x_ln2", "w_up"], "shape": [1, k_slots]},
        {"id": "swiglu_hid", "op": {"op": "mul"}, "inputs": ["gate_act", "up_lin"], "shape": [1, k_slots]},
        {"id": "d_resid", "op": {"op": "mat_mul"}, "inputs": ["swiglu_hid", "w_down"], "shape": [1, d_model]},
    ]
    total_numel = sum(int(np.prod(n["shape"])) for n in nodes)
    doc: dict[str, Any] = {
        "schema": NEIR_SCHEMA_V2,
        "ir_kind": "tensor_graph",
        "function": {
            "name": name,
            "input_dim": d_model,
            "output_dim": d_model,
            "param_names": [f"ln2_{i}" for i in range(d_model)],
            "output_names": [f"d_resid_{i}" for i in range(d_model)],
        },
        "domain": {
            "kind": "l_inf_box",
            "dim": d_model,
            "radius": float(domain_radius),
            "outside_status": "unknown",
        },
        "semantics": {
            "precision": "ieee754_binary64",
            "real_vs_float": "real_algebraic_spec_with_f64_interpreter",
            "accumulation_order": "bias_first_left_fold",
            "approx_error_bound": float(approx_error_bound),
        },
        "body": {
            "kind": "tensor_graph",
            "nodes": nodes,
            "output_node": "d_resid",
            "memory_budget_bytes": int(total_numel * 8 + 1024),
        },
        "guarantees": {
            "claimed_level": "within_tolerance",
            "domain_scope": "id_box_only",
            "outside_domain_guarantee": "none_unknown",
            "formal_proof_status": "unproven",
            "open_obligations": [
                "OPEN-3: f32 vs f64 execution rounding contract on target runtime",
                "OPEN-6: Target residual stream distribution outside evaluated E/I/B prompts",
            ],
        },
        "provenance": {
            "origin_kind": "smooth_mlp_weights",
            "source_digest_sha256": None,
            "parent_neir_digest_sha256": None,
            "model_digest_sha256": model_digest_sha256,
            "tool_version": TOOL_VERSION,
            "cerune_rev": None,
            "history": [
                {
                    "step": 0,
                    "pass": "export_swiglu_circuit_to_neir_v2",
                    "input_digests": [model_digest_sha256],
                    "notes": f"Exported {k_slots}-slot native bias-free SwiGLU circuit delta to NEIR v2 tensor_graph",
                }
            ],
        },
        "diagnostics": [],
        "content_digest_sha256": "",
    }
    return sign_neir_v2_canonical(doc)


# ---------------------------------------------------------------------------
# H2–H8 Unified S2 Shift-Invariant Quotient, Approximate Contract & Composition Builders
# ---------------------------------------------------------------------------


def shift_invariant_prob_delta(logits_mod: np.ndarray, logits_base: np.ndarray) -> np.ndarray:
    """Shift-invariant probability distribution delta `softmax(l_mod) - softmax(l_base)` (H3).

    Quotients out arbitrary common-mode logit shifts `l -> l + c * 1` induced by final LayerNorm.
    """
    a = logits_mod.astype(np.float64)
    b = logits_base.astype(np.float64)
    a = a - np.max(a)
    b = b - np.max(b)
    pa = np.exp(a) / float(np.sum(np.exp(a)))
    pb = np.exp(b) / float(np.sum(np.exp(b)))
    return pa - pb


def build_s2_approx_abstraction_contract(
    *,
    model_id: str,
    circuit_origin: str,
    variable_name: str,
    variable_kind: S2VariableKind,
    domain_D: str,
    sites: list[dict[str, Any]],
    intervention_kind: str,
    subspace_rank_r: int | None,
    iia_pair: float,
    iia_top1: float,
    final_norm_couples_vocab_logits: bool,
    equivalence_quotient: S2EquivalenceQuotient = S2EquivalenceQuotient.SHIFT_INVARIANT_PROB_DISTRIBUTION,
    random_control_iia_pair: float | None = None,
    source_leak_rate: float | None = None,
    claims_zero_shot_unseen_entity_transfer: bool = False,
    prob_distribution_verified: bool = False,
    max_prob_l1_error: float | None = None,
) -> tuple[dict[str, Any], str]:
    """Constructs and SHA-256-signs a unified approximate S2 abstraction contract (H5/H6/H6b/H8).

    Separates binary pairwise agreement (`iia_pair`), full-vocabulary Top-1 agreement (`iia_top1`),
    and full-vocabulary probability distribution equivalence (`prob_distribution_verified`,
    `max_prob_l1_error`). Under `shift_invariant_prob_distribution` (or `raw_logit_vector`),
    neither `iia_pair == 1.0` nor `iia_top1 == 1.0` alone proves distribution equivalence, so
    `strict_exact_equivalence` remains `False` unless full distribution equivalence is explicitly
    verified with zero error.
    """
    rho = float(max(0.0, min(1.0, 1.0 - float(iia_pair))))
    rho_top1 = float(max(0.0, min(1.0, 1.0 - float(iia_top1))))
    if equivalence_quotient == S2EquivalenceQuotient.PAIRWISE_LOGIT_MARGIN:
        strict_exact = bool(rho <= 1e-6)
    else:
        strict_exact = bool(
            prob_distribution_verified
            and max_prob_l1_error is not None
            and float(max_prob_l1_error) <= 1e-6
            and rho <= 1e-6
            and rho_top1 <= 1e-6
        )
    doc: dict[str, Any] = {
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "s2_approx_abstraction_contract",
        "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
        "model_id": model_id,
        "circuit_origin": circuit_origin,
        "variable_name": variable_name,
        "variable_kind": variable_kind.value,
        "equivalence_quotient": equivalence_quotient.value,
        "final_norm_couples_vocab_logits": bool(final_norm_couples_vocab_logits),
        "domain_D": domain_D,
        "outside_domain_status": "unknown_empirical_only",
        "sites": sites,
        "intervention_kind": intervention_kind,
        "subspace_rank_r": subspace_rank_r,
        "causal_intervention_verified": True,
        "iia_pair": float(iia_pair),
        "iia_top1": float(iia_top1),
        "unexplained_residual_rho": rho,
        "unexplained_residual_rho_top1": rho_top1,
        "prob_distribution_verified": bool(prob_distribution_verified),
        "max_prob_l1_error": float(max_prob_l1_error) if max_prob_l1_error is not None else None,
        "random_control_iia_pair": float(random_control_iia_pair) if random_control_iia_pair is not None else None,
        "source_leak_rate": float(source_leak_rate) if source_leak_rate is not None else None,
        "strict_exact_equivalence": strict_exact,
        "claims_zero_shot_unseen_entity_transfer": bool(claims_zero_shot_unseen_entity_transfer),
        "content_digest_sha256": "",
    }
    return sign_common_ir_document(doc)


def build_s2_composition_contract(
    *,
    composition_kind: str,
    model_id: str,
    domain_D: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Constructs and SHA-256-signs an S2 composition contract (H7 parallel/hybrid or H8 2-hop)."""
    doc: dict[str, Any] = {
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "s2_composition_contract",
        "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
        "composition_kind": composition_kind,
        "model_id": model_id,
        "domain_D": domain_D,
        "outside_domain_status": "unknown_empirical_only",
        **payload,
        "content_digest_sha256": "",
    }
    return sign_common_ir_document(doc)


def build_contracts_from_recorded_h5_to_h8(base_dir: Path | None = None) -> list[tuple[dict[str, Any], str]]:
    """Builds verified S2 abstraction & composition contracts directly from recorded H5-H8 JSONs."""
    root = base_dir if base_dir is not None else Path(__file__).resolve().parent
    contracts: list[tuple[dict[str, Any], str]] = []

    p_h56 = root / "observations_semantics_h5_h6.json"
    if p_h56.exists():
        d56 = json.loads(p_h56.read_text(encoding="utf-8"))
        g = d56["models"]["gpt2_small"]["h6_approximate_s2_contract"]
        contracts.append(
            build_s2_approx_abstraction_contract(
                model_id=g["model_id"],
                circuit_origin="natural_pretrained",
                variable_name="IO_POSITION",
                variable_kind=S2VariableKind.FINITE_DOMAIN_SUBSPACE,
                domain_D=g["domain_D"],
                sites=[{"layer": int(g["localized_layer"]), "token_role": "END", "token_pos": None}],
                intervention_kind="low_rank_subspace",
                subspace_rank_r=int(g["subspace_rank_r"]),
                iia_pair=float(g["iia_pair_binary"]),
                iia_top1=float(g["iia_top1_exact"]),
                final_norm_couples_vocab_logits=True,
                random_control_iia_pair=float(g["random_same_rank_iia_pair"]),
                source_leak_rate=float(g["source_name_leak_rate"]),
                claims_zero_shot_unseen_entity_transfer=True,
            )
        )

    p_h6b = root / "observations_semantics_h6b_qwen_multisite.json"
    if p_h6b.exists():
        d6b = json.loads(p_h6b.read_text(encoding="utf-8"))
        best = d6b["best_overall_contract"]
        contracts.append(
            build_s2_approx_abstraction_contract(
                model_id=d6b["model_id"],
                circuit_origin="natural_pretrained",
                variable_name="IO_POSITION",
                variable_kind=S2VariableKind.FINITE_DOMAIN_SUBSPACE,
                domain_D="heldout_unseen_name_pairs_IOI (24 cross-pair swaps, Qwen2.5 2-site cut)",
                sites=[
                    {"layer": int(d6b["exp2_upstream_s2"]["best_s2_layer"]), "token_role": "S2", "token_pos": 9},
                    {"layer": 19, "token_role": "END", "token_pos": 13},
                ],
                intervention_kind="low_rank_subspace",
                subspace_rank_r=int(best["rank_r"]),
                iia_pair=float(best["causal_svd"]["iia_pair_binary"]),
                iia_top1=float(best["causal_svd"]["iia_top1_exact"]),
                final_norm_couples_vocab_logits=True,
                random_control_iia_pair=float(best["random_control"]["iia_pair_binary"]),
                source_leak_rate=float(best["causal_svd"]["src_beats_base_pair_rate"]),
                claims_zero_shot_unseen_entity_transfer=True,
            )
        )

    p_h7 = root / "observations_semantics_h7_compositionality.json"
    if p_h7.exists():
        d7 = json.loads(p_h7.read_text(encoding="utf-8"))
        for mk in ("gpt2_small", "qwen25_0_5b"):
            mv = d7["models"][mk]
            g1 = mv["part1_parallel_2var"]["geometry_by_rank"]["1"]
            cg1 = mv["part1_parallel_2var"]["cross_gender_24swaps_by_rank"]["1"]
            cs = cg1["composition_summary"]
            contracts.append(
                build_s2_composition_contract(
                    composition_kind="parallel_2var",
                    model_id=mv["model_id"],
                    domain_D="heldout_cross_gender_IOI_24swaps (r=1+1)",
                    payload={
                        "site": mv["site"],
                        "variables": ["IO_POSITION", "SUBJECT_GENDER"],
                        "min_principal_angle_deg": float(g1["min_angle_deg"]),
                        "commutator_fro_norm": float(g1["commutator_fro_norm"]),
                        "commutativity_max_logit_diff": float(cg1["V1_then_V2"]["commutativity_max_logit_diff"]),
                        "claims_exact_commutativity": False,
                        "rho_1": float(cs["rho_1"]),
                        "rho_2": float(cs["rho_2"]),
                        "rho_12": float(cs["rho_12"]),
                        "satisfies_additive_bound": bool(cs["satisfies_additive_bound"]),
                    },
                )
            )
            hyb = mv["part2_hybrid_natural_to_added"]
            contracts.append(
                build_s2_composition_contract(
                    composition_kind="serial_hybrid_natural_to_added",
                    model_id=mv["model_id"],
                    domain_D="heldout_unseen_IOI_to_added_branch (24 swaps)",
                    payload={
                        "read_only_base_weights": True,
                        "upstream_natural_site": mv["site"],
                        "clean_unseen_branch_acc": float(hyb["clean_unseen_branch_acc"]),
                        "hybrid_iia_pair": float(hyb["upstream_natural_POS_r2"]["hybrid_iia_pair"]),
                        "hybrid_iia_top1": float(hyb["upstream_natural_POS_r2"]["hybrid_iia_top1"]),
                        "random_control_iia_pair": float(hyb["upstream_random_control"]["hybrid_iia_pair"]),
                        "ood_prose_delta_ppl": float(hyb["ood_prose_delta_ppl"]),
                    },
                )
            )

    p_h8 = root / "observations_semantics_h8_multihop.json"
    if p_h8.exists():
        d8 = json.loads(p_h8.read_text(encoding="utf-8"))
        for mk in ("gpt2_small", "qwen25_0_5b"):
            mv = d8["models"][mk]
            p1 = mv["part1_parametric_2hop"]
            contracts.append(
                build_s2_approx_abstraction_contract(
                    model_id=mv["model_id"],
                    circuit_origin="natural_pretrained",
                    variable_name="IMPLICIT_COUNTRY_BRIDGE",
                    variable_kind=S2VariableKind.OPEN_VOCAB_ENTITY_BRIDGE,
                    domain_D="factual_2hop_city_to_language_90pairs",
                    sites=[{"layer": int(p1["lang_best_bridge_layer"]), "token_role": "CITY_BRIDGE", "token_pos": None}],
                    intervention_kind="full_site_bridge_swap",
                    subspace_rank_r=None,
                    iia_pair=float(p1["lang_best_bridge_all90_pairs"]["iia_pair"]),
                    iia_top1=float(p1["lang_best_bridge_all90_pairs"]["iia_top1"]),
                    final_norm_couples_vocab_logits=True,
                    claims_zero_shot_unseen_entity_transfer=False,
                )
            )
            contracts.append(
                build_s2_composition_contract(
                    composition_kind="serial_2hop_bridge",
                    model_id=mv["model_id"],
                    domain_D="factual_2hop_city_to_language_and_currency",
                    payload={
                        "bridge_variable_kind": S2VariableKind.OPEN_VOCAB_ENTITY_BRIDGE.value,
                        "lang_best_bridge_layer": int(p1["lang_best_bridge_layer"]),
                        "neutral_bridge_lang_iia_pair": float(p1["lang_best_bridge_all90_pairs"]["iia_pair"]),
                        "neutral_bridge_lang_iia_top1": float(p1["lang_best_bridge_all90_pairs"]["iia_top1"]),
                        "neutral_bridge_curr_iia_pair": float(p1["curr_best_bridge_metrics"]["iia_pair"]),
                        "low_rank_unseen4_iia_pair": float(p1["unseen4_countries_subspace_sweep"][-1]["country_bridge_svd"]["iia_pair"]),
                        "claims_low_rank_unseen_transfer": False,
                    },
                )
            )

    return contracts
