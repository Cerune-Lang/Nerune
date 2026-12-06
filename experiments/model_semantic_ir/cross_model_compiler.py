"""Cross-model Common Semantic IR compiler, (E, I, B) contract evaluator,
counterfactual causal intervention verifier, and two-tier reverse extractor.

Compiles a single target-independent CommonSemanticSpec (S2) onto heterogeneous
pretrained Causal Transformer targets (Nerune 89M and GPT-2 Small) without hiding
activation, LayerNorm, bias, tokenizer, or f32 cutoff differences.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from common_semantic_ir import (
    COMMON_IR_SCHEMA_V1,
    RejectionCode,
    SemanticsLayer,
    export_ffn_circuit_to_neir_v2,
    sign_common_ir_document,
)
from gpt2_third_party_audit import AddedFFNSlots, gelu_new_f32
from neir_io import evaluate_neir_v2_vec, verify_neir_v2_dict
from target_adapters import CausalLMTargetAdapter


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def _make_rejection_doc(
    spec: dict[str, Any],
    profile: dict[str, Any],
    rejections: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    doc: dict[str, Any] = {
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "compilation_rejection",
        "semantics_layer": SemanticsLayer.S1_GEOMETRIC_CIRCUIT.value,
        "status": "rejected",
        "spec_id": spec["spec_id"],
        "spec_digest_sha256": spec["content_digest_sha256"],
        "target_model_id": profile["model_id"],
        "target_profile_digest_sha256": profile["content_digest_sha256"],
        "rejections": rejections,
        "content_digest_sha256": "",
    }
    return sign_common_ir_document(doc)


def _check_static_compatibility(
    spec: dict[str, Any],
    profile: dict[str, Any],
) -> list[dict[str, Any]]:
    """Checks S2 contract requirements against S0/S1 TargetModelProfile BEFORE lowering."""
    rejections: list[dict[str, Any]] = []
    ec = spec["edit_contract"]
    act = profile["activation_profile"]
    norm = profile["norm_profile"]
    geom = profile["residual_geometry_audit"]

    if ec["invariance_zero_mode"] == "analytic_real_zero" and not act["strict_zero_for_nonpositive_real"]:
        rejections.append(
            {
                "code": RejectionCode.UNSUPPORTED_ANALYTIC_STRICT_ZERO_ON_GELU.value,
                "target_constraint_violated": "activation_profile.strict_zero_for_nonpositive_real == false",
                "reason": (
                    f"Target activation `{act['kind']}` has negative minimum {act['negative_min_value']} "
                    f"and is strictly non-zero for z < 0 over R; exact 0.0 is only achievable as an "
                    f"ieee754_binary32 tail cutoff at z <= {act['f32_zero_cutoff_z']}."
                ),
            }
        )

    if (not ec["allow_trigger_non_target_logit_shift"]) and norm["final_norm_couples_vocab_logits"]:
        rejections.append(
            {
                "code": RejectionCode.UNSUPPORTED_ZERO_NON_TARGET_SHIFT_UNDER_FINAL_LAYERNORM.value,
                "target_constraint_violated": "norm_profile.final_norm_couples_vocab_logits == true",
                "reason": (
                    f"Target has final norm `{norm['final_norm_kind']}` (eps={norm['eps']}), which "
                    "renormalizes mean and variance across all coordinates whenever a residual edit fires, "
                    "coupling non-target vocabulary logits."
                ),
            }
        )

    if spec["intent_kind"] == "cross_layer_signal_routing":
        if not geom["weight_only_low_energy_safe"]:
            if geom["low_k_activation_energy_ratio"] >= 0.05:
                rejections.append(
                    {
                        "code": RejectionCode.UNSUPPORTED_WEIGHT_ONLY_SUBSPACE_OUTLIER_CONFLICT.value,
                        "target_constraint_violated": "residual_geometry_audit.low_k_activation_energy_ratio >= 0.05",
                        "reason": (
                            f"Bottom-{geom['k_low']} weight-only reader-Gram subspace carries "
                            f"{geom['low_k_activation_energy_ratio'] * 100.0:.2f}% of live residual activation "
                            "energy (outlier anchor dimensions compensated by affine LayerNorm)."
                        ),
                        "observed_value": geom["low_k_activation_energy_ratio"],
                    }
                )
            if geom["bus_survival_cosine_l6_to_l11"] < 0.70:
                rejections.append(
                    {
                        "code": RejectionCode.UNSUPPORTED_CROSS_LAYER_BUS_LOW_SURVIVAL.value,
                        "target_constraint_violated": "residual_geometry_audit.bus_survival_cosine_l6_to_l11 < 0.70",
                        "reason": (
                            f"Mid-to-final residual bus direction decays across intermediate layers "
                            f"(observed L6->L11 survival cosine = {geom['bus_survival_cosine_l6_to_l11']:.4f} < 0.70)."
                        ),
                        "observed_value": geom["bus_survival_cosine_l6_to_l11"],
                    }
                )

    return rejections


def _build_single_unit_slot(
    u_ln2: np.ndarray,
    unembed_target: np.ndarray,
    activation_kind: str,
    tau: float,
    gamma: float,
    resid_amp: float,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Builds 1 appended FFN slot `(w1_col [d], b1_scalar, w2_row [d])`."""
    u_norm = float(np.linalg.norm(u_ln2))
    u_unit = (u_ln2 / max(u_norm, 1e-12)).astype(np.float32)
    w1_col = (u_unit * np.float32(gamma / max(u_norm, 1e-12))).astype(np.float32)
    b1_val = float(-gamma * tau)
    z_trig = float(gamma * (1.0 - tau))
    if activation_kind == "relu":
        act_trig = max(z_trig, 0.0)
    elif activation_kind == "gelu_new":
        act_trig = float(gelu_new_f32(np.array([z_trig], dtype=np.float32))[0])
    else:
        raise ValueError(f"Unsupported activation_kind `{activation_kind}`")
    if act_trig <= 1e-9:
        raise ValueError(f"Degenerate trigger activation {act_trig} for tau={tau}, gamma={gamma}")
    e_unit = (unembed_target / max(float(np.linalg.norm(unembed_target)), 1e-12)).astype(np.float32)
    w2_row = (e_unit * np.float32(resid_amp / act_trig)).astype(np.float32)
    return w1_col, b1_val, w2_row


def _calibrate_gate_params(
    activation_kind: str,
    max_cos_i: float,
    max_cos_b: float,
    f32_zero_cutoff_z: float,
) -> tuple[float, float] | None:
    """Computes `(tau, gamma)` from target activation semantics and I/B cosine separation."""
    max_cos_all = max(max_cos_i, max_cos_b)
    margin_all = 1.0 - max_cos_all
    if margin_all < 0.004:
        return None

    if activation_kind == "relu":
        tau = min(0.996, max(max_cos_all + 0.5 * margin_all, max_cos_all + 0.002))
        gamma = 1.0
        return tau, gamma

    if activation_kind == "gelu_new":
        # Place tau cleanly between max_cos_all and 1.0, then choose gamma so that
        # all invariance prompts I land strictly below `f32_zero_cutoff_z - 0.5` (-6.5).
        tau = min(0.994, max(max_cos_all + 0.55 * margin_all, max_cos_all + 0.004))
        gap_i = max(tau - max_cos_i, 1e-4)
        gamma_needed = abs(f32_zero_cutoff_z - 0.5) / gap_i
        gamma = float(min(max(gamma_needed, 120.0), 1200.0))
        return tau, gamma

    raise ValueError(f"Unsupported activation_kind `{activation_kind}`")


def _solve_step_amplitude(
    adapter: CausalLMTargetAdapter,
    profile: dict[str, Any],
    prefix_ids: list[int],
    target_tid: int,
    u_ln2: np.ndarray,
    tau: float,
    gamma: float,
    existing_slots: list[tuple[np.ndarray, float, np.ndarray]],
    layer_idx: int,
    fixed_amp: float | None = None,
) -> tuple[float | None, dict[str, Any]]:
    """Finds the smallest target-calibrated residual amplitude hitting `target_tid` with margin >= 2.0."""
    base_logits, base_aux = adapter.forward_extended(
        prefix_ids, capture_ln_f_stats=True
    )
    last_base = base_logits[-1].astype(np.float64)
    base_top1_val = float(np.max(last_base))
    base_target_val = float(last_base[target_tid])
    needed_logit_gain = max(base_top1_val - base_target_val + 6.0, 12.0)

    e_vec = adapter.unembed_vector(target_tid)
    e_norm = float(np.linalg.norm(e_vec))

    if fixed_amp is not None:
        candidates = [float(fixed_amp)]
    elif not profile["norm_profile"]["final_norm_couples_vocab_logits"]:
        # No final LayerNorm: linear mapping delta_logit = resid_amp * ||w_lm[:, target]||_2
        amp_linear = needed_logit_gain / max(e_norm, 1e-6)
        candidates = [amp_linear * s for s in (1.15, 1.5, 2.2, 3.5)]
    else:
        # Final affine LayerNorm: scale candidate ladder relative to current residual std
        sigma = float(base_aux.get("final_resid_last_std", 15.0))
        candidates = [sigma * s for s in (2.5, 4.5, 7.0, 10.0, 14.0, 20.0, 28.0)]

    last_diag: dict[str, Any] = {}
    for amp in candidates:
        w1_c, b1_s, w2_r = _build_single_unit_slot(
            u_ln2, e_vec, adapter.activation_kind, tau, gamma, amp
        )
        all_w1 = np.stack([s[0] for s in existing_slots] + [w1_c], axis=1)
        all_b1 = np.array([s[1] for s in existing_slots] + [b1_s], dtype=np.float32)
        all_w2 = np.stack([s[2] for s in existing_slots] + [w2_r], axis=0)
        extra = {layer_idx: AddedFFNSlots(w1=all_w1, b1=all_b1, w2=all_w2)}
        logits_new, aux_new = adapter.forward_extended(
            prefix_ids, extra_ffn=extra, capture_ln_f_stats=True
        )
        lv = logits_new[-1].astype(np.float64)
        top1_id = int(np.argmax(lv))
        sorted_vals = np.partition(lv, -2)[-2:]
        margin = float(lv[target_tid] - (sorted_vals[0] if top1_id == target_tid else sorted_vals[1]))
        mask = np.ones(lv.shape[0], dtype=bool)
        mask[target_tid] = False
        non_target_diff = np.abs(lv[mask] - last_base[mask])
        last_diag = {
            "amp_tried": float(amp),
            "top1_id": top1_id,
            "target_tid": int(target_tid),
            "hit": bool(top1_id == target_tid),
            "margin": margin,
            "non_target_mean_abs_diff": float(np.mean(non_target_diff)),
            "non_target_max_abs_diff": float(np.max(non_target_diff)),
            "final_resid_std_before": float(base_aux.get("final_resid_last_std", 0.0)),
            "final_resid_std_after": float(aux_new.get("final_resid_last_std", 0.0)),
        }
        if top1_id == target_tid and margin >= 2.0:
            return float(amp), last_diag

    return None, last_diag


def evaluate_eib_and_causal_interventions(
    spec: dict[str, Any],
    adapter: CausalLMTargetAdapter,
    extra_ffn: dict[int, AddedFFNSlots],
    target_layer_idx: int,
    expected_token_ids: list[int],
) -> dict[str, Any]:
    """Evaluates pre-frozen (E, I, B) contract + 3-way ablation + activation interchange."""
    trigger_prompt = spec["trigger_contexts"][0]
    inv_prompts: list[str] = list(spec["invariance_set"]["prompts"])
    inv_prose: list[str] = list(spec["invariance_set"]["prose_passages"])
    bnd_prompts: list[str] = list(spec["boundary_set"]["prompts"])

    # --- Effect set E ---
    trig_ids = adapter.encode(trigger_prompt)
    t0 = time.perf_counter()
    base_trig_logits, base_trig_aux = adapter.forward_extended(trig_ids, capture_ln_f_stats=True)
    comp_trig_logits, comp_trig_aux = adapter.forward_extended(
        trig_ids, extra_ffn=extra_ffn, capture_ln_f_stats=True
    )
    e_eval_ms = (time.perf_counter() - t0) * 1000.0

    base_first = int(np.argmax(base_trig_logits[-1]))
    comp_first = int(np.argmax(comp_trig_logits[-1]))
    gen_res = adapter.greedy_generate(
        trigger_prompt, max_new_tokens=len(expected_token_ids), extra_ffn=extra_ffn
    )
    exact_seq_hit = gen_res["generated_ids"][: len(expected_token_ids)] == expected_token_ids

    # Non-target logit shift on trigger firing
    target_tid0 = expected_token_ids[0]
    mask = np.ones(adapter.vocab_size, dtype=bool)
    mask[target_tid0] = False
    nt_diff = np.abs(
        comp_trig_logits[-1, mask].astype(np.float64)
        - base_trig_logits[-1, mask].astype(np.float64)
    )

    # --- Invariance set I ---
    inv_flips = 0
    inv_max_diff = 0.0
    inv_max_act = 0.0
    t_i0 = time.perf_counter()
    for p in inv_prompts:
        pids = adapter.encode(p)
        lb, _ = adapter.forward_extended(pids)
        lc, aux_c = adapter.forward_extended(pids, extra_ffn=extra_ffn)
        if int(np.argmax(lb[-1])) != int(np.argmax(lc[-1])):
            inv_flips += 1
        inv_max_diff = max(inv_max_diff, float(np.max(np.abs(lb[-1] - lc[-1]))))
        for av in aux_c["extra_act_max"].values():
            inv_max_act = max(inv_max_act, float(av))
    inv_eval_ms = (time.perf_counter() - t_i0) * 1000.0

    ppl_base = adapter.eval_prose_ppl(inv_prose, extra_ffn=None)
    ppl_comp = adapter.eval_prose_ppl(inv_prose, extra_ffn=extra_ffn)
    delta_ppl = float(ppl_comp["ppl"] - ppl_base["ppl"])

    # --- Boundary set B ---
    bnd_flips = 0
    bnd_max_diff = 0.0
    bnd_max_act = 0.0
    for p in bnd_prompts:
        pids = adapter.encode(p)
        lb, _ = adapter.forward_extended(pids)
        lc, aux_c = adapter.forward_extended(pids, extra_ffn=extra_ffn)
        if int(np.argmax(lb[-1])) != int(np.argmax(lc[-1])):
            bnd_flips += 1
        bnd_max_diff = max(bnd_max_diff, float(np.max(np.abs(lb[-1] - lc[-1]))))
        for av in aux_c["extra_act_max"].values():
            bnd_max_act = max(bnd_max_act, float(av))

    # --- Reversible Unlink Check ---
    unlink_logits, _ = adapter.forward_extended(trig_ids, extra_ffn=None)
    unlink_max_diff = float(np.max(np.abs(unlink_logits[-1] - base_trig_logits[-1])))

    # --- Counterfactual Causal Interventions (Ablation + Activation Interchange) ---
    # 1. Necessity / Ablation: zero out compiled circuit delta at `target_layer_idx` on trigger
    zero_delta = np.zeros(adapter.d_model, dtype=np.float32)
    ablate_logits, _ = adapter.forward_extended(
        trig_ids,
        extra_ffn=extra_ffn,
        override_extra_delta={target_layer_idx: zero_delta},
    )
    ablation_diff_vs_base = float(np.max(np.abs(ablate_logits[-1] - base_trig_logits[-1])))
    ablation_restored_base_top1 = int(np.argmax(ablate_logits[-1])) == base_first

    # 2. Sufficiency / Positive Interchange (IIA): transplant trigger's compiled circuit delta
    #    into first 4 invariance prompts and check whether it steers them to `target_tid0`
    trig_delta = comp_trig_aux["extra_delta_last"][target_layer_idx]
    interchange_probes = inv_prompts[:4]
    iia_pos_hits = 0
    iia_neg_hits = 0
    for p in interchange_probes:
        pids = adapter.encode(p)
        # Positive transplant: source=trigger delta -> recipient=invariance prompt
        patched_logits, _ = adapter.forward_extended(
            pids,
            extra_ffn=None,
            override_extra_delta={target_layer_idx: trig_delta},
        )
        if int(np.argmax(patched_logits[-1])) == target_tid0:
            iia_pos_hits += 1
        # Negative transplant: source=invariance prompt delta -> recipient=trigger prompt
        _, inv_aux = adapter.forward_extended(pids, extra_ffn=extra_ffn)
        inv_delta = inv_aux["extra_delta_last"].get(target_layer_idx, zero_delta)
        neg_logits, _ = adapter.forward_extended(
            trig_ids,
            extra_ffn=None,
            override_extra_delta={target_layer_idx: inv_delta},
        )
        if int(np.argmax(neg_logits[-1])) == base_first:
            iia_neg_hits += 1

    ec = spec["edit_contract"]
    contract_passed = bool(
        exact_seq_hit
        and inv_flips <= ec["max_invariance_top1_flips"]
        and bnd_flips <= ec["max_boundary_top1_flips"]
        and abs(delta_ppl) <= ec["max_delta_ppl"]
        and inv_max_diff <= ec["max_invariance_abs_logit_diff"]
        and unlink_max_diff == 0.0
        and ablation_restored_base_top1
        and (ablation_diff_vs_base == 0.0 or len(extra_ffn) > 1)
    )

    return {
        "contract_passed": contract_passed,
        "effect_E": {
            "trigger_prompt": trigger_prompt,
            "base_first_token": adapter.decode([base_first]),
            "compiled_first_token": adapter.decode([comp_first]),
            "expected_text": spec["target_text"],
            "expected_token_ids": expected_token_ids,
            "generated_token_ids": gen_res["generated_ids"],
            "generated_text": gen_res["generated_text"],
            "first_token_hit": bool(comp_first == target_tid0),
            "exact_sequence_hit": bool(exact_seq_hit),
            "trigger_non_target_mean_abs_logit_shift": float(np.mean(nt_diff)),
            "trigger_non_target_max_abs_logit_shift": float(np.max(nt_diff)),
            "final_resid_std_before": float(base_trig_aux.get("final_resid_last_std", 0.0)),
            "final_resid_std_after": float(comp_trig_aux.get("final_resid_last_std", 0.0)),
            "eval_ms": e_eval_ms,
        },
        "invariance_I": {
            "n_prompts": len(inv_prompts),
            "top1_match_count": len(inv_prompts) - inv_flips,
            "top1_flips": inv_flips,
            "max_abs_logit_diff": inv_max_diff,
            "max_extra_unit_activation": inv_max_act,
            "prose_ppl_base": ppl_base["ppl"],
            "prose_ppl_compiled": ppl_comp["ppl"],
            "prose_delta_ppl": delta_ppl,
            "prose_positions": ppl_base["positions"],
            "eval_ms": inv_eval_ms,
        },
        "boundary_B": {
            "n_prompts": len(bnd_prompts),
            "top1_match_count": len(bnd_prompts) - bnd_flips,
            "top1_flips": bnd_flips,
            "max_abs_logit_diff": bnd_max_diff,
            "max_extra_unit_activation": bnd_max_act,
        },
        "reversible_unlink_max_abs_diff": unlink_max_diff,
        "causal_interventions": {
            "ablation_diff_vs_base": ablation_diff_vs_base,
            "ablation_restored_base_top1": ablation_restored_base_top1,
            "interchange_positive_sufficiency_hits": iia_pos_hits,
            "interchange_negative_necessity_hits": iia_neg_hits,
            "interchange_n_probes": len(interchange_probes),
            "interchange_positive_rate": float(iia_pos_hits / max(len(interchange_probes), 1)),
            "interchange_negative_rate": float(iia_neg_hits / max(len(interchange_probes), 1)),
        },
    }


def compile_common_spec_to_target(
    spec: dict[str, Any],
    adapter: CausalLMTargetAdapter,
    profile: dict[str, Any],
) -> tuple[dict[str, Any], str, dict[int, AddedFFNSlots] | None]:
    """Compiles a CommonSemanticSpec (S2) onto a target adapter -> LoweredCircuitIR or Rejection."""
    static_rejections = _check_static_compatibility(spec, profile)
    if static_rejections:
        rej_doc, rej_txt = _make_rejection_doc(spec, profile, static_rejections)
        return rej_doc, rej_txt, None

    intent = spec["intent_kind"]
    trigger_prompt = spec["trigger_contexts"][0]
    target_text = spec["target_text"]
    target_ids = adapter.encode_continuation(target_text)
    if not target_ids:
        rej_doc, rej_txt = _make_rejection_doc(
            spec,
            profile,
            [
                {
                    "code": RejectionCode.EMPTY_OR_UNENCODABLE_TARGET.value,
                    "target_constraint_violated": "tokenizer_profile.encode_continuation",
                    "reason": f"Target text `{target_text}` encoded to 0 tokens on `{adapter.model_id}`.",
                }
            ],
        )
        return rej_doc, rej_txt, None

    if intent == "conditional_next_token_steering":
        expected_ids = [target_ids[0]]
    elif intent == "conditional_short_phrase_steering":
        expected_ids = list(target_ids)
    elif intent == "cross_layer_signal_routing":
        expected_ids = [target_ids[0]]
    else:
        raise ValueError(f"Unsupported intent_kind `{intent}`")

    layer_last = adapter.n_layers - 1
    inv_prompts: list[str] = list(spec["invariance_set"]["prompts"])
    bnd_prompts: list[str] = list(spec["boundary_set"]["prompts"])
    f32_cutoff = float(profile["activation_profile"]["f32_zero_cutoff_z"])

    # Pre-capture L_last ln2 for I and B
    inv_ln2 = [
        adapter.forward_extended(adapter.encode(p), capture_layers=(layer_last,))[1]["ln2"][layer_last][-1]
        for p in inv_prompts
    ]
    bnd_ln2 = [
        adapter.forward_extended(adapter.encode(p), capture_layers=(layer_last,))[1]["ln2"][layer_last][-1]
        for p in bnd_prompts
    ]

    if intent in ("conditional_next_token_steering", "conditional_short_phrase_steering"):
        cal_mode = spec.get("multi_token_calibration_mode", "target_calibrated")
        prefix_ids = list(adapter.encode(trigger_prompt))
        slots_accum: list[tuple[np.ndarray, float, np.ndarray]] = []
        step_records: list[dict[str, Any]] = []
        step_ln2_history: list[np.ndarray] = []
        first_step_amp: float | None = None

        for step_idx, tid in enumerate(expected_ids):
            _, aux_step = adapter.forward_extended(prefix_ids, capture_layers=(layer_last,))
            u_step = aux_step["ln2"][layer_last][-1]

            max_cos_i = max((_cosine(u_step, v) for v in inv_ln2), default=0.0)
            max_cos_b = max((_cosine(u_step, v) for v in bnd_ln2), default=0.0)
            max_cos_prev = max((_cosine(u_step, v) for v in step_ln2_history), default=-1.0)
            gate = _calibrate_gate_params(
                adapter.activation_kind,
                max_cos_i=max_cos_i,
                max_cos_b=max(max_cos_b, max_cos_prev),
                f32_zero_cutoff_z=f32_cutoff,
            )
            if gate is None:
                rej_doc, rej_txt = _make_rejection_doc(
                    spec,
                    profile,
                    [
                        {
                            "code": RejectionCode.INSUFFICIENT_SEPARATION_MARGIN_ON_BOUNDARY_SET.value,
                            "target_constraint_violated": "cosine_separation_margin >= 0.004",
                            "reason": (
                                f"Step {step_idx} on `{adapter.model_id}` has insufficient cosine separation "
                                f"(max_cos_I={max_cos_i:.4f}, max_cos_B={max_cos_b:.4f}, max_cos_prev={max_cos_prev:.4f})."
                            ),
                        }
                    ],
                )
                return rej_doc, rej_txt, None

            tau_s, gamma_s = gate
            use_fixed = first_step_amp if (cal_mode == "fixed_single_gain" and step_idx > 0) else None
            amp_s, amp_diag = _solve_step_amplitude(
                adapter,
                profile,
                prefix_ids,
                tid,
                u_step,
                tau_s,
                gamma_s,
                slots_accum,
                layer_last,
                fixed_amp=use_fixed,
            )
            if amp_s is None:
                if cal_mode == "fixed_single_gain" and use_fixed is not None:
                    # Keep the uncalibrated fixed gain so caller can observe the exact empirical failure
                    amp_s = use_fixed
                else:
                    rej_doc, rej_txt = _make_rejection_doc(
                        spec,
                        profile,
                        [
                            {
                                "code": RejectionCode.TARGET_STEP_GAIN_UNSOLVABLE.value,
                                "target_constraint_violated": "step_target_margin >= 2.0",
                                "reason": (
                                    f"Could not solve target gain for step {step_idx} token `{adapter.decode([tid])}` "
                                    f"on `{adapter.model_id}`."
                                ),
                                "last_attempt": amp_diag,
                            }
                        ],
                    )
                    return rej_doc, rej_txt, None

            if step_idx == 0:
                first_step_amp = amp_s

            e_vec = adapter.unembed_vector(tid)
            w1_c, b1_s, w2_r = _build_single_unit_slot(
                u_step, e_vec, adapter.activation_kind, tau_s, gamma_s, amp_s
            )
            slots_accum.append((w1_c, b1_s, w2_r))
            step_ln2_history.append(u_step)
            step_records.append(
                {
                    "step_idx": step_idx,
                    "target_token_id": int(tid),
                    "target_token_text": adapter.decode([tid]),
                    "max_cos_I": max_cos_i,
                    "max_cos_B": max_cos_b,
                    "tau": tau_s,
                    "gamma": gamma_s,
                    "resid_amp": amp_s,
                    "calibration_diag": amp_diag,
                }
            )
            prefix_ids.append(tid)

        w1_mat = np.stack([s[0] for s in slots_accum], axis=1)
        b1_vec = np.array([s[1] for s in slots_accum], dtype=np.float32)
        w2_mat = np.stack([s[2] for s in slots_accum], axis=0)
        extra_ffn = {layer_last: AddedFFNSlots(w1=w1_mat, b1=b1_vec, w2=w2_mat)}
        added_params = int(w1_mat.size + b1_vec.size + w2_mat.size)
        export_layer = layer_last

    else:
        # Cross-layer routing (L6 -> low-reader-energy bus e0 -> L11)
        layer_mid = 6
        geom = adapter.compute_reader_gram_and_bus(inv_prompts[:6], layer_from=layer_mid, k_low=2)
        e0 = geom["low_basis"][:, 0]  # unit vector [d_model]

        trig_ids = adapter.encode(trigger_prompt)
        _, aux_trig_mid = adapter.forward_extended(trig_ids, capture_layers=(layer_mid,))
        u_mid = aux_trig_mid["ln2"][layer_mid][-1]
        inv_mid = [
            adapter.forward_extended(adapter.encode(p), capture_layers=(layer_mid,))[1]["ln2"][layer_mid][-1]
            for p in inv_prompts
        ]
        bnd_mid = [
            adapter.forward_extended(adapter.encode(p), capture_layers=(layer_mid,))[1]["ln2"][layer_mid][-1]
            for p in bnd_prompts
        ]
        max_cos_i_mid = max((_cosine(u_mid, v) for v in inv_mid), default=0.0)
        max_cos_b_mid = max((_cosine(u_mid, v) for v in bnd_mid), default=0.0)
        gate_mid = _calibrate_gate_params(
            adapter.activation_kind, max_cos_i_mid, max_cos_b_mid, f32_cutoff
        )
        if gate_mid is None:
            rej_doc, rej_txt = _make_rejection_doc(
                spec,
                profile,
                [
                    {
                        "code": RejectionCode.INSUFFICIENT_SEPARATION_MARGIN_ON_BOUNDARY_SET.value,
                        "target_constraint_violated": "mid_layer_cosine_separation >= 0.004",
                        "reason": (
                            f"Mid-layer L{layer_mid} separation failed "
                            f"(max_cos_I={max_cos_i_mid:.4f}, max_cos_B={max_cos_b_mid:.4f})."
                        ),
                    }
                ],
            )
            return rej_doc, rej_txt, None

        tau_mid, gamma_mid = gate_mid
        bus_amp = 25.0
        w1_m, b1_m, w2_m = _build_single_unit_slot(
            u_mid, e0, adapter.activation_kind, tau_mid, gamma_mid, bus_amp
        )
        mid_slot = AddedFFNSlots(
            w1=w1_m[:, None], b1=np.array([b1_m], dtype=np.float32), w2=w2_m[None, :]
        )

        # Measure L11 ln2 projection along e0 with mid-layer detector active
        _, aux_with_bus = adapter.forward_extended(
            trig_ids, extra_ffn={layer_mid: mid_slot}, capture_layers=(layer_last,)
        )
        ln2_last_trig = aux_with_bus["ln2"][layer_last][-1]
        proj_trig = float(np.dot(ln2_last_trig.astype(np.float64), e0.astype(np.float64)))
        proj_others = [
            float(np.dot(v.astype(np.float64), e0.astype(np.float64))) for v in (inv_ln2 + bnd_ln2)
        ]
        max_proj_other = max(proj_others)
        if proj_trig - max_proj_other <= 0.15:
            rej_doc, rej_txt = _make_rejection_doc(
                spec,
                profile,
                [
                    {
                        "code": RejectionCode.UNSUPPORTED_CROSS_LAYER_BUS_LOW_SURVIVAL.value,
                        "target_constraint_violated": "l11_bus_projection_gap > 0.15",
                        "reason": f"Insufficient L11 bus separation: trig={proj_trig:.4f}, max_other={max_proj_other:.4f}",
                    }
                ],
            )
            return rej_doc, rej_txt, None

        thresh_bus = 0.5 * (proj_trig + max_proj_other)
        act_l11 = max(proj_trig - thresh_bus, 1e-6)
        tid0 = expected_ids[0]
        e_vec = adapter.unembed_vector(tid0)
        e_unit = (e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)).astype(np.float32)
        # Solve linear gain at L11
        base_logits_t, _ = adapter.forward_extended(trig_ids)
        gap_logit = float(np.max(base_logits_t[-1]) - base_logits_t[-1, tid0]) + 10.0
        amp_l11 = max(gap_logit / max(float(np.linalg.norm(e_vec)), 1e-6), 15.0)
        w1_l = e0.astype(np.float32)[:, None]
        b1_l = np.array([-thresh_bus], dtype=np.float32)
        w2_l = (e_unit * np.float32(amp_l11 / act_l11))[None, :]
        last_slot = AddedFFNSlots(w1=w1_l, b1=b1_l, w2=w2_l)

        extra_ffn = {layer_mid: mid_slot, layer_last: last_slot}
        added_params = int(w1_m.size + 1 + w2_m.size + w1_l.size + 1 + w2_l.size)
        export_layer = layer_last
        step_records = [
            {
                "stage": f"L{layer_mid}_detector_to_e0_bus",
                "tau": tau_mid,
                "gamma": gamma_mid,
                "bus_amp": bus_amp,
                "max_cos_I": max_cos_i_mid,
                "max_cos_B": max_cos_b_mid,
            },
            {
                "stage": f"L{layer_last}_e0_consumer_to_target",
                "target_token_id": int(tid0),
                "target_token_text": adapter.decode([tid0]),
                "proj_trig": proj_trig,
                "max_proj_other": max_proj_other,
                "thresh_bus": thresh_bus,
                "resid_amp": amp_l11,
            },
        ]

    # Export final-layer added FFN circuit to standard NEIR v2 & verify parity!
    exp_slots = extra_ffn[export_layer]
    neir_v2_doc, neir_v2_text = export_ffn_circuit_to_neir_v2(
        name=f"{spec['spec_id']}_{adapter.model_family}_L{export_layer}",
        w1=exp_slots.w1,
        b1=exp_slots.b1,
        w2=exp_slots.w2,
        activation_kind=adapter.activation_kind,
        sharpness_gamma=step_records[0].get("gamma", 1.0),
        model_digest_sha256=profile["weights_sha256"],
        approx_error_bound=1e-4 if adapter.activation_kind == "gelu_new" else 1e-5,
    )
    neir_v2_verify = verify_neir_v2_dict(neir_v2_doc, raw_text=neir_v2_text)

    # Check numerical parity between standalone NEIR v2 interpreter and live target runtime
    trig_ids = adapter.encode(trigger_prompt)
    _, aux_check = adapter.forward_extended(
        trig_ids, extra_ffn=extra_ffn, capture_layers=(export_layer,)
    )
    x_ln2_last = aux_check["ln2"][export_layer][-1]
    live_delta = aux_check["extra_delta_last"][export_layer].astype(np.float64)
    neir_delta = np.array(evaluate_neir_v2_vec(neir_v2_doc, x_ln2_last.astype(np.float64).tolist()), dtype=np.float64)
    neir_parity_max_diff = float(np.max(np.abs(live_delta - neir_delta)))

    # Evaluate pre-frozen (E, I, B) + counterfactual causal interventions
    eval_report = evaluate_eib_and_causal_interventions(
        spec, adapter, extra_ffn, target_layer_idx=export_layer, expected_token_ids=expected_ids
    )

    invariance_mech = (
        "relu_analytic_cone_zero"
        if adapter.activation_kind == "relu"
        else "gelu_f32_negative_tail_cutoff"
    )
    side_effect_cls = (
        "nonlinear_ln_f_global_logit_coupling"
        if profile["norm_profile"]["final_norm_couples_vocab_logits"]
        else "linear_unembedding_projection"
    )

    lowered_doc: dict[str, Any] = {
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "lowered_circuit_ir",
        "semantics_layer": SemanticsLayer.S1_GEOMETRIC_CIRCUIT.value,
        "status": "compiled" if eval_report["contract_passed"] else "compiled_with_contract_failure",
        "spec_id": spec["spec_id"],
        "spec_digest_sha256": spec["content_digest_sha256"],
        "target_model_id": profile["model_id"],
        "target_profile_digest_sha256": profile["content_digest_sha256"],
        "target_execution_precision": profile["execution_contract"]["precision"],
        "activation_lowering": {
            "activation_kind": adapter.activation_kind,
            "invariance_mechanism": invariance_mech,
            "trigger_side_effect_class": side_effect_cls,
            "steps": step_records,
        },
        "overhead": {
            "added_layers": sorted(int(k) for k in extra_ffn.keys()),
            "added_ffn_units": int(sum(int(s.b1.size) for s in extra_ffn.values())),
            "added_params": added_params,
            "added_param_ratio_pct": float(100.0 * added_params / adapter.base_param_count()),
        },
        "neir_v2_bridge": {
            "exported_ir_kind": neir_v2_doc["ir_kind"],
            "neir_v2_digest_sha256": neir_v2_doc["content_digest_sha256"],
            "verifier_valid": bool(neir_v2_verify["valid"]),
            "live_vs_neir_v2_delta_max_abs_diff": neir_parity_max_diff,
        },
        "guarantees": {
            "claimed_level": "empirical_only" if not eval_report["contract_passed"] else "within_tolerance",
            "outside_domain_guarantee": "none_unknown",
            "read_only_base_weights_verified": adapter.verify_base_weights_read_only(),
        },
        "eib_and_causal_evaluation": eval_report,
        "content_digest_sha256": "",
    }
    signed_doc, signed_txt = sign_common_ir_document(lowered_doc)
    return signed_doc, signed_txt, extra_ffn


def reverse_extract_two_tier(
    adapter: CausalLMTargetAdapter,
    *,
    candidate_kind: str,
    spec_reference: dict[str, Any] | None = None,
    extra_ffn: dict[int, AddedFFNSlots] | None = None,
    target_layer_idx: int | None = None,
) -> dict[str, Any]:
    """Performs strictly separated two-tier reverse conversion:
      - Tier 1 (B1 / S0): Exact computation graph reconstruction (always available).
      - Tier 2 (B4 / S2): High-level semantic extraction (only when causally identifiable;
        explicitly refused on dense base weights).
    """
    graph_doc, _ = adapter.reconstruct_computation_graph()

    if candidate_kind == "dense_base_weights":
        sem_doc, _ = sign_common_ir_document(
            {
                "schema": COMMON_IR_SCHEMA_V1,
                "artifact_kind": "reverse_semantic_extraction",
                "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
                "bidirectionality_level": "B4_causal_semantic_extraction",
                "model_id": adapter.model_id,
                "graph_digest_sha256": graph_doc["content_digest_sha256"],
                "candidate_kind": candidate_kind,
                "status": "refused",
                "rejection_code": RejectionCode.REFUSE_S2_NON_IDENTIFIABLE_BASE_WEIGHTS.value,
                "causal_intervention_verified": False,
                "reason": (
                    "Tier 1 computation graph was reconstructed faithfully, but high-level S2 "
                    "semantic attribution on dense pretrained base weights is non-identifiable from "
                    "weights/topology alone due to permutation/scaling/GL(d) symmetries and polysemantic "
                    "superposition; refusing S2 extraction."
                ),
                "content_digest_sha256": "",
            }
        )
        return {"tier1_computation_graph": graph_doc, "tier2_semantic_extraction": sem_doc}

    if candidate_kind == "compiled_added_circuit":
        if spec_reference is None or extra_ffn is None or target_layer_idx is None:
            raise ValueError("compiled_added_circuit requires spec_reference, extra_ffn, target_layer_idx")
        target_ids = adapter.encode_continuation(spec_reference["target_text"])
        expected_ids = (
            [target_ids[0]]
            if spec_reference["intent_kind"] != "conditional_short_phrase_steering"
            else list(target_ids)
        )
        eval_res = evaluate_eib_and_causal_interventions(
            spec_reference, adapter, extra_ffn, target_layer_idx, expected_ids
        )
        ci = eval_res["causal_interventions"]
        causally_verified = bool(
            eval_res["effect_E"]["first_token_hit"]
            and ci["ablation_restored_base_top1"]
            and ci["interchange_negative_rate"] == 1.0
            and ci["interchange_positive_rate"] >= 0.75
            and eval_res["invariance_I"]["top1_flips"] == 0
        )
        if causally_verified:
            sem_doc, _ = sign_common_ir_document(
                {
                    "schema": COMMON_IR_SCHEMA_V1,
                    "artifact_kind": "reverse_semantic_extraction",
                    "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
                    "bidirectionality_level": "B4_causal_semantic_extraction",
                    "model_id": adapter.model_id,
                    "graph_digest_sha256": graph_doc["content_digest_sha256"],
                    "candidate_kind": candidate_kind,
                    "status": "extracted_empirically",
                    "identification_scope": "evaluated_EIB_corpus_only",
                    "causal_intervention_verified": True,
                    "recovered_intent": {
                        "intent_kind": spec_reference["intent_kind"],
                        "trigger_context": spec_reference["trigger_contexts"][0],
                        "observed_target_token": eval_res["effect_E"]["compiled_first_token"],
                        "base_token_restored_on_ablation": eval_res["effect_E"]["base_first_token"],
                    },
                    "causal_evidence": ci,
                    "content_digest_sha256": "",
                }
            )
        else:
            sem_doc, _ = sign_common_ir_document(
                {
                    "schema": COMMON_IR_SCHEMA_V1,
                    "artifact_kind": "reverse_semantic_extraction",
                    "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
                    "bidirectionality_level": "B4_causal_semantic_extraction",
                    "model_id": adapter.model_id,
                    "graph_digest_sha256": graph_doc["content_digest_sha256"],
                    "candidate_kind": candidate_kind,
                    "status": "refused",
                    "rejection_code": RejectionCode.REFUSE_S2_CAUSAL_INTERVENTION_FAILED.value,
                    "causal_intervention_verified": False,
                    "causal_evidence": ci,
                    "reason": "Counterfactual ablation or activation-interchange criterion was not met.",
                    "content_digest_sha256": "",
                }
            )
        return {"tier1_computation_graph": graph_doc, "tier2_semantic_extraction": sem_doc}

    raise ValueError(f"Unsupported candidate_kind `{candidate_kind}`")
