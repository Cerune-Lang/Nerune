"""Phase 10h: Integrated End-to-End Neural HLS Pipeline
(Reverse Synthesis -> Budget-Guarded Cross-Architecture Transfer -> Rotated Partial Re-Synthesis -> NEIR v2).

Directly mirrors Lean 4 Theorems T47 (`neural_hls_end_to_end_pipeline_sound`),
T48 (`neural_hls_pipeline_fail_closed`), and T49 (`f64_rounding_margin_preserves_partial_resynth_invariant`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from phase8b_multilayer_causal_lm import MultiLayerCausalTransformerLM, certify_layer_ffn_dead_units
from phase9a_causal_abstraction import find_match_slot
from phase10c_resource_cost_model import (
    ResourceBudget,
    SynthesisResourceCost,
    check_budget_feasibility,
    estimate_neir_v2_tensor_graph_cost,
)
from phase10d_algo_to_transformer_synth import ResourceBudgetExceededError
from phase10e_reverse_synthesis_and_sec import (
    ReverseSynthesisCertificate,
    reverse_synthesize_transformer_to_spec,
)
from phase10f_partial_resynthesis import (
    eval_conditional_override_spec,
    evaluate_eib_contract,
)
from phase10g_semantic_transfer import (
    SemanticTransferArtifact,
    SemanticTransferRefusalError,
    evaluate_transferred_subspace_iia,
    post_transfer_rotated_override_patch,
    transfer_s2_to_target_architecture,
)


class IntegratedPipelineRefusalError(ValueError):
    """Fail-closed refusal of the integrated Neural HLS pipeline (Theorem T48)."""


@dataclass
class IntegratedHLSResult:
    source_cert: ReverseSynthesisCertificate
    transfer_artifact: SemanticTransferArtifact
    edited_model: MultiLayerCausalTransformerLM
    edited_neir_doc: dict[str, Any]
    edited_neir_raw: str
    target_cost: SynthesisResourceCost
    io_agreement_source_vs_transfer: float
    transfer_rotated_iia: float
    transfer_rotated_control: float
    eib_vs_transferred: dict[str, Any]
    eib_vs_original_source: dict[str, Any]
    dead_lanes_before: int
    dead_lanes_after: int


def run_integrated_neural_hls_pipeline(
    source_model: MultiLayerCausalTransformerLM,
    eval_xs: np.ndarray,
    das_train_xs: np.ndarray,
    budget: ResourceBudget,
    target_d_model: int = 24,
    target_n_layers: int = 3,
    target_d_ff: int = 48,
    basis_seed: int = 10801,
    v_trigger: int = 2,
    v_target: int = 4,
    lane_idx: int = 0,
    das_steps: int = 120,
) -> IntegratedHLSResult:
    """Executes the full closed-loop Neural HLS pipeline with fail-closed guards (T47/T48)."""
    # Stage 1 (Phase 10e): Reverse synthesis with causal IIA + control certification
    cert = reverse_synthesize_transformer_to_spec(
        source_model,
        eval_xs=eval_xs,
        das_train_xs=das_train_xs,
        das_steps=das_steps,
    )
    if cert.status != "certified" or cert.recovered_spec is None:
        raise IntegratedPipelineRefusalError(
            f"Stage 1 (Reverse Synthesis) refused source model: {cert.refusal_reason}"
        )

    # Stage 2 (Phase 10g + 10c): Cross-architecture transfer + resource budget guard
    try:
        art = transfer_s2_to_target_architecture(
            cert,
            target_d_model=target_d_model,
            target_n_layers=target_n_layers,
            target_d_ff=target_d_ff,
            basis_seed=basis_seed,
        )
    except SemanticTransferRefusalError as exc:
        raise IntegratedPipelineRefusalError(f"Stage 2 (Transfer) refused: {exc}") from exc

    cost = estimate_neir_v2_tensor_graph_cost(art.neir_doc)
    feas = check_budget_feasibility(cost, budget)
    if not feas["feasible"]:
        raise IntegratedPipelineRefusalError(
            f"Stage 2 (Resource Budget) refused: {feas['violations']}"
        )

    # Stage 3 (Phase 10f): Dead-lane conservation check + rotated final-layer partial re-synthesis
    final_lay = art.target_model.layers[-1]
    dead_before = len(certify_layer_ffn_dead_units(final_lay))
    try:
        edited_model, edited_doc, edited_raw = post_transfer_rotated_override_patch(
            art, v_trigger=v_trigger, v_target=v_target, lane_idx=lane_idx
        )
    except SemanticTransferRefusalError as exc:
        raise IntegratedPipelineRefusalError(f"Stage 3 (Partial Re-Synthesis) refused: {exc}") from exc
    dead_after = len(certify_layer_ffn_dead_units(edited_model.layers[-1]))

    # Verification metrics
    preds_src = np.argmax(source_model.forward(eval_xs)[:, -1, :], axis=-1)
    preds_tgt = np.argmax(art.target_model.forward(eval_xs)[:, -1, :], axis=-1)
    io_agree = float(np.mean(preds_src == preds_tgt))
    rot_iia, rot_ctrl = evaluate_transferred_subspace_iia(
        art.target_model, eval_xs, cert.recovered_spec, art.rotated_value_subspace_u
    )

    is_edit = lambda s: int(s[2 * find_match_slot(s) + 1]) == v_trigger
    exp_fn = lambda s: eval_conditional_override_spec(s, v_trigger, v_target)
    eib_vs_tgt = evaluate_eib_contract(art.target_model, edited_model, eval_xs, is_edit, exp_fn)
    eib_vs_src = evaluate_eib_contract(source_model, edited_model, eval_xs, is_edit, exp_fn)

    return IntegratedHLSResult(
        source_cert=cert,
        transfer_artifact=art,
        edited_model=edited_model,
        edited_neir_doc=edited_doc,
        edited_neir_raw=edited_raw,
        target_cost=cost,
        io_agreement_source_vs_transfer=io_agree,
        transfer_rotated_iia=rot_iia,
        transfer_rotated_control=rot_ctrl,
        eib_vs_transferred=eib_vs_tgt,
        eib_vs_original_source=eib_vs_src,
        dead_lanes_before=dead_before,
        dead_lanes_after=dead_after,
    )
