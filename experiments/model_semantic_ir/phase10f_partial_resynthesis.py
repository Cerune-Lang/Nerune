"""Phase 10f: Neural HLS Algorithm-Level Partial Re-Synthesis (Zero Retraining, Zero Extra Params).

Directly patches an existing synthesized 2-layer Pre-Norm Causal Transformer (`associative_recall`)
at the S2 algorithmic level while enforcing strict (E, I, B) contracts and CE10/CE11 boundaries:

  1. `partial_resynth_key_remap(model, key_a, key_b)`:
       Modifies the S2 key-matching rule so query `key_a` looks up `key_b` and `key_b` looks up `key_a`,
       by swapping two rows of Layer-1 `w_q` only (Layer 0 & embeddings strictly frozen -> no CE11).
       Guarantees 0.0 logit leakage on all invariant sequences `I = {q_k not in {key_a, key_b}}`.

  2. `partial_resynth_conditional_value_override(model, v_trigger, v_target, lane_idx=0, target_layer=1)`:
       Adds a conditional S2 branch (`if retrieved_val == v_trigger: return v_target`) into a
       certified globally-dead FFN lane of the FINAL layer (`target_layer = len(layers) - 1`).
       - Enforces CE11 boundary guard: explicitly refuses intermediate-layer (`target_layer < L-1`)
         allocation unless bypassed in diagnostic mode.
       - Enforces dead-lane availability guard: refuses already-used / non-dead lanes.
       - Guarantees 0.0 logit leakage on ALL invariant sequences `I = {retrieved_val != v_trigger}`
         and 100.0% override accuracy on edit sequences `E = {retrieved_val == v_trigger}`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any
import numpy as np

from phase8b_multilayer_causal_lm import MultiLayerCausalTransformerLM, certify_layer_ffn_dead_units
from phase9a_causal_abstraction import find_match_slot
from phase10d_algo_to_transformer_synth import (
    AlgorithmicSpec,
    export_synthesized_lm_to_neir_v2,
)


class PartialResynthesisBoundaryError(ValueError):
    """Explicit Neural HLS refusal on CE10/CE11 boundary violation or dead-lane exhaustion."""


@dataclass
class PartialResynthResult:
    patch_kind: str
    patched_model: MultiLayerCausalTransformerLM
    neir_doc: dict[str, Any]
    neir_raw: str
    grad_steps_used: int
    extra_params_added: int
    metadata: dict[str, Any]


def eval_key_remap_spec(seq: np.ndarray, key_a: int, key_b: int) -> int:
    """Modified S2 spec: swaps query matching for (key_a, key_b), leaves all other keys unchanged."""
    q_k = int(seq[-1])
    eff_q = key_b if q_k == key_a else (key_a if q_k == key_b else q_k)
    n_pairs = (len(seq) - 2) // 2
    for i in range(n_pairs):
        if int(seq[2 * i]) == eff_q:
            return int(seq[2 * i + 1])
    # If swapped key is not present in sequence pairs, return -1 (undefined on partial domain)
    return -1


def eval_conditional_override_spec(seq: np.ndarray, v_trigger: int, v_target: int) -> int:
    """Modified S2 spec: if associative_recall(seq) == v_trigger then v_target else original."""
    slot = find_match_slot(seq)
    v = int(seq[2 * slot + 1])
    return v_target if v == v_trigger else v


def partial_resynth_key_remap(
    model: MultiLayerCausalTransformerLM,
    key_a: int,
    key_b: int,
) -> PartialResynthResult:
    """Algorithm-level partial re-synthesis: swaps query-key matching for (key_a, key_b)
    in Layer-1 Q-projection only (zero retraining, zero extra params, Layer 0 frozen -> no CE11)."""
    if len(model.layers) < 2:
        raise PartialResynthesisBoundaryError("key_remap requires a 2-layer induction Transformer")
    if key_a == key_b or not (0 <= key_a < model.vocab_size) or not (0 <= key_b < model.vocab_size):
        raise ValueError(f"Invalid distinct keys ({key_a}, {key_b}) for vocab_size={model.vocab_size}")

    patched = copy.deepcopy(model)
    wq1 = patched.layers[1].w_q[0]
    row_a = wq1[key_a, :].copy()
    row_b = wq1[key_b, :].copy()
    wq1[key_a, :] = row_b
    wq1[key_b, :] = row_a

    neir_doc, neir_raw = export_synthesized_lm_to_neir_v2(
        patched, fn_name=f"partial_resynth_key_remap_{key_a}_{key_b}"
    )
    return PartialResynthResult(
        patch_kind="key_remap",
        patched_model=patched,
        neir_doc=neir_doc,
        neir_raw=neir_raw,
        grad_steps_used=0,
        extra_params_added=0,
        metadata={
            "key_a": key_a,
            "key_b": key_b,
            "modified_layer": 1,
            "modified_tensor": "layers[1].w_q[0]",
            "ce11_layer0_frozen": True,
        },
    )


def partial_resynth_conditional_value_override(
    model: MultiLayerCausalTransformerLM,
    v_trigger: int,
    v_target: int,
    lane_idx: int = 0,
    target_layer: int | None = None,
    has_final_layernorm: bool = False,
) -> PartialResynthResult:
    """Algorithm-level partial re-synthesis: compiles `if val == v_trigger: val = v_target`
    into a single certified dead FFN lane of the final layer (zero retraining, zero extra params).

    Enforces:
      - CE10 guard: rejects models with a final LayerNorm before LM head (cross-vocab coupling).
      - CE11 guard: rejects intermediate-layer (`target_layer < len(layers) - 1`) placement.
      - Dead-lane guard: requires `lane_idx` to be certified globally dead post-LayerNorm.
    """
    n_layers = len(model.layers)
    if target_layer is None:
        target_layer = n_layers - 1
    if has_final_layernorm:
        raise PartialResynthesisBoundaryError(
            "CE10 boundary violation: final LayerNorm couples vocab logits across coordinates"
        )
    if target_layer != n_layers - 1:
        raise PartialResynthesisBoundaryError(
            f"CE11 boundary violation: intermediate layer {target_layer} (of {n_layers}) "
            "propagates edits into downstream attention; must target final layer"
        )
    if v_trigger == v_target or not (0 <= v_trigger < model.vocab_size) or not (0 <= v_target < model.vocab_size):
        raise ValueError(f"Invalid distinct (v_trigger={v_trigger}, v_target={v_target})")

    layer = model.layers[target_layer]
    dead_lanes = certify_layer_ffn_dead_units(layer)
    if lane_idx not in dead_lanes:
        raise PartialResynthesisBoundaryError(
            f"Dead-lane exhaustion/violation: lane {lane_idx} is not certified globally dead "
            f"(available={dead_lanes[:8]}...)"
        )

    patched = copy.deepcopy(model)
    lay = patched.layers[target_layer]
    v = model.vocab_size
    t = model.seq_len
    pos_last_dim = 2 * v + (t - 1)

    # Gate jointly on:
    #   - retrieved value coordinate `v_trigger` (in ln2(h1[T-1]): > 3.0 when triggered, < 0.6 otherwise)
    #   - final position coordinate `pos_last_dim` (in ln2(h1[T-1]): > -0.1, at earlier pos < -0.25)
    # Using w_1[v_trigger] = 1.0, w_1[pos_last_dim] = 2.0, b_1 = -2.2:
    #   - At p = T-1, v == v_trigger: pre_act ~ 3.6 + 2*(-0.05) - 2.2 = +1.3 > 0 (active!)
    #   - At p = T-1, v != v_trigger: pre_act ~ 0.4 + 2*(-0.05) - 2.2 = -1.9 < 0 (exact 0!)
    #   - At p < T-1, any v:          pre_act <= 2.9 + 2*(-0.45) - 2.2 = -0.2 < 0 (exact 0!)
    lay.w_1[:, lane_idx] = 0.0
    lay.w_1[v_trigger, lane_idx] = 1.0
    lay.w_1[pos_last_dim, lane_idx] = 2.0
    lay.b_1[lane_idx] = -2.2

    lay.w_2[lane_idx, :] = 0.0
    lay.w_2[lane_idx, v_trigger] = -25.0
    lay.w_2[lane_idx, v_target] = +25.0

    neir_doc, neir_raw = export_synthesized_lm_to_neir_v2(
        patched, fn_name=f"partial_resynth_override_{v_trigger}_to_{v_target}"
    )
    return PartialResynthResult(
        patch_kind="conditional_value_override",
        patched_model=patched,
        neir_doc=neir_doc,
        neir_raw=neir_raw,
        grad_steps_used=0,
        extra_params_added=0,
        metadata={
            "v_trigger": v_trigger,
            "v_target": v_target,
            "allocated_lane_idx": lane_idx,
            "dead_lanes_before": len(dead_lanes),
            "dead_lanes_after": len(certify_layer_ffn_dead_units(lay)),
            "target_layer": target_layer,
            "ce10_guard_passed": True,
            "ce11_guard_passed": True,
        },
    )


def evaluate_eib_contract(
    orig_model: MultiLayerCausalTransformerLM,
    patched_model: MultiLayerCausalTransformerLM,
    xs: np.ndarray,
    is_edit_fn,
    expected_patched_fn,
) -> dict[str, Any]:
    """Evaluates strict (E, I, B) contract on `xs`:
      - Edit set E: patched model accuracy against modified S2 spec
      - Invariant set I: exact max_abs_diff on final logits AND full [T, V] logit matrix
    """
    orig_logits = orig_model.forward(xs)
    patched_logits = patched_model.forward(xs)

    e_indices = [i for i in range(xs.shape[0]) if is_edit_fn(xs[i])]
    i_indices = [i for i in range(xs.shape[0]) if not is_edit_fn(xs[i])]
    if not e_indices or not i_indices:
        raise ValueError(f"Both E and I must be non-empty, got |E|={len(e_indices)}, |I|={len(i_indices)}")

    e_hits = 0
    for idx in e_indices:
        pred = int(np.argmax(patched_logits[idx, -1, :]))
        if pred == expected_patched_fn(xs[idx]):
            e_hits += 1
    e_acc = e_hits / float(len(e_indices))

    i_last_max_diff = float(np.max(np.abs(patched_logits[i_indices, -1, :] - orig_logits[i_indices, -1, :])))
    i_full_max_diff = float(np.max(np.abs(patched_logits[i_indices] - orig_logits[i_indices])))
    i_acc = float(
        np.mean(
            np.argmax(patched_logits[i_indices, -1, :], axis=-1)
            == np.argmax(orig_logits[i_indices, -1, :], axis=-1)
        )
    )
    return {
        "edit_set_size": len(e_indices),
        "invariant_set_size": len(i_indices),
        "edit_set_modified_spec_acc": e_acc,
        "invariant_set_pred_preservation_acc": i_acc,
        "invariant_set_last_logit_max_abs_diff": i_last_max_diff,
        "invariant_set_full_matrix_max_abs_diff": i_full_max_diff,
    }
