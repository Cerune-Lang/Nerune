"""Phase 10e: Neural HLS Reverse Synthesis from Trained Transformers + Semantic Equivalence Checking (SEC).

Implements the B4 reverse-synthesis pipeline and cross-architecture Semantic Equivalence Checker:
  1. `reverse_synthesize_transformer_to_spec(model, ...)`:
       Given a Transformer LM (synthesized or random-init gradient-trained), screens candidate S2
       `AlgorithmicSpec`s on held-out inputs, discovers attention head roles, recovers an orthonormal
       causal subspace `U` (`U^T U = I_r`) via Distributed Alignment Search (DAS) when needed, and
       verifies both counterfactual Interchange Intervention Accuracy (IIA) and non-matched slot
       control preservation. Explicitly REJECTS non-causal/memorized models (CE12) or untrained models.
  2. `check_semantic_equivalence(model_a, model_b, ...)`:
       Checks S2 semantic equivalence between two models with different architectures, widths,
       head counts, and coordinate bases (e.g., Phase 10d forward-synthesized Model A with
       `d_model=18, n_heads=1` vs Phase 9b random-init trained Model B with `d_model=16, n_heads=2`).
  3. `closed_loop_roundtrip_resynthesis(cert_b, budget=...)`:
       Closes the B4 Neural HLS loop: `Trained Model B -> Reverse Synthesis -> S2 AlgorithmicSpec
       -> Forward Synthesis -> Canonical NEIR v2 Model A'`, enabling Rust `nerune-neir eval` parity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from phase8b_multilayer_causal_lm import (
    MultiLayerCausalTransformerLM,
    make_induction_recall_dataset,
)
from phase9a_causal_abstraction import discover_induction_head_roles, find_match_slot
from phase9b_das_subspace_abstraction import (
    evaluate_subspace_interchange_iia,
    fit_das_orthogonal_subspace,
    make_cross_key_pairs,
)
from phase10c_resource_cost_model import ResourceBudget
from phase10d_algo_to_transformer_synth import (
    AlgorithmicSpec,
    SynthesisArtifact,
    synthesize_algorithm_to_transformer,
)


@dataclass
class ReverseSynthesisCertificate:
    status: str  # "certified" | "rejected"
    recovered_spec: AlgorithmicSpec | None
    functional_acc: float
    causal_iia: float
    control_acc: float
    alignment_method: str  # "standard_basis" | "das_orthogonal" | "input_pos_interchange" | "none"
    subspace_rank: int
    orthonormality_err: float
    head_roles: dict[str, Any] | None
    refusal_reason: str | None
    alignment_basis_u: np.ndarray | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "recovered_spec": (
                {
                    "kind": self.recovered_spec.kind,
                    "vocab_size": self.recovered_spec.vocab_size,
                    "seq_len": self.recovered_spec.seq_len,
                }
                if self.recovered_spec is not None
                else None
            ),
            "functional_acc": float(self.functional_acc),
            "causal_iia": float(self.causal_iia),
            "control_acc": float(self.control_acc),
            "alignment_method": self.alignment_method,
            "subspace_rank": int(self.subspace_rank),
            "orthonormality_err": float(self.orthonormality_err),
            "head_roles": self.head_roles,
            "refusal_reason": self.refusal_reason,
        }


def count_lm_parameters(model: MultiLayerCausalTransformerLM) -> int:
    return int(sum(p.size for p in model.param_dict().values()))


def _evaluate_non_matched_slot_control_subspace(
    model: MultiLayerCausalTransformerLM,
    pairs: list[tuple[np.ndarray, np.ndarray, int, int, int, int]],
    u_basis: np.ndarray,
) -> float:
    """Control check: applies the SAME orthogonal subspace projection U U^T at a NON-MATCHED
    value slot in Layer 0, verifying that the final prediction stays equal to `v_base`."""
    n_pairs = (model.seq_len - 2) // 2
    if n_pairs < 2:
        raise ValueError("Need at least 2 key-value pairs for non-matched slot control")
    preserved = 0
    for base_seq, src_seq, bpos, spos, v_base, _ in pairs:
        matched_slot = (bpos - 1) // 2
        other_slot = (matched_slot + 1) % n_pairs
        ctrl_pos = 2 * other_slot + 1
        _, bc = model.forward_with_cache(base_seq[None, :])
        _, sc = model.forward_with_cache(src_seq[None, :])
        h_l0 = bc["layer_caches"][0]["h2"].copy()
        delta = sc["layer_caches"][0]["h2"][0, spos, :] - h_l0[0, ctrl_pos, :]
        h_l0[0, ctrl_pos, :] = h_l0[0, ctrl_pos, :] + (delta @ u_basis) @ u_basis.T
        h_l1, _ = model.layers[1].forward_with_cache(h_l0)
        logits = h_l1 @ model.w_lm + model.b_lm
        if int(np.argmax(logits[0, -1, :])) == v_base:
            preserved += 1
    return preserved / float(len(pairs))


def _evaluate_single_layer_pos_interchange(
    model: MultiLayerCausalTransformerLM,
    eval_xs: np.ndarray,
    src_pos: int,
) -> tuple[float, float]:
    """Causal interchange + control check for 1-layer position-copy specs (`first_token_copy`, `prev_token_echo`)."""
    n = eval_xs.shape[0]
    ctrl_pos = 1 if src_pos != 1 else 2
    iia_hits = 0
    ctrl_hits = 0
    total = 0
    for i in range(min(n, 64)):
        j = (i + 13) % n
        base_seq = eval_xs[i].copy()
        src_seq = eval_xs[j]
        if int(base_seq[src_pos]) == int(src_seq[src_pos]):
            continue
        total += 1
        # Interchange at src_pos -> prediction should switch to src_seq[src_pos]
        int_seq = base_seq.copy()
        int_seq[src_pos] = src_seq[src_pos]
        pred_int = int(np.argmax(model.forward(int_seq[None, :])[0, -1, :]))
        if pred_int == int(src_seq[src_pos]):
            iia_hits += 1
        # Control interchange at ctrl_pos -> prediction should stay base_seq[src_pos]
        ctrl_seq = base_seq.copy()
        ctrl_seq[ctrl_pos] = src_seq[ctrl_pos]
        pred_ctrl = int(np.argmax(model.forward(ctrl_seq[None, :])[0, -1, :]))
        if pred_ctrl == int(base_seq[src_pos]):
            ctrl_hits += 1
    if total == 0:
        return 0.0, 0.0
    return iia_hits / float(total), ctrl_hits / float(total)


def reverse_synthesize_transformer_to_spec(
    model: MultiLayerCausalTransformerLM,
    eval_xs: np.ndarray,
    das_train_xs: np.ndarray | None = None,
    candidate_kinds: tuple[str, ...] = ("associative_recall", "first_token_copy", "prev_token_echo"),
    min_functional_acc: float = 0.95,
    min_iia: float = 0.90,
    min_control_acc: float = 0.90,
    das_rank: int | None = None,
    das_steps: int = 120,
    das_seed: int = 2026,
) -> ReverseSynthesisCertificate:
    """Reverse-synthesizes an S2 `AlgorithmicSpec` from a Transformer LM with strict causal
    verification (IIA + non-matched slot control). Refuses if no candidate meets all contracts."""
    v = model.vocab_size
    t = model.seq_len
    preds = np.argmax(model.forward(eval_xs)[:, -1, :], axis=-1)

    best_failed_acc = 0.0
    best_failed_iia = 0.0
    best_failed_ctrl = 0.0
    best_failed_kind = "none"

    for kind in candidate_kinds:
        if kind == "associative_recall" and (t < 6 or t % 2 != 0):
            continue
        spec = AlgorithmicSpec(kind=kind, vocab_size=v, seq_len=t)
        targets = np.array([spec.eval_spec(eval_xs[i]) for i in range(eval_xs.shape[0])], dtype=np.int64)
        func_acc = float(np.mean(preds == targets))
        if func_acc > best_failed_acc:
            best_failed_acc = func_acc
            best_failed_kind = kind
        if func_acc < min_functional_acc:
            continue

        if kind == "associative_recall":
            if len(model.layers) < 2:
                continue
            head_roles = discover_induction_head_roles(model, eval_xs)
            eval_ys = np.zeros_like(eval_xs)
            eval_ys[:, -1] = targets
            eval_pairs = make_cross_key_pairs(eval_xs, eval_ys, max_pairs=64)
            rank = das_rank if das_rank is not None else min(v, model.d_model - 1)

            # 1. Try standard-basis value subspace [0:rank] first (succeeds directly on Model A)
            u_std = np.zeros((model.d_model, rank), dtype=np.float64)
            for k in range(rank):
                u_std[k, k] = 1.0
            std_iia = evaluate_subspace_interchange_iia(model, eval_pairs, u_std)
            std_ctrl = _evaluate_non_matched_slot_control_subspace(model, eval_pairs, u_std)
            if std_iia >= min_iia and std_ctrl >= min_control_acc:
                return ReverseSynthesisCertificate(
                    status="certified",
                    recovered_spec=spec,
                    functional_acc=func_acc,
                    causal_iia=std_iia,
                    control_acc=std_ctrl,
                    alignment_method="standard_basis",
                    subspace_rank=rank,
                    orthonormality_err=float(np.max(np.abs(u_std.T @ u_std - np.eye(rank)))),
                    head_roles=head_roles,
                    refusal_reason=None,
                    alignment_basis_u=u_std,
                )

            # 2. Otherwise fit DAS orthogonal subspace on disjoint train pairs (Model B)
            if das_train_xs is None:
                das_train_xs, das_train_ys = make_induction_recall_dataset(
                    num_seqs=160, seq_len=t, vocab_size=v, seed=88001
                )
            else:
                das_train_ys = np.zeros_like(das_train_xs)
                das_train_ys[:, -1] = np.array(
                    [spec.eval_spec(das_train_xs[i]) for i in range(das_train_xs.shape[0])],
                    dtype=np.int64,
                )
            train_pairs = make_cross_key_pairs(das_train_xs, das_train_ys, max_pairs=64)
            u_das, das_info = fit_das_orthogonal_subspace(
                model, train_pairs, rank=rank, steps=das_steps, lr=0.08, seed=das_seed
            )
            das_iia = evaluate_subspace_interchange_iia(model, eval_pairs, u_das)
            das_ctrl = _evaluate_non_matched_slot_control_subspace(model, eval_pairs, u_das)
            best_failed_iia = max(best_failed_iia, std_iia, das_iia)
            best_failed_ctrl = max(best_failed_ctrl, std_ctrl, das_ctrl)
            if das_iia >= min_iia and das_ctrl >= min_control_acc:
                return ReverseSynthesisCertificate(
                    status="certified",
                    recovered_spec=spec,
                    functional_acc=func_acc,
                    causal_iia=das_iia,
                    control_acc=das_ctrl,
                    alignment_method="das_orthogonal",
                    subspace_rank=rank,
                    orthonormality_err=float(das_info["orthonormality_err"]),
                    head_roles=head_roles,
                    refusal_reason=None,
                    alignment_basis_u=u_das,
                )
        else:
            src_pos = 0 if kind == "first_token_copy" else t - 2
            iia, ctrl = _evaluate_single_layer_pos_interchange(model, eval_xs, src_pos=src_pos)
            best_failed_iia = max(best_failed_iia, iia)
            best_failed_ctrl = max(best_failed_ctrl, ctrl)
            if iia >= min_iia and ctrl >= min_control_acc:
                return ReverseSynthesisCertificate(
                    status="certified",
                    recovered_spec=spec,
                    functional_acc=func_acc,
                    causal_iia=iia,
                    control_acc=ctrl,
                    alignment_method="input_pos_interchange",
                    subspace_rank=1,
                    orthonormality_err=0.0,
                    head_roles=None,
                    refusal_reason=None,
                    alignment_basis_u=None,
                )

    return ReverseSynthesisCertificate(
        status="rejected",
        recovered_spec=None,
        functional_acc=best_failed_acc,
        causal_iia=best_failed_iia,
        control_acc=best_failed_ctrl,
        alignment_method="none",
        subspace_rank=0,
        orthonormality_err=0.0,
        head_roles=None,
        refusal_reason=(
            f"No candidate spec satisfied functional_acc>={min_functional_acc}, "
            f"causal_iia>={min_iia}, control_acc>={min_control_acc} "
            f"(best candidate={best_failed_kind}, acc={best_failed_acc:.3f}, "
            f"iia={best_failed_iia:.3f}, ctrl={best_failed_ctrl:.3f})"
        ),
        alignment_basis_u=None,
    )


def check_semantic_equivalence(
    model_a: MultiLayerCausalTransformerLM,
    model_b: MultiLayerCausalTransformerLM,
    eval_xs: np.ndarray,
    das_train_xs: np.ndarray | None = None,
    min_functional_acc: float = 0.95,
    min_iia: float = 0.90,
    min_control_acc: float = 0.90,
    min_io_agreement: float = 0.95,
    das_steps: int = 120,
) -> dict[str, Any]:
    """Semantic Equivalence Checker (SEC) between two Transformers (possibly different width,
    depth, head count, or basis) via S2 Reverse Synthesis + held-out I/O agreement."""
    cert_a = reverse_synthesize_transformer_to_spec(
        model_a,
        eval_xs=eval_xs,
        das_train_xs=das_train_xs,
        min_functional_acc=min_functional_acc,
        min_iia=min_iia,
        min_control_acc=min_control_acc,
        das_steps=das_steps,
    )
    cert_b = reverse_synthesize_transformer_to_spec(
        model_b,
        eval_xs=eval_xs,
        das_train_xs=das_train_xs,
        min_functional_acc=min_functional_acc,
        min_iia=min_iia,
        min_control_acc=min_control_acc,
        das_steps=das_steps,
    )
    preds_a = np.argmax(model_a.forward(eval_xs)[:, -1, :], axis=-1)
    preds_b = np.argmax(model_b.forward(eval_xs)[:, -1, :], axis=-1)
    io_agreement = float(np.mean(preds_a == preds_b))

    reasons: list[str] = []
    if cert_a.status != "certified":
        reasons.append(f"model_a rejected: {cert_a.refusal_reason}")
    if cert_b.status != "certified":
        reasons.append(f"model_b rejected: {cert_b.refusal_reason}")
    if cert_a.recovered_spec != cert_b.recovered_spec:
        reasons.append(f"recovered spec mismatch: {cert_a.recovered_spec} vs {cert_b.recovered_spec}")
    if io_agreement < min_io_agreement:
        reasons.append(f"io_agreement {io_agreement:.3f} < {min_io_agreement:.3f}")

    equivalent = len(reasons) == 0
    return {
        "equivalent": equivalent,
        "io_agreement_rate": io_agreement,
        "shared_spec": (
            {
                "kind": cert_a.recovered_spec.kind,
                "vocab_size": cert_a.recovered_spec.vocab_size,
                "seq_len": cert_a.recovered_spec.seq_len,
            }
            if equivalent and cert_a.recovered_spec is not None
            else None
        ),
        "reasons": reasons,
        "model_a": {
            "d_model": model_a.d_model,
            "n_layers": len(model_a.layers),
            "n_heads": model_a.n_heads,
            "param_count": count_lm_parameters(model_a),
            "certificate": cert_a.to_summary_dict(),
        },
        "model_b": {
            "d_model": model_b.d_model,
            "n_layers": len(model_b.layers),
            "n_heads": model_b.n_heads,
            "param_count": count_lm_parameters(model_b),
            "certificate": cert_b.to_summary_dict(),
        },
    }


def closed_loop_roundtrip_resynthesis(
    cert_b: ReverseSynthesisCertificate,
    budget: ResourceBudget | None = None,
) -> SynthesisArtifact:
    """Closed-loop B4 round-trip: re-synthesizes a canonical NEIR v2 Model A' directly from
    the S2 AlgorithmicSpec reverse-synthesized out of trained Model B."""
    if cert_b.status != "certified" or cert_b.recovered_spec is None:
        raise ValueError(f"Cannot re-synthesize from uncertified reverse synthesis: {cert_b.refusal_reason}")
    return synthesize_algorithm_to_transformer(cert_b.recovered_spec, budget=budget)
