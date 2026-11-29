"""Two-stage write-back from Model Semantic IR edits to MLP weights,
plus evaluation and failure taxonomy on pre-frozen held-out sets (E, I, B).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from ir_core import (
    BoundaryPlane,
    ModelSemanticIR,
    ReLUMLP,
    canonicalize_mlp,
    make_probe_grid,
)
from tasks import FrozenHeldOutSets, SemanticEditSpec


@dataclass
class WriteBackResult:
    stage: str  # "stage1_analytical" | "stage2_constrained_solver"
    edited_model: ReLUMLP
    conflict_predicted: bool
    conflict_reasons: list[str]
    matched_plane_ids: list[str]
    param_l2_change_canon: float
    diagnostics: dict[str, Any]


def _match_boundary_planes(
    ir: ModelSemanticIR,
    target_normal: np.ndarray,
    old_hinge_offset: float,
    cos_thresh: float = 0.90,
    offset_thresh: float = 0.22,
    min_out_norm: float = 0.08,
) -> tuple[list[BoundaryPlane], list[str]]:
    """Match canonical boundary planes aligned with a semantic hinge and predict conflicts."""
    t_norm = np.asarray(target_normal, dtype=np.float64)
    t_norm = t_norm / np.linalg.norm(t_norm)

    matched: list[BoundaryPlane] = []
    for p in ir.boundary_planes:
        cos = float(np.dot(p.normal, t_norm))
        off_err = abs(float(p.offset) - old_hinge_offset)
        out_norm = float(np.linalg.norm(p.output_vector))
        if cos >= cos_thresh and off_err <= offset_thresh and out_norm >= min_out_norm:
            matched.append(p)

    reasons: list[str] = []
    if len(matched) == 0:
        reasons.append("no_aligned_unit")
    elif len(matched) > 1:
        reasons.append("distributed_units")

    for p in matched:
        cos = float(np.dot(p.normal, t_norm))
        if cos < 0.995:
            if "oblique_misalignment" not in reasons:
                reasons.append("oblique_misalignment")

    return matched, reasons


def apply_stage1_analytical_patch(
    model: ReLUMLP,
    ir: ModelSemanticIR,
    edit: SemanticEditSpec,
    probe_grid: np.ndarray | None = None,
) -> WriteBackResult:
    """Stage 1 baseline: directly patch matched hidden unit(s) via canonical IR provenance.

    All parameter updates are scaled by each unit's raw_weight_norm so the patch
    is strictly equivariant to permutation and positive-scaling symmetries.
    """
    if probe_grid is None:
        probe_grid = make_probe_grid(ir.domain_bounds, steps=81)

    before_canon, _ = canonicalize_mlp(model, probe_grid)
    edited = model.copy()
    params = edit.params
    target_normal = np.asarray(params["target_normal"], dtype=np.float64)
    old_offset = float(params["old_hinge_offset"])

    matched, conflict_reasons = _match_boundary_planes(
        ir, target_normal=target_normal, old_hinge_offset=old_offset
    )

    # Check shared-region coupling BEFORE patching
    if edit.task_kind == "classification" and matched:
        inv_classes = set(params.get("expected_invariant_classes", []))
        target_cls = params.get("target_class")
        for p in matched:
            if any(c in inv_classes for c in p.active_classes):
                if "shared_with_invariant_region" not in conflict_reasons:
                    conflict_reasons.append("shared_with_invariant_region")
            if edit.op_type == "shift_boundary" and target_cls is not None:
                v = np.abs(p.output_vector)
                other_max = float(np.max(np.delete(v, int(target_cls))))
                if other_max > 0.25 * float(v[int(target_cls)] + 1e-12):
                    if "multi_class_output_coupling" not in conflict_reasons:
                        conflict_reasons.append("multi_class_output_coupling")
        if edit.op_type == "relabel_region":
            src_cls = int(params["source_class"])
            if abs(float(ir.global_b[src_cls])) > 0.25 or float(np.linalg.norm(ir.global_A[src_cls])) > 0.25:
                conflict_reasons.append("global_affine_class_coupling")

    fallback_used = False
    planes_to_patch = list(matched)

    # If no cleanly aligned plane exists, pick closest geometric plane as naive fallback
    if not planes_to_patch and ir.boundary_planes:
        t_norm = target_normal / np.linalg.norm(target_normal)
        best = max(
            ir.boundary_planes,
            key=lambda p: float(np.dot(p.normal, t_norm)) - 0.5 * abs(float(p.offset) - old_offset),
        )
        if float(np.dot(best.normal, t_norm)) > 0.4:
            planes_to_patch = [best]
            fallback_used = True

    if edit.op_type == "shift_boundary":
        delta_off = float(params["delta_offset"])
        for p in planes_to_patch:
            idx = p.raw_unit_index
            edited.b1[idx] = edited.b1[idx] + p.raw_weight_norm * delta_off

    elif edit.op_type == "relabel_region":
        src_cls = int(params["source_class"])
        dst_cls = int(params["target_class"])
        for p in planes_to_patch:
            idx = p.raw_unit_index
            edited.W2[dst_cls, idx] = edited.W2[dst_cls, idx] + edited.W2[src_cls, idx]
            edited.W2[src_cls, idx] = 0.0

    elif edit.op_type == "scale_slope":
        delta_slope = float(params["delta_slope"])
        if planes_to_patch:
            per_plane_delta = delta_slope / len(planes_to_patch)
            for p in planes_to_patch:
                idx = p.raw_unit_index
                edited.W2[0, idx] = edited.W2[0, idx] + per_plane_delta / p.raw_weight_norm
    else:
        raise ValueError(f"Unsupported op_type for Stage 1: {edit.op_type}")

    after_canon, _ = canonicalize_mlp(edited, probe_grid)
    # Compare parameter L2 distance on canonicalized space directly against unpermuted copy
    canon_delta = float(
        np.linalg.norm(
            ReLUMLP(
                W1=edited.W1 / np.maximum(np.linalg.norm(model.W1, axis=1, keepdims=True), 1e-9),
                b1=edited.b1 / np.maximum(np.linalg.norm(model.W1, axis=1), 1e-9),
                W2=edited.W2 * np.maximum(np.linalg.norm(model.W1, axis=1, keepdims=True).T, 1e-9),
                b2=edited.b2,
            ).flatten()
            - ReLUMLP(
                W1=model.W1 / np.maximum(np.linalg.norm(model.W1, axis=1, keepdims=True), 1e-9),
                b1=model.b1 / np.maximum(np.linalg.norm(model.W1, axis=1), 1e-9),
                W2=model.W2 * np.maximum(np.linalg.norm(model.W1, axis=1, keepdims=True).T, 1e-9),
                b2=model.b2,
            ).flatten()
        )
    )
    _ = (before_canon, after_canon)

    return WriteBackResult(
        stage="stage1_analytical",
        edited_model=edited,
        conflict_predicted=len(conflict_reasons) > 0,
        conflict_reasons=conflict_reasons,
        matched_plane_ids=[p.plane_id for p in matched],
        param_l2_change_canon=round(canon_delta, 6),
        diagnostics={
            "fallback_used": fallback_used,
            "patched_plane_ids": [p.plane_id for p in planes_to_patch],
        },
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def apply_stage2_constrained_solver(
    model: ReLUMLP,
    ir: ModelSemanticIR,
    edit: SemanticEditSpec,
    anchor_steps: int = 41,
    margin_eps: float = 0.04,
    max_iter: int = 400,
) -> WriteBackResult:
    """Stage 2: IR-constrained minimal-change solver executed in canonical parameter space.

    Zero leakage guarantee:
      - NEVER receives FrozenHeldOutSets (E, I, B).
      - Generates its own deterministic collocation grid strictly from ir.domain_bounds.
      - Derives all effect/invariance targets strictly from `ir` and `edit`.
    Symmetry guarantee:
      - Canonicalizes the starting MLP before optimization, making the solved function
        invariant to hidden-unit permutation and positive scaling.
    Two-step optimization:
      - Step 2a: Solve convex minimal-change update on output layer (W2, b2) first.
        This solves pure slope/relabeling edits without collapsing ReLU units when
        outgoing weights flip sign.
      - Step 2b: Starting from the lower-objective state between theta0 and Step 2a,
        run full-network Adam warm-start + L-BFGS-B polish to handle boundary shifts.
    """
    probe_grid = make_probe_grid(ir.domain_bounds, steps=81)
    canon_model, _ = canonicalize_mlp(model, probe_grid)
    theta0 = canon_model.flatten()
    h = canon_model.hidden_dim
    d_in = canon_model.input_dim
    d_out = canon_model.output_dim

    # Independent collocation anchors derived strictly from the IR
    X_anchor = make_probe_grid(ir.domain_bounds, steps=anchor_steps)
    dists = edit.boundary_distance(X_anchor)
    in_margin = dists < margin_eps

    if edit.task_kind == "classification":
        orig_logits = ir.evaluate(X_anchor)
        orig_cls = np.argmax(orig_logits, axis=1)
        edited_cls = edit.predict_edited_output(ir, X_anchor)
        mask_E = (~in_margin) & (edited_cls != orig_cls)
        mask_I = (~in_margin) & (edited_cls == orig_cls)

        X_aE = X_anchor[mask_E]
        Y_aE_onehot = np.eye(d_out, dtype=np.float64)[edited_cls[mask_E]]
        X_aI = X_anchor[mask_I]
        Y_aI_onehot = np.eye(d_out, dtype=np.float64)[orig_cls[mask_I]]

        lam_E = 15.0
        lam_I = 25.0
        lam_reg = 2e-3

        def obj_and_grad(theta: np.ndarray, head_only: bool = False) -> tuple[float, np.ndarray]:
            m = ReLUMLP.unflatten(theta, h, d_in, d_out)
            loss = 0.0
            dW1 = np.zeros_like(m.W1)
            db1 = np.zeros_like(m.b1)
            dW2 = np.zeros_like(m.W2)
            db2 = np.zeros_like(m.b2)

            if X_aE.shape[0] > 0:
                pre_E = X_aE @ m.W1.T + m.b1[None, :]
                h_E = np.maximum(0.0, pre_E)
                logits_E = h_E @ m.W2.T + m.b2[None, :]
                probs_E = _softmax(logits_E)
                ce_E = -np.mean(
                    np.sum(Y_aE_onehot * np.log(np.clip(probs_E, 1e-12, 1.0)), axis=1)
                )
                loss += lam_E * float(ce_E)

                dlog_E = (lam_E / X_aE.shape[0]) * (probs_E - Y_aE_onehot)
                dW2 += dlog_E.T @ h_E
                db2 += np.sum(dlog_E, axis=0)
                if not head_only:
                    dpre_E = (dlog_E @ m.W2) * (pre_E > 0.0)
                    dW1 += dpre_E.T @ X_aE
                    db1 += np.sum(dpre_E, axis=0)

            if X_aI.shape[0] > 0:
                pre_I = X_aI @ m.W1.T + m.b1[None, :]
                h_I = np.maximum(0.0, pre_I)
                logits_I = h_I @ m.W2.T + m.b2[None, :]
                probs_I = _softmax(logits_I)
                ce_I = -np.mean(
                    np.sum(Y_aI_onehot * np.log(np.clip(probs_I, 1e-12, 1.0)), axis=1)
                )
                loss += lam_I * float(ce_I)

                dlog_I = (lam_I / X_aI.shape[0]) * (probs_I - Y_aI_onehot)
                dW2 += dlog_I.T @ h_I
                db2 += np.sum(dlog_I, axis=0)
                if not head_only:
                    dpre_I = (dlog_I @ m.W2) * (pre_I > 0.0)
                    dW1 += dpre_I.T @ X_aI
                    db1 += np.sum(dpre_I, axis=0)

            delta = theta - theta0
            loss += 0.5 * lam_reg * float(np.sum(delta**2))
            grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])
            if head_only:
                n_first = h * d_in + h
                grad[:n_first] = 0.0
                grad[n_first:] += lam_reg * delta[n_first:]
            else:
                grad += lam_reg * delta
            return loss, grad

    else:
        orig_val = ir.evaluate(X_anchor)
        edited_val = edit.predict_edited_output(ir, X_anchor)
        changed = np.abs(edited_val[:, 0] - orig_val[:, 0]) > 1e-3
        mask_E = (~in_margin) & changed
        mask_I = (~in_margin) & (~changed)

        X_aE = X_anchor[mask_E]
        Y_aE = edited_val[mask_E]
        X_aI = X_anchor[mask_I]
        Y_aI = orig_val[mask_I]

        lam_E = 30.0
        lam_I = 50.0
        lam_reg = 1e-4

        def obj_and_grad(theta: np.ndarray, head_only: bool = False) -> tuple[float, np.ndarray]:
            m = ReLUMLP.unflatten(theta, h, d_in, d_out)
            loss = 0.0
            dW1 = np.zeros_like(m.W1)
            db1 = np.zeros_like(m.b1)
            dW2 = np.zeros_like(m.W2)
            db2 = np.zeros_like(m.b2)

            if X_aE.shape[0] > 0:
                pre_E = X_aE @ m.W1.T + m.b1[None, :]
                h_E = np.maximum(0.0, pre_E)
                pred_E = h_E @ m.W2.T + m.b2[None, :]
                diff_E = pred_E - Y_aE
                loss += 0.5 * lam_E * float(np.mean(diff_E**2))

                dpred_E = (lam_E / X_aE.shape[0]) * diff_E
                dW2 += dpred_E.T @ h_E
                db2 += np.sum(dpred_E, axis=0)
                if not head_only:
                    dpre_E = (dpred_E @ m.W2) * (pre_E > 0.0)
                    dW1 += dpre_E.T @ X_aE
                    db1 += np.sum(dpre_E, axis=0)

            if X_aI.shape[0] > 0:
                pre_I = X_aI @ m.W1.T + m.b1[None, :]
                h_I = np.maximum(0.0, pre_I)
                pred_I = h_I @ m.W2.T + m.b2[None, :]
                diff_I = pred_I - Y_aI
                loss += 0.5 * lam_I * float(np.mean(diff_I**2))

                dpred_I = (lam_I / X_aI.shape[0]) * diff_I
                dW2 += dpred_I.T @ h_I
                db2 += np.sum(dpred_I, axis=0)
                if not head_only:
                    dpre_I = (dpred_I @ m.W2) * (pre_I > 0.0)
                    dW1 += dpre_I.T @ X_aI
                    db1 += np.sum(dpre_I, axis=0)

            delta = theta - theta0
            loss += 0.5 * lam_reg * float(np.sum(delta**2))
            grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])
            if head_only:
                n_first = h * d_in + h
                grad[:n_first] = 0.0
                grad[n_first:] += lam_reg * delta[n_first:]
            else:
                grad += lam_reg * delta
            return loss, grad

    # Step 2a: Convex output-head-only minimal-change solve
    res_head = minimize(
        lambda t: obj_and_grad(t, head_only=True),
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "ftol": 1e-12},
    )

    # Step 2b: Full-network refinement (Adam warm-start to cross ReLU kinks + L-BFGS-B)
    # Try starting from both theta0 and res_head.x and pick the better objective.
    best_x = res_head.x.copy()
    best_fun = float(res_head.fun)
    best_nit = int(res_head.nit)
    best_mode = "head_only"

    for start_name, start_theta in (("from_head", res_head.x), ("from_orig", theta0)):
        theta_cur = start_theta.copy()
        m_adam = np.zeros_like(theta_cur)
        v_adam = np.zeros_like(theta_cur)
        for step in range(1, 161):
            _, g = obj_and_grad(theta_cur, head_only=False)
            m_adam = 0.9 * m_adam + 0.1 * g
            v_adam = 0.999 * v_adam + 0.001 * (g * g)
            m_hat = m_adam / (1.0 - 0.9**step)
            v_hat = v_adam / (1.0 - 0.999**step)
            theta_cur -= 0.02 * m_hat / (np.sqrt(v_hat) + 1e-8)

        res_full = minimize(
            lambda t: obj_and_grad(t, head_only=False),
            theta_cur,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": max_iter, "ftol": 1e-12},
        )
        if float(res_full.fun) < best_fun - 1e-6:
            best_x = res_full.x.copy()
            best_fun = float(res_full.fun)
            best_nit = int(res_full.nit)
            best_mode = f"full_{start_name}"

    edited_canon = ReLUMLP.unflatten(best_x, h, d_in, d_out)
    delta_l2 = float(np.linalg.norm(best_x - theta0))

    return WriteBackResult(
        stage="stage2_constrained_solver",
        edited_model=edited_canon,
        conflict_predicted=False,
        conflict_reasons=[],
        matched_plane_ids=[],
        param_l2_change_canon=round(delta_l2, 6),
        diagnostics={
            "anchor_E_count": int(X_aE.shape[0]),
            "anchor_I_count": int(X_aI.shape[0]),
            "final_objective": round(best_fun, 8),
            "nit": best_nit,
            "solver_branch": best_mode,
        },
    )


def evaluate_writeback(
    orig_model: ReLUMLP,
    wb: WriteBackResult,
    frozen: FrozenHeldOutSets,
    task_kind: str,
    reg_pass_mae: float = 0.05,
    cls_pass_rate: float = 0.95,
) -> dict[str, Any]:
    """Evaluate edited model strictly on pre-frozen held-out E, I, B sets."""
    m1 = wb.edited_model
    failure_modes: list[str] = []

    if task_kind == "classification":
        pred_E = m1.predict_class(frozen.X_E)
        pred_I = m1.predict_class(frozen.X_I)
        pred_B = m1.predict_class(frozen.X_B)
        orig_I_actual = orig_model.predict_class(frozen.X_I)

        efficacy_E = float(np.mean(pred_E == frozen.target_E)) if len(pred_E) else 1.0
        locality_I_vs_orig = (
            float(np.mean(pred_I == orig_I_actual)) if len(pred_I) else 1.0
        )
        locality_I_vs_ir = (
            float(np.mean(pred_I == frozen.target_I)) if len(pred_I) else 1.0
        )
        boundary_match_B = (
            float(np.mean(pred_B == frozen.target_B)) if len(pred_B) else 1.0
        )
        leakage_rate_I = 1.0 - locality_I_vs_orig

        if efficacy_E < cls_pass_rate:
            failure_modes.append("insufficient_efficacy")
        if locality_I_vs_orig < cls_pass_rate:
            failure_modes.append("locality_leakage")
        if (
            "insufficient_efficacy" in failure_modes
            and "locality_leakage" in failure_modes
            and wb.conflict_predicted
        ):
            failure_modes.append("structural_inseparability")

        passed = len(failure_modes) == 0
        metrics: dict[str, Any] = {
            "efficacy_E": round(efficacy_E, 6),
            "locality_I_vs_orig": round(locality_I_vs_orig, 6),
            "locality_I_vs_ir": round(locality_I_vs_ir, 6),
            "leakage_rate_I": round(leakage_rate_I, 6),
            "boundary_match_B": round(boundary_match_B, 6),
        }
    else:
        pred_E = m1.forward(frozen.X_E)
        pred_I = m1.forward(frozen.X_I)
        pred_B = m1.forward(frozen.X_B)
        orig_I_actual = orig_model.forward(frozen.X_I)

        err_E = np.abs(pred_E - frozen.target_E)
        err_I_orig = np.abs(pred_I - orig_I_actual)
        err_I_ir = np.abs(pred_I - frozen.target_I)
        err_B = np.abs(pred_B - frozen.target_B)

        mae_E = float(np.mean(err_E)) if err_E.size else 0.0
        max_E = float(np.max(err_E)) if err_E.size else 0.0
        mae_I_orig = float(np.mean(err_I_orig)) if err_I_orig.size else 0.0
        max_I_orig = float(np.max(err_I_orig)) if err_I_orig.size else 0.0
        mae_I_ir = float(np.mean(err_I_ir)) if err_I_ir.size else 0.0
        mae_B = float(np.mean(err_B)) if err_B.size else 0.0

        # Fraction of E/I points within tolerance 0.05
        within_tol_E = float(np.mean(err_E <= reg_pass_mae)) if err_E.size else 1.0
        within_tol_I = (
            float(np.mean(err_I_orig <= reg_pass_mae)) if err_I_orig.size else 1.0
        )

        if mae_E > reg_pass_mae:
            failure_modes.append("insufficient_efficacy")
        if mae_I_orig > reg_pass_mae:
            failure_modes.append("locality_leakage")
        if (
            "insufficient_efficacy" in failure_modes
            and "locality_leakage" in failure_modes
            and wb.conflict_predicted
        ):
            failure_modes.append("structural_inseparability")

        passed = len(failure_modes) == 0
        metrics = {
            "mae_E": round(mae_E, 6),
            "max_err_E": round(max_E, 6),
            "within_tol_E": round(within_tol_E, 6),
            "mae_I_vs_orig": round(mae_I_orig, 6),
            "max_err_I_vs_orig": round(max_I_orig, 6),
            "mae_I_vs_ir": round(mae_I_ir, 6),
            "within_tol_I": round(within_tol_I, 6),
            "mae_B": round(mae_B, 6),
        }

    actual_leak_or_fail = len(failure_modes) > 0
    calibration_outcome = (
        "TP_warned_and_failed"
        if (wb.conflict_predicted and actual_leak_or_fail)
        else "TN_clean_and_passed"
        if ((not wb.conflict_predicted) and (not actual_leak_or_fail))
        else "FP_warned_but_passed"
        if (wb.conflict_predicted and (not actual_leak_or_fail))
        else "FN_unwarned_failure"
    )

    return {
        "stage": wb.stage,
        "passed": passed,
        "failure_modes": failure_modes,
        "conflict_predicted": wb.conflict_predicted,
        "conflict_reasons": wb.conflict_reasons,
        "calibration_outcome": calibration_outcome,
        "matched_plane_ids": wb.matched_plane_ids,
        "param_l2_change_canon": wb.param_l2_change_canon,
        "metrics": metrics,
        "diagnostics": wb.diagnostics,
    }
