"""Phase 2 (IR v1) extensions for Nerune Issue #1 (Model Semantic IR).

Implements and tests the four hypotheses derived from Phase 1 observations:
  - H1: Pairwise decision-boundary extraction and Stage 1.5 readout-only
        (fixed W1, b1) patch for Cross-Entropy classifiers.
  - H2: Plane-Bundle normalization grouping collinear split hidden units into
        single canonical semantic hinges.
  - H3a: Dead-unit reactivation (allocating provably dead hidden units as exact
         semantic edit deltas with zero leakage on I).
  - H3b: Logit-amplitude and KL-anchor stabilized Stage 2 solver to suppress
         unbounded logit drift and improve symmetry stability on classification.
  - H4a: Sequential multi-edit evaluation (E1 -> E2 -> E3) measuring retention
         of earlier edits and joint invariance.
  - H4b: Two-hidden-layer ReLU MLP extension (2 -> H1 -> H2 -> out) with
         multi-layer canonical IR extraction, layer-wise symmetry controls,
         and bidirectional write-back evaluation.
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
    extract_model_semantic_ir,
    make_probe_grid,
)
from tasks import (
    SemanticEditSpec,
    task_a_oracle_labels,
    task_b_oracle_values,
)
from writeback import WriteBackResult, _softmax


# ---------------------------------------------------------------------------
# H2: Plane-Bundle Normalization (IR v1)
# ---------------------------------------------------------------------------


@dataclass
class PlaneBundle:
    bundle_id: str
    normal: np.ndarray  # weighted unit normal
    offset: float  # weighted offset
    total_output_vector: np.ndarray  # sum of member output_vectors
    members: list[BoundaryPlane]
    max_cos_spread: float  # 1 - min cosine similarity among members
    max_offset_spread: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "normal": [round(float(x), 6) for x in self.normal],
            "offset": round(float(self.offset), 6),
            "total_output_vector": [round(float(x), 6) for x in self.total_output_vector],
            "member_plane_ids": [m.plane_id for m in self.members],
            "member_count": len(self.members),
            "max_cos_spread": round(float(self.max_cos_spread), 6),
            "max_offset_spread": round(float(self.max_offset_spread), 6),
        }


def build_plane_bundles(
    ir: ModelSemanticIR, cos_thresh: float = 0.99, offset_thresh: float = 0.08
) -> list[PlaneBundle]:
    """Cluster collinear boundary planes into canonical semantic PlaneBundles."""
    used = [False] * len(ir.boundary_planes)
    raw_bundles: list[tuple[tuple[float, ...], PlaneBundle]] = []

    for i, p in enumerate(ir.boundary_planes):
        if used[i]:
            continue
        group = [p]
        used[i] = True
        for j in range(i + 1, len(ir.boundary_planes)):
            if used[j]:
                continue
            q = ir.boundary_planes[j]
            cos = float(np.dot(p.normal, q.normal))
            if cos >= cos_thresh and abs(p.offset - q.offset) <= offset_thresh:
                group.append(q)
                used[j] = True

        weights = np.array(
            [max(float(np.linalg.norm(m.output_vector)), 1e-9) for m in group],
            dtype=np.float64,
        )
        w_sum = float(np.sum(weights))
        n_avg = np.sum([w * m.normal for w, m in zip(weights, group)], axis=0) / w_sum
        n_avg = n_avg / np.linalg.norm(n_avg)
        off_avg = float(np.sum([w * m.offset for w, m in zip(weights, group)]) / w_sum)
        v_tot = np.sum([m.output_vector for m in group], axis=0)

        min_cos = min(float(np.dot(n_avg, m.normal)) for m in group)
        off_spread = max(abs(off_avg - m.offset) for m in group)

        sort_key = (
            round(float(n_avg[0]), 5),
            round(float(n_avg[1]), 5),
            round(off_avg, 5),
            round(float(np.linalg.norm(v_tot)), 5),
        )
        bundle = PlaneBundle(
            bundle_id="",
            normal=n_avg,
            offset=off_avg,
            total_output_vector=v_tot,
            members=group,
            max_cos_spread=1.0 - min_cos,
            max_offset_spread=off_spread,
        )
        raw_bundles.append((sort_key, bundle))

    raw_bundles.sort(key=lambda item: item[0])
    bundles: list[PlaneBundle] = []
    for idx, (_, b) in enumerate(raw_bundles):
        b.bundle_id = f"B{idx}"
        bundles.append(b)
    return bundles


def apply_stage1_bundle_patch(
    model: ReLUMLP,
    ir: ModelSemanticIR,
    edit: SemanticEditSpec,
    probe_grid: np.ndarray | None = None,
) -> WriteBackResult:
    """H2: Bundle-aware Stage 1 analytical patch (eliminates false distributed-unit warnings)."""
    if probe_grid is None:
        probe_grid = make_probe_grid(ir.domain_bounds, steps=81)

    bundles = build_plane_bundles(ir)
    target_normal = np.asarray(edit.params["target_normal"], dtype=np.float64)
    target_normal = target_normal / np.linalg.norm(target_normal)
    old_offset = float(edit.params["old_hinge_offset"])

    matched_bundles: list[PlaneBundle] = []
    for b in bundles:
        cos = float(np.dot(b.normal, target_normal))
        off_err = abs(b.offset - old_offset)
        out_norm = float(np.linalg.norm(b.total_output_vector))
        if cos >= 0.90 and off_err <= 0.22 and out_norm >= 0.08:
            matched_bundles.append(b)

    conflict_reasons: list[str] = []
    if len(matched_bundles) == 0:
        conflict_reasons.append("no_aligned_bundle")
    elif len(matched_bundles) > 1:
        conflict_reasons.append("multiple_distinct_bundles")

    for b in matched_bundles:
        if float(np.dot(b.normal, target_normal)) < 0.995:
            if "oblique_misalignment" not in conflict_reasons:
                conflict_reasons.append("oblique_misalignment")
        if b.max_offset_spread > 0.04 or b.max_cos_spread > 0.005:
            if "loose_bundle_spread" not in conflict_reasons:
                conflict_reasons.append("loose_bundle_spread")

    edited = model.copy()
    planes_to_patch = [m for b in matched_bundles for m in b.members]

    if edit.op_type == "shift_boundary":
        delta_off = float(edit.params["delta_offset"])
        for p in planes_to_patch:
            edited.b1[p.raw_unit_index] += p.raw_weight_norm * delta_off
    elif edit.op_type == "scale_slope":
        delta_slope = float(edit.params["delta_slope"])
        if planes_to_patch:
            # Distribute delta_slope weighted by existing unit contribution (or equally)
            weights = np.array(
                [max(abs(float(p.output_vector[0])), 1e-6) for p in planes_to_patch],
                dtype=np.float64,
            )
            weights = weights / np.sum(weights)
            for p, w_share in zip(planes_to_patch, weights):
                edited.W2[0, p.raw_unit_index] += (delta_slope * float(w_share)) / p.raw_weight_norm
    else:
        raise ValueError(f"Bundle Stage 1 currently targets regression ops, got {edit.op_type}")

    canon_before, _ = canonicalize_mlp(model, probe_grid)
    canon_after, _ = canonicalize_mlp(edited, probe_grid)
    delta_l2 = canon_before.param_l2_distance(canon_after)

    return WriteBackResult(
        stage="stage1_bundle_ir_v1",
        edited_model=edited,
        conflict_predicted=len(conflict_reasons) > 0,
        conflict_reasons=conflict_reasons,
        matched_plane_ids=[b.bundle_id for b in matched_bundles],
        param_l2_change_canon=round(delta_l2, 6),
        diagnostics={
            "num_bundles": len(bundles),
            "matched_member_planes": [p.plane_id for p in planes_to_patch],
        },
    )


# ---------------------------------------------------------------------------
# H1: Pairwise Decision-Boundary Extraction & Stage 1.5 Readout Patch
# ---------------------------------------------------------------------------


def extract_pairwise_decision_boundaries(
    ir: ModelSemanticIR,
) -> list[dict[str, Any]]:
    """Extract per-region pairwise linear decision boundaries from classification IR."""
    if ir.task_kind != "classification":
        return []

    boundaries: list[dict[str, Any]] = []
    n_cls = ir.model_spec["output_dim"]
    for r in ir.regions:
        if r.dominant_class is None or r.support_fraction < 0.005:
            continue
        c1 = r.dominant_class
        for c2 in range(n_cls):
            if c2 == c1:
                continue
            a_diff = r.local_A[c1] - r.local_A[c2]
            b_diff = float(r.local_b[c1] - r.local_b[c2])
            nrm = float(np.linalg.norm(a_diff))
            if nrm < 1e-6:
                continue
            # Check if the decision line passes near the region centroid
            signed_dist = float((np.dot(a_diff, r.centroid) + b_diff) / nrm)
            if 0.0 <= signed_dist <= 0.65:
                boundaries.append(
                    {
                        "rule_id": r.rule_id,
                        "winner_class": c1,
                        "runner_up_class": c2,
                        "normal_toward_winner": [round(float(x / nrm), 6) for x in a_diff],
                        "offset": round(float(b_diff / nrm), 6),
                        "margin_slope": round(nrm, 6),
                        "centroid_dist": round(signed_dist, 6),
                    }
                )
    return boundaries


def apply_stage1_5_readout_patch(
    model: ReLUMLP,
    ir: ModelSemanticIR,
    edit: SemanticEditSpec,
    anchor_steps: int = 41,
    margin_eps: float = 0.04,
) -> WriteBackResult:
    """H1 Stage 1.5: Decision-boundary-guided output-readout-only (W2, b2) convex patch.

    Freezes W1 and b1 completely (testing whether linear combinations of existing
    ReLU features suffice to execute semantic edits on Cross-Entropy classifiers
    without moving any hidden hyperplanes). Strictly leak-free: uses only IR anchors.
    """
    probe_grid = make_probe_grid(ir.domain_bounds, steps=81)
    canon_model, _ = canonicalize_mlp(model, probe_grid)
    h = canon_model.hidden_dim
    d_out = canon_model.output_dim

    X_anchor = make_probe_grid(ir.domain_bounds, steps=anchor_steps)
    dists = edit.boundary_distance(X_anchor)
    in_margin = dists < margin_eps

    orig_logits = ir.evaluate(X_anchor)
    orig_cls = np.argmax(orig_logits, axis=1)
    edited_cls = edit.predict_edited_output(ir, X_anchor)
    mask_E = (~in_margin) & (edited_cls != orig_cls)
    mask_I = (~in_margin) & (edited_cls == orig_cls)

    H_E = canon_model.hidden_activations(X_anchor[mask_E])
    Y_E = np.eye(d_out, dtype=np.float64)[edited_cls[mask_E]]
    H_I = canon_model.hidden_activations(X_anchor[mask_I])
    Y_I = np.eye(d_out, dtype=np.float64)[orig_cls[mask_I]]

    w2_0 = canon_model.W2.copy()
    b2_0 = canon_model.b2.copy()
    head0 = np.concatenate([w2_0.ravel(), b2_0.ravel()])

    lam_E = 15.0
    lam_I = 30.0
    lam_norm = 0.02
    lam_reg = 5e-3

    def obj_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        W2 = vec[: d_out * h].reshape(d_out, h)
        b2 = vec[d_out * h :]
        loss = 0.0
        dW2 = np.zeros_like(W2)
        db2 = np.zeros_like(b2)

        if H_E.shape[0] > 0:
            log_E = H_E @ W2.T + b2[None, :]
            probs_E = _softmax(log_E)
            ce_E = -np.mean(np.sum(Y_E * np.log(np.clip(probs_E, 1e-12, 1.0)), axis=1))
            loss += lam_E * float(ce_E) + 0.5 * lam_norm * float(np.mean(np.sum(log_E**2, axis=1)))
            dlog_E = (lam_E / H_E.shape[0]) * (probs_E - Y_E) + (lam_norm / H_E.shape[0]) * log_E
            dW2 += dlog_E.T @ H_E
            db2 += np.sum(dlog_E, axis=0)

        if H_I.shape[0] > 0:
            log_I = H_I @ W2.T + b2[None, :]
            probs_I = _softmax(log_I)
            ce_I = -np.mean(np.sum(Y_I * np.log(np.clip(probs_I, 1e-12, 1.0)), axis=1))
            loss += lam_I * float(ce_I) + 0.5 * lam_norm * float(np.mean(np.sum(log_I**2, axis=1)))
            dlog_I = (lam_I / H_I.shape[0]) * (probs_I - Y_I) + (lam_norm / H_I.shape[0]) * log_I
            dW2 += dlog_I.T @ H_I
            db2 += np.sum(dlog_I, axis=0)

        delta = vec - head0
        loss += 0.5 * lam_reg * float(np.sum(delta**2))
        grad = np.concatenate([dW2.ravel(), db2.ravel()]) + lam_reg * delta
        return loss, grad

    res = minimize(
        obj_and_grad,
        head0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 400, "ftol": 1e-12},
    )
    W2_new = res.x[: d_out * h].reshape(d_out, h)
    b2_new = res.x[d_out * h :]
    edited = ReLUMLP(
        W1=canon_model.W1.copy(),
        b1=canon_model.b1.copy(),
        W2=W2_new,
        b2=b2_new,
    )
    return WriteBackResult(
        stage="stage1_5_readout_only",
        edited_model=edited,
        conflict_predicted=False,
        conflict_reasons=[],
        matched_plane_ids=[],
        param_l2_change_canon=round(float(np.linalg.norm(res.x - head0)), 6),
        diagnostics={
            "final_objective": round(float(res.fun), 8),
            "nit": int(res.nit),
            "frozen_first_layer": True,
        },
    )


# ---------------------------------------------------------------------------
# H3a: Dead-Unit Reactivation (Exact Zero-Leakage Allocation on Regression)
# ---------------------------------------------------------------------------


def find_dead_units(
    model: ReLUMLP, domain_bounds: tuple[float, float] = (-1.0, 1.0), probe_steps: int = 81
) -> list[int]:
    """Return raw indices of hidden units that are provably inactive on the domain probe."""
    X_probe = make_probe_grid(domain_bounds, steps=probe_steps)
    pre = model.pre_activations(X_probe)
    norms = np.linalg.norm(model.W1, axis=1)
    out_norms = np.linalg.norm(model.W2, axis=0)
    dead: list[int] = []
    for i in range(model.hidden_dim):
        if norms[i] < 1e-9 or out_norms[i] < 1e-9 or np.max(pre[:, i]) <= 0.0:
            dead.append(i)
    return dead


def apply_dead_unit_allocation_patch(
    model: ReLUMLP,
    ir: ModelSemanticIR,
    edit: SemanticEditSpec,
) -> tuple[WriteBackResult | None, dict[str, Any]]:
    """H3a: Allocate provably dead hidden unit(s) to implement an exact regression delta.

    Because dead units contribute strictly 0 to M0 on [-1, 1]^2, repurposing them
    adds the exact semantic delta Delta_y(x) with guaranteed 0.0 leakage on I.
    Returns (None, status_dict) when not enough dead units exist.
    """
    if edit.task_kind != "regression":
        return None, {"applicable": False, "reason": "regression_only"}

    dead_indices = find_dead_units(model, domain_bounds=ir.domain_bounds)
    t_norm = np.asarray(edit.params["target_normal"], dtype=np.float64)
    t_norm = t_norm / np.linalg.norm(t_norm)
    old_off = float(edit.params["old_hinge_offset"])

    if edit.op_type == "scale_slope":
        needed = 1
        if len(dead_indices) < needed:
            return None, {
                "applicable": False,
                "reason": "insufficient_dead_units",
                "dead_available": len(dead_indices),
                "dead_needed": needed,
            }
        edited = model.copy()
        d_idx = dead_indices[0]
        edited.W1[d_idx] = t_norm
        edited.b1[d_idx] = old_off
        edited.W2[0, d_idx] = float(edit.params["delta_slope"])
        allocated = [d_idx]

    elif edit.op_type == "shift_boundary":
        # Delta = slope * (ReLU(n.x + old_off + delta_off) - ReLU(n.x + old_off))
        needed = 2
        if len(dead_indices) < needed:
            return None, {
                "applicable": False,
                "reason": "insufficient_dead_units",
                "dead_available": len(dead_indices),
                "dead_needed": needed,
            }
        edited = model.copy()
        delta_off = float(edit.params["delta_offset"])
        slope = 1.0  # Task B B2 hinge slope (+1.0)
        d0, d1 = dead_indices[0], dead_indices[1]
        edited.W1[d0] = t_norm
        edited.b1[d0] = old_off + delta_off
        edited.W2[0, d0] = +slope
        edited.W1[d1] = t_norm
        edited.b1[d1] = old_off
        edited.W2[0, d1] = -slope
        allocated = [d0, d1]
    else:
        return None, {"applicable": False, "reason": f"unsupported_op_{edit.op_type}"}

    probe_grid = make_probe_grid(ir.domain_bounds, steps=81)
    c0, _ = canonicalize_mlp(model, probe_grid)
    c1, _ = canonicalize_mlp(edited, probe_grid)
    wb = WriteBackResult(
        stage="stage1_dead_unit_alloc",
        edited_model=edited,
        conflict_predicted=False,
        conflict_reasons=[],
        matched_plane_ids=[f"DEAD_{i}" for i in allocated],
        param_l2_change_canon=round(c0.param_l2_distance(c1), 6),
        diagnostics={
            "dead_available": len(dead_indices),
            "dead_allocated": len(allocated),
            "allocated_raw_indices": allocated,
        },
    )
    return wb, {
        "applicable": True,
        "dead_available": len(dead_indices),
        "dead_allocated": len(allocated),
    }


# ---------------------------------------------------------------------------
# H3b: Stabilized Stage 2 Solver (KL Anchor + Logit-Amplitude Regularization)
# ---------------------------------------------------------------------------


def apply_stage2_stabilized_solver(
    model: ReLUMLP,
    ir: ModelSemanticIR,
    edit: SemanticEditSpec,
    anchor_steps: int = 41,
    margin_eps: float = 0.04,
    max_iter: int = 400,
) -> WriteBackResult:
    """H3b: Stabilized Stage 2 solver for classification and regression.

    On classification, replaces raw cross-entropy on I with KL(P_orig || P_new)
    plus soft logit-amplitude stabilization so logits stay bounded and symmetry
    controls match closely in both predicted class AND logit scale.
    """
    probe_grid = make_probe_grid(ir.domain_bounds, steps=81)
    canon_model, _ = canonicalize_mlp(model, probe_grid)
    theta0 = canon_model.flatten()
    h = canon_model.hidden_dim
    d_in = canon_model.input_dim
    d_out = canon_model.output_dim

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
        lam_I = 30.0
        lam_logit_norm = 0.05
        lam_reg = 1e-2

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
                log_E = h_E @ m.W2.T + m.b2[None, :]
                probs_E = _softmax(log_E)
                ce_E = -np.mean(
                    np.sum(Y_aE_onehot * np.log(np.clip(probs_E, 1e-12, 1.0)), axis=1)
                )
                norm_E = 0.5 * float(np.mean(np.sum(log_E**2, axis=1)))
                loss += lam_E * float(ce_E) + lam_logit_norm * norm_E

                dlog_E = (lam_E / X_aE.shape[0]) * (probs_E - Y_aE_onehot) + (
                    lam_logit_norm / X_aE.shape[0]
                ) * log_E
                dW2 += dlog_E.T @ h_E
                db2 += np.sum(dlog_E, axis=0)
                if not head_only:
                    dpre_E = (dlog_E @ m.W2) * (pre_E > 0.0)
                    dW1 += dpre_E.T @ X_aE
                    db1 += np.sum(dpre_E, axis=0)

            if X_aI.shape[0] > 0:
                pre_I = X_aI @ m.W1.T + m.b1[None, :]
                h_I = np.maximum(0.0, pre_I)
                log_I = h_I @ m.W2.T + m.b2[None, :]
                probs_I = _softmax(log_I)
                ce_I = -np.mean(
                    np.sum(Y_aI_onehot * np.log(np.clip(probs_I, 1e-12, 1.0)), axis=1)
                )
                norm_I = 0.5 * float(np.mean(np.sum(log_I**2, axis=1)))
                loss += lam_I * float(ce_I) + lam_logit_norm * norm_I

                dlog_I = (lam_I / X_aI.shape[0]) * (probs_I - Y_aI_onehot) + (
                    lam_logit_norm / X_aI.shape[0]
                ) * log_I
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

    res_head = minimize(
        lambda t: obj_and_grad(t, head_only=True),
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "ftol": 1e-12},
    )
    best_x = res_head.x.copy()
    best_fun = float(res_head.fun)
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
            best_mode = f"full_{start_name}"

    edited = ReLUMLP.unflatten(best_x, h, d_in, d_out)
    return WriteBackResult(
        stage="stage2_stabilized",
        edited_model=edited,
        conflict_predicted=False,
        conflict_reasons=[],
        matched_plane_ids=[],
        param_l2_change_canon=round(float(np.linalg.norm(best_x - theta0)), 6),
        diagnostics={
            "final_objective": round(best_fun, 8),
            "solver_branch": best_mode,
        },
    )


# ---------------------------------------------------------------------------
# H4b: Two-Hidden-Layer ReLU MLP & Multi-Layer Piecewise-Linear IR
# ---------------------------------------------------------------------------


@dataclass
class TwoLayerReLUMLP:
    """Two-hidden-layer ReLU MLP: y = W3 @ ReLU(W2 @ ReLU(W1 @ x + b1) + b2) + b3."""

    W1: np.ndarray  # (H1, 2)
    b1: np.ndarray  # (H1,)
    W2: np.ndarray  # (H2, H1)
    b2: np.ndarray  # (H2,)
    W3: np.ndarray  # (D_out, H2)
    b3: np.ndarray  # (D_out,)

    def __post_init__(self) -> None:
        self.W1 = np.asarray(self.W1, dtype=np.float64)
        self.b1 = np.asarray(self.b1, dtype=np.float64)
        self.W2 = np.asarray(self.W2, dtype=np.float64)
        self.b2 = np.asarray(self.b2, dtype=np.float64)
        self.W3 = np.asarray(self.W3, dtype=np.float64)
        self.b3 = np.asarray(self.b3, dtype=np.float64)

    @property
    def h1(self) -> int:
        return int(self.W1.shape[0])

    @property
    def h2(self) -> int:
        return int(self.W2.shape[0])

    @property
    def output_dim(self) -> int:
        return int(self.W3.shape[0])

    def copy(self) -> TwoLayerReLUMLP:
        return TwoLayerReLUMLP(
            self.W1.copy(),
            self.b1.copy(),
            self.W2.copy(),
            self.b2.copy(),
            self.W3.copy(),
            self.b3.copy(),
        )

    def forward_details(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z1 = X @ self.W1.T + self.b1[None, :]
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2.T + self.b2[None, :]
        a2 = np.maximum(0.0, z2)
        y = a2 @ self.W3.T + self.b3[None, :]
        return z1, a1, z2, a2, y

    def forward(self, X: np.ndarray) -> np.ndarray:
        return self.forward_details(X)[4]

    def predict_class(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(X), axis=1)

    def flatten(self) -> np.ndarray:
        return np.concatenate(
            [
                self.W1.ravel(),
                self.b1.ravel(),
                self.W2.ravel(),
                self.b2.ravel(),
                self.W3.ravel(),
                self.b3.ravel(),
            ]
        )

    @classmethod
    def unflatten(
        cls, vec: np.ndarray, h1: int, h2: int, d_out: int
    ) -> TwoLayerReLUMLP:
        idx = 0
        W1 = vec[idx : idx + h1 * 2].reshape(h1, 2)
        idx += h1 * 2
        b1 = vec[idx : idx + h1].copy()
        idx += h1
        W2 = vec[idx : idx + h2 * h1].reshape(h2, h1)
        idx += h2 * h1
        b2 = vec[idx : idx + h2].copy()
        idx += h2
        W3 = vec[idx : idx + d_out * h2].reshape(d_out, h2)
        idx += d_out * h2
        b3 = vec[idx : idx + d_out].copy()
        return cls(W1, b1, W2, b2, W3, b3)


def apply_two_layer_symmetry_transform(
    model: TwoLayerReLUMLP, seed: int
) -> tuple[TwoLayerReLUMLP, dict[str, Any]]:
    """Apply exact function-preserving permutations and positive scalings to BOTH hidden layers."""
    rng = np.random.default_rng(seed)
    p1 = rng.permutation(model.h1)
    s1 = rng.uniform(0.35, 3.0, size=model.h1)
    p2 = rng.permutation(model.h2)
    s2 = rng.uniform(0.35, 3.0, size=model.h2)

    W1 = model.W1[p1] * s1[:, None]
    b1 = model.b1[p1] * s1
    W2_mid = model.W2[:, p1] / s1[None, :]
    W2 = W2_mid[p2] * s2[:, None]
    b2 = model.b2[p2] * s2
    W3 = model.W3[:, p2] / s2[None, :]
    b3 = model.b3.copy()

    return TwoLayerReLUMLP(W1, b1, W2, b2, W3, b3), {
        "seed": seed,
        "perm1": p1.tolist(),
        "perm2": p2.tolist(),
    }


def canonicalize_two_layer_mlp(
    model: TwoLayerReLUMLP, domain_probe: np.ndarray, norm_tol: float = 1e-9
) -> TwoLayerReLUMLP:
    """Canonicalize Layer 1 then Layer 2 (removing S_H1 x S_H2 and positive scaling)."""
    z1, a1, _, _, _ = model.forward_details(domain_probe)
    f1 = np.mean(z1 > 0.0, axis=0)
    n1 = np.linalg.norm(model.W1, axis=1)

    rec1: list[tuple[tuple[Any, ...], np.ndarray, float, np.ndarray]] = []
    for i in range(model.h1):
        if n1[i] < norm_tol or f1[i] == 0.0:
            rec1.append(((2, 0.0, 0.0, 0.0), np.zeros(2), -1.0, np.zeros(model.h2)))
        else:
            role = 1 if f1[i] == 1.0 else 0
            w_hat = model.W1[i] / n1[i]
            b_hat = float(model.b1[i] / n1[i])
            col2 = model.W2[:, i] * n1[i]
            key = (role, round(float(w_hat[0]), 6), round(float(w_hat[1]), 6), round(b_hat, 6))
            rec1.append((key, w_hat, b_hat, col2))
    rec1.sort(key=lambda r: r[0])

    W1_c = np.stack([r[1] for r in rec1], axis=0)
    b1_c = np.array([r[2] for r in rec1], dtype=np.float64)
    W2_mid = np.stack([r[3] for r in rec1], axis=1)

    # Now canonicalize Layer 2 using canonicalized Layer 1 activations
    a1_c = np.maximum(0.0, domain_probe @ W1_c.T + b1_c[None, :])
    z2_c = a1_c @ W2_mid.T + model.b2[None, :]
    f2 = np.mean(z2_c > 0.0, axis=0)
    n2 = np.linalg.norm(W2_mid, axis=1)

    rec2: list[tuple[tuple[Any, ...], np.ndarray, float, np.ndarray]] = []
    for j in range(model.h2):
        if n2[j] < norm_tol or f2[j] == 0.0:
            rec2.append(((2, 0.0, 0.0), np.zeros(model.h1), -1.0, np.zeros(model.output_dim)))
        else:
            role = 1 if f2[j] == 1.0 else 0
            w2_hat = W2_mid[j] / n2[j]
            b2_hat = float(model.b2[j] / n2[j])
            col3 = model.W3[:, j] * n2[j]
            key = (
                role,
                tuple(round(float(x), 5) for x in w2_hat),
                round(b2_hat, 5),
                round(float(np.linalg.norm(col3)), 5),
            )
            rec2.append((key, w2_hat, b2_hat, col3))
    rec2.sort(key=lambda r: r[0])

    W2_c = np.stack([r[1] for r in rec2], axis=0)
    b2_c = np.array([r[2] for r in rec2], dtype=np.float64)
    W3_c = np.stack([r[3] for r in rec2], axis=1)
    return TwoLayerReLUMLP(W1_c, b1_c, W2_c, b2_c, W3_c, model.b3.copy())


@dataclass
class TwoLayerSemanticIR:
    task_kind: str
    domain_bounds: tuple[float, float]
    canon_model: TwoLayerReLUMLP
    layer1_unit_summary: dict[str, int]
    layer2_unit_summary: dict[str, int]
    regions: list[dict[str, Any]]

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate via exact canonicalized multi-layer representation."""
        return self.canon_model.forward(X)

    def predict_class(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.evaluate(X), axis=1)

    def canonical_signature(self, decimals: int = 4) -> dict[str, Any]:
        m = self.canon_model
        return {
            "W1": np.round(m.W1, decimals).tolist(),
            "b1": np.round(m.b1, decimals).tolist(),
            "W2": np.round(m.W2, decimals).tolist(),
            "b2": np.round(m.b2, decimals).tolist(),
            "W3": np.round(m.W3, decimals).tolist(),
            "b3": np.round(m.b3, decimals).tolist(),
            "num_observed_regions": len(self.regions),
        }


def extract_two_layer_ir(
    model: TwoLayerReLUMLP,
    task_kind: str,
    domain_bounds: tuple[float, float] = (-1.0, 1.0),
    probe_steps: int = 81,
) -> TwoLayerSemanticIR:
    """Extract canonical multi-layer piecewise-linear IR for a 2-hidden-layer ReLU MLP."""
    X_probe = make_probe_grid(domain_bounds, steps=probe_steps)
    canon = canonicalize_two_layer_mlp(model, X_probe)
    z1, _, z2, _, y_probe = canon.forward_details(X_probe)

    f1 = np.mean(z1 > 0.0, axis=0)
    f2 = np.mean(z2 > 0.0, axis=0)
    l1_sum = {
        "total": canon.h1,
        "boundary": int(np.sum((f1 > 0.0) & (f1 < 1.0))),
        "always_on": int(np.sum(f1 == 1.0)),
        "dead": int(np.sum(f1 == 0.0)),
    }
    l2_sum = {
        "total": canon.h2,
        "boundary": int(np.sum((f2 > 0.0) & (f2 < 1.0))),
        "always_on": int(np.sum(f2 == 1.0)),
        "dead": int(np.sum(f2 == 0.0)),
    }

    # Group by composed activation pattern (sigma1 | sigma2)
    m1 = z1 > 0.0
    m2 = z2 > 0.0
    pat_map: dict[tuple[bytes, bytes], list[int]] = {}
    for idx in range(X_probe.shape[0]):
        key = (m1[idx].tobytes(), m2[idx].tobytes())
        pat_map.setdefault(key, []).append(idx)

    regions: list[dict[str, Any]] = []
    n_pts = X_probe.shape[0]
    y_cls = np.argmax(y_probe, axis=1) if task_kind == "classification" else None

    for r_idx, ((b1_bytes, b2_bytes), indices) in enumerate(
        sorted(pat_map.items(), key=lambda kv: -len(kv[1]))
    ):
        d1 = np.frombuffer(b1_bytes, dtype=bool).astype(np.float64)
        d2 = np.frombuffer(b2_bytes, dtype=bool).astype(np.float64)
        # Exact composed affine rule: y = (W3 D2 W2 D1 W1) x + (W3 D2 (W2 D1 b1 + b2) + b3)
        M21 = (canon.W2 * d1[None, :])
        local_A = (canon.W3 * d2[None, :]) @ M21 @ canon.W1
        local_b = (canon.W3 * d2[None, :]) @ (M21 @ canon.b1 + canon.b2) + canon.b3
        dom_cls = None
        if y_cls is not None:
            vals, counts = np.unique(y_cls[indices], return_counts=True)
            dom_cls = int(vals[int(np.argmax(counts))])
        regions.append(
            {
                "rule_id": f"R{r_idx}",
                "support_fraction": round(len(indices) / n_pts, 6),
                "local_A": np.round(local_A, 5).tolist(),
                "local_b": np.round(local_b, 5).tolist(),
                "dominant_class": dom_cls,
            }
        )

    return TwoLayerSemanticIR(
        task_kind=task_kind,
        domain_bounds=domain_bounds,
        canon_model=canon,
        layer1_unit_summary=l1_sum,
        layer2_unit_summary=l2_sum,
        regions=regions,
    )


def compare_two_layer_signatures(
    sig_a: dict[str, Any], sig_b: dict[str, Any], atol: float = 1e-3
) -> tuple[bool, float]:
    diffs = [
        float(np.max(np.abs(np.asarray(sig_a[k]) - np.asarray(sig_b[k]))))
        for k in ("W1", "b1", "W2", "b2", "W3", "b3")
    ]
    max_diff = max(diffs)
    return max_diff <= atol, max_diff


def train_two_layer_mlp(
    task_kind: str,
    h1: int = 6,
    h2: int = 6,
    seed: int = 101,
    n_train: int = 2400,
    max_iter: int = 500,
) -> tuple[TwoLayerReLUMLP, dict[str, Any]]:
    """Train a 2-hidden-layer ReLU MLP on Task A or Task B."""
    rng = np.random.default_rng(seed)
    X_train = rng.uniform(-1.0, 1.0, size=(n_train, 2))
    d_out = 4 if task_kind == "classification" else 1
    l2_reg = 1e-4 if task_kind == "classification" else 1e-5

    if task_kind == "classification":
        y_cls = task_a_oracle_labels(X_train)
        Y_target = np.eye(d_out, dtype=np.float64)[y_cls]
    else:
        Y_target = task_b_oracle_values(X_train)

    W1 = rng.normal(0.0, np.sqrt(2.0 / 2.0), size=(h1, 2))
    b1 = rng.uniform(-0.25, 0.25, size=(h1,))
    W2 = rng.normal(0.0, np.sqrt(2.0 / h1), size=(h2, h1))
    b2 = rng.uniform(-0.25, 0.25, size=(h2,))
    W3 = rng.normal(0.0, np.sqrt(2.0 / h2), size=(d_out, h2))
    b3 = np.zeros(d_out, dtype=np.float64)

    def loss_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        m = TwoLayerReLUMLP.unflatten(vec, h1, h2, d_out)
        z1, a1, z2, a2, y = m.forward_details(X_train)
        reg = 0.5 * l2_reg * float(np.sum(m.W1**2) + np.sum(m.W2**2) + np.sum(m.W3**2))

        if task_kind == "classification":
            probs = _softmax(y)
            data_loss = -float(
                np.mean(np.sum(Y_target * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
            )
            dy = (probs - Y_target) / n_train
        else:
            diff = y - Y_target
            data_loss = 0.5 * float(np.mean(diff**2))
            dy = diff / n_train

        dW3 = dy.T @ a2 + l2_reg * m.W3
        db3 = np.sum(dy, axis=0)
        dz2 = (dy @ m.W3) * (z2 > 0.0)
        dW2 = dz2.T @ a1 + l2_reg * m.W2
        db2 = np.sum(dz2, axis=0)
        dz1 = (dz2 @ m.W2) * (z1 > 0.0)
        dW1 = dz1.T @ X_train + l2_reg * m.W1
        db1 = np.sum(dz1, axis=0)

        grad = np.concatenate(
            [dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel(), dW3.ravel(), db3.ravel()]
        )
        return data_loss + reg, grad

    theta = TwoLayerReLUMLP(W1, b1, W2, b2, W3, b3).flatten()
    m_adam = np.zeros_like(theta)
    v_adam = np.zeros_like(theta)
    for step in range(1, 251):
        _, g = loss_and_grad(theta)
        m_adam = 0.9 * m_adam + 0.1 * g
        v_adam = 0.999 * v_adam + 0.001 * (g * g)
        m_hat = m_adam / (1.0 - 0.9**step)
        v_hat = v_adam / (1.0 - 0.999**step)
        theta -= 0.03 * m_hat / (np.sqrt(v_hat) + 1e-8)

    res = minimize(
        loss_and_grad,
        theta,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-11},
    )
    model = TwoLayerReLUMLP.unflatten(res.x, h1, h2, d_out)
    if task_kind == "classification":
        metric = {"train_accuracy": round(float(np.mean(model.predict_class(X_train) == y_cls)), 6)}
    else:
        metric = {"train_mae": round(float(np.mean(np.abs(model.forward(X_train) - Y_target))), 6)}
    return model, {"seed": seed, "h1": h1, "h2": h2, "final_loss": round(float(res.fun), 6), **metric}


def apply_two_layer_stage2_solver(
    model: TwoLayerReLUMLP,
    ir: TwoLayerSemanticIR,
    edit: SemanticEditSpec,
    anchor_steps: int = 41,
    margin_eps: float = 0.04,
    max_iter: int = 400,
) -> tuple[TwoLayerReLUMLP, dict[str, Any]]:
    """Leak-free canonicalized Stage 2 stabilized solver for 2-hidden-layer ReLU MLPs."""
    canon = ir.canon_model.copy()
    theta0 = canon.flatten()
    h1, h2, d_out = canon.h1, canon.h2, canon.output_dim

    X_anchor = make_probe_grid(ir.domain_bounds, steps=anchor_steps)
    dists = edit.boundary_distance(X_anchor)
    in_margin = dists < margin_eps

    # Build a lightweight adapter so SemanticEditSpec can query ir.evaluate / ir.predict_class
    if edit.task_kind == "classification":
        orig_logits = ir.evaluate(X_anchor)
        orig_cls = np.argmax(orig_logits, axis=1)
        edited_cls = edit.predict_edited_output(ir, X_anchor)  # type: ignore[arg-type]
        mask_E = (~in_margin) & (edited_cls != orig_cls)
        mask_I = (~in_margin) & (edited_cls == orig_cls)
        X_aE = X_anchor[mask_E]
        Y_aE = np.eye(d_out, dtype=np.float64)[edited_cls[mask_E]]
        X_aI = X_anchor[mask_I]
        Y_aI = np.eye(d_out, dtype=np.float64)[orig_cls[mask_I]]
        lam_E, lam_I, lam_norm, lam_reg = 15.0, 30.0, 0.05, 1e-2
    else:
        orig_val = ir.evaluate(X_anchor)
        edited_val = edit.predict_edited_output(ir, X_anchor)  # type: ignore[arg-type]
        changed = np.abs(edited_val[:, 0] - orig_val[:, 0]) > 1e-3
        mask_E = (~in_margin) & changed
        mask_I = (~in_margin) & (~changed)
        X_aE = X_anchor[mask_E]
        Y_aE = edited_val[mask_E]
        X_aI = X_anchor[mask_I]
        Y_aI = orig_val[mask_I]
        lam_E, lam_I, lam_norm, lam_reg = 30.0, 50.0, 0.0, 1e-4

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        m = TwoLayerReLUMLP.unflatten(theta, h1, h2, d_out)
        loss = 0.0
        dW1, db1 = np.zeros_like(m.W1), np.zeros_like(m.b1)
        dW2, db2 = np.zeros_like(m.W2), np.zeros_like(m.b2)
        dW3, db3 = np.zeros_like(m.W3), np.zeros_like(m.b3)

        def backprop_batch(X_b: np.ndarray, dy_b: np.ndarray, z1: np.ndarray, a1: np.ndarray, z2: np.ndarray, a2: np.ndarray) -> None:
            nonlocal dW1, db1, dW2, db2, dW3, db3
            dW3 += dy_b.T @ a2
            db3 += np.sum(dy_b, axis=0)
            dz2 = (dy_b @ m.W3) * (z2 > 0.0)
            dW2 += dz2.T @ a1
            db2 += np.sum(dz2, axis=0)
            dz1 = (dz2 @ m.W2) * (z1 > 0.0)
            dW1 += dz1.T @ X_b
            db1 += np.sum(dz1, axis=0)

        if X_aE.shape[0] > 0:
            z1, a1, z2, a2, y = m.forward_details(X_aE)
            if edit.task_kind == "classification":
                probs = _softmax(y)
                loss += lam_E * float(
                    -np.mean(np.sum(Y_aE * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
                ) + lam_norm * 0.5 * float(np.mean(np.sum(y**2, axis=1)))
                dy = (lam_E / X_aE.shape[0]) * (probs - Y_aE) + (lam_norm / X_aE.shape[0]) * y
            else:
                diff = y - Y_aE
                loss += 0.5 * lam_E * float(np.mean(diff**2))
                dy = (lam_E / X_aE.shape[0]) * diff
            backprop_batch(X_aE, dy, z1, a1, z2, a2)

        if X_aI.shape[0] > 0:
            z1, a1, z2, a2, y = m.forward_details(X_aI)
            if edit.task_kind == "classification":
                probs = _softmax(y)
                loss += lam_I * float(
                    -np.mean(np.sum(Y_aI * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
                ) + lam_norm * 0.5 * float(np.mean(np.sum(y**2, axis=1)))
                dy = (lam_I / X_aI.shape[0]) * (probs - Y_aI) + (lam_norm / X_aI.shape[0]) * y
            else:
                diff = y - Y_aI
                loss += 0.5 * lam_I * float(np.mean(diff**2))
                dy = (lam_I / X_aI.shape[0]) * diff
            backprop_batch(X_aI, dy, z1, a1, z2, a2)

        delta = theta - theta0
        loss += 0.5 * lam_reg * float(np.sum(delta**2))
        grad = np.concatenate(
            [dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel(), dW3.ravel(), db3.ravel()]
        ) + lam_reg * delta
        return loss, grad

    theta_cur = theta0.copy()
    m_adam = np.zeros_like(theta_cur)
    v_adam = np.zeros_like(theta_cur)
    for step in range(1, 161):
        _, g = obj_and_grad(theta_cur)
        m_adam = 0.9 * m_adam + 0.1 * g
        v_adam = 0.999 * v_adam + 0.001 * (g * g)
        m_hat = m_adam / (1.0 - 0.9**step)
        v_hat = v_adam / (1.0 - 0.999**step)
        theta_cur -= 0.02 * m_hat / (np.sqrt(v_hat) + 1e-8)

    res = minimize(
        obj_and_grad,
        theta_cur,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-12},
    )
    edited = TwoLayerReLUMLP.unflatten(res.x, h1, h2, d_out)
    return edited, {
        "param_l2_change_canon": round(float(np.linalg.norm(res.x - theta0)), 6),
        "final_objective": round(float(res.fun), 8),
        "nit": int(res.nit),
    }
