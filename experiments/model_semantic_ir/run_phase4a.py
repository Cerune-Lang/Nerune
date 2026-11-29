"""Phase 4a runner:
  Part A: Strict IR v2 audit (5-state unit classification, unrounded float64 metrics,
          2-layer independent region-table coverage vs probe density).
  Part B: Confound-separation control experiments:
          - 4a-1: Identical 4-output target (Cross-Entropy vs MSE-on-Logits)
          - 4a-2: Identical 1-output binary classification (BCE vs Squared Hinge vs MSE-on-Margin)
  Part C: Locked Independent Holdout Suite (brand-new 37-deg rotated tasks, brand-new
          dimensions d=2 & d=12, brand-new seeds, single-shot evaluation with frozen hyperparams).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.optimize import minimize

from phase2_ir_v1 import train_two_layer_mlp
from phase3_highdim import (
    NDEditSpec,
    NDReLUMLP,
    apply_nd_bundle_stage1,
    apply_nd_dead_unit_alloc,
    apply_nd_mc_solver,
    evaluate_nd_edit,
    extract_nd_semantic_ir,
    freeze_nd_heldout,
    train_nd_mlp,
)
from phase4a_strict_ir import (
    classify_error_tier,
    extract_strict_nd_ir_v2,
    extract_strict_two_layer_ir_v2,
    unrounded_metric,
)
from tasks import make_task_a_handcrafted
from writeback import _softmax


# ---------------------------------------------------------------------------
# Part A: Strict 2-Layer Independent Region-Table Coverage vs Probe Density
# ---------------------------------------------------------------------------


def run_part_a_strict_audit() -> dict[str, Any]:
    rng = np.random.default_rng(404001)
    X_eval = rng.uniform(-1.0, 1.0, size=(5000, 2))

    two_layer_audit: dict[str, Any] = {}
    for kind in ("classification", "regression"):
        per_model = []
        for seed in (101, 202, 303):
            m, _ = train_two_layer_mlp(kind, h1=6, h2=6, seed=seed)
            y_raw = m.forward(X_eval)
            density_curve = []
            for steps in (21, 41, 81):
                ir2 = extract_strict_two_layer_ir_v2(m, kind, probe_steps=steps)
                canon_err = float(np.max(np.abs(y_raw - ir2.evaluate_canon_model(X_eval))))
                rt = ir2.evaluate_region_table(X_eval)
                hit_mask = rt["hit_mask"]
                max_hit_err = (
                    float(np.max(np.abs(y_raw[hit_mask] - rt["predictions"][hit_mask])))
                    if np.any(hit_mask)
                    else float("nan")
                )
                density_curve.append(
                    {
                        "probe_steps": steps,
                        "num_observed_regions": len(ir2.region_table),
                        "canon_model_max_diff": unrounded_metric(canon_err, 1e-6),
                        "region_table_hit_count": rt["hit_count"],
                        "region_table_unknown_count": rt["unknown_region_count"],
                        "region_table_unknown_rate": rt["unknown_region_rate"],
                        "region_table_max_hit_diff": unrounded_metric(max_hit_err, 1e-6),
                    }
                )
            per_model.append({"model_id": f"2L_{kind[:3]}_s{seed}", "probe_density_audit": density_curve})
        two_layer_audit[kind] = per_model

    # 1-layer high-D strict 5-state audit (d = 8, 16, 32) with unrounded diffs
    nd_strict_audit: dict[str, Any] = {}
    for d in (8, 16, 32):
        rng_d = np.random.default_rng(404100 + d)
        X_d = rng_d.uniform(-1.0, 1.0, size=(4000, d))
        rows = []
        for seed in (101, 202, 303):
            m, _ = train_nd_mlp(d, "regression", hidden_dim=12, seed=seed)
            ir = extract_strict_nd_ir_v2(m, "regression", domain_radius=1.0, probe_samples=4096)
            y_raw = m.forward(X_d)
            plane_err = float(np.max(np.abs(y_raw - ir.evaluate_canonical_planes(X_d))))
            rt = ir.evaluate_region_table(X_d)
            hit_mask = rt["hit_mask"]
            hit_err = (
                float(np.max(np.abs(y_raw[hit_mask] - rt["predictions"][hit_mask])))
                if np.any(hit_mask)
                else float("nan")
            )
            rows.append(
                {
                    "model_id": f"B_d{d}_s{seed}",
                    "unit_states": ir.state_counts(),
                    "canonical_plane_max_diff": unrounded_metric(plane_err, 1e-6),
                    "region_table_unknown_rate": rt["unknown_region_rate"],
                    "region_table_max_hit_diff": unrounded_metric(hit_err, 1e-6),
                    "negligible_error_upper_bound": ir.uncertainty["negligible_error_upper_bound"],
                }
            )
        nd_strict_audit[f"d{d}"] = rows

    return {
        "two_layer_region_table_vs_canon_audit": two_layer_audit,
        "nd_strict_5state_audit": nd_strict_audit,
    }


# ---------------------------------------------------------------------------
# Part B: Confound-Separation Control Experiments
# ---------------------------------------------------------------------------


def _train_4out_control(
    loss_mode: str,  # "cross_entropy" | "mse_on_logits"
    hidden_dim: int = 12,
    seed: int = 101,
    n_train: int = 2400,
) -> tuple[NDReLUMLP, dict[str, Any]]:
    """Train identical 2 -> 12 -> 4 architecture on Task A teacher with either CE or MSE-on-logits."""
    rng = np.random.default_rng(seed)
    X_train = rng.uniform(-1.0, 1.0, size=(n_train, 2))
    teacher = make_task_a_handcrafted()
    Y_logits = teacher.forward(X_train)
    y_cls = np.argmax(Y_logits, axis=1)
    Y_onehot = np.eye(4, dtype=np.float64)[y_cls]
    l2_reg = 1e-4 if loss_mode == "cross_entropy" else 1e-5

    W1 = rng.normal(0.0, np.sqrt(2.0 / 2.0), size=(hidden_dim, 2))
    b1 = rng.uniform(-0.3, 0.3, size=(hidden_dim,))
    W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(4, hidden_dim))
    b2 = np.zeros(4, dtype=np.float64)

    def loss_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        m = NDReLUMLP.unflatten(vec, hidden_dim, 2, 4)
        pre = X_train @ m.W1.T + m.b1[None, :]
        h = np.maximum(0.0, pre)
        logits = h @ m.W2.T + m.b2[None, :]
        reg = 0.5 * l2_reg * float(np.sum(m.W1**2) + np.sum(m.W2**2))
        if loss_mode == "cross_entropy":
            probs = _softmax(logits)
            data_loss = -float(np.mean(np.sum(Y_onehot * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)))
            dy = (probs - Y_onehot) / n_train
        else:
            diff = logits - Y_logits
            data_loss = 0.5 * float(np.mean(np.sum(diff**2, axis=1)))
            dy = diff / n_train
        dW2 = dy.T @ h + l2_reg * m.W2
        db2 = np.sum(dy, axis=0)
        dpre = (dy @ m.W2) * (pre > 0.0)
        dW1 = dpre.T @ X_train + l2_reg * m.W1
        db1 = np.sum(dpre, axis=0)
        return data_loss + reg, np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])

    theta = NDReLUMLP(W1, b1, W2, b2).flatten()
    m_a, v_a = np.zeros_like(theta), np.zeros_like(theta)
    for step in range(1, 251):
        _, g = loss_and_grad(theta)
        m_a = 0.9 * m_a + 0.1 * g
        v_a = 0.999 * v_a + 0.001 * (g * g)
        theta -= 0.04 * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)

    res = minimize(loss_and_grad, theta, method="L-BFGS-B", jac=True, options={"maxiter": 500, "ftol": 1e-12})
    model = NDReLUMLP.unflatten(res.x, hidden_dim, 2, 4)
    acc = float(np.mean(model.predict_class(X_train) == y_cls))
    logit_mae = float(np.mean(np.abs(model.forward(X_train) - Y_logits)))
    return model, {"loss_mode": loss_mode, "seed": seed, "train_acc": acc, "train_logit_mae": logit_mae}


def _apply_4out_bundle_stage1_cls(
    model: NDReLUMLP,
    target_normal: np.ndarray,
    old_offset: float,
    op_type: str,
    params: dict[str, Any],
) -> tuple[NDReLUMLP, dict[str, Any]]:
    """Bundle Stage 1 for 4-output classification models (shared between CE and MSE-on-logits)."""
    ir = extract_nd_semantic_ir(model, "classification")
    t_norm = target_normal / np.linalg.norm(target_normal)
    matched = [
        b
        for b in ir.bundles
        if float(np.dot(b.normal, t_norm)) >= 0.90
        and abs(b.offset - old_offset) <= 0.22
        and float(np.linalg.norm(b.total_output_vector)) >= 0.08
    ]
    best_cos = max((float(np.dot(b.normal, t_norm)) for b in ir.bundles), default=-1.0)
    edited = model.copy()
    planes = [m for b in matched for m in b.members]
    if op_type == "shift_boundary":
        delta_off = float(params["delta_offset"])
        for p in planes:
            edited.b1[p.raw_unit_index] += p.raw_weight_norm * delta_off
    elif op_type == "relabel_region":
        src, dst = int(params["source_class"]), int(params["target_class"])
        for p in planes:
            edited.W2[dst, p.raw_unit_index] += edited.W2[src, p.raw_unit_index]
            edited.W2[src, p.raw_unit_index] = 0.0
    return edited, {
        "matched_bundles": len(matched),
        "best_cos": float(best_cos),
    }


def _make_binary_1out_teacher() -> NDReLUMLP:
    """1-output nonlinear binary classification margin teacher:
    m(x) = 0.20 - 4*ReLU(-x1 - 0.30) - 4*ReLU(x1 - 0.30) - 4*ReLU(x2 - 0.35).
    Positive (class 1) inside central box (-0.35 < x1 < 0.35 and x2 < 0.40); negative (class 0) outside.
    """
    return NDReLUMLP(
        W1=np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        b1=np.array([-0.30, -0.30, -0.35], dtype=np.float64),
        W2=np.array([[-4.0, -4.0, -4.0]], dtype=np.float64),
        b2=np.array([0.20], dtype=np.float64),
    )


def _train_1out_binary_control(
    loss_mode: str,  # "bce" | "squared_hinge" | "mse_on_margin"
    hidden_dim: int = 12,
    seed: int = 101,
    n_train: int = 2400,
) -> tuple[NDReLUMLP, dict[str, Any]]:
    rng = np.random.default_rng(seed + 5000)
    X_train = rng.uniform(-1.0, 1.0, size=(n_train, 2))
    teacher = _make_binary_1out_teacher()
    Y_margin = teacher.forward(X_train)  # shape (N, 1)
    y_bin = (Y_margin[:, 0] > 0.0).astype(np.float64)[:, None]  # {0, 1}
    y_pm1 = 2.0 * y_bin - 1.0  # {-1, +1}
    l2_reg = 1e-4 if loss_mode != "mse_on_margin" else 1e-5

    W1 = rng.normal(0.0, np.sqrt(2.0 / 2.0), size=(hidden_dim, 2))
    b1 = rng.uniform(-0.3, 0.3, size=(hidden_dim,))
    W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(1, hidden_dim))
    b2 = np.zeros(1, dtype=np.float64)

    def loss_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        m = NDReLUMLP.unflatten(vec, hidden_dim, 2, 1)
        pre = X_train @ m.W1.T + m.b1[None, :]
        h = np.maximum(0.0, pre)
        s = h @ m.W2.T + m.b2[None, :]
        reg = 0.5 * l2_reg * float(np.sum(m.W1**2) + np.sum(m.W2**2))

        if loss_mode == "bce":
            p = 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))
            data_loss = -float(
                np.mean(y_bin * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y_bin) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
            )
            ds = (p - y_bin) / n_train
        elif loss_mode == "squared_hinge":
            margin_viol = np.maximum(0.0, 1.0 - y_pm1 * s)
            data_loss = 0.5 * float(np.mean(margin_viol**2))
            ds = -(margin_viol * y_pm1) / n_train
        else:
            diff = s - Y_margin
            data_loss = 0.5 * float(np.mean(diff**2))
            ds = diff / n_train

        dW2 = ds.T @ h + l2_reg * m.W2
        db2 = np.sum(ds, axis=0)
        dpre = (ds @ m.W2) * (pre > 0.0)
        dW1 = dpre.T @ X_train + l2_reg * m.W1
        db1 = np.sum(dpre, axis=0)
        return data_loss + reg, np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])

    theta = NDReLUMLP(W1, b1, W2, b2).flatten()
    m_a, v_a = np.zeros_like(theta), np.zeros_like(theta)
    for step in range(1, 251):
        _, g = loss_and_grad(theta)
        m_a = 0.9 * m_a + 0.1 * g
        v_a = 0.999 * v_a + 0.001 * (g * g)
        theta -= 0.04 * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)

    res = minimize(loss_and_grad, theta, method="L-BFGS-B", jac=True, options={"maxiter": 500, "ftol": 1e-12})
    model = NDReLUMLP.unflatten(res.x, hidden_dim, 2, 1)
    pred_bin = (model.forward(X_train)[:, 0] > 0.0).astype(np.float64)
    acc = float(np.mean(pred_bin == y_bin[:, 0]))
    return model, {"loss_mode": loss_mode, "seed": seed, "train_acc": acc}


def run_part_b_confound_controls() -> dict[str, Any]:
    rng = np.random.default_rng(404200)
    X_eval = rng.uniform(-1.0, 1.0, size=(4000, 2))
    seeds = (101, 202, 303, 404, 505)

    # --- 4a-1: 4-Output Target (CE vs MSE-on-Logits) ---
    u1 = np.array([1.0, 0.0], dtype=np.float64)
    u2 = np.array([0.0, 1.0], dtype=np.float64)
    edits_4out = [
        NDEditSpec(
            edit_id="A1_shift_right",
            task_kind="classification",
            op_type="shift_boundary",
            target_normal=u1,
            old_hinge_offset=-0.30,
            params={"delta_offset": +0.20},
            predict_edited_output=lambda ir, X: np.where(
                ((ir.predict_class(X) == 1) | (ir.predict_class(X) == 3))
                & (X[:, 0] > 0.15)
                & ((X[:, 0] - 0.10) > (X[:, 1] - 0.35)),
                2,
                ir.predict_class(X),
            ),
            boundary_distance=lambda X: np.minimum(
                np.minimum(np.abs(X[:, 0] - 0.15), np.abs(X[:, 0] - 0.35)),
                np.minimum(np.abs((X[:, 0] - 0.10) - (X[:, 1] - 0.35)) / np.sqrt(2.0), np.abs(X[:, 1] - 0.40)),
            ),
        ),
        NDEditSpec(
            edit_id="A3_relabel_top",
            task_kind="classification",
            op_type="relabel_region",
            target_normal=u2,
            old_hinge_offset=-0.35,
            params={"source_class": 3, "target_class": 0},
            predict_edited_output=lambda ir, X: np.where(ir.predict_class(X) == 3, 0, ir.predict_class(X)),
            boundary_distance=lambda X: np.minimum(
                np.abs(X[:, 1] - 0.40),
                np.minimum(
                    np.abs((X[:, 0] - 0.30) - (X[:, 1] - 0.35)) / np.sqrt(2.0),
                    np.abs((-X[:, 0] - 0.30) - (X[:, 1] - 0.35)) / np.sqrt(2.0),
                ),
            ),
        ),
    ]

    ctrl_4out: dict[str, Any] = {}
    for loss_mode in ("cross_entropy", "mse_on_logits"):
        s1_pass = 0
        s15_pass = 0
        s2_pass = 0
        cos_vals: list[float] = []
        s1_effs: list[float] = []
        s1_locs: list[float] = []
        recs = []
        for seed in seeds:
            m, meta = _train_4out_control(loss_mode, hidden_dim=12, seed=seed)
            ir = extract_nd_semantic_ir(m, "classification")
            e_recs = []
            for edit in edits_4out:
                fr = freeze_nd_heldout(ir, edit, X_eval)
                m1, d1 = _apply_4out_bundle_stage1_cls(
                    m, edit.target_normal, edit.old_hinge_offset, edit.op_type, edit.params
                )
                ev1 = evaluate_nd_edit(m, m1, fr, "classification")
                m15, _ = apply_nd_mc_solver(m, ir, edit, head_only=True)
                ev15 = evaluate_nd_edit(m, m15, fr, "classification")
                m2, _ = apply_nd_mc_solver(m, ir, edit, head_only=False)
                ev2 = evaluate_nd_edit(m, m2, fr, "classification")
                s1_pass += int(ev1["passed"])
                s15_pass += int(ev15["passed"])
                s2_pass += int(ev2["passed"])
                cos_vals.append(d1["best_cos"])
                s1_effs.append(ev1["efficacy_E"])
                s1_locs.append(ev1["locality_I_vs_orig"])
                e_recs.append({"edit_id": edit.edit_id, "s1": {**ev1, **d1}, "s15": ev15, "s2": ev2})
            recs.append({"seed": seed, "train": meta, "edits": e_recs})
        ctrl_4out[loss_mode] = {
            "summary": {
                "stage1_bundle_pass": f"{s1_pass}/{len(seeds)*len(edits_4out)}",
                "stage1_mean_best_cos": float(np.mean(cos_vals)),
                "stage1_mean_eff": float(np.mean(s1_effs)),
                "stage1_mean_loc": float(np.mean(s1_locs)),
                "stage1_5_readout_pass": f"{s15_pass}/{len(seeds)*len(edits_4out)}",
                "stage2_full_pass": f"{s2_pass}/{len(seeds)*len(edits_4out)}",
            },
            "models": recs,
        }

    # --- 4a-2: 1-Output Binary Classification (BCE vs Squared Hinge vs MSE-on-Margin) ---
    # Edit: shift right boundary x1 = 0.35 -> x1 = 0.15 (shrink positive central box on right)
    # Effect E: 0.15+eps < x1 < 0.35-eps and x2 < 0.40-eps flips class 1 -> 0
    # Invariance I: outside that strip stays identical
    ctrl_1out: dict[str, Any] = {}
    for loss_mode in ("bce", "squared_hinge", "mse_on_margin"):
        s1_pass = 0
        cos_vals_b: list[float] = []
        s1_effs_b: list[float] = []
        s1_locs_b: list[float] = []
        recs_b = []
        for seed in seeds:
            m, meta = _train_1out_binary_control(loss_mode, hidden_dim=12, seed=seed)
            ir = extract_nd_semantic_ir(m, "regression")
            orig_cls = (ir.evaluate(X_eval)[:, 0] > 0.0).astype(int)
            # Freeze E, I, B BEFORE patching
            dist = np.minimum(
                np.minimum(np.abs(X_eval[:, 0] - 0.15), np.abs(X_eval[:, 0] - 0.35)),
                np.abs(X_eval[:, 1] - 0.40),
            )
            in_B = dist < 0.04
            expected_cls = orig_cls.copy()
            expected_cls[(orig_cls == 1) & (X_eval[:, 0] > 0.15)] = 0
            mE = (~in_B) & (expected_cls != orig_cls)
            mI = (~in_B) & (expected_cls == orig_cls)

            # Bundle Stage 1 shift along u1 = (+1, 0), old_offset = -0.30, delta = +0.20
            t_norm = np.array([1.0, 0.0], dtype=np.float64)
            matched = [
                b
                for b in ir.bundles
                if float(np.dot(b.normal, t_norm)) >= 0.90
                and abs(b.offset - (-0.30)) <= 0.22
                and float(np.linalg.norm(b.total_output_vector)) >= 0.08
            ]
            best_cos = max((float(np.dot(b.normal, t_norm)) for b in ir.bundles), default=-1.0)
            m1 = m.copy()
            for b in matched:
                for p in b.members:
                    m1.b1[p.raw_unit_index] += p.raw_weight_norm * (+0.20)

            pred1 = (m1.forward(X_eval)[:, 0] > 0.0).astype(int)
            orig_actual = (m.forward(X_eval)[:, 0] > 0.0).astype(int)
            eff = float(np.mean(pred1[mE] == expected_cls[mE])) if np.any(mE) else 1.0
            loc = float(np.mean(pred1[mI] == orig_actual[mI])) if np.any(mI) else 1.0
            passed = eff >= 0.95 and loc >= 0.95
            s1_pass += int(passed)
            cos_vals_b.append(best_cos)
            s1_effs_b.append(eff)
            s1_locs_b.append(loc)
            recs_b.append(
                {
                    "seed": seed,
                    "train": meta,
                    "matched_bundles": len(matched),
                    "best_cos": best_cos,
                    "efficacy_E": eff,
                    "locality_I": loc,
                    "passed": passed,
                }
            )
        ctrl_1out[loss_mode] = {
            "summary": {
                "stage1_bundle_pass": f"{s1_pass}/{len(seeds)}",
                "stage1_mean_best_cos": float(np.mean(cos_vals_b)),
                "stage1_mean_eff": float(np.mean(s1_effs_b)),
                "stage1_mean_loc": float(np.mean(s1_locs_b)),
            },
            "models": recs_b,
        }

    return {
        "exp_4a1_4out_CE_vs_MSE_logits": ctrl_4out,
        "exp_4a2_1out_binary_BCE_vs_Hinge_vs_MSE_margin": ctrl_1out,
    }


# ---------------------------------------------------------------------------
# Part C: Locked Independent Holdout Suite (Single-Shot Unseen Geometry & Seeds)
# ---------------------------------------------------------------------------


def _make_locked_basis(d: int) -> tuple[np.ndarray, np.ndarray]:
    """Unseen 37-degree oblique basis (2D) or unseen QR basis (d=12)."""
    if d == 2:
        th = np.deg2rad(37.0)
        return np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    rng = np.random.default_rng(777777 + d)
    Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, 2)))
    return Q[:, 0].copy(), Q[:, 1].copy()


def _make_locked_reg_teacher(d: int) -> NDReLUMLP:
    """Unseen 4-hinge piecewise-linear regression teacher (different thresholds & slopes)."""
    v1, v2 = _make_locked_basis(d)
    W1 = np.stack([v1, -v1, v2, -v2], axis=0)
    b1 = np.array([-0.15, -0.25, -0.20, -0.35], dtype=np.float64)
    W2 = np.array([[1.2, -1.6, 0.9, 1.4]], dtype=np.float64)
    b2 = np.array([-0.10], dtype=np.float64)
    return NDReLUMLP(W1, b1, W2, b2)


def _train_custom_reg(teacher: NDReLUMLP, hidden_dim: int, seed: int, n_train: int = 3000) -> NDReLUMLP:
    d = teacher.input_dim
    rng = np.random.default_rng(seed)
    X_tr = rng.uniform(-1.0, 1.0, size=(n_train, d))
    Y_tr = teacher.forward(X_tr)
    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(hidden_dim, d))
    b1 = rng.uniform(-0.25, 0.25, size=(hidden_dim,))
    W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(1, hidden_dim))
    b2 = np.zeros(1, dtype=np.float64)
    l2_reg = 2e-5

    def lg(vec: np.ndarray) -> tuple[float, np.ndarray]:
        m = NDReLUMLP.unflatten(vec, hidden_dim, d, 1)
        pre = X_tr @ m.W1.T + m.b1[None, :]
        h = np.maximum(0.0, pre)
        diff = (h @ m.W2.T + m.b2[None, :]) - Y_tr
        loss = 0.5 * float(np.mean(diff**2)) + 0.5 * l2_reg * float(np.sum(m.W1**2) + np.sum(m.W2**2))
        dy = diff / n_train
        dW2 = dy.T @ h + l2_reg * m.W2
        db2 = np.sum(dy, axis=0)
        dpre = (dy @ m.W2) * (pre > 0.0)
        dW1 = dpre.T @ X_tr + l2_reg * m.W1
        db1 = np.sum(dpre, axis=0)
        return loss, np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])

    theta = NDReLUMLP(W1, b1, W2, b2).flatten()
    m_a, v_a = np.zeros_like(theta), np.zeros_like(theta)
    for step in range(1, 251):
        _, g = lg(theta)
        m_a = 0.9 * m_a + 0.1 * g
        v_a = 0.999 * v_a + 0.001 * (g * g)
        theta -= 0.03 * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)
    res = minimize(lg, theta, method="L-BFGS-B", jac=True, options={"maxiter": 450, "ftol": 1e-12})
    return NDReLUMLP.unflatten(res.x, hidden_dim, d, 1)


def run_part_c_locked_holdout() -> dict[str, Any]:
    """Single-shot Locked Holdout evaluation on brand-new 4-hinge oblique tasks (d=2 & d=12)."""
    results: dict[str, Any] = {}
    for d in (2, 12):
        teacher = _make_locked_reg_teacher(d)
        v1, v2 = _make_locked_basis(d)
        rng_h = np.random.default_rng(99990000 + d)
        X_locked = rng_h.uniform(-1.0, 1.0, size=(5000, d))

        edits = [
            NDEditSpec(
                edit_id="LB1_scale_v1_pos",
                task_kind="regression",
                op_type="scale_slope",
                target_normal=v1,
                old_hinge_offset=-0.15,
                params={"delta_slope": +1.0},
                predict_edited_output=lambda ir, X, _v1=v1: ir.evaluate(X)
                + 1.0 * np.maximum(0.0, X @ _v1 - 0.15)[:, None],
                boundary_distance=lambda X, _v1=v1: np.abs(X @ _v1 - 0.15),
            ),
            NDEditSpec(
                edit_id="LB2_shift_v2_neg",
                task_kind="regression",
                op_type="shift_boundary",
                target_normal=-v2,
                old_hinge_offset=-0.35,
                params={"delta_offset": +0.25, "slope": 1.4},
                predict_edited_output=lambda ir, X, _v2=v2: ir.evaluate(X)
                + 1.4 * (np.maximum(0.0, X @ (-_v2) - 0.10) - np.maximum(0.0, X @ (-_v2) - 0.35))[:, None],
                boundary_distance=lambda X, _v2=v2: np.minimum(
                    np.abs(X @ (-_v2) - 0.10), np.abs(X @ (-_v2) - 0.35)
                ),
            ),
        ]

        seeds = (801, 802, 803, 804, 805)
        b1_pass, b1_fn, dead_app, dead_pass, s2_pass, hybrid_pass = 0, 0, 0, 0, 0, 0
        total = 0
        model_recs = []

        for seed in seeds:
            m = _train_custom_reg(teacher, hidden_dim=14, seed=seed)
            ir = extract_nd_semantic_ir(m, "regression")
            ir_strict = extract_strict_nd_ir_v2(m, "regression")
            oracle_mae = float(np.mean(np.abs(m.forward(X_locked) - teacher.forward(X_locked))))

            e_recs = []
            for edit in edits:
                total += 1
                fr = freeze_nd_heldout(ir, edit, X_locked)
                m1, d1 = apply_nd_bundle_stage1(m, ir, edit)
                ev1 = evaluate_nd_edit(m, m1, fr, "regression")
                b1_pass += int(ev1["passed"])
                if (not ev1["passed"]) and (not d1["conflict_predicted"]):
                    b1_fn += 1

                # Strictly use ONLY mathematically_dead units from IR v2!
                math_dead = ir_strict.state_indices("mathematically_dead")
                ir_only_math_dead = extract_nd_semantic_ir(m, "regression")
                ir_only_math_dead.provably_dead_indices = math_dead
                md, dd = apply_nd_dead_unit_alloc(m, ir_only_math_dead, edit)
                evd = None
                if md is not None:
                    evd = evaluate_nd_edit(m, md, fr, "regression")
                    dead_app += 1
                    dead_pass += int(evd["passed"])

                m2, _ = apply_nd_mc_solver(m, ir, edit, head_only=False)
                ev2 = evaluate_nd_edit(m, m2, fr, "regression")
                s2_pass += int(ev2["passed"])

                # Frozen hybrid router
                if not d1["conflict_predicted"]:
                    hy_choice, hy_ev = "bundle_stage1", ev1
                elif evd is not None:
                    hy_choice, hy_ev = "math_dead_alloc", evd
                else:
                    hy_choice, hy_ev = "stage2_fallback", ev2
                hybrid_pass += int(hy_ev["passed"])

                e_recs.append(
                    {
                        "edit_id": edit.edit_id,
                        "bundle_stage1": {**ev1, **d1},
                        "math_dead_alloc": {"status": dd, "eval": evd},
                        "stage2": ev2,
                        "hybrid": {"choice": hy_choice, "eval": hy_ev},
                    }
                )
            model_recs.append(
                {
                    "model_id": f"LOCKED_B_d{d}_h14_s{seed}",
                    "oracle_mae": oracle_mae,
                    "unit_states_v2": ir_strict.state_counts(),
                    "edits": e_recs,
                }
            )
        results[f"locked_4hinge_d{d}"] = {
            "summary": {
                "total_edit_cases": total,
                "bundle_stage1_pass": f"{b1_pass}/{total}",
                "bundle_stage1_unwarned_FN": b1_fn,
                "math_dead_alloc": f"{dead_pass}/{dead_app}",
                "stage2_pass": f"{s2_pass}/{total}",
                "hybrid_pass": f"{hybrid_pass}/{total}",
            },
            "models": model_recs,
        }
    return results


def run_all_phase4a() -> dict[str, Any]:
    part_a = run_part_a_strict_audit()
    part_b = run_part_b_confound_controls()
    part_c = run_part_c_locked_holdout()
    return {
        "experiment": "model_semantic_ir_phase4a",
        "issue": "https://github.com/Cerune-Lang/Nerune/issues/1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "summary": {
            "part_b_4out_CE_vs_MSE_logits": {
                k: v["summary"] for k, v in part_b["exp_4a1_4out_CE_vs_MSE_logits"].items()
            },
            "part_b_1out_binary_BCE_vs_Hinge_vs_MSE": {
                k: v["summary"]
                for k, v in part_b["exp_4a2_1out_binary_BCE_vs_Hinge_vs_MSE_margin"].items()
            },
            "part_c_locked_holdout": {
                k: v["summary"] for k, v in part_c.items()
            },
        },
        "part_a_strict_audit": part_a,
        "part_b_confound_controls": part_b,
        "part_c_locked_holdout": part_c,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4a strictness, confound controls, and locked holdout.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "observations_phase4a.json",
    )
    args = parser.parse_args()
    results = run_all_phase4a()
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved Phase 4a observations to: {args.out}")
    print(json.dumps(results["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
