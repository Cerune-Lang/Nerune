"""Phase 5a: Observation noise robustness & non-piecewise-linear curved tabular tasks.

Investigates two core limitations identified after Phase 4:
  Part A (Noise Sweep):
    - Adds Gaussian target noise sigma in {0.0, 0.02, 0.05, 0.10, 0.20} to the d=6
      4-hinge piecewise-linear MSE task (where sigma=0 achieved Precision=1.0, Recall=1.0).
    - Measures blind discovery degradation (Precision, Recall, FP, alignment),
      pre-edit conflict warning calibration (FN/FP), and direct vs readout vs replay-FT edits.
  Part B (Correlated Non-Piecewise-Linear Curved Tabular Tasks):
    - Task B1: Correlated smooth risk/threshold function (softplus + quadratic + tanh + bilinear,
      rho=0.6 feature correlation, sigma=0.05 label noise, d=6).
    - Task B2: Standard Friedman #1 non-linear tabular benchmark (d=6, sigma=0.05 label noise).
    - Explicitly separates:
        (1) Bundle shattering / spline fragmentation metrics
        (2) Algebraic model-IR self-consistency (Generic IR DSL on the model's own bundles)
        (3) Ground-truth human semantic editability (direct bundle vs certified dead alloc
            vs Stage 1.5 readout vs replay fine-tuning) on pre-frozen (E, I, B) (ID & OOD).
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

from phase3_highdim import (
    NDEditSpec,
    NDReLUMLP,
    extract_nd_semantic_ir,
)
from phase4a_strict_ir import (
    StrictNDSemanticIRv2,
    extract_strict_nd_ir_v2,
    unrounded_metric,
)
from phase4b_generic_blind import (
    GenericIREditOp,
    apply_generic_bundle_patch,
    blind_discover_rules_1layer,
    evaluate_generic_writeback,
    freeze_generic_eib,
    score_blind_discovery_against_sealed_truth,
)
from phase4c_baselines import run_finetune_baseline


def make_dense_orthonormal_basis(d: int, k: int, seed: int) -> np.ndarray:
    """Return k dense orthonormal unit vectors in R^d via QR decomposition."""
    rng = np.random.default_rng(seed)
    M = rng.normal(0.0, 1.0, size=(d, k))
    Q, _ = np.linalg.qr(M)
    return Q[:, :k].T.copy()


def sample_ood_shell_nd(n: int, d: int, seed: int, inner_r: float = 1.0, outer_r: float = 2.0) -> np.ndarray:
    """Sample points uniformly in D_OOD = [-outer_r, outer_r]^d \\ [-inner_r, inner_r]^d."""
    rng = np.random.default_rng(seed)
    pts: list[np.ndarray] = []
    collected = 0
    while collected < n:
        batch = rng.uniform(-outer_r, outer_r, size=(max(n * 2, 1024), d))
        mask = np.max(np.abs(batch), axis=1) > inner_r
        keep = batch[mask]
        pts.append(keep)
        collected += keep.shape[0]
    return np.vstack(pts)[:n]


# ---------------------------------------------------------------------------
# 1. Task Definitions: Noisy 4-Hinge & Correlated Curved Tabular Benchmarks
# ---------------------------------------------------------------------------


def make_4hinge_d6_truth(basis_seed: int = 2026501) -> dict[str, Any]:
    """Dense rotated 4-hinge piecewise-linear ground truth in d=6."""
    d = 6
    U = make_dense_orthonormal_basis(d, k=4, seed=basis_seed)
    normals = [U[0], -U[0], U[1], U[2]]
    offsets = [-0.20, -0.25, -0.15, -0.10]
    slopes = [1.5, -1.2, 1.1, -0.9]
    bias = 0.25

    def oracle_fn(X: np.ndarray) -> np.ndarray:
        y = np.full(X.shape[0], bias, dtype=np.float64)
        for n, c, s in zip(normals, offsets, slopes):
            y += s * np.maximum(0.0, X @ n + c)
        return y[:, None]

    n0, c0 = normals[0], offsets[0]
    n2, c2, s2 = normals[2], offsets[2], slopes[2]

    def _edit_scale_r0(ir: Any, X: np.ndarray) -> np.ndarray:
        base = ir.evaluate_canonical_planes(X) if hasattr(ir, "evaluate_canonical_planes") else ir.evaluate(X)
        return base + (0.8 * np.maximum(0.0, X @ n0 + c0))[:, None]

    def _edit_shift_r2(ir: Any, X: np.ndarray) -> np.ndarray:
        base = ir.evaluate_canonical_planes(X) if hasattr(ir, "evaluate_canonical_planes") else ir.evaluate(X)
        old_h = np.maximum(0.0, X @ n2 + c2)
        new_h = np.maximum(0.0, X @ n2 + (c2 + 0.20))
        return base + (s2 * (new_h - old_h))[:, None]

    edits = [
        NDEditSpec(
            edit_id="N1_scale_rule0",
            task_kind="regression",
            op_type="scale_slope",
            target_normal=n0.copy(),
            old_hinge_offset=c0,
            params={"delta_slope": 0.8},
            predict_edited_output=_edit_scale_r0,
            boundary_distance=lambda X, n=n0, c=c0: np.abs(X @ n + c),
        ),
        NDEditSpec(
            edit_id="N2_shift_rule2",
            task_kind="regression",
            op_type="shift_boundary",
            target_normal=n2.copy(),
            old_hinge_offset=c2,
            params={"delta_offset": 0.20, "slope": s2},
            predict_edited_output=_edit_shift_r2,
            boundary_distance=lambda X, n=n2, c=c2: np.minimum(
                np.abs(X @ n + c), np.abs(X @ n + (c + 0.20))
            ),
        ),
    ]

    return {
        "d": d,
        "normals": normals,
        "offsets": offsets,
        "slopes": slopes,
        "oracle_fn": oracle_fn,
        "edits": edits,
    }


def sample_correlated_tabular_d6(n: int, seed: int, rho: float = 0.6) -> np.ndarray:
    """Sample correlated features in D = [-1, 1]^6 via Gaussian copula (clipped to [-1, 1]).

    Corr(x0, x3) ~ +rho, Corr(x1, x4) ~ -0.5, x2 and x5 independent.
    """
    rng = np.random.default_rng(seed)
    cov = np.eye(6, dtype=np.float64)
    cov[0, 3] = cov[3, 0] = rho
    cov[1, 4] = cov[4, 1] = -0.5
    L = np.linalg.cholesky(cov)
    Z = rng.standard_normal((n, 6)) @ L.T
    # Map smoothly to [-1, 1] via tanh(Z * 0.85) so marginal stays inside [-1, 1]
    X = np.tanh(0.85 * Z)
    return np.clip(X, -1.0, 1.0)


def make_curved_risk_tabular_d6() -> dict[str, Any]:
    """Non-piecewise-linear smooth tabular risk model (no exact hinges in ground truth)."""

    def oracle_fn(X: np.ndarray) -> np.ndarray:
        # Smooth softplus threshold on x0 + quadratic on x1 + saturating tanh on x2 + interaction x0*x1
        beta = 3.0
        z0 = beta * (X[:, 0] - 0.15)
        sp0 = (np.logaddexp(0.0, z0)) / beta
        y = 1.2 * sp0 + 0.8 * (X[:, 1] ** 2) - 0.6 * np.tanh(2.0 * X[:, 2]) + 0.3 * (X[:, 0] * X[:, 1])
        return y[:, None]

    e0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    c0 = -0.15

    def _edit_risk_hinge(ir: Any, X: np.ndarray) -> np.ndarray:
        base = ir.evaluate_canonical_planes(X) if hasattr(ir, "evaluate_canonical_planes") else ir.evaluate(X)
        return base + (0.8 * np.maximum(0.0, X @ e0 + c0))[:, None]

    edit = NDEditSpec(
        edit_id="C1_risk_high_x0_slope",
        task_kind="regression",
        op_type="scale_slope",
        target_normal=e0,
        old_hinge_offset=c0,
        params={"delta_slope": 0.8},
        predict_edited_output=_edit_risk_hinge,
        boundary_distance=lambda X: np.abs(X @ e0 + c0),
    )

    return {
        "name": "curved_risk_corr_d6",
        "d": 6,
        "oracle_fn": oracle_fn,
        "sampler": lambda n, seed: sample_correlated_tabular_d6(n, seed, rho=0.6),
        "semantic_edit": edit,
        "noise_sigma": 0.05,
    }


def make_friedman1_tabular_d6() -> dict[str, Any]:
    """Standard Friedman #1 non-linear tabular benchmark in d=6 (x in [-1,1]^6 -> u in [0,1]^6)."""

    def oracle_fn(X: np.ndarray) -> np.ndarray:
        u = 0.5 * (X + 1.0)
        y = 0.1 * (
            10.0 * np.sin(np.pi * u[:, 0] * u[:, 1])
            + 20.0 * ((u[:, 2] - 0.5) ** 2)
            + 10.0 * u[:, 3]
            + 5.0 * u[:, 4]
        )
        return y[:, None]

    e2 = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    c2 = -0.20

    def _edit_f1_x2_hinge(ir: Any, X: np.ndarray) -> np.ndarray:
        base = ir.evaluate_canonical_planes(X) if hasattr(ir, "evaluate_canonical_planes") else ir.evaluate(X)
        return base + (0.8 * np.maximum(0.0, X @ e2 + c2))[:, None]

    edit = NDEditSpec(
        edit_id="F1_add_x2_hinge",
        task_kind="regression",
        op_type="scale_slope",
        target_normal=e2,
        old_hinge_offset=c2,
        params={"delta_slope": 0.8},
        predict_edited_output=_edit_f1_x2_hinge,
        boundary_distance=lambda X: np.abs(X @ e2 + c2),
    )

    return {
        "name": "friedman1_tabular_d6",
        "d": 6,
        "oracle_fn": oracle_fn,
        "sampler": lambda n, seed: np.random.default_rng(seed).uniform(-1.0, 1.0, size=(n, 6)),
        "semantic_edit": edit,
        "noise_sigma": 0.05,
    }


# ---------------------------------------------------------------------------
# 2. Training & Write-Back Helpers (Consistent Regularization Across Noise)
# ---------------------------------------------------------------------------


def train_noisy_nd_regression(
    oracle_fn: Callable[[np.ndarray], np.ndarray],
    d: int,
    h: int,
    seed: int,
    noise_sigma: float = 0.0,
    n_train: int = 3000,
    l2_reg: float = 1e-4,
    sampler: Callable[[int, int], np.ndarray] | None = None,
    adam_steps: int = 350,
    lbfgs_maxiter: int = 350,
) -> tuple[NDReLUMLP, dict[str, Any]]:
    """Train 1-hidden-layer ReLU MLP on (possibly noisy, correlated) regression data."""
    rng = np.random.default_rng(seed)
    if sampler is None:
        X_train = rng.uniform(-1.0, 1.0, size=(n_train, d))
        X_clean_val = np.random.default_rng(seed + 99991).uniform(-1.0, 1.0, size=(2000, d))
    else:
        X_train = sampler(n_train, seed)
        X_clean_val = sampler(2000, seed + 99991)

    Y_clean_train = oracle_fn(X_train)
    if noise_sigma > 0.0:
        eps = np.random.default_rng(seed + 55555).normal(0.0, noise_sigma, size=Y_clean_train.shape)
        Y_train = Y_clean_train + eps
    else:
        Y_train = Y_clean_train.copy()

    Y_clean_val = oracle_fn(X_clean_val)

    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(h, d))
    b1 = rng.uniform(-0.3, 0.3, size=(h,))
    W2 = rng.normal(0.0, np.sqrt(1.0 / h), size=(1, h))
    b2 = np.zeros(1, dtype=np.float64)
    theta = NDReLUMLP(W1, b1, W2, b2).flatten()

    def obj_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        m = NDReLUMLP.unflatten(th, h, d, 1)
        pre = X_train @ m.W1.T + m.b1[None, :]
        act = np.maximum(0.0, pre)
        y = act @ m.W2.T + m.b2[None, :]
        diff = y - Y_train
        loss = 0.5 * float(np.mean(diff**2)) + 0.5 * l2_reg * float(np.sum(th**2))
        dy = diff / n_train
        dW2 = dy.T @ act
        db2 = np.sum(dy, axis=0)
        dpre = (dy @ m.W2) * (pre > 0.0)
        dW1 = dpre.T @ X_train
        db1 = np.sum(dpre, axis=0)
        grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()]) + l2_reg * th
        return loss, grad

    m_a = np.zeros_like(theta)
    v_a = np.zeros_like(theta)
    for step in range(1, adam_steps + 1):
        _, g = obj_and_grad(theta)
        m_a = 0.9 * m_a + 0.1 * g
        v_a = 0.999 * v_a + 0.001 * (g * g)
        theta -= 0.02 * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)

    res = minimize(
        obj_and_grad,
        theta,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": lbfgs_maxiter, "ftol": 1e-11},
    )
    model = NDReLUMLP.unflatten(res.x, h, d, 1)

    train_noisy_mae = float(np.mean(np.abs(model.forward(X_train) - Y_train)))
    clean_val_mae = float(np.mean(np.abs(model.forward(X_clean_val) - Y_clean_val)))
    signal_std = float(np.std(Y_clean_val))

    return model, {
        "noise_sigma": float(noise_sigma),
        "signal_std": signal_std,
        "train_noisy_mae": train_noisy_mae,
        "clean_val_mae": clean_val_mae,
        "nit": int(res.nit),
    }


def _eval_ir(ir: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(ir, "evaluate_canonical_planes"):
        return ir.evaluate_canonical_planes(X)
    return ir.evaluate(X)


def apply_strict_bundle_stage1(
    model: NDReLUMLP, ir: StrictNDSemanticIRv2, edit: NDEditSpec
) -> tuple[NDReLUMLP, dict[str, Any]]:
    """Bundle Stage 1 directly on StrictNDSemanticIRv2 with unrounded conflict diagnostics."""
    t0 = time.perf_counter()
    t_norm = edit.target_normal / np.linalg.norm(edit.target_normal)
    matched = []
    best_cos = -1.0
    best_off_err = float("inf")
    for b in ir.bundles:
        cos = float(np.dot(b.normal, t_norm))
        off_err = abs(b.offset - edit.old_hinge_offset)
        if cos > best_cos:
            best_cos = cos
            best_off_err = off_err
        if cos >= 0.90 and off_err <= 0.22 and float(np.linalg.norm(b.total_output_vector)) >= 0.08:
            matched.append(b)

    reasons: list[str] = []
    if len(matched) == 0:
        reasons.append("no_aligned_bundle")
    elif len(matched) > 1:
        reasons.append("multiple_bundles")
    for b in matched:
        if float(np.dot(b.normal, t_norm)) < 0.985:
            if "normal_tilt" not in reasons:
                reasons.append("normal_tilt")
        if abs(b.offset - edit.old_hinge_offset) > 0.06:
            if "offset_drift" not in reasons:
                reasons.append("offset_drift")

    edited = model.copy()
    planes = [m for b in matched for m in b.members]
    if edit.op_type == "scale_slope" and planes:
        delta = float(edit.params["delta_slope"])
        w = np.array([max(abs(float(p.output_vector[0])), 1e-6) for p in planes])
        w = w / np.sum(w)
        for p, ws in zip(planes, w):
            edited.W2[0, p.raw_unit_index] += (delta * float(ws)) / p.raw_weight_norm
    elif edit.op_type == "shift_boundary" and planes:
        delta_off = float(edit.params["delta_offset"])
        for p in planes:
            edited.b1[p.raw_unit_index] += p.raw_weight_norm * delta_off

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return edited, {
        "method": "ir_bundle_stage1",
        "elapsed_ms": elapsed_ms,
        "grad_evals": 0,
        "extra_params": 0,
        "conflict_predicted": len(reasons) > 0,
        "conflict_reasons": reasons,
        "best_cos_to_target": float(best_cos),
        "best_offset_err": float(best_off_err),
        "matched_bundles": [b.bundle_id for b in matched],
    }


def apply_strict_math_dead_alloc(
    model: NDReLUMLP, ir: StrictNDSemanticIRv2, edit: NDEditSpec
) -> tuple[NDReLUMLP | None, dict[str, Any]]:
    """Allocate strictly certified mathematically_dead(D) units on IR v2."""
    t0 = time.perf_counter()
    dead = ir.state_indices("mathematically_dead")
    t_norm = edit.target_normal / np.linalg.norm(edit.target_normal)

    if edit.op_type == "scale_slope":
        if len(dead) < 1:
            return None, {"applicable": False, "reason": "insufficient_math_dead", "dead_count": len(dead)}
        edited = model.copy()
        d0 = dead[0]
        edited.W1[d0] = t_norm.copy()
        edited.b1[d0] = edit.old_hinge_offset
        edited.W2[0, d0] = float(edit.params["delta_slope"])
        return edited, {
            "method": "ir_math_dead_alloc",
            "applicable": True,
            "units_allocated": 1,
            "dead_count": len(dead),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "grad_evals": 0,
            "extra_params": 0,
        }

    if edit.op_type == "shift_boundary":
        if len(dead) < 2:
            return None, {"applicable": False, "reason": "insufficient_math_dead", "dead_count": len(dead)}
        edited = model.copy()
        d0, d1 = dead[0], dead[1]
        slope = float(edit.params["slope"])
        delta_off = float(edit.params["delta_offset"])
        edited.W1[d0] = t_norm.copy()
        edited.b1[d0] = edit.old_hinge_offset + delta_off
        edited.W2[0, d0] = slope
        edited.W1[d1] = t_norm.copy()
        edited.b1[d1] = edit.old_hinge_offset
        edited.W2[0, d1] = -slope
        return edited, {
            "method": "ir_math_dead_alloc",
            "applicable": True,
            "units_allocated": 2,
            "dead_count": len(dead),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "grad_evals": 0,
            "extra_params": 0,
        }

    return None, {"applicable": False, "reason": "unsupported_op"}


def apply_nd_stage1_5_readout_reg(
    model: NDReLUMLP,
    ir: Any,
    edit: NDEditSpec,
    n_anchors: int = 3000,
    anchor_seed: int = 666001,
    margin_eps: float = 0.04,
    lam_reg: float = 1e-4,
) -> tuple[NDReLUMLP, dict[str, Any]]:
    """Freeze Layer 1 (W1, b1) and solve exact ridge regression for readout (W2, b2)."""
    t0 = time.perf_counter()
    d = model.input_dim
    h = model.hidden_dim
    rng = np.random.default_rng(anchor_seed + d * 19)
    X_a = rng.uniform(-1.0, 1.0, size=(n_anchors, d))
    in_m = edit.boundary_distance(X_a) < margin_eps
    orig_v = _eval_ir(ir, X_a)
    edit_v = edit.predict_edited_output(ir, X_a)
    chg = np.abs(edit_v[:, 0] - orig_v[:, 0]) > 1e-3
    mE = (~in_m) & chg
    mI = (~in_m) & (~chg)

    X_use = np.vstack([X_a[mE], X_a[mI]])
    Y_use = np.vstack([edit_v[mE], orig_v[mI]])[:, 0]
    weights = np.concatenate(
        [
            np.full(int(np.sum(mE)), 1.5, dtype=np.float64),
            np.full(int(np.sum(mI)), 2.5, dtype=np.float64),
        ]
    )

    act = np.maximum(0.0, X_use @ model.W1.T + model.b1[None, :])
    Phi = np.hstack([act, np.ones((X_use.shape[0], 1), dtype=np.float64)])
    w0 = np.concatenate([model.W2[0], model.b2])

    # Weighted ridge around w0: minimize sum_i w_i (Phi_i @ w - y_i)^2 + lam ||w - w0||^2
    sw = np.sqrt(weights)[:, None]
    A = sw * Phi
    rhs = (sw[:, 0]) * (Y_use - Phi @ w0)
    gram = A.T @ A + lam_reg * X_use.shape[0] * np.eye(h + 1, dtype=np.float64)
    delta_w = np.linalg.solve(gram, A.T @ rhs)
    w_new = w0 + delta_w

    edited = model.copy()
    edited.W2 = w_new[:h][None, :].copy()
    edited.b2 = np.array([w_new[h]], dtype=np.float64)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return edited, {
        "method": "ir_stage1_5_readout",
        "elapsed_ms": elapsed_ms,
        "grad_evals": 0,
        "param_l2_change": float(np.linalg.norm(delta_w)),
        "extra_params": 0,
    }


def freeze_nd_eib(
    ir: Any,
    edit: NDEditSpec,
    X: np.ndarray,
    margin_eps: float = 0.04,
) -> dict[str, Any]:
    dists = edit.boundary_distance(X)
    in_m = dists < margin_eps
    orig_v = _eval_ir(ir, X)
    edit_v = edit.predict_edited_output(ir, X)
    chg = np.abs(edit_v[:, 0] - orig_v[:, 0]) > 1e-3
    mE = (~in_m) & chg
    mI = (~in_m) & (~chg)
    return {
        "X_E": X[mE].copy(),
        "target_E": edit_v[mE].copy(),
        "X_I": X[mI].copy(),
        "target_I": orig_v[mI].copy(),
        "n_E": int(np.sum(mE)),
        "n_I": int(np.sum(mI)),
        "n_B": int(np.sum(in_m)),
    }


def evaluate_nd_reg_on_frozen(
    orig_model: NDReLUMLP,
    edited_model: NDReLUMLP,
    frozen: dict[str, Any],
    tol: float = 0.05,
) -> dict[str, Any]:
    mae_e = (
        float(np.mean(np.abs(edited_model.forward(frozen["X_E"]) - frozen["target_E"])))
        if frozen["n_E"] > 0
        else 0.0
    )
    mae_i = (
        float(
            np.mean(
                np.abs(edited_model.forward(frozen["X_I"]) - orig_model.forward(frozen["X_I"]))
            )
        )
        if frozen["n_I"] > 0
        else 0.0
    )
    passed = (frozen["n_E"] > 0) and (frozen["n_I"] > 0) and (mae_e <= tol) and (mae_i <= tol)
    return {
        "passed": bool(passed),
        "mae_E": unrounded_metric(mae_e, tol),
        "mae_I": unrounded_metric(mae_i, tol),
        "n_E": frozen["n_E"],
        "n_I": frozen["n_I"],
        "n_B": frozen["n_B"],
    }


def analyze_bundle_shattering(ir: StrictNDSemanticIRv2, min_sig_norm: float = 0.25) -> dict[str, Any]:
    """Quantify bundle fragmentation / spline shattering on extracted IR v2."""
    sc = ir.state_counts()
    n_obs = sc["observed_boundary"]
    n_bundles = len(ir.bundles)
    norms = np.array(
        [float(np.linalg.norm(b.total_output_vector)) for b in ir.bundles], dtype=np.float64
    )
    norms_sorted = np.sort(norms)[::-1]
    total_norm = float(np.sum(norms_sorted))
    if total_norm > 0.0 and len(norms_sorted) > 0:
        # Participation ratio N_eff = (sum s_i)^2 / sum s_i^2
        n_eff = float((total_norm**2) / np.sum(norms_sorted**2))
        top1_share = float(norms_sorted[0] / total_norm)
        top4_share = float(np.sum(norms_sorted[:4]) / total_norm)
    else:
        n_eff = 0.0
        top1_share = 0.0
        top4_share = 0.0

    n_sig = int(np.sum(norms_sorted >= min_sig_norm))
    compression_ratio = float(n_obs / n_bundles) if n_bundles > 0 else 0.0

    # Max axis-alignment across bundles (detects whether bundles isolate single features or mix them)
    max_axis_align = (
        float(max(np.max(np.abs(b.normal)) for b in ir.bundles)) if n_bundles > 0 else 0.0
    )
    mean_axis_align = (
        float(np.mean([np.max(np.abs(b.normal)) for b in ir.bundles])) if n_bundles > 0 else 0.0
    )

    return {
        "state_counts": sc,
        "n_observed_units": n_obs,
        "n_bundles": n_bundles,
        "n_sig_bundles": n_sig,
        "compression_ratio": compression_ratio,
        "effective_bundle_count": n_eff,
        "top1_energy_share": top1_share,
        "top4_energy_share": top4_share,
        "max_single_axis_align": max_axis_align,
        "mean_single_axis_align": mean_axis_align,
    }


def verify_generic_self_consistency(
    model: NDReLUMLP,
    ir_strict: StrictNDSemanticIRv2,
    X_id: np.ndarray,
    X_ood: np.ndarray,
) -> dict[str, Any]:
    """Verify whether model-IR algebraic self-consistency holds on the top extracted bundle."""
    if not ir_strict.bundles:
        return {"applicable": False}
    top_b = max(ir_strict.bundles, key=lambda b: float(np.linalg.norm(b.total_output_vector)))
    op_scale = GenericIREditOp(
        op_type="scale_bundle_output",
        bundle_id=top_b.bundle_id,
        delta_output_vec=np.array([0.8], dtype=np.float64),
    )
    op_shift = GenericIREditOp(
        op_type="shift_bundle",
        bundle_id=top_b.bundle_id,
        delta_offset=0.20,
    )
    results = {}
    for label, op in (("scale", op_scale), ("shift", op_shift)):
        f_id = freeze_generic_eib(ir_strict, op, X_id)
        f_ood = freeze_generic_eib(ir_strict, op, X_ood)
        edited = apply_generic_bundle_patch(model, ir_strict, op)
        results[label] = {
            "id": evaluate_generic_writeback(model, edited, f_id, "regression"),
            "ood": evaluate_generic_writeback(model, edited, f_ood, "regression"),
        }
    return {
        "applicable": True,
        "top_bundle_id": top_b.bundle_id,
        "top_bundle_member_count": len(top_b.members),
        "results": results,
    }
