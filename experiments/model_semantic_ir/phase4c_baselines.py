"""Phase 4c (Issue #1 RQ5): External baselines and fine-tuning/retraining comparison.

Provides fair, leak-free implementations of:
  1. FT_target_only: Adam fine-tuning on edit-region samples only (no replay).
  2. FT_with_replay: Adam fine-tuning with replay buffer on invariant-region samples.
  3. Full_retrain: Scratch retraining (Adam + L-BFGS-B) on updated target dataset.
  4. BlackBox_residual: Opaque black-box additive residual MLP f(x) = M0(x) + r_phi(x).
  5. IR Direct / Stage 1.5 and IR Stage 2 (reusing Phase 3/4a strict implementations).

Every method returns wall-clock runtime (ms), exact gradient evaluation count,
parameter L2 drift (when editing M0 in place), and extra inference parameters.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from phase3_highdim import (
    NDEditSpec,
    NDReLUMLP,
    apply_nd_bundle_stage1,
    apply_nd_dead_unit_alloc,
    apply_nd_mc_solver,
    extract_nd_semantic_ir,
)
from phase4a_strict_ir import extract_strict_nd_ir_v2
from writeback import _softmax


@dataclass
class BlackBoxResidualModel:
    """Black-box surrogate wrapper: y(x) = base_model(x) + residual_mlp(x)."""

    base_model: NDReLUMLP
    residual_mlp: NDReLUMLP

    def forward(self, X: np.ndarray) -> np.ndarray:
        return self.base_model.forward(X) + self.residual_mlp.forward(X)

    def predict_class(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(X), axis=1)


def _sample_method_data(
    ir: Any,
    edit: NDEditSpec,
    d: int,
    n_pool: int = 3000,
    seed: int = 555001,
    margin_eps: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample training/replay data strictly disjoint from held-out evaluation sets."""
    rng = np.random.default_rng(seed + d * 31)
    X_pool = rng.uniform(-1.0, 1.0, size=(n_pool, d))
    in_m = edit.boundary_distance(X_pool) < margin_eps
    if edit.task_kind == "classification":
        orig_cls = ir.predict_class(X_pool)
        edit_cls = edit.predict_edited_output(ir, X_pool)
        mE = (~in_m) & (edit_cls != orig_cls)
        mI = (~in_m) & (edit_cls == orig_cls)
        d_out = 4
        return (
            X_pool[mE],
            np.eye(d_out, dtype=np.float64)[edit_cls[mE]],
            X_pool[mI],
            np.eye(d_out, dtype=np.float64)[orig_cls[mI]],
        )
    orig_v = ir.evaluate(X_pool)
    edit_v = edit.predict_edited_output(ir, X_pool)
    chg = np.abs(edit_v[:, 0] - orig_v[:, 0]) > 1e-3
    mE = (~in_m) & chg
    mI = (~in_m) & (~chg)
    return X_pool[mE], edit_v[mE], X_pool[mI], orig_v[mI]


def _grad_step_batch(
    m: NDReLUMLP, X: np.ndarray, Y: np.ndarray, task_kind: str
) -> tuple[float, np.ndarray]:
    pre = X @ m.W1.T + m.b1[None, :]
    act = np.maximum(0.0, pre)
    y = act @ m.W2.T + m.b2[None, :]
    n = X.shape[0]
    if task_kind == "classification":
        probs = _softmax(y)
        loss = -float(np.mean(np.sum(Y * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)))
        dy = (probs - Y) / n
    else:
        diff = y - Y
        loss = 0.5 * float(np.mean(diff**2))
        dy = diff / n
    dW2 = dy.T @ act
    db2 = np.sum(dy, axis=0)
    dpre = (dy @ m.W2) * (pre > 0.0)
    dW1 = dpre.T @ X
    db1 = np.sum(dpre, axis=0)
    return loss, np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])


def run_finetune_baseline(
    model: NDReLUMLP,
    ir: Any,
    edit: NDEditSpec,
    use_replay: bool,
    steps: int = 250,
    lr: float = 0.015,
    data_seed: int = 555001,
) -> tuple[NDReLUMLP, dict[str, Any]]:
    """Standard Adam fine-tuning (target-only or with replay buffer)."""
    t0 = time.perf_counter()
    d = model.input_dim
    h = model.hidden_dim
    d_out = model.output_dim
    X_E, Y_E, X_I, Y_I = _sample_method_data(ir, edit, d=d, seed=data_seed)

    theta0 = model.flatten()
    theta = theta0.copy()
    m_a, v_a = np.zeros_like(theta), np.zeros_like(theta)
    grad_evals = 0

    for step in range(1, steps + 1):
        m_cur = NDReLUMLP.unflatten(theta, h, d, d_out)
        _, g_e = _grad_step_batch(m_cur, X_E, Y_E, edit.task_kind)
        grad_evals += 1
        if use_replay and X_I.shape[0] > 0:
            _, g_i = _grad_step_batch(m_cur, X_I, Y_I, edit.task_kind)
            grad_evals += 1
            g = g_e + 1.5 * g_i
        else:
            g = g_e
        m_a = 0.9 * m_a + 0.1 * g
        v_a = 0.999 * v_a + 0.001 * (g * g)
        theta -= lr * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    edited = NDReLUMLP.unflatten(theta, h, d, d_out)
    return edited, {
        "method": "ft_with_replay" if use_replay else "ft_target_only",
        "elapsed_ms": elapsed_ms,
        "grad_evals": grad_evals,
        "param_l2_change": float(np.linalg.norm(theta - theta0)),
        "extra_params": 0,
    }


def run_full_retrain_baseline(
    model: NDReLUMLP,
    ir: Any,
    edit: NDEditSpec,
    retrain_seed: int = 777001,
    data_seed: int = 555001,
) -> tuple[NDReLUMLP, dict[str, Any]]:
    """Scratch retraining on the combined updated dataset (Adam warm-up + L-BFGS-B)."""
    t0 = time.perf_counter()
    d = model.input_dim
    h = model.hidden_dim
    d_out = model.output_dim
    X_E, Y_E, X_I, Y_I = _sample_method_data(ir, edit, d=d, seed=data_seed)
    X_all = np.vstack([X_E, X_I])
    Y_all = np.vstack([Y_E, Y_I])
    l2_reg = 2e-4 if edit.task_kind == "classification" else 2e-5

    rng = np.random.default_rng(retrain_seed + d)
    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(h, d))
    b1 = rng.uniform(-0.25, 0.25, size=(h,))
    W2 = rng.normal(0.0, np.sqrt(2.0 / h), size=(d_out, h))
    b2 = np.zeros(d_out, dtype=np.float64)
    theta = NDReLUMLP(W1, b1, W2, b2).flatten()

    grad_evals = 0

    def lg(vec: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal grad_evals
        grad_evals += 1
        m_cur = NDReLUMLP.unflatten(vec, h, d, d_out)
        loss, g = _grad_step_batch(m_cur, X_all, Y_all, edit.task_kind)
        reg = 0.5 * l2_reg * float(np.sum(m_cur.W1**2) + np.sum(m_cur.W2**2))
        g_reg = np.concatenate(
            [
                (l2_reg * m_cur.W1).ravel(),
                np.zeros(h, dtype=np.float64),
                (l2_reg * m_cur.W2).ravel(),
                np.zeros(d_out, dtype=np.float64),
            ]
        )
        return loss + reg, g + g_reg

    m_a, v_a = np.zeros_like(theta), np.zeros_like(theta)
    for step in range(1, 201):
        _, g = lg(theta)
        m_a = 0.9 * m_a + 0.1 * g
        v_a = 0.999 * v_a + 0.001 * (g * g)
        theta -= 0.03 * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)

    res = minimize(lg, theta, method="L-BFGS-B", jac=True, options={"maxiter": 350, "ftol": 1e-11})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    retrained = NDReLUMLP.unflatten(res.x, h, d, d_out)
    return retrained, {
        "method": "full_retrain",
        "elapsed_ms": elapsed_ms,
        "grad_evals": grad_evals,
        "param_l2_change": float(np.linalg.norm(res.x - model.flatten())),
        "extra_params": 0,
    }


def run_blackbox_residual_baseline(
    model: NDReLUMLP,
    ir: Any,
    edit: NDEditSpec,
    adapter_hidden: int = 8,
    adapter_seed: int = 888001,
    data_seed: int = 555001,
) -> tuple[BlackBoxResidualModel, dict[str, Any]]:
    """Train a separate opaque additive residual MLP r_phi(x) leaving M0 weights untouched."""
    t0 = time.perf_counter()
    d = model.input_dim
    d_out = model.output_dim
    X_E, Y_E, X_I, Y_I = _sample_method_data(ir, edit, d=d, seed=data_seed)
    base_E = model.forward(X_E)
    base_I = model.forward(X_I)

    rng = np.random.default_rng(adapter_seed + d)
    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(adapter_hidden, d))
    b1 = rng.uniform(-0.2, 0.2, size=(adapter_hidden,))
    W2 = np.zeros((d_out, adapter_hidden), dtype=np.float64)
    b2 = np.zeros(d_out, dtype=np.float64)
    theta = NDReLUMLP(W1, b1, W2, b2).flatten()
    l2_reg = 1e-3 if edit.task_kind == "classification" else 1e-4
    grad_evals = 0

    def lg(vec: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal grad_evals
        grad_evals += 1
        r = NDReLUMLP.unflatten(vec, adapter_hidden, d, d_out)
        loss = 0.0
        dW1, db1 = np.zeros_like(r.W1), np.zeros_like(r.b1)
        dW2, db2 = np.zeros_like(r.W2), np.zeros_like(r.b2)
        for X_b, Y_b, base_b, lam in ((X_E, Y_E, base_E, 15.0), (X_I, Y_I, base_I, 30.0)):
            if X_b.shape[0] == 0:
                continue
            pre = X_b @ r.W1.T + r.b1[None, :]
            act = np.maximum(0.0, pre)
            y = base_b + (act @ r.W2.T + r.b2[None, :])
            if edit.task_kind == "classification":
                probs = _softmax(y)
                loss += lam * float(
                    -np.mean(np.sum(Y_b * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
                )
                dy = (lam / X_b.shape[0]) * (probs - Y_b)
            else:
                diff = y - Y_b
                loss += 0.5 * lam * float(np.mean(diff**2))
                dy = (lam / X_b.shape[0]) * diff
            dW2 += dy.T @ act
            db2 += np.sum(dy, axis=0)
            dpre = (dy @ r.W2) * (pre > 0.0)
            dW1 += dpre.T @ X_b
            db1 += np.sum(dpre, axis=0)
        loss += 0.5 * l2_reg * float(np.sum(vec**2))
        grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()]) + l2_reg * vec
        return loss, grad

    m_a, v_a = np.zeros_like(theta), np.zeros_like(theta)
    for step in range(1, 121):
        _, g = lg(theta)
        m_a = 0.9 * m_a + 0.1 * g
        v_a = 0.999 * v_a + 0.001 * (g * g)
        theta -= 0.02 * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)

    res = minimize(lg, theta, method="L-BFGS-B", jac=True, options={"maxiter": 250, "ftol": 1e-11})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    adapter = NDReLUMLP.unflatten(res.x, adapter_hidden, d, d_out)
    return BlackBoxResidualModel(model.copy(), adapter), {
        "method": "blackbox_residual",
        "elapsed_ms": elapsed_ms,
        "grad_evals": grad_evals,
        "param_l2_change": 0.0,  # M0 untouched; cost paid via extra inference params
        "extra_params": int(res.x.size),
    }


def run_ir_direct_or_stage15(
    model: NDReLUMLP,
    ir: Any,
    edit: NDEditSpec,
) -> tuple[NDReLUMLP, dict[str, Any]]:
    """Timed Model Semantic IR direct hybrid (regression) or Stage 1.5 readout-only (classification)."""
    t0 = time.perf_counter()
    if edit.task_kind == "regression":
        ir_strict = extract_strict_nd_ir_v2(model, "regression")
        m1, d1 = apply_nd_bundle_stage1(model, ir, edit)
        if not d1["conflict_predicted"]:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return m1, {
                "method": "ir_direct_bundle",
                "elapsed_ms": elapsed_ms,
                "grad_evals": 0,
                "param_l2_change": float(np.linalg.norm(m1.flatten() - model.flatten())),
                "extra_params": 0,
            }
        ir_copy = extract_nd_semantic_ir(model, "regression")
        ir_copy.provably_dead_indices = ir_strict.state_indices("mathematically_dead")
        md, _ = apply_nd_dead_unit_alloc(model, ir_copy, edit)
        if md is not None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return md, {
                "method": "ir_direct_math_dead",
                "elapsed_ms": elapsed_ms,
                "grad_evals": 0,
                "param_l2_change": float(np.linalg.norm(md.flatten() - model.flatten())),
                "extra_params": 0,
            }
        m2, d2 = apply_nd_mc_solver(model, ir, edit, head_only=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return m2, {
            "method": "ir_hybrid_stage2_fallback",
            "elapsed_ms": elapsed_ms,
            "grad_evals": -1,
            "param_l2_change": float(d2["param_l2_change"]),
            "extra_params": 0,
        }

    m15, d15 = apply_nd_mc_solver(model, ir, edit, head_only=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return m15, {
        "method": "ir_stage1_5_readout",
        "elapsed_ms": elapsed_ms,
        "grad_evals": -1,
        "param_l2_change": float(d15["param_l2_change"]),
        "extra_params": 0,
    }


def run_ir_stage2_timed(
    model: NDReLUMLP, ir: Any, edit: NDEditSpec
) -> tuple[NDReLUMLP, dict[str, Any]]:
    t0 = time.perf_counter()
    m2, d2 = apply_nd_mc_solver(model, ir, edit, head_only=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return m2, {
        "method": "ir_stage2_full",
        "elapsed_ms": elapsed_ms,
        "grad_evals": -1,
        "param_l2_change": float(d2["param_l2_change"]),
        "extra_params": 0,
    }
