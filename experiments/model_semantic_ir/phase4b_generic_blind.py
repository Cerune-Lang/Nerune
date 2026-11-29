"""Phase 4b: Task-agnostic Generic IR Edit DSL, Blind Discovery protocol,
and Intrinsic Semantic Complexity Scaling (k = 2, 4, 6; Additive vs AND/XOR).

Strictly separates:
  - Generic IR editing (depends ONLY on extracted IR bundle/region IDs, ZERO oracle data)
  - Blind discovery (receives ONLY raw weights + domain radius; ground truth unsealed post-hoc)
  - Compositional scaling (fixed input dim d=8, varying intrinsic semantic dim k=2,4,6)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from phase3_highdim import NDReLUMLP, canonicalize_nd_mlp
from phase4a_strict_ir import (
    StrictNDBoundaryPlane,
    StrictNDPlaneBundle,
    StrictNDSemanticIRv2,
    extract_strict_nd_ir_v2,
    unrounded_metric,
)
from writeback import _softmax


# ---------------------------------------------------------------------------
# 1. Task-Agnostic Generic IR Edit DSL (Zero Oracle Knowledge!)
# ---------------------------------------------------------------------------


@dataclass
class GenericIREditOp:
    """Task-agnostic edit operation referencing ONLY extracted IR bundle_id."""

    op_type: str  # "shift_bundle" | "scale_bundle_output"
    bundle_id: str
    delta_offset: float = 0.0
    delta_output_vec: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_type": self.op_type,
            "bundle_id": self.bundle_id,
            "delta_offset": float(self.delta_offset),
            "delta_output_vec": (
                self.delta_output_vec.tolist() if self.delta_output_vec is not None else None
            ),
        }


def _find_bundle(ir: StrictNDSemanticIRv2, bundle_id: str) -> StrictNDPlaneBundle:
    for b in ir.bundles:
        if b.bundle_id == bundle_id:
            return b
    raise KeyError(f"Bundle {bundle_id} not found in IR")


def evaluate_generic_edited_ir(
    ir: StrictNDSemanticIRv2, op: GenericIREditOp, X: np.ndarray
) -> np.ndarray:
    """Compute edited output prediction STRICTLY from IR + GenericIREditOp (zero oracle info)."""
    b = _find_bundle(ir, op.bundle_id)
    base = ir.evaluate_canonical_planes(X)
    if op.op_type == "shift_bundle":
        # Exact symbolic delta when shifting bundle b's offset by delta_offset:
        # sum_{m in b} m.output_vector * (ReLU(m.n.x + m.c + delta) - ReLU(m.n.x + m.c))
        delta = np.zeros_like(base)
        for m in b.members:
            old_act = np.maximum(0.0, X @ m.normal + m.offset)
            new_act = np.maximum(0.0, X @ m.normal + m.offset + op.delta_offset)
            delta += (new_act - old_act)[:, None] * m.output_vector[None, :]
        return base + delta
    if op.op_type == "scale_bundle_output":
        assert op.delta_output_vec is not None
        # Add delta_output_vec * ReLU(b.normal . x + b.offset)
        act = np.maximum(0.0, X @ b.normal + b.offset)
        return base + act[:, None] * op.delta_output_vec[None, :]
    raise ValueError(f"Unsupported generic op_type: {op.op_type}")


def generic_boundary_distance(
    ir: StrictNDSemanticIRv2, op: GenericIREditOp, X: np.ndarray
) -> np.ndarray:
    """Compute geometric margin distance strictly from the IR bundle's own normal & offset."""
    b = _find_bundle(ir, op.bundle_id)
    z = X @ b.normal + b.offset
    if op.op_type == "shift_bundle":
        return np.minimum(np.abs(z), np.abs(z + op.delta_offset))
    return np.abs(z)


def freeze_generic_eib(
    ir: StrictNDSemanticIRv2,
    op: GenericIREditOp,
    X_heldout: np.ndarray,
    margin_eps: float = 0.04,
    reg_effect_tol: float = 1e-3,
) -> dict[str, Any]:
    """Freeze (E, I, B) BEFORE write-back using ONLY IR + GenericIREditOp."""
    dists = generic_boundary_distance(ir, op, X_heldout)
    mask_B = dists < margin_eps
    orig_val = ir.evaluate_canonical_planes(X_heldout)
    edited_val = evaluate_generic_edited_ir(ir, op, X_heldout)

    if ir.task_kind == "classification":
        orig_cls = np.argmax(orig_val, axis=1)
        edited_cls = np.argmax(edited_val, axis=1)
        changed = edited_cls != orig_cls
        t_E = edited_cls
        t_I = orig_cls
    else:
        changed = np.max(np.abs(edited_val - orig_val), axis=1) > reg_effect_tol
        t_E = edited_val
        t_I = orig_val

    mask_E = (~mask_B) & changed
    mask_I = (~mask_B) & (~changed)
    return {
        "X_E": X_heldout[mask_E].copy(),
        "target_E": t_E[mask_E].copy(),
        "X_I": X_heldout[mask_I].copy(),
        "target_I": t_I[mask_I].copy(),
        "X_B": X_heldout[mask_B].copy(),
        "n_E": int(np.sum(mask_E)),
        "n_I": int(np.sum(mask_I)),
        "n_B": int(np.sum(mask_B)),
    }


def apply_generic_bundle_patch(
    model: NDReLUMLP, ir: StrictNDSemanticIRv2, op: GenericIREditOp
) -> NDReLUMLP:
    """Task-agnostic direct write-back via IR provenance ONLY."""
    b = _find_bundle(ir, op.bundle_id)
    edited = model.copy()
    if op.op_type == "shift_bundle":
        for m in b.members:
            edited.b1[m.raw_unit_index] += m.raw_weight_norm * op.delta_offset
    elif op.op_type == "scale_bundle_output":
        assert op.delta_output_vec is not None
        w = np.array([max(float(np.linalg.norm(m.output_vector)), 1e-12) for m in b.members])
        w = w / np.sum(w)
        for m, share in zip(b.members, w):
            edited.W2[:, m.raw_unit_index] += (op.delta_output_vec * float(share)) / m.raw_weight_norm
    else:
        raise ValueError(f"Unsupported op_type: {op.op_type}")
    return edited


def apply_generic_math_dead_alloc(
    model: NDReLUMLP, ir: StrictNDSemanticIRv2, op: GenericIREditOp
) -> tuple[NDReLUMLP | None, dict[str, Any]]:
    """Task-agnostic dead-unit allocation using ONLY mathematically_dead units & IR bundle geometry."""
    if ir.task_kind != "regression":
        return None, {"applicable": False, "reason": "regression_only"}
    dead = ir.state_indices("mathematically_dead")
    b = _find_bundle(ir, op.bundle_id)

    if op.op_type == "scale_bundle_output":
        assert op.delta_output_vec is not None
        if len(dead) < 1:
            return None, {"applicable": False, "reason": "insufficient_math_dead", "dead": len(dead)}
        edited = model.copy()
        d0 = dead[0]
        edited.W1[d0] = b.normal.copy()
        edited.b1[d0] = b.offset
        edited.W2[:, d0] = op.delta_output_vec.copy()
        return edited, {"applicable": True, "allocated": 1}

    if op.op_type == "shift_bundle":
        if len(dead) < 2:
            return None, {"applicable": False, "reason": "insufficient_math_dead", "dead": len(dead)}
        edited = model.copy()
        d0, d1 = dead[0], dead[1]
        edited.W1[d0] = b.normal.copy()
        edited.b1[d0] = b.offset + op.delta_offset
        edited.W2[:, d0] = b.total_output_vector.copy()
        edited.W1[d1] = b.normal.copy()
        edited.b1[d1] = b.offset
        edited.W2[:, d1] = -b.total_output_vector.copy()
        return edited, {"applicable": True, "allocated": 2}

    return None, {"applicable": False, "reason": "unsupported"}


def apply_generic_stage2_solver(
    model: NDReLUMLP,
    ir: StrictNDSemanticIRv2,
    op: GenericIREditOp,
    n_anchors: int = 3000,
    anchor_seed: int = 444444,
    margin_eps: float = 0.04,
    max_iter: int = 300,
) -> NDReLUMLP:
    """Leak-free generic Stage 2 solver driven STRICTLY by IR + GenericIREditOp."""
    canon = canonicalize_nd_mlp(model)
    theta0 = canon.flatten()
    h, d, d_out = canon.hidden_dim, canon.input_dim, canon.output_dim

    rng = np.random.default_rng(anchor_seed + d * 13)
    X_anchor = rng.uniform(-ir.domain_radius, ir.domain_radius, size=(n_anchors, d))
    dists = generic_boundary_distance(ir, op, X_anchor)
    in_margin = dists < margin_eps
    orig_v = ir.evaluate_canonical_planes(X_anchor)
    edit_v = evaluate_generic_edited_ir(ir, op, X_anchor)

    if ir.task_kind == "classification":
        o_cls = np.argmax(orig_v, axis=1)
        e_cls = np.argmax(edit_v, axis=1)
        mE = (~in_margin) & (e_cls != o_cls)
        mI = (~in_margin) & (e_cls == o_cls)
        X_aE, Y_aE = X_anchor[mE], np.eye(d_out, dtype=np.float64)[e_cls[mE]]
        X_aI, Y_aI = X_anchor[mI], np.eye(d_out, dtype=np.float64)[o_cls[mI]]
        lam_E, lam_I, lam_norm, lam_reg = 15.0, 30.0, 0.05, 1e-2
    else:
        chg = np.max(np.abs(edit_v - orig_v), axis=1) > 1e-3
        mE = (~in_margin) & chg
        mI = (~in_margin) & (~chg)
        X_aE, Y_aE = X_anchor[mE], edit_v[mE]
        X_aI, Y_aI = X_anchor[mI], orig_v[mI]
        lam_E, lam_I, lam_norm, lam_reg = 30.0, 50.0, 0.0, 1e-4

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        m = NDReLUMLP.unflatten(theta, h, d, d_out)
        loss = 0.0
        dW1, db1 = np.zeros_like(m.W1), np.zeros_like(m.b1)
        dW2, db2 = np.zeros_like(m.W2), np.zeros_like(m.b2)
        for X_b, Y_b, lam in ((X_aE, Y_aE, lam_E), (X_aI, Y_aI, lam_I)):
            if X_b.shape[0] == 0:
                continue
            pre = X_b @ m.W1.T + m.b1[None, :]
            act = np.maximum(0.0, pre)
            y = act @ m.W2.T + m.b2[None, :]
            if ir.task_kind == "classification":
                probs = _softmax(y)
                loss += lam * float(
                    -np.mean(np.sum(Y_b * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
                ) + 0.5 * lam_norm * float(np.mean(np.sum(y**2, axis=1)))
                dy = (lam / X_b.shape[0]) * (probs - Y_b) + (lam_norm / X_b.shape[0]) * y
            else:
                diff = y - Y_b
                loss += 0.5 * lam * float(np.mean(diff**2))
                dy = (lam / X_b.shape[0]) * diff
            dW2 += dy.T @ act
            db2 += np.sum(dy, axis=0)
            dpre = (dy @ m.W2) * (pre > 0.0)
            dW1 += dpre.T @ X_b
            db1 += np.sum(dpre, axis=0)
        delta = theta - theta0
        loss += 0.5 * lam_reg * float(np.sum(delta**2))
        grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()]) + lam_reg * delta
        return loss, grad

    t_cur = theta0.copy()
    m_a, v_a = np.zeros_like(t_cur), np.zeros_like(t_cur)
    for step in range(1, 121):
        _, g = obj_and_grad(t_cur)
        m_a = 0.9 * m_a + 0.1 * g
        v_a = 0.999 * v_a + 0.001 * (g * g)
        t_cur -= 0.02 * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)

    res = minimize(obj_and_grad, t_cur, method="L-BFGS-B", jac=True, options={"maxiter": max_iter, "ftol": 1e-12})
    return NDReLUMLP.unflatten(res.x, h, d, d_out)


def evaluate_generic_writeback(
    orig_model: NDReLUMLP,
    edited_model: NDReLUMLP,
    frozen: dict[str, Any],
    task_kind: str,
) -> dict[str, Any]:
    non_empty = (frozen["n_E"] > 0) and (frozen["n_I"] > 0)
    if task_kind == "classification":
        eff = (
            float(np.mean(edited_model.predict_class(frozen["X_E"]) == frozen["target_E"]))
            if frozen["n_E"] > 0
            else 0.0
        )
        loc = (
            float(
                np.mean(
                    edited_model.predict_class(frozen["X_I"])
                    == orig_model.predict_class(frozen["X_I"])
                )
            )
            if frozen["n_I"] > 0
            else 0.0
        )
        return {
            "passed": bool(non_empty and eff >= 0.95 and loc >= 0.95),
            "efficacy_E": eff,
            "locality_I": loc,
            "n_E": int(frozen["n_E"]),
            "n_I": int(frozen["n_I"]),
            "n_B": int(frozen["n_B"]),
        }
    mae_e = (
        float(np.mean(np.abs(edited_model.forward(frozen["X_E"]) - frozen["target_E"])))
        if frozen["n_E"] > 0
        else float("inf")
    )
    mae_i = (
        float(
            np.mean(
                np.abs(edited_model.forward(frozen["X_I"]) - orig_model.forward(frozen["X_I"]))
            )
        )
        if frozen["n_I"] > 0
        else float("inf")
    )
    return {
        "passed": bool(non_empty and mae_e <= 0.05 and mae_i <= 0.05),
        "mae_E": unrounded_metric(mae_e, 0.05),
        "mae_I": unrounded_metric(mae_i, 0.05),
        "n_E": int(frozen["n_E"]),
        "n_I": int(frozen["n_I"]),
        "n_B": int(frozen["n_B"]),
    }


# ---------------------------------------------------------------------------
# 2. General-d Two-Layer ReLU MLP (for Interacting AND/XOR Tasks in d=4, 8)
# ---------------------------------------------------------------------------


@dataclass
class NDTwoLayerReLUMLP:
    """General-d two-hidden-layer ReLU MLP: y = W3 @ ReLU(W2 @ ReLU(W1 @ x + b1) + b2) + b3."""

    W1: np.ndarray  # (H1, d)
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
    def input_dim(self) -> int:
        return int(self.W1.shape[1])

    @property
    def h1(self) -> int:
        return int(self.W1.shape[0])

    @property
    def h2(self) -> int:
        return int(self.W2.shape[0])

    @property
    def output_dim(self) -> int:
        return int(self.W3.shape[0])

    def copy(self) -> NDTwoLayerReLUMLP:
        return NDTwoLayerReLUMLP(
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
        cls, vec: np.ndarray, d_in: int, h1: int, h2: int, d_out: int
    ) -> NDTwoLayerReLUMLP:
        idx = 0
        W1 = vec[idx : idx + h1 * d_in].reshape(h1, d_in)
        idx += h1 * d_in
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


def train_nd_two_layer_reg(
    oracle_fn: Any,
    d: int,
    h1: int,
    h2: int,
    seed: int,
    n_train: int = 4000,
    max_iter: int = 450,
) -> tuple[NDTwoLayerReLUMLP, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    X_tr = rng.uniform(-1.0, 1.0, size=(n_train, d))
    Y_tr = oracle_fn(X_tr)
    if Y_tr.ndim == 1:
        Y_tr = Y_tr[:, None]
    d_out = Y_tr.shape[1]
    l2_reg = 2e-5

    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(h1, d))
    b1 = rng.uniform(-0.2, 0.2, size=(h1,))
    W2 = rng.normal(0.0, np.sqrt(2.0 / h1), size=(h2, h1))
    b2 = rng.uniform(-0.2, 0.2, size=(h2,))
    W3 = rng.normal(0.0, np.sqrt(2.0 / h2), size=(d_out, h2))
    b3 = np.zeros(d_out, dtype=np.float64)

    def lg(vec: np.ndarray) -> tuple[float, np.ndarray]:
        m = NDTwoLayerReLUMLP.unflatten(vec, d, h1, h2, d_out)
        z1, a1, z2, a2, y = m.forward_details(X_tr)
        diff = y - Y_tr
        loss = 0.5 * float(np.mean(diff**2)) + 0.5 * l2_reg * float(
            np.sum(m.W1**2) + np.sum(m.W2**2) + np.sum(m.W3**2)
        )
        dy = diff / n_train
        dW3 = dy.T @ a2 + l2_reg * m.W3
        db3 = np.sum(dy, axis=0)
        dz2 = (dy @ m.W3) * (z2 > 0.0)
        dW2 = dz2.T @ a1 + l2_reg * m.W2
        db2 = np.sum(dz2, axis=0)
        dz1 = (dz2 @ m.W2) * (z1 > 0.0)
        dW1 = dz1.T @ X_tr + l2_reg * m.W1
        db1 = np.sum(dz1, axis=0)
        return loss, np.concatenate(
            [dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel(), dW3.ravel(), db3.ravel()]
        )

    theta = NDTwoLayerReLUMLP(W1, b1, W2, b2, W3, b3).flatten()
    m_a, v_a = np.zeros_like(theta), np.zeros_like(theta)
    for step in range(1, 251):
        _, g = lg(theta)
        m_a = 0.9 * m_a + 0.1 * g
        v_a = 0.999 * v_a + 0.001 * (g * g)
        theta -= 0.03 * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)

    res = minimize(lg, theta, method="L-BFGS-B", jac=True, options={"maxiter": max_iter, "ftol": 1e-11})
    m = NDTwoLayerReLUMLP.unflatten(res.x, d, h1, h2, d_out)
    tr_mae = float(np.mean(np.abs(m.forward(X_tr) - Y_tr)))
    return m, {"seed": seed, "d": d, "h1": h1, "h2": h2, "train_mae": tr_mae}


def probe_two_layer_region_coverage(
    model: NDTwoLayerReLUMLP,
    X_eval: np.ndarray,
    probe_samples: int = 4096,
    probe_seed: int = 555555,
) -> dict[str, Any]:
    """Build probe region table for general-d 2-layer MLP and measure unknown_region_rate."""
    rng = np.random.default_rng(probe_seed)
    X_probe = rng.uniform(-1.0, 1.0, size=(probe_samples, model.input_dim))
    z1_p, _, z2_p, _, _ = model.forward_details(X_probe)
    m1_p = z1_p > 0.0
    m2_p = z2_p > 0.0

    region_table: dict[tuple[bytes, bytes], tuple[np.ndarray, np.ndarray]] = {}
    for idx in range(X_probe.shape[0]):
        key = (m1_p[idx].tobytes(), m2_p[idx].tobytes())
        if key not in region_table:
            d1 = m1_p[idx].astype(np.float64)
            d2 = m2_p[idx].astype(np.float64)
            M21 = model.W2 * d1[None, :]
            A_r = (model.W3 * d2[None, :]) @ M21 @ model.W1
            b_r = (model.W3 * d2[None, :]) @ (M21 @ model.b1 + model.b2) + model.b3
            region_table[key] = (A_r, b_r)

    z1_e, _, z2_e, _, y_e = model.forward_details(X_eval)
    m1_e = z1_e > 0.0
    m2_e = z2_e > 0.0
    hits = 0
    max_hit_err = 0.0
    for idx in range(X_eval.shape[0]):
        key = (m1_e[idx].tobytes(), m2_e[idx].tobytes())
        entry = region_table.get(key)
        if entry is not None:
            hits += 1
            A_r, b_r = entry
            err = float(np.max(np.abs((A_r @ X_eval[idx] + b_r) - y_e[idx])))
            if err > max_hit_err:
                max_hit_err = err
    misses = X_eval.shape[0] - hits
    return {
        "num_probe_observed_regions": len(region_table),
        "hit_count": hits,
        "unknown_region_count": misses,
        "unknown_region_rate": float(misses / X_eval.shape[0]),
        "max_hit_err": unrounded_metric(max_hit_err, 1e-6),
    }


def blind_discover_rules_1layer(
    model: NDReLUMLP,
    task_kind: str,
    domain_radius: float = 1.0,
    min_sig_output_norm: float = 0.25,
) -> dict[str, Any]:
    """Blindly discover semantic rules from raw weights ONLY (ZERO oracle inputs).

    Returns discovered bundles, their estimated equations, and selects the top
    significant bundle for a blind bidirectional falsification edit.
    """
    ir = extract_strict_nd_ir_v2(model, task_kind, domain_radius=domain_radius)
    sig_bundles = [
        b
        for b in ir.bundles
        if float(np.linalg.norm(b.total_output_vector)) >= min_sig_output_norm
        and any(m.state == "observed_boundary" for m in b.members)
    ]
    sig_bundles.sort(key=lambda b: -float(np.linalg.norm(b.total_output_vector)))

    discovered_rules = [
        {
            "bundle_id": b.bundle_id,
            "normal": b.normal.tolist(),
            "offset": float(b.offset),
            "output_vector": b.total_output_vector.tolist(),
            "output_norm": float(np.linalg.norm(b.total_output_vector)),
            "member_count": len(b.members),
            "max_cos_spread": float(b.max_cos_spread),
            "max_offset_spread": float(b.max_offset_spread),
        }
        for b in sig_bundles
    ]
    return {
        "ir": ir,
        "discovered_count": len(discovered_rules),
        "discovered_rules": discovered_rules,
        "top_bundle_id": discovered_rules[0]["bundle_id"] if discovered_rules else None,
    }


def score_blind_discovery_against_sealed_truth(
    discovered_rules: list[dict[str, Any]],
    true_normals: list[np.ndarray],
    true_offsets: list[float],
    cos_tol: float = 0.98,
    offset_tol: float = 0.08,
) -> dict[str, Any]:
    """Post-hoc unsealing audit: score blind-discovered rules against hidden ground truth."""
    matched_true: set[int] = set()
    matched_disc: set[int] = set()
    match_details: list[dict[str, Any]] = []

    for d_idx, dr in enumerate(discovered_rules):
        dn = np.asarray(dr["normal"], dtype=np.float64)
        do = float(dr["offset"])
        best_t = -1
        best_cos = -1.0
        best_off_err = float("inf")
        for t_idx, (tn, to) in enumerate(zip(true_normals, true_offsets)):
            if t_idx in matched_true:
                continue
            cos = float(np.dot(dn, tn))
            off_err = abs(do - to)
            if cos >= cos_tol and off_err <= offset_tol and cos > best_cos:
                best_cos = cos
                best_off_err = off_err
                best_t = t_idx
        if best_t >= 0:
            matched_true.add(best_t)
            matched_disc.add(d_idx)
            match_details.append(
                {
                    "discovered_bundle": dr["bundle_id"],
                    "true_rule_index": best_t,
                    "cos": best_cos,
                    "offset_err": best_off_err,
                }
            )

    n_true = len(true_normals)
    n_disc = len(discovered_rules)
    tp = len(matched_true)
    precision = float(tp / n_disc) if n_disc > 0 else 0.0
    recall = float(tp / n_true) if n_true > 0 else 0.0
    false_discoveries = n_disc - tp
    missed_truths = n_true - tp
    return {
        "n_true_rules": n_true,
        "n_discovered_rules": n_disc,
        "true_positives": tp,
        "false_discoveries": false_discoveries,
        "missed_truths": missed_truths,
        "precision": precision,
        "recall": recall,
        "matches": match_details,
    }
