"""Task A (2D Piecewise Classification), Task B (2D Piecewise Linear Regression),
model training, semantic edit specifications, and pre-edit held-out set freezing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

from ir_core import ModelSemanticIR, ReLUMLP


# ---------------------------------------------------------------------------
# Task A: 2D Piecewise Region Classification (4 classes: LEFT, CENTER, RIGHT, TOP)
# ---------------------------------------------------------------------------


def make_task_a_handcrafted() -> ReLUMLP:
    """Exact 1-hidden-layer ReLU MLP for Task A.

    Classes:
      0 (LEFT):   4.0 * ReLU(-x1 - 0.30)
      1 (CENTER): 0.20 (constant baseline)
      2 (RIGHT):  4.0 * ReLU( x1 - 0.30)
      3 (TOP):    4.0 * ReLU( x2 - 0.35)
    """
    W1 = np.array(
        [
            [-1.0, 0.0],  # u0: -x1 - 0.30 > 0  => x1 < -0.30 (beats CENTER at x1 < -0.35)
            [1.0, 0.0],   # u1:  x1 - 0.30 > 0  => x1 >  0.30 (beats CENTER at x1 >  0.35)
            [0.0, 1.0],   # u2:  x2 - 0.35 > 0  => x2 >  0.35 (beats CENTER at x2 >  0.40)
        ],
        dtype=np.float64,
    )
    b1 = np.array([-0.30, -0.30, -0.35], dtype=np.float64)
    W2 = np.array(
        [
            [4.0, 0.0, 0.0],  # class 0: LEFT
            [0.0, 0.0, 0.0],  # class 1: CENTER
            [0.0, 4.0, 0.0],  # class 2: RIGHT
            [0.0, 0.0, 4.0],  # class 3: TOP
        ],
        dtype=np.float64,
    )
    b2 = np.array([0.0, 0.20, 0.0, 0.0], dtype=np.float64)
    return ReLUMLP(W1=W1, b1=b1, W2=W2, b2=b2)


def task_a_oracle_labels(X: np.ndarray) -> np.ndarray:
    return make_task_a_handcrafted().predict_class(X)


# ---------------------------------------------------------------------------
# Task B: 2D Piecewise Linear Regression (6 convex linear regions)
# ---------------------------------------------------------------------------


def make_task_b_handcrafted() -> ReLUMLP:
    """Exact 1-hidden-layer ReLU MLP for Task B.

    y(x) = 0.25 + 1.5 * ReLU(x1 - 0.20) - 1.2 * ReLU(-x1 - 0.30) + 1.0 * ReLU(x2 - 0.15)
    """
    W1 = np.array(
        [
            [1.0, 0.0],   # P_right: x1 > 0.20
            [-1.0, 0.0],  # P_left:  x1 < -0.30
            [0.0, 1.0],   # P_top:   x2 > 0.15
        ],
        dtype=np.float64,
    )
    b1 = np.array([-0.20, -0.30, -0.15], dtype=np.float64)
    W2 = np.array([[1.5, -1.2, 1.0]], dtype=np.float64)
    b2 = np.array([0.25], dtype=np.float64)
    return ReLUMLP(W1=W1, b1=b1, W2=W2, b2=b2)


def task_b_oracle_values(X: np.ndarray) -> np.ndarray:
    return make_task_b_handcrafted().forward(X)


# ---------------------------------------------------------------------------
# Deterministic Gradient-Based Training (L-BFGS-B + Adam warm start)
# ---------------------------------------------------------------------------


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def train_classification_mlp(
    hidden_dim: int,
    seed: int,
    n_train: int = 2400,
    l2_reg: float = 1e-4,
    max_iter: int = 500,
) -> tuple[ReLUMLP, dict[str, Any]]:
    """Train a 1-hidden-layer ReLU MLP on Task A using Adam warm-up + L-BFGS-B."""
    rng = np.random.default_rng(seed)
    X_train = rng.uniform(-1.0, 1.0, size=(n_train, 2))
    y_train = task_a_oracle_labels(X_train)
    n_classes = 4
    Y_onehot = np.eye(n_classes, dtype=np.float64)[y_train]

    # He initialization
    W1 = rng.normal(0.0, np.sqrt(2.0 / 2.0), size=(hidden_dim, 2))
    b1 = rng.uniform(-0.3, 0.3, size=(hidden_dim,))
    W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(n_classes, hidden_dim))
    b2 = np.zeros(n_classes, dtype=np.float64)

    def loss_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        m = ReLUMLP.unflatten(vec, hidden_dim, 2, n_classes)
        pre = X_train @ m.W1.T + m.b1[None, :]
        h = np.maximum(0.0, pre)
        logits = h @ m.W2.T + m.b2[None, :]
        probs = _softmax(logits)

        ce = -np.mean(np.sum(Y_onehot * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
        reg = 0.5 * l2_reg * float(np.sum(m.W1**2) + np.sum(m.W2**2))
        loss = float(ce + reg)

        dlogits = (probs - Y_onehot) / n_train
        dW2 = dlogits.T @ h + l2_reg * m.W2
        db2 = np.sum(dlogits, axis=0)
        dh = dlogits @ m.W2
        dpre = dh * (pre > 0.0)
        dW1 = dpre.T @ X_train + l2_reg * m.W1
        db1 = np.sum(dpre, axis=0)
        grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])
        return loss, grad

    # Brief Adam warm-start to escape symmetric saddle points
    theta = ReLUMLP(W1, b1, W2, b2).flatten()
    m_adam = np.zeros_like(theta)
    v_adam = np.zeros_like(theta)
    lr = 0.05
    for step in range(1, 251):
        _, g = loss_and_grad(theta)
        m_adam = 0.9 * m_adam + 0.1 * g
        v_adam = 0.999 * v_adam + 0.001 * (g * g)
        m_hat = m_adam / (1.0 - 0.9**step)
        v_hat = v_adam / (1.0 - 0.999**step)
        theta -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    res = minimize(
        loss_and_grad,
        theta,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-11},
    )
    model = ReLUMLP.unflatten(res.x, hidden_dim, 2, n_classes)
    train_acc = float(np.mean(model.predict_class(X_train) == y_train))
    meta = {
        "seed": seed,
        "hidden_dim": hidden_dim,
        "n_train": n_train,
        "l2_reg": l2_reg,
        "final_loss": round(float(res.fun), 6),
        "train_accuracy": round(train_acc, 6),
        "nit": int(res.nit),
    }
    return model, meta


def train_regression_mlp(
    hidden_dim: int,
    seed: int,
    n_train: int = 2400,
    l2_reg: float = 1e-5,
    max_iter: int = 600,
) -> tuple[ReLUMLP, dict[str, Any]]:
    """Train a 1-hidden-layer ReLU MLP on Task B using Adam warm-up + L-BFGS-B."""
    rng = np.random.default_rng(seed)
    X_train = rng.uniform(-1.0, 1.0, size=(n_train, 2))
    Y_train = task_b_oracle_values(X_train)

    W1 = rng.normal(0.0, np.sqrt(2.0 / 2.0), size=(hidden_dim, 2))
    b1 = rng.uniform(-0.3, 0.3, size=(hidden_dim,))
    W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(1, hidden_dim))
    b2 = np.zeros(1, dtype=np.float64)

    def loss_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        m = ReLUMLP.unflatten(vec, hidden_dim, 2, 1)
        pre = X_train @ m.W1.T + m.b1[None, :]
        h = np.maximum(0.0, pre)
        pred = h @ m.W2.T + m.b2[None, :]
        diff = pred - Y_train
        mse = 0.5 * float(np.mean(diff**2))
        reg = 0.5 * l2_reg * float(np.sum(m.W1**2) + np.sum(m.W2**2))
        loss = mse + reg

        dpred = diff / n_train
        dW2 = dpred.T @ h + l2_reg * m.W2
        db2 = np.sum(dpred, axis=0)
        dh = dpred @ m.W2
        dpre = dh * (pre > 0.0)
        dW1 = dpre.T @ X_train + l2_reg * m.W1
        db1 = np.sum(dpre, axis=0)
        grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])
        return loss, grad

    theta = ReLUMLP(W1, b1, W2, b2).flatten()
    m_adam = np.zeros_like(theta)
    v_adam = np.zeros_like(theta)
    lr = 0.04
    for step in range(1, 251):
        _, g = loss_and_grad(theta)
        m_adam = 0.9 * m_adam + 0.1 * g
        v_adam = 0.999 * v_adam + 0.001 * (g * g)
        m_hat = m_adam / (1.0 - 0.9**step)
        v_hat = v_adam / (1.0 - 0.999**step)
        theta -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    res = minimize(
        loss_and_grad,
        theta,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-12},
    )
    model = ReLUMLP.unflatten(res.x, hidden_dim, 2, 1)
    pred = model.forward(X_train)
    train_mae = float(np.mean(np.abs(pred - Y_train)))
    train_max_err = float(np.max(np.abs(pred - Y_train)))
    meta = {
        "seed": seed,
        "hidden_dim": hidden_dim,
        "n_train": n_train,
        "l2_reg": l2_reg,
        "final_loss": round(float(res.fun), 8),
        "train_mae": round(train_mae, 6),
        "train_max_err": round(train_max_err, 6),
        "nit": int(res.nit),
    }
    return model, meta


# ---------------------------------------------------------------------------
# Semantic Edit Specifications & Pre-Edit Frozen Held-Out Sets (E, I, B)
# ---------------------------------------------------------------------------


@dataclass
class SemanticEditSpec:
    """Declarative semantic edit expressed on the IR level (independent of raw neuron IDs)."""

    edit_id: str
    task_kind: str  # "classification" | "regression"
    op_type: str    # "shift_boundary" | "relabel_region" | "scale_slope"
    description: str
    params: dict[str, Any]
    # Predicts the edited IR output for any X using ONLY the extracted IR (never raw weights)
    predict_edited_output: Callable[[ModelSemanticIR, np.ndarray], np.ndarray]
    # Computes distance to the edit transition boundary for margin separation of B
    boundary_distance: Callable[[np.ndarray], np.ndarray]


@dataclass
class FrozenHeldOutSets:
    """Held-out evaluation sets frozen BEFORE weight write-back."""

    edit_id: str
    X_E: np.ndarray
    target_E: np.ndarray  # predicted new class (int) or new scalar value (float, shape (N, 1))
    orig_E: np.ndarray    # original IR prediction on E
    X_I: np.ndarray
    target_I: np.ndarray  # original IR prediction on I (expected unchanged)
    X_B: np.ndarray
    target_B: np.ndarray  # edited IR prediction on B (observed separately)
    orig_B: np.ndarray
    margin_eps: float

    def summary(self) -> dict[str, Any]:
        return {
            "edit_id": self.edit_id,
            "n_E": int(self.X_E.shape[0]),
            "n_I": int(self.X_I.shape[0]),
            "n_B": int(self.X_B.shape[0]),
            "margin_eps": self.margin_eps,
        }


def get_task_a_edits() -> list[SemanticEditSpec]:
    """Three semantic edits for Task A (2D Piecewise Region Classification)."""

    def pred_a1(ir: ModelSemanticIR, X: np.ndarray) -> np.ndarray:
        """Shift RIGHT boundary from x1=0.35 to x1=0.15 (expand RIGHT into CENTER)."""
        base_cls = ir.predict_class(X).copy()
        # Semantic rule: points currently CENTER with x1 > 0.15 and below TOP corner become RIGHT (2)
        in_new_right = (base_cls == 1) & (X[:, 0] > 0.15) & ((X[:, 0] - 0.10) > (X[:, 1] - 0.35))
        # Also corner points in TOP where shifted RIGHT (x1 - 0.10) now dominates TOP (x2 - 0.35)
        in_corner_flip = (base_cls == 3) & (X[:, 0] > 0.15) & ((X[:, 0] - 0.10) > (X[:, 1] - 0.35))
        edited = base_cls.copy()
        edited[in_new_right | in_corner_flip] = 2
        return edited

    def dist_a1(X: np.ndarray) -> np.ndarray:
        d_new = np.abs(X[:, 0] - 0.15)
        d_old = np.abs(X[:, 0] - 0.35)
        d_diag = np.abs((X[:, 0] - 0.10) - (X[:, 1] - 0.35)) / np.sqrt(2.0)
        d_top = np.abs(X[:, 1] - 0.40)
        return np.minimum(np.minimum(d_new, d_old), np.minimum(d_diag, d_top))

    def pred_a2(ir: ModelSemanticIR, X: np.ndarray) -> np.ndarray:
        """Shift LEFT boundary from x1=-0.35 to x1=-0.55 (shrink LEFT into CENTER)."""
        base_cls = ir.predict_class(X).copy()
        edited = base_cls.copy()
        in_shrunk_left = (base_cls == 0) & (X[:, 0] > -0.55)
        # If above TOP threshold x2 > 0.40, TOP wins; else CENTER wins
        edited[in_shrunk_left & (X[:, 1] <= 0.40)] = 1
        edited[in_shrunk_left & (X[:, 1] > 0.40)] = 3
        return edited

    def dist_a2(X: np.ndarray) -> np.ndarray:
        d_new = np.abs(X[:, 0] + 0.55)
        d_old = np.abs(X[:, 0] + 0.35)
        d_top = np.abs(X[:, 1] - 0.40)
        d_diag = np.abs((-X[:, 0] - 0.50) - (X[:, 1] - 0.35)) / np.sqrt(2.0)
        return np.minimum(np.minimum(d_new, d_old), np.minimum(d_top, d_diag))

    def pred_a3(ir: ModelSemanticIR, X: np.ndarray) -> np.ndarray:
        """Relabel TOP region (class 3) to LEFT (class 0); keep LEFT, CENTER, RIGHT unchanged."""
        base_cls = ir.predict_class(X).copy()
        edited = base_cls.copy()
        edited[base_cls == 3] = 0
        return edited

    def dist_a3(X: np.ndarray) -> np.ndarray:
        d_top = np.abs(X[:, 1] - 0.40)
        d_diag_r = np.abs((X[:, 0] - 0.30) - (X[:, 1] - 0.35)) / np.sqrt(2.0)
        d_diag_l = np.abs((-X[:, 0] - 0.30) - (X[:, 1] - 0.35)) / np.sqrt(2.0)
        return np.minimum(d_top, np.minimum(d_diag_r, d_diag_l))

    return [
        SemanticEditSpec(
            edit_id="A1_shift_right_boundary",
            task_kind="classification",
            op_type="shift_boundary",
            description="RIGHT境界を x1=0.35 から x1=0.15 へ移動する（RIGHTを左へ0.20拡大）",
            params={
                "target_normal": [1.0, 0.0],
                "old_hinge_offset": -0.30,
                "delta_offset": +0.20,
                "target_class": 2,
                "expected_invariant_classes": [0],
            },
            predict_edited_output=pred_a1,
            boundary_distance=dist_a1,
        ),
        SemanticEditSpec(
            edit_id="A2_shift_left_boundary",
            task_kind="classification",
            op_type="shift_boundary",
            description="LEFT境界を x1=-0.35 から x1=-0.55 へ移動する（LEFTを0.20縮小）",
            params={
                "target_normal": [-1.0, 0.0],
                "old_hinge_offset": -0.30,
                "delta_offset": -0.20,
                "target_class": 0,
                "expected_invariant_classes": [2],
            },
            predict_edited_output=pred_a2,
            boundary_distance=dist_a2,
        ),
        SemanticEditSpec(
            edit_id="A3_relabel_top_to_left",
            task_kind="classification",
            op_type="relabel_region",
            description="TOP領域（class 3）の出力クラスを LEFT（class 0）へ再割当てする",
            params={
                "source_class": 3,
                "target_class": 0,
                "target_normal": [0.0, 1.0],
                "old_hinge_offset": -0.35,
            },
            predict_edited_output=pred_a3,
            boundary_distance=dist_a3,
        ),
    ]


def get_task_b_edits() -> list[SemanticEditSpec]:
    """Three semantic edits for Task B (2D Piecewise Linear Regression)."""

    def pred_b1(ir: ModelSemanticIR, X: np.ndarray) -> np.ndarray:
        """Double right-hinge slope (+1.5 -> +3.0) for x1 > 0.20."""
        base = ir.evaluate(X)
        delta = 1.5 * np.maximum(0.0, X[:, 0] - 0.20)[:, None]
        return base + delta

    def dist_b1(X: np.ndarray) -> np.ndarray:
        return np.abs(X[:, 0] - 0.20)

    def pred_b2(ir: ModelSemanticIR, X: np.ndarray) -> np.ndarray:
        """Shift top hinge from x2=0.15 down to x2=-0.15 (keeping slope +1.0)."""
        base = ir.evaluate(X)
        delta = 1.0 * (
            np.maximum(0.0, X[:, 1] + 0.15) - np.maximum(0.0, X[:, 1] - 0.15)
        )[:, None]
        return base + delta

    def dist_b2(X: np.ndarray) -> np.ndarray:
        return np.minimum(np.abs(X[:, 1] + 0.15), np.abs(X[:, 1] - 0.15))

    def pred_b3(ir: ModelSemanticIR, X: np.ndarray) -> np.ndarray:
        """Flip left-hinge slope (-1.2 -> +0.8, delta +2.0) for x1 < -0.30."""
        base = ir.evaluate(X)
        delta = 2.0 * np.maximum(0.0, -X[:, 0] - 0.30)[:, None]
        return base + delta

    def dist_b3(X: np.ndarray) -> np.ndarray:
        return np.abs(X[:, 0] + 0.30)

    return [
        SemanticEditSpec(
            edit_id="B1_scale_right_slope",
            task_kind="regression",
            op_type="scale_slope",
            description="右ヒンジ（x1 > 0.20）の傾き寄与を +1.5 から +3.0 へ倍増する",
            params={
                "target_normal": [1.0, 0.0],
                "old_hinge_offset": -0.20,
                "delta_slope": +1.5,
                "slope_multiplier": 2.0,
            },
            predict_edited_output=pred_b1,
            boundary_distance=dist_b1,
        ),
        SemanticEditSpec(
            edit_id="B2_shift_top_hinge",
            task_kind="regression",
            op_type="shift_boundary",
            description="上ヒンジ（x2 = 0.15）を x2 = -0.15 へ移動する（傾き +1.0 維持）",
            params={
                "target_normal": [0.0, 1.0],
                "old_hinge_offset": -0.15,
                "delta_offset": +0.30,
            },
            predict_edited_output=pred_b2,
            boundary_distance=dist_b2,
        ),
        SemanticEditSpec(
            edit_id="B3_invert_left_slope",
            task_kind="regression",
            op_type="scale_slope",
            description="左ヒンジ（x1 < -0.30）の傾き寄与を -1.2 から +0.8 へ反転変更する",
            params={
                "target_normal": [-1.0, 0.0],
                "old_hinge_offset": -0.30,
                "delta_slope": +2.0,
                "target_slope": +0.8,
            },
            predict_edited_output=pred_b3,
            boundary_distance=dist_b3,
        ),
    ]


def freeze_heldout_sets(
    ir: ModelSemanticIR,
    edit: SemanticEditSpec,
    X_heldout: np.ndarray,
    margin_eps: float = 0.04,
    reg_effect_tol: float = 1e-3,
) -> FrozenHeldOutSets:
    """Freeze E (Effect), I (Invariance), and B (Boundary) sets BEFORE weight write-back.

    Partitioning depends strictly on the extracted IR and edit specification,
    never on post-edit weights.
    """
    dists = edit.boundary_distance(X_heldout)
    in_boundary = dists < margin_eps

    if edit.task_kind == "classification":
        orig_pred = ir.predict_class(X_heldout)
        edited_pred = edit.predict_edited_output(ir, X_heldout)
        changed = edited_pred != orig_pred
    else:
        orig_pred = ir.evaluate(X_heldout)
        edited_pred = edit.predict_edited_output(ir, X_heldout)
        changed = np.abs(edited_pred[:, 0] - orig_pred[:, 0]) > reg_effect_tol

    mask_B = in_boundary
    mask_E = (~mask_B) & changed
    mask_I = (~mask_B) & (~changed)

    return FrozenHeldOutSets(
        edit_id=edit.edit_id,
        X_E=X_heldout[mask_E].copy(),
        target_E=edited_pred[mask_E].copy(),
        orig_E=orig_pred[mask_E].copy(),
        X_I=X_heldout[mask_I].copy(),
        target_I=orig_pred[mask_I].copy(),
        X_B=X_heldout[mask_B].copy(),
        target_B=edited_pred[mask_B].copy(),
        orig_B=orig_pred[mask_B].copy(),
        margin_eps=margin_eps,
    )
