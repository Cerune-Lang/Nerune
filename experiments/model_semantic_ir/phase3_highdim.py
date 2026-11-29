"""Phase 3 (P3-1): Grid-free general-d (d = 8, 16, 32) Model Semantic IR and write-back.

Eliminates the 2D grid dependency completely:
  1. Uses exact L1-norm hypercube bounds on [-1, 1]^d to certify units as
     `provably_dead`, `provably_always_on`, or `geometric_boundary` in O(H * d).
  2. Uses Monte-Carlo domain probing to distinguish `empirically_dead` rare-corner
     units from `provably_dead` units (explicitly separating absent vs unknown).
  3. Embeds nonlinear classification (Task A-ND) and piecewise-linear regression
     (Task B-ND) along dense orthogonal rotated directions u1, u2, u3 in R^d so
     all d coordinates are active (no coordinate-sparsity shortcut).
  4. Compares Bundle Stage 1, Provably-Dead-Unit Allocation, Grid-Free Stage 1.5
     (readout-only), and Grid-Free Stage 2 (Monte-Carlo IR-anchored solver) on
     strictly disjoint pre-frozen held-out sets (E, I, B).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

from writeback import _softmax


@dataclass
class NDReLUMLP:
    """General input-dimension single-hidden-layer ReLU MLP."""

    W1: np.ndarray  # (H, d)
    b1: np.ndarray  # (H,)
    W2: np.ndarray  # (D_out, H)
    b2: np.ndarray  # (D_out,)

    def __post_init__(self) -> None:
        self.W1 = np.asarray(self.W1, dtype=np.float64)
        self.b1 = np.asarray(self.b1, dtype=np.float64)
        self.W2 = np.asarray(self.W2, dtype=np.float64)
        self.b2 = np.asarray(self.b2, dtype=np.float64)

    @property
    def hidden_dim(self) -> int:
        return int(self.W1.shape[0])

    @property
    def input_dim(self) -> int:
        return int(self.W1.shape[1])

    @property
    def output_dim(self) -> int:
        return int(self.W2.shape[0])

    def copy(self) -> NDReLUMLP:
        return NDReLUMLP(self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy())

    def pre_activations(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W1.T + self.b1[None, :]

    def hidden_activations(self, X: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, self.pre_activations(X))

    def forward(self, X: np.ndarray) -> np.ndarray:
        return self.hidden_activations(X) @ self.W2.T + self.b2[None, :]

    def predict_class(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(X), axis=1)

    def flatten(self) -> np.ndarray:
        return np.concatenate([self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()])

    @classmethod
    def unflatten(cls, vec: np.ndarray, h: int, d_in: int, d_out: int) -> NDReLUMLP:
        idx = 0
        W1 = vec[idx : idx + h * d_in].reshape(h, d_in)
        idx += h * d_in
        b1 = vec[idx : idx + h].copy()
        idx += h
        W2 = vec[idx : idx + d_out * h].reshape(d_out, h)
        idx += d_out * h
        b2 = vec[idx : idx + d_out].copy()
        return cls(W1, b1, W2, b2)

    def param_l2_distance(self, other: NDReLUMLP) -> float:
        return float(np.linalg.norm(self.flatten() - other.flatten()))


def apply_nd_symmetry_transform(model: NDReLUMLP, seed: int) -> tuple[NDReLUMLP, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    h = model.hidden_dim
    perm = rng.permutation(h)
    scales = rng.uniform(0.35, 3.2, size=h)
    return (
        NDReLUMLP(
            W1=model.W1[perm] * scales[:, None],
            b1=model.b1[perm] * scales,
            W2=model.W2[:, perm] / scales[None, :],
            b2=model.b2.copy(),
        ),
        {"seed": seed, "permutation": perm.tolist()},
    )


def canonicalize_nd_mlp(model: NDReLUMLP, norm_tol: float = 1e-9) -> NDReLUMLP:
    """Grid-free canonicalization using exact [-1, 1]^d L1 hypercube bounds."""
    l1_norms = np.sum(np.abs(model.W1), axis=1)
    l2_norms = np.linalg.norm(model.W1, axis=1)
    out_norms = np.linalg.norm(model.W2, axis=0)

    records: list[tuple[tuple[Any, ...], np.ndarray, float, np.ndarray]] = []
    for i in range(model.hidden_dim):
        n2 = float(l2_norms[i])
        max_cube = float(l1_norms[i] + model.b1[i])
        min_cube = float(-l1_norms[i] + model.b1[i])
        if n2 < norm_tol or out_norms[i] < 1e-9 or max_cube <= 0.0:
            role = 2  # provably_dead
            w_hat = np.zeros(model.input_dim, dtype=np.float64)
            b_hat = -1.0
            v_hat = np.zeros(model.output_dim, dtype=np.float64)
            key: tuple[Any, ...] = (role, 0.0)
        else:
            role = 1 if min_cube >= 0.0 else 0  # 1=provably_always_on, 0=boundary
            w_hat = model.W1[i] / n2
            b_hat = float(model.b1[i] / n2)
            v_hat = model.W2[:, i] * n2
            key = (
                role,
                tuple(round(float(x), 5) for x in w_hat),
                round(b_hat, 5),
                round(float(np.linalg.norm(v_hat)), 5),
            )
        records.append((key, w_hat, b_hat, v_hat))

    records.sort(key=lambda r: r[0])
    return NDReLUMLP(
        W1=np.stack([r[1] for r in records], axis=0),
        b1=np.array([r[2] for r in records], dtype=np.float64),
        W2=np.stack([r[3] for r in records], axis=1),
        b2=model.b2.copy(),
    )


@dataclass
class NDBoundaryPlane:
    plane_id: str
    raw_unit_index: int
    raw_weight_norm: float
    normal: np.ndarray  # unit vector in R^d
    offset: float
    output_vector: np.ndarray
    empirical_active_fraction: float
    epistemic_status: str  # "observed_active" | "empirically_unobserved_rare_corner"


@dataclass
class NDPlaneBundle:
    bundle_id: str
    normal: np.ndarray
    offset: float
    total_output_vector: np.ndarray
    members: list[NDBoundaryPlane]
    max_cos_spread: float
    max_offset_spread: float


@dataclass
class NDModelSemanticIR:
    input_dim: int
    task_kind: str
    global_A: np.ndarray  # (D_out, d)
    global_b: np.ndarray  # (D_out,)
    boundary_planes: list[NDBoundaryPlane]
    bundles: list[NDPlaneBundle]
    provably_dead_indices: list[int]
    empirically_dead_non_provable_indices: list[int]
    unit_summary: dict[str, int]
    num_observed_regions_probe: int

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        out = X @ self.global_A.T + self.global_b[None, :]
        for p in self.boundary_planes:
            act = np.maximum(0.0, X @ p.normal + p.offset)
            out = out + act[:, None] * p.output_vector[None, :]
        return out

    def predict_class(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.evaluate(X), axis=1)

    def canonical_signature(self, decimals: int = 4) -> dict[str, Any]:
        return {
            "global_A": np.round(self.global_A, decimals).tolist(),
            "global_b": np.round(self.global_b, decimals).tolist(),
            "boundary_planes": [
                {
                    "normal": np.round(p.normal, decimals).tolist(),
                    "offset": round(float(p.offset), decimals),
                    "output_vector": np.round(p.output_vector, decimals).tolist(),
                }
                for p in self.boundary_planes
            ],
            "num_provably_dead": len(self.provably_dead_indices),
        }


def compare_nd_signatures(
    sig_a: dict[str, Any], sig_b: dict[str, Any], atol: float = 1e-3
) -> tuple[bool, float]:
    if len(sig_a["boundary_planes"]) != len(sig_b["boundary_planes"]):
        return False, float("inf")
    diffs = [
        float(np.max(np.abs(np.asarray(sig_a["global_A"]) - np.asarray(sig_b["global_A"])))),
        float(np.max(np.abs(np.asarray(sig_a["global_b"]) - np.asarray(sig_b["global_b"])))),
    ]
    for pa, pb in zip(sig_a["boundary_planes"], sig_b["boundary_planes"]):
        diffs.append(float(np.max(np.abs(np.asarray(pa["normal"]) - np.asarray(pb["normal"])))))
        diffs.append(abs(float(pa["offset"]) - float(pb["offset"])))
        diffs.append(
            float(np.max(np.abs(np.asarray(pa["output_vector"]) - np.asarray(pb["output_vector"]))))
        )
    max_diff = max(diffs) if diffs else 0.0
    return max_diff <= atol, max_diff


def extract_nd_semantic_ir(
    model: NDReLUMLP,
    task_kind: str,
    probe_samples: int = 4096,
    probe_seed: int = 314159,
    norm_tol: float = 1e-9,
    output_tol: float = 1e-7,
) -> NDModelSemanticIR:
    """Grid-free IR extraction in R^d using exact L1 hypercube bounds + Monte-Carlo probe."""
    rng = np.random.default_rng(probe_seed)
    X_probe = rng.uniform(-1.0, 1.0, size=(probe_samples, model.input_dim))
    pre_probe = model.pre_activations(X_probe)
    emp_frac = np.mean(pre_probe > 0.0, axis=0)

    l1_norms = np.sum(np.abs(model.W1), axis=1)
    l2_norms = np.linalg.norm(model.W1, axis=1)

    global_A = np.zeros((model.output_dim, model.input_dim), dtype=np.float64)
    global_b = model.b2.copy()

    provably_dead: list[int] = []
    empirically_dead_non_provable: list[int] = []
    always_on_count = 0
    zero_out_count = 0

    raw_planes: list[tuple[tuple[Any, ...], NDBoundaryPlane]] = []
    for i in range(model.hidden_dim):
        n2 = float(l2_norms[i])
        v_raw = model.W2[:, i]
        v_eff_norm = float(np.linalg.norm(v_raw) * n2)
        max_cube = float(l1_norms[i] + model.b1[i])
        min_cube = float(-l1_norms[i] + model.b1[i])

        if n2 < norm_tol or max_cube <= 0.0:
            provably_dead.append(i)
            continue
        if v_eff_norm < output_tol:
            zero_out_count += 1
            provably_dead.append(i)
            continue
        if min_cube >= 0.0:
            always_on_count += 1
            global_A += np.outer(v_raw, model.W1[i])
            global_b += v_raw * model.b1[i]
            continue

        ef = float(emp_frac[i])
        if ef == 0.0:
            empirically_dead_non_provable.append(i)
            status = "empirically_unobserved_rare_corner"
        else:
            status = "observed_active"

        n_hat = model.W1[i] / n2
        c_hat = float(model.b1[i] / n2)
        v_hat = v_raw * n2
        sort_key = (
            tuple(round(float(x), 5) for x in n_hat),
            round(c_hat, 5),
            round(float(np.linalg.norm(v_hat)), 5),
        )
        raw_planes.append(
            (
                sort_key,
                NDBoundaryPlane(
                    plane_id="",
                    raw_unit_index=i,
                    raw_weight_norm=n2,
                    normal=n_hat,
                    offset=c_hat,
                    output_vector=v_hat,
                    empirical_active_fraction=ef,
                    epistemic_status=status,
                ),
            )
        )

    raw_planes.sort(key=lambda item: item[0])
    boundary_planes: list[NDBoundaryPlane] = []
    for idx, (_, p) in enumerate(raw_planes):
        p.plane_id = f"P{idx}"
        boundary_planes.append(p)

    # Cluster into canonical PlaneBundles
    used = [False] * len(boundary_planes)
    raw_bundles: list[tuple[tuple[Any, ...], NDPlaneBundle]] = []
    for i, p in enumerate(boundary_planes):
        if used[i]:
            continue
        group = [p]
        used[i] = True
        for j in range(i + 1, len(boundary_planes)):
            if used[j]:
                continue
            q = boundary_planes[j]
            if float(np.dot(p.normal, q.normal)) >= 0.98 and abs(p.offset - q.offset) <= 0.10:
                group.append(q)
                used[j] = True
        w = np.array([max(float(np.linalg.norm(m.output_vector)), 1e-9) for m in group])
        n_avg = np.sum([wi * m.normal for wi, m in zip(w, group)], axis=0) / np.sum(w)
        n_avg = n_avg / np.linalg.norm(n_avg)
        off_avg = float(np.sum([wi * m.offset for wi, m in zip(w, group)]) / np.sum(w))
        v_tot = np.sum([m.output_vector for m in group], axis=0)
        min_cos = min(float(np.dot(n_avg, m.normal)) for m in group)
        off_spread = max(abs(off_avg - m.offset) for m in group)
        b_key = (tuple(round(float(x), 4) for x in n_avg), round(off_avg, 4))
        raw_bundles.append(
            (
                b_key,
                NDPlaneBundle(
                    bundle_id="",
                    normal=n_avg,
                    offset=off_avg,
                    total_output_vector=v_tot,
                    members=group,
                    max_cos_spread=1.0 - min_cos,
                    max_offset_spread=off_spread,
                ),
            )
        )
    raw_bundles.sort(key=lambda item: item[0])
    bundles: list[NDPlaneBundle] = []
    for idx, (_, b) in enumerate(raw_bundles):
        b.bundle_id = f"B{idx}"
        bundles.append(b)

    # Count distinct activation patterns observed on the Monte-Carlo probe
    if boundary_planes:
        acts = np.stack([(X_probe @ p.normal + p.offset) > 0.0 for p in boundary_planes], axis=1)
        unique_pats = len({row.tobytes() for row in acts})
    else:
        unique_pats = 1

    return NDModelSemanticIR(
        input_dim=model.input_dim,
        task_kind=task_kind,
        global_A=global_A,
        global_b=global_b,
        boundary_planes=boundary_planes,
        bundles=bundles,
        provably_dead_indices=provably_dead,
        empirically_dead_non_provable_indices=empirically_dead_non_provable,
        unit_summary={
            "total": model.hidden_dim,
            "boundary": len(boundary_planes),
            "provably_always_on": always_on_count,
            "provably_dead": len(provably_dead),
            "empirically_dead_rare_corner": len(empirically_dead_non_provable),
            "zero_output": zero_out_count,
        },
        num_observed_regions_probe=unique_pats,
    )


# ---------------------------------------------------------------------------
# High-D Dense Rotated Semantic Tasks (d = 8, 16, 32)
# ---------------------------------------------------------------------------


def make_semantic_basis(d: int, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    """Generate 2 dense orthogonal unit vectors (u1, u2) in R^d via QR decomposition.

    For x ~ Uniform([-1, 1]^d), Var(u . x) = 1/3 independent of d, so thresholds
    and region probabilities remain directly comparable across d = 8, 16, 32.
    """
    rng = np.random.default_rng(seed + d)
    M = rng.normal(0.0, 1.0, size=(d, 2))
    Q, _ = np.linalg.qr(M)
    return Q[:, 0].copy(), Q[:, 1].copy()


def make_nd_task_a_handcrafted(d: int) -> NDReLUMLP:
    u1, u2 = make_semantic_basis(d)
    W1 = np.stack([-u1, u1, u2], axis=0)
    b1 = np.array([-0.30, -0.30, -0.35], dtype=np.float64)
    W2 = np.array(
        [
            [4.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 4.0],
        ],
        dtype=np.float64,
    )
    b2 = np.array([0.0, 0.20, 0.0, 0.0], dtype=np.float64)
    return NDReLUMLP(W1, b1, W2, b2)


def make_nd_task_b_handcrafted(d: int) -> NDReLUMLP:
    u1, u2 = make_semantic_basis(d)
    W1 = np.stack([u1, -u1, u2], axis=0)
    b1 = np.array([-0.20, -0.30, -0.15], dtype=np.float64)
    W2 = np.array([[1.5, -1.2, 1.0]], dtype=np.float64)
    b2 = np.array([0.25], dtype=np.float64)
    return NDReLUMLP(W1, b1, W2, b2)


def train_nd_mlp(
    d: int,
    task_kind: str,
    hidden_dim: int,
    seed: int,
    n_train: int = 3000,
    max_iter: int = 450,
) -> tuple[NDReLUMLP, dict[str, Any]]:
    rng = np.random.default_rng(seed + d * 1000)
    X_train = rng.uniform(-1.0, 1.0, size=(n_train, d))
    if task_kind == "classification":
        oracle = make_nd_task_a_handcrafted(d)
        y_cls = oracle.predict_class(X_train)
        d_out = 4
        Y_target = np.eye(d_out, dtype=np.float64)[y_cls]
        l2_reg = 2e-4
    else:
        oracle = make_nd_task_b_handcrafted(d)
        Y_target = oracle.forward(X_train)
        d_out = 1
        l2_reg = 2e-5

    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(hidden_dim, d))
    b1 = rng.uniform(-0.25, 0.25, size=(hidden_dim,))
    W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(d_out, hidden_dim))
    b2 = np.zeros(d_out, dtype=np.float64)

    def loss_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        m = NDReLUMLP.unflatten(vec, hidden_dim, d, d_out)
        pre = X_train @ m.W1.T + m.b1[None, :]
        h = np.maximum(0.0, pre)
        y = h @ m.W2.T + m.b2[None, :]
        reg = 0.5 * l2_reg * float(np.sum(m.W1**2) + np.sum(m.W2**2))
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
        dW2 = dy.T @ h + l2_reg * m.W2
        db2 = np.sum(dy, axis=0)
        dpre = (dy @ m.W2) * (pre > 0.0)
        dW1 = dpre.T @ X_train + l2_reg * m.W1
        db1 = np.sum(dpre, axis=0)
        return data_loss + reg, np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])

    theta = NDReLUMLP(W1, b1, W2, b2).flatten()
    m_a = np.zeros_like(theta)
    v_a = np.zeros_like(theta)
    for step in range(1, 251):
        _, g = loss_and_grad(theta)
        m_a = 0.9 * m_a + 0.1 * g
        v_a = 0.999 * v_a + 0.001 * (g * g)
        theta -= 0.03 * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)

    res = minimize(
        loss_and_grad,
        theta,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-11},
    )
    model = NDReLUMLP.unflatten(res.x, hidden_dim, d, d_out)
    if task_kind == "classification":
        tr_m = {"train_accuracy": round(float(np.mean(model.predict_class(X_train) == y_cls)), 6)}
    else:
        tr_m = {"train_mae": round(float(np.mean(np.abs(model.forward(X_train) - Y_target))), 6)}
    return model, {"d": d, "hidden_dim": hidden_dim, "seed": seed, **tr_m}


@dataclass
class NDEditSpec:
    edit_id: str
    task_kind: str
    op_type: str
    target_normal: np.ndarray
    old_hinge_offset: float
    params: dict[str, Any]
    predict_edited_output: Callable[[NDModelSemanticIR, np.ndarray], np.ndarray]
    boundary_distance: Callable[[np.ndarray], np.ndarray]


def get_nd_edits(d: int, task_kind: str) -> list[NDEditSpec]:
    u1, u2 = make_semantic_basis(d)
    if task_kind == "classification":

        def pred_a1(ir: NDModelSemanticIR, X: np.ndarray) -> np.ndarray:
            z1, z2 = X @ u1, X @ u2
            base = ir.predict_class(X).copy()
            flip = ((base == 1) | (base == 3)) & (z1 > 0.15) & ((z1 - 0.10) > (z2 - 0.35))
            base[flip] = 2
            return base

        def dist_a1(X: np.ndarray) -> np.ndarray:
            z1, z2 = X @ u1, X @ u2
            return np.minimum(
                np.minimum(np.abs(z1 - 0.15), np.abs(z1 - 0.35)),
                np.minimum(np.abs((z1 - 0.10) - (z2 - 0.35)) / np.sqrt(2.0), np.abs(z2 - 0.40)),
            )

        def pred_a3(ir: NDModelSemanticIR, X: np.ndarray) -> np.ndarray:
            base = ir.predict_class(X).copy()
            base[base == 3] = 0
            return base

        def dist_a3(X: np.ndarray) -> np.ndarray:
            z1, z2 = X @ u1, X @ u2
            return np.minimum(
                np.abs(z2 - 0.40),
                np.minimum(
                    np.abs((z1 - 0.30) - (z2 - 0.35)) / np.sqrt(2.0),
                    np.abs((-z1 - 0.30) - (z2 - 0.35)) / np.sqrt(2.0),
                ),
            )

        return [
            NDEditSpec(
                edit_id="A1_nd_shift_right",
                task_kind="classification",
                op_type="shift_boundary",
                target_normal=u1,
                old_hinge_offset=-0.30,
                params={"delta_offset": +0.20},
                predict_edited_output=pred_a1,
                boundary_distance=dist_a1,
            ),
            NDEditSpec(
                edit_id="A3_nd_relabel_top",
                task_kind="classification",
                op_type="relabel_region",
                target_normal=u2,
                old_hinge_offset=-0.35,
                params={"source_class": 3, "target_class": 0},
                predict_edited_output=pred_a3,
                boundary_distance=dist_a3,
            ),
        ]
    else:

        def pred_b1(ir: NDModelSemanticIR, X: np.ndarray) -> np.ndarray:
            return ir.evaluate(X) + 1.5 * np.maximum(0.0, X @ u1 - 0.20)[:, None]

        def dist_b1(X: np.ndarray) -> np.ndarray:
            return np.abs(X @ u1 - 0.20)

        def pred_b2(ir: NDModelSemanticIR, X: np.ndarray) -> np.ndarray:
            z2 = X @ u2
            return ir.evaluate(X) + (np.maximum(0.0, z2 + 0.15) - np.maximum(0.0, z2 - 0.15))[:, None]

        def dist_b2(X: np.ndarray) -> np.ndarray:
            z2 = X @ u2
            return np.minimum(np.abs(z2 + 0.15), np.abs(z2 - 0.15))

        return [
            NDEditSpec(
                edit_id="B1_nd_scale_right_slope",
                task_kind="regression",
                op_type="scale_slope",
                target_normal=u1,
                old_hinge_offset=-0.20,
                params={"delta_slope": +1.5},
                predict_edited_output=pred_b1,
                boundary_distance=dist_b1,
            ),
            NDEditSpec(
                edit_id="B2_nd_shift_top_hinge",
                task_kind="regression",
                op_type="shift_boundary",
                target_normal=u2,
                old_hinge_offset=-0.15,
                params={"delta_offset": +0.30, "slope": 1.0},
                predict_edited_output=pred_b2,
                boundary_distance=dist_b2,
            ),
        ]


def freeze_nd_heldout(
    ir: NDModelSemanticIR, edit: NDEditSpec, X_heldout: np.ndarray, margin_eps: float = 0.04
) -> dict[str, Any]:
    dists = edit.boundary_distance(X_heldout)
    mask_B = dists < margin_eps
    if edit.task_kind == "classification":
        orig = ir.predict_class(X_heldout)
        edited = edit.predict_edited_output(ir, X_heldout)
        changed = edited != orig
    else:
        orig = ir.evaluate(X_heldout)
        edited = edit.predict_edited_output(ir, X_heldout)
        changed = np.abs(edited[:, 0] - orig[:, 0]) > 1e-3

    mask_E = (~mask_B) & changed
    mask_I = (~mask_B) & (~changed)
    return {
        "X_E": X_heldout[mask_E].copy(),
        "target_E": edited[mask_E].copy(),
        "X_I": X_heldout[mask_I].copy(),
        "target_I": orig[mask_I].copy(),
        "X_B": X_heldout[mask_B].copy(),
        "n_E": int(np.sum(mask_E)),
        "n_I": int(np.sum(mask_I)),
        "n_B": int(np.sum(mask_B)),
    }


def apply_nd_bundle_stage1(
    model: NDReLUMLP, ir: NDModelSemanticIR, edit: NDEditSpec
) -> tuple[NDReLUMLP, dict[str, Any]]:
    """Bundle Stage 1 in R^d."""
    t_norm = edit.target_normal / np.linalg.norm(edit.target_normal)
    matched: list[NDPlaneBundle] = []
    best_cos = -1.0
    for b in ir.bundles:
        cos = float(np.dot(b.normal, t_norm))
        best_cos = max(best_cos, cos)
        if cos >= 0.90 and abs(b.offset - edit.old_hinge_offset) <= 0.22 and np.linalg.norm(b.total_output_vector) >= 0.08:
            matched.append(b)

    reasons: list[str] = []
    if len(matched) == 0:
        reasons.append("no_aligned_bundle")
    elif len(matched) > 1:
        reasons.append("multiple_bundles")
    for b in matched:
        if float(np.dot(b.normal, t_norm)) < 0.985:
            if "high_d_normal_tilt" not in reasons:
                reasons.append("high_d_normal_tilt")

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

    return edited, {
        "conflict_predicted": len(reasons) > 0,
        "conflict_reasons": reasons,
        "best_cos_to_target": round(best_cos, 6),
        "matched_bundles": [b.bundle_id for b in matched],
    }


def apply_nd_dead_unit_alloc(
    model: NDReLUMLP, ir: NDModelSemanticIR, edit: NDEditSpec
) -> tuple[NDReLUMLP | None, dict[str, Any]]:
    """Allocate ONLY provably_dead units on [-1, 1]^d (guaranteed 0.0 leakage everywhere on cube)."""
    if edit.task_kind != "regression":
        return None, {"applicable": False, "reason": "regression_only"}
    dead = ir.provably_dead_indices
    t_norm = edit.target_normal / np.linalg.norm(edit.target_normal)

    if edit.op_type == "scale_slope":
        if len(dead) < 1:
            return None, {"applicable": False, "reason": "insufficient_provably_dead", "dead": len(dead)}
        edited = model.copy()
        d0 = dead[0]
        edited.W1[d0] = t_norm
        edited.b1[d0] = edit.old_hinge_offset
        edited.W2[0, d0] = float(edit.params["delta_slope"])
        return edited, {"applicable": True, "allocated": 1, "dead_available": len(dead)}

    if edit.op_type == "shift_boundary":
        if len(dead) < 2:
            return None, {"applicable": False, "reason": "insufficient_provably_dead", "dead": len(dead)}
        edited = model.copy()
        slope = float(edit.params["slope"])
        delta_off = float(edit.params["delta_offset"])
        d0, d1 = dead[0], dead[1]
        edited.W1[d0] = t_norm
        edited.b1[d0] = edit.old_hinge_offset + delta_off
        edited.W2[0, d0] = +slope
        edited.W1[d1] = t_norm
        edited.b1[d1] = edit.old_hinge_offset
        edited.W2[0, d1] = -slope
        return edited, {"applicable": True, "allocated": 2, "dead_available": len(dead)}

    return None, {"applicable": False, "reason": "unsupported"}


def apply_nd_mc_solver(
    model: NDReLUMLP,
    ir: NDModelSemanticIR,
    edit: NDEditSpec,
    head_only: bool = False,
    n_anchors: int = 3000,
    anchor_seed: int = 618033,
    margin_eps: float = 0.04,
    max_iter: int = 350,
) -> tuple[NDReLUMLP, dict[str, Any]]:
    """Grid-free Monte-Carlo IR-anchored minimal-change solver (Stage 1.5 if head_only else Stage 2)."""
    canon = canonicalize_nd_mlp(model)
    theta0 = canon.flatten()
    h, d, d_out = canon.hidden_dim, canon.input_dim, canon.output_dim

    # Strictly leak-free Monte-Carlo anchors (distinct seed from held-out evaluation)
    rng = np.random.default_rng(anchor_seed + d * 17)
    X_anchor = rng.uniform(-1.0, 1.0, size=(n_anchors, d))
    dists = edit.boundary_distance(X_anchor)
    in_margin = dists < margin_eps

    if edit.task_kind == "classification":
        orig_cls = ir.predict_class(X_anchor)
        edited_cls = edit.predict_edited_output(ir, X_anchor)
        mask_E = (~in_margin) & (edited_cls != orig_cls)
        mask_I = (~in_margin) & (edited_cls == orig_cls)
        X_aE = X_anchor[mask_E]
        Y_aE = np.eye(d_out, dtype=np.float64)[edited_cls[mask_E]]
        X_aI = X_anchor[mask_I]
        Y_aI = np.eye(d_out, dtype=np.float64)[orig_cls[mask_I]]
        lam_E, lam_I, lam_norm, lam_reg = 15.0, 30.0, 0.05, 1e-2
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
        lam_E, lam_I, lam_norm, lam_reg = 30.0, 50.0, 0.0, 1e-4

    n_first = h * d + h

    def obj_and_grad(theta: np.ndarray, freeze_first: bool) -> tuple[float, np.ndarray]:
        m = NDReLUMLP.unflatten(theta, h, d, d_out)
        loss = 0.0
        dW1 = np.zeros_like(m.W1)
        db1 = np.zeros_like(m.b1)
        dW2 = np.zeros_like(m.W2)
        db2 = np.zeros_like(m.b2)

        for X_b, Y_b, lam in ((X_aE, Y_aE, lam_E), (X_aI, Y_aI, lam_I)):
            if X_b.shape[0] == 0:
                continue
            pre = X_b @ m.W1.T + m.b1[None, :]
            act = np.maximum(0.0, pre)
            y = act @ m.W2.T + m.b2[None, :]
            if edit.task_kind == "classification":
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
            if not freeze_first:
                dpre = (dy @ m.W2) * (pre > 0.0)
                dW1 += dpre.T @ X_b
                db1 += np.sum(dpre, axis=0)

        delta = theta - theta0
        loss += 0.5 * lam_reg * float(np.sum(delta**2))
        grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])
        if freeze_first:
            grad[:n_first] = 0.0
            grad[n_first:] += lam_reg * delta[n_first:]
        else:
            grad += lam_reg * delta
        return loss, grad

    res_head = minimize(
        lambda t: obj_and_grad(t, True),
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 250, "ftol": 1e-12},
    )
    if head_only:
        edited = NDReLUMLP.unflatten(res_head.x, h, d, d_out)
        return edited, {
            "anchor_E": int(X_aE.shape[0]),
            "anchor_I": int(X_aI.shape[0]),
            "param_l2_change": round(float(np.linalg.norm(res_head.x - theta0)), 6),
        }

    best_x = res_head.x.copy()
    best_fun = float(res_head.fun)
    for start_theta in (res_head.x, theta0):
        t_cur = start_theta.copy()
        m_a = np.zeros_like(t_cur)
        v_a = np.zeros_like(t_cur)
        for step in range(1, 141):
            _, g = obj_and_grad(t_cur, False)
            m_a = 0.9 * m_a + 0.1 * g
            v_a = 0.999 * v_a + 0.001 * (g * g)
            t_cur -= 0.02 * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)
        res_full = minimize(
            lambda t: obj_and_grad(t, False),
            t_cur,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": max_iter, "ftol": 1e-12},
        )
        if float(res_full.fun) < best_fun - 1e-6:
            best_x = res_full.x.copy()
            best_fun = float(res_full.fun)

    edited = NDReLUMLP.unflatten(best_x, h, d, d_out)
    return edited, {
        "anchor_E": int(X_aE.shape[0]),
        "anchor_I": int(X_aI.shape[0]),
        "param_l2_change": round(float(np.linalg.norm(best_x - theta0)), 6),
    }


def evaluate_nd_edit(
    orig_model: NDReLUMLP,
    edited_model: NDReLUMLP,
    frozen: dict[str, Any],
    task_kind: str,
) -> dict[str, Any]:
    if task_kind == "classification":
        eff = float(np.mean(edited_model.predict_class(frozen["X_E"]) == frozen["target_E"]))
        loc = float(
            np.mean(edited_model.predict_class(frozen["X_I"]) == orig_model.predict_class(frozen["X_I"]))
        )
        return {
            "passed": eff >= 0.95 and loc >= 0.95,
            "efficacy_E": round(eff, 6),
            "locality_I_vs_orig": round(loc, 6),
        }
    mae_e = float(np.mean(np.abs(edited_model.forward(frozen["X_E"]) - frozen["target_E"])))
    mae_i = float(
        np.mean(np.abs(edited_model.forward(frozen["X_I"]) - orig_model.forward(frozen["X_I"])))
    )
    return {
        "passed": mae_e <= 0.05 and mae_i <= 0.05,
        "mae_E": round(mae_e, 6),
        "mae_I_vs_orig": round(mae_i, 6),
    }
