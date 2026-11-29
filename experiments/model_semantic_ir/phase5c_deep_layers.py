"""Phase 5c: Deep compositional ReLU MLPs (L = 1, 2, 3, 4 hidden layers).

Investigates depth scaling beyond 1-2 hidden layers:
  1. General L-layer canonicalization (removing prod_{l=1}^L S_{h_l} x R_+^*).
  2. Exact Layer-by-Layer Interval Bound Propagation (IBP) for sound deep dead-unit
     certification vs empirically-unfired units (quantifying the IBP relaxation gap).
  3. Explicit composite region-table evaluation across L = 1, 2, 3, 4 on both additive
     3-hinge and interacting AND/XOR tasks (tracking region explosion & unknown_region_rate).
  4. Layer-1 blind alignment decay vs depth L.
  5. Deep multi-layer write-back comparison on pre-frozen (E, I, B) (ID & OOD):
       - deep_dead_channel_chain (isolated L-layer relay d_1 -> ... -> d_L -> out)
       - readout_only_last_layer (frozen Layers 1..L, closed-form ridge on Layer L+1)
       - ft_with_replay (full-network Adam fine-tuning with replay).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

from phase4a_strict_ir import unrounded_metric


# ---------------------------------------------------------------------------
# 1. Arbitrary-Depth L-Hidden-Layer ReLU MLP
# ---------------------------------------------------------------------------


@dataclass
class DeepReLUMLP:
    """L-hidden-layer ReLU MLP with weights [W_1, ..., W_{L+1}] and biases [b_1, ..., b_{L+1}]."""

    weights: list[np.ndarray]  # W_l shape: (out_l, in_l)
    biases: list[np.ndarray]  # b_l shape: (out_l,)

    def __post_init__(self) -> None:
        self.weights = [np.asarray(W, dtype=np.float64) for W in self.weights]
        self.biases = [np.asarray(b, dtype=np.float64) for b in self.biases]
        assert len(self.weights) == len(self.biases) >= 2

    @property
    def num_hidden_layers(self) -> int:
        return len(self.weights) - 1

    @property
    def layer_dims(self) -> list[int]:
        dims = [int(self.weights[0].shape[1])]
        for W in self.weights:
            dims.append(int(W.shape[0]))
        return dims

    def copy(self) -> DeepReLUMLP:
        return DeepReLUMLP(
            [W.copy() for W in self.weights],
            [b.copy() for b in self.biases],
        )

    def forward_trace(
        self, X: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        """Return (pre_acts[0..L-1], post_acts[0..L-1], output)."""
        pres: list[np.ndarray] = []
        acts: list[np.ndarray] = []
        h = X
        for l in range(self.num_hidden_layers):
            z = h @ self.weights[l].T + self.biases[l][None, :]
            a = np.maximum(0.0, z)
            pres.append(z)
            acts.append(a)
            h = a
        y = h @ self.weights[-1].T + self.biases[-1][None, :]
        return pres, acts, y

    def forward(self, X: np.ndarray) -> np.ndarray:
        return self.forward_trace(X)[2]

    def flatten(self) -> np.ndarray:
        parts: list[np.ndarray] = []
        for W, b in zip(self.weights, self.biases):
            parts.append(W.ravel())
            parts.append(b.ravel())
        return np.concatenate(parts)

    @classmethod
    def unflatten(cls, vec: np.ndarray, layer_dims: list[int]) -> DeepReLUMLP:
        weights: list[np.ndarray] = []
        biases: list[np.ndarray] = []
        idx = 0
        for l in range(len(layer_dims) - 1):
            d_in, d_out = layer_dims[l], layer_dims[l + 1]
            W = vec[idx : idx + d_out * d_in].reshape(d_out, d_in).copy()
            idx += d_out * d_in
            b = vec[idx : idx + d_out].copy()
            idx += d_out
            weights.append(W)
            biases.append(b)
        return cls(weights, biases)


def apply_deep_symmetry(
    model: DeepReLUMLP,
    perms: list[np.ndarray],
    scales: list[np.ndarray],
) -> DeepReLUMLP:
    """Apply exact prod_{l=1}^L (S_{h_l} x R_+^*) symmetry transformation."""
    L = model.num_hidden_layers
    assert len(perms) == L and len(scales) == L
    m = model.copy()
    for l in range(L):
        p = np.asarray(perms[l], dtype=np.int64)
        s = np.asarray(scales[l], dtype=np.float64)
        # Apply to output of layer l: W_l <- diag(s) P W_l, b_l <- diag(s) P b_l
        m.weights[l] = m.weights[l][p] * s[:, None]
        m.biases[l] = m.biases[l][p] * s
        # Compensate in input of layer l+1: W_{l+1} <- W_{l+1} P^T diag(1/s)
        m.weights[l + 1] = m.weights[l + 1][:, p] / s[None, :]
    return m


def canonicalize_deep_mlp(model: DeepReLUMLP, norm_tol: float = 1e-12) -> DeepReLUMLP:
    """Factor out prod_{l=1}^L (S_{h_l} x R_+^*) sequentially across all L hidden layers."""
    m = model.copy()
    L = m.num_hidden_layers
    for l in range(L):
        W = m.weights[l]
        b = m.biases[l]
        W_next = m.weights[l + 1]
        norms = np.linalg.norm(W, axis=1)
        for i in range(W.shape[0]):
            if norms[i] > norm_tol:
                W[i] = W[i] / norms[i]
                b[i] = b[i] / norms[i]
                W_next[:, i] = W_next[:, i] * norms[i]
        # Canonical permutation order by normalized (W[i], b[i], ||W_next[:, i]||)
        keys = [
            (
                tuple(np.round(W[i], 6).tolist()),
                round(float(b[i]), 6),
                round(float(np.linalg.norm(W_next[:, i])), 6),
            )
            for i in range(W.shape[0])
        ]
        order = np.array(sorted(range(W.shape[0]), key=lambda i: keys[i]), dtype=np.int64)
        m.weights[l] = W[order]
        m.biases[l] = b[order]
        m.weights[l + 1] = W_next[:, order]
    return m


# ---------------------------------------------------------------------------
# 2. Sound Layer-by-Layer IBP Dead Certification & Deep Region-Table Audit
# ---------------------------------------------------------------------------


def compute_ibp_bounds(
    model: DeepReLUMLP, domain_radius: float = 1.0
) -> dict[str, Any]:
    """Sound Interval Bound Propagation (IBP) on D = [-domain_radius, domain_radius]^d.

    Layer 1 uses exact l1 hypercube bounds; Layers 2..L use exact positive/negative
    weight splits W+ = max(W,0), W- = min(W,0) over post-ReLU box [a_min, a_max].
    """
    L = model.num_hidden_layers
    d_in = model.layer_dims[0]
    a_min = np.full(d_in, -domain_radius, dtype=np.float64)
    a_max = np.full(d_in, domain_radius, dtype=np.float64)

    pre_mins: list[np.ndarray] = []
    pre_maxs: list[np.ndarray] = []
    ibp_dead_per_layer: list[list[int]] = []
    ibp_always_on_per_layer: list[list[int]] = []

    for l in range(L):
        W = model.weights[l]
        b = model.biases[l]
        W_pos = np.maximum(0.0, W)
        W_neg = np.minimum(0.0, W)
        z_min = W_pos @ a_min + W_neg @ a_max + b
        z_max = W_pos @ a_max + W_neg @ a_min + b
        pre_mins.append(z_min)
        pre_maxs.append(z_max)
        dead_idx = [int(i) for i in range(W.shape[0]) if float(z_max[i]) <= 0.0]
        on_idx = [int(i) for i in range(W.shape[0]) if float(z_min[i]) >= 0.0 and float(z_max[i]) > 0.0]
        ibp_dead_per_layer.append(dead_idx)
        ibp_always_on_per_layer.append(on_idx)
        a_min = np.maximum(0.0, z_min)
        a_max = np.maximum(0.0, z_max)

    return {
        "pre_mins": pre_mins,
        "pre_maxs": pre_maxs,
        "ibp_dead_per_layer": ibp_dead_per_layer,
        "ibp_always_on_per_layer": ibp_always_on_per_layer,
    }


def audit_deep_ibp_and_regions(
    model: DeepReLUMLP,
    X_probe: np.ndarray,
    X_eval: np.ndarray,
    domain_radius: float = 1.0,
) -> dict[str, Any]:
    """Audit IBP soundness/relaxation gap and independent L-layer region-table coverage."""
    L = model.num_hidden_layers
    ibp = compute_ibp_bounds(model, domain_radius=domain_radius)
    pres_p, _, _ = model.forward_trace(X_probe)
    pres_e, _, y_e = model.forward_trace(X_eval)

    # 1. Verify IBP soundness on X_probe U X_eval and measure relaxation gap
    ibp_sound_violations = 0
    layer_dead_stats: list[dict[str, Any]] = []
    for l in range(L):
        z_all = np.vstack([pres_p[l], pres_e[l]])
        z_emp_max = np.max(z_all, axis=0)
        z_emp_min = np.min(z_all, axis=0)
        if np.any(z_emp_max > ibp["pre_maxs"][l] + 1e-11) or np.any(
            z_emp_min < ibp["pre_mins"][l] - 1e-11
        ):
            ibp_sound_violations += 1
        emp_unfired = [int(i) for i in range(z_all.shape[1]) if float(z_emp_max[i]) <= 0.0]
        ibp_dead = ibp["ibp_dead_per_layer"][l]
        gap = len(set(emp_unfired) - set(ibp_dead))
        layer_dead_stats.append(
            {
                "layer": l + 1,
                "width": int(z_all.shape[1]),
                "ibp_certified_dead": len(ibp_dead),
                "ibp_dead_indices": ibp_dead,
                "empirically_unfired": len(emp_unfired),
                "ibp_relaxation_gap": gap,
            }
        )

    # 2. Build independent L-layer composite region table: (m_1, ..., m_L) -> (A_r, b_r)
    masks_p = [(z > 0.0) for z in pres_p]
    region_table: dict[tuple[bytes, ...], tuple[np.ndarray, np.ndarray]] = {}
    d_in = model.layer_dims[0]
    for idx in range(X_probe.shape[0]):
        key = tuple(masks_p[l][idx].tobytes() for l in range(L))
        if key in region_table:
            continue
        A = np.eye(d_in, dtype=np.float64)
        b_acc = np.zeros(d_in, dtype=np.float64)
        for l in range(L):
            d_mask = masks_p[l][idx].astype(np.float64)
            W_eff = model.weights[l] * d_mask[:, None]
            b_eff = model.biases[l] * d_mask
            A = W_eff @ A
            b_acc = W_eff @ b_acc + b_eff
        A_r = model.weights[-1] @ A
        b_r = model.weights[-1] @ b_acc + model.biases[-1]
        region_table[key] = (A_r, b_r)

    # 3. Independent evaluation on X_eval
    masks_e = [(z > 0.0) for z in pres_e]
    hits = 0
    max_hit_err = 0.0
    for idx in range(X_eval.shape[0]):
        key = tuple(masks_e[l][idx].tobytes() for l in range(L))
        entry = region_table.get(key)
        if entry is not None:
            hits += 1
            A_r, b_r = entry
            err = float(np.max(np.abs((A_r @ X_eval[idx] + b_r) - y_e[idx])))
            if err > max_hit_err:
                max_hit_err = err
    misses = X_eval.shape[0] - hits

    return {
        "num_hidden_layers": L,
        "ibp_sound_violations": ibp_sound_violations,
        "layer_dead_stats": layer_dead_stats,
        "ibp_dead_per_layer": ibp["ibp_dead_per_layer"],
        "num_probe_observed_regions": len(region_table),
        "hit_count": hits,
        "unknown_region_count": misses,
        "unknown_region_rate": float(misses / X_eval.shape[0]),
        "max_hit_err": unrounded_metric(max_hit_err, 1e-6),
    }


def score_layer1_alignment(
    model: DeepReLUMLP,
    true_normals: list[np.ndarray],
    true_offsets: list[float],
    cos_tol: float = 0.96,
    off_tol: float = 0.12,
) -> dict[str, Any]:
    """Check how many ground-truth input hinges are still aligned in Layer 1 weights."""
    W1 = model.weights[0]
    b1 = model.biases[0]
    norms = np.linalg.norm(W1, axis=1)
    matched = 0
    best_cos_list: list[float] = []
    for tn, to in zip(true_normals, true_offsets):
        best_c = -1.0
        found = False
        for i in range(W1.shape[0]):
            if norms[i] < 1e-8:
                continue
            n_i = W1[i] / norms[i]
            c_i = float(b1[i] / norms[i])
            cos = float(np.dot(n_i, tn))
            if cos > best_c:
                best_c = cos
            if cos >= cos_tol and abs(c_i - to) <= off_tol:
                found = True
        best_cos_list.append(best_c)
        if found:
            matched += 1
    return {
        "l1_recall": float(matched / len(true_normals)),
        "matched_count": matched,
        "n_true": len(true_normals),
        "mean_best_cos": float(np.mean(best_cos_list)),
    }


# ---------------------------------------------------------------------------
# 3. Training & Deep Multi-Layer Write-Back Strategies
# ---------------------------------------------------------------------------


def make_2d_tasks_for_depth() -> list[dict[str, Any]]:
    """Two 2D regression tasks to test depth L = 1, 2, 3, 4:
    1. additive_3hinge: standard 3-hinge additive ReLU target
    2. interacting_and_xor: continuous AND + XOR interacting target
    """
    n0 = np.array([1.0, 0.0], dtype=np.float64)
    n1 = np.array([-1.0, 0.0], dtype=np.float64)
    n2 = np.array([0.0, 1.0], dtype=np.float64)

    def additive_fn(X: np.ndarray) -> np.ndarray:
        y = (
            0.25
            + 1.5 * np.maximum(0.0, X[:, 0] - 0.20)
            - 1.2 * np.maximum(0.0, -X[:, 0] - 0.30)
            + 1.0 * np.maximum(0.0, X[:, 1] - 0.15)
        )
        return y[:, None]

    def interacting_fn(X: np.ndarray) -> np.ndarray:
        a = np.maximum(0.0, X[:, 0] - 0.10)
        b = np.maximum(0.0, X[:, 1] - 0.10)
        c = np.maximum(0.0, -X[:, 0] - 0.15)
        d = np.maximum(0.0, -X[:, 1] - 0.15)
        # Continuous AND min(a, b) + continuous XOR |c - d|
        y = 0.2 + 1.5 * np.minimum(a, b) + 1.0 * np.abs(c - d)
        return y[:, None]

    return [
        {
            "name": "additive_3hinge",
            "oracle_fn": additive_fn,
            "true_normals": [n0, n1, n2],
            "true_offsets": [-0.20, -0.30, -0.15],
            "edit_normal": n0,
            "edit_offset": -0.20,
            "delta_slope": 1.2,
        },
        {
            "name": "interacting_and_xor",
            "oracle_fn": interacting_fn,
            "true_normals": [n0, n2, n1, -n2],
            "true_offsets": [-0.10, -0.10, -0.15, -0.15],
            "edit_normal": n0,
            "edit_offset": -0.10,
            "delta_slope": 1.2,
        },
    ]


def train_deep_relu_mlp(
    oracle_fn: Callable[[np.ndarray], np.ndarray],
    layer_dims: list[int],
    seed: int,
    n_train: int = 2500,
    l2_reg: float = 1e-4,
    adam_steps: int = 350,
    lbfgs_maxiter: int = 350,
) -> tuple[DeepReLUMLP, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    d_in = layer_dims[0]
    X_train = rng.uniform(-1.0, 1.0, size=(n_train, d_in))
    Y_train = oracle_fn(X_train)
    X_val = np.random.default_rng(seed + 77771).uniform(-1.0, 1.0, size=(2000, d_in))
    Y_val = oracle_fn(X_val)

    weights: list[np.ndarray] = []
    biases: list[np.ndarray] = []
    for l in range(len(layer_dims) - 1):
        di, do = layer_dims[l], layer_dims[l + 1]
        scale = np.sqrt(2.0 / di) if l < len(layer_dims) - 2 else np.sqrt(1.0 / di)
        weights.append(rng.normal(0.0, scale, size=(do, di)))
        biases.append(
            rng.uniform(-0.15, 0.15, size=(do,))
            if l < len(layer_dims) - 2
            else np.zeros(do, dtype=np.float64)
        )
    theta = DeepReLUMLP(weights, biases).flatten()

    def obj_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        m = DeepReLUMLP.unflatten(th, layer_dims)
        L = m.num_hidden_layers
        pres, acts, y = m.forward_trace(X_train)
        diff = y - Y_train
        loss = 0.5 * float(np.mean(diff**2)) + 0.5 * l2_reg * float(np.sum(th**2))
        dy = diff / n_train

        dW: list[np.ndarray] = [np.zeros_like(W) for W in m.weights]
        db: list[np.ndarray] = [np.zeros_like(b) for b in m.biases]

        # Output layer L
        dW[L] = dy.T @ acts[L - 1]
        db[L] = np.sum(dy, axis=0)
        dh = dy @ m.weights[L]
        for l in range(L - 1, -1, -1):
            dz = dh * (pres[l] > 0.0)
            h_prev = X_train if l == 0 else acts[l - 1]
            dW[l] = dz.T @ h_prev
            db[l] = np.sum(dz, axis=0)
            if l > 0:
                dh = dz @ m.weights[l]

        parts: list[np.ndarray] = []
        for gW, gb in zip(dW, db):
            parts.append(gW.ravel())
            parts.append(gb.ravel())
        grad = np.concatenate(parts) + l2_reg * th
        return loss, grad

    ma = np.zeros_like(theta)
    va = np.zeros_like(theta)
    for step in range(1, adam_steps + 1):
        _, g = obj_and_grad(theta)
        ma = 0.9 * ma + 0.1 * g
        va = 0.999 * va + 0.001 * (g * g)
        theta -= 0.015 * (ma / (1.0 - 0.9**step)) / (np.sqrt(va / (1.0 - 0.999**step)) + 1e-8)

    res = minimize(
        obj_and_grad,
        theta,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": lbfgs_maxiter, "ftol": 1e-11},
    )
    model = DeepReLUMLP.unflatten(res.x, layer_dims)
    val_mae = float(np.mean(np.abs(model.forward(X_val) - Y_val)))
    return model, {"val_mae": val_mae, "nit": int(res.nit)}


def freeze_deep_eib(
    model: DeepReLUMLP,
    target_normal: np.ndarray,
    target_offset: float,
    delta_slope: float,
    X: np.ndarray,
    margin_eps: float = 0.04,
) -> dict[str, Any]:
    z = X @ target_normal + target_offset
    in_m = np.abs(z) < margin_eps
    orig_v = model.forward(X)
    edit_v = orig_v + (delta_slope * np.maximum(0.0, z))[:, None]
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


def apply_deep_dead_channel_chain(
    model: DeepReLUMLP,
    ibp_dead_per_layer: list[list[int]],
    target_normal: np.ndarray,
    target_offset: float,
    delta_slope: float,
) -> tuple[DeepReLUMLP | None, dict[str, Any]]:
    """Wire an isolated IBP-certified dead-unit relay chain d_1 -> d_2 -> ... -> d_L -> out.

    Requires >= 1 IBP-certified dead unit in every hidden layer. Guarantees exact 0.0
    leakage on I across both ID and OOD (unless an allocated unit wakes in OOD, which
    cannot happen if the dead unit's original outgoing weights are zeroed or if we zero
    any non-chain outgoing weights from the allocated units — here we preserve downstream
    safety by explicitly zeroing old outgoing weights of d_l to non-chain neurons!).
    """
    t0 = time.perf_counter()
    L = model.num_hidden_layers
    if any(len(dl) == 0 for dl in ibp_dead_per_layer):
        return None, {
            "applicable": False,
            "reason": "missing_ibp_dead_in_some_layer",
            "dead_counts_per_layer": [len(dl) for dl in ibp_dead_per_layer],
        }

    chain = [dl[0] for dl in ibp_dead_per_layer]
    edited = model.copy()
    n = target_normal / np.linalg.norm(target_normal)

    # Zero outgoing columns of every allocated dead unit (prevents OOD spillover into other neurons)
    for l in range(L):
        d_l = chain[l]
        edited.weights[l + 1][:, d_l] = 0.0

    # Layer 1: compute ReLU(n . x + c) >= 0
    edited.weights[0][chain[0], :] = n
    edited.biases[0][chain[0]] = target_offset

    # Intermediate layers 2..L: exact identity relay ReLU(1.0 * a_{l-1}[d_{l-1}] + 0) = a_{l-1}[d_{l-1}]
    for l in range(1, L):
        d_prev = chain[l - 1]
        d_cur = chain[l]
        edited.weights[l][d_cur, :] = 0.0
        edited.weights[l][d_cur, d_prev] = 1.0
        edited.biases[l][d_cur] = 0.0

    # Output layer: add delta_slope * a_L[d_L]
    edited.weights[L][0, chain[L - 1]] = delta_slope

    return edited, {
        "applicable": True,
        "chain_indices": chain,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "grad_evals": 0,
        "extra_params": 0,
    }


def apply_deep_readout_only(
    model: DeepReLUMLP,
    target_normal: np.ndarray,
    target_offset: float,
    delta_slope: float,
    n_anchors: int = 2500,
    anchor_seed: int = 888001,
    lam_reg: float = 1e-4,
) -> tuple[DeepReLUMLP, dict[str, Any]]:
    """Freeze hidden layers 1..L and solve exact closed-form ridge for readout (W_{L+1}, b_{L+1})."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(anchor_seed)
    X_a = rng.uniform(-1.0, 1.0, size=(n_anchors, model.layer_dims[0]))
    f_a = freeze_deep_eib(model, target_normal, target_offset, delta_slope, X_a, 0.04)
    X_use = np.vstack([f_a["X_E"], f_a["X_I"]])
    Y_use = np.vstack([f_a["target_E"], f_a["target_I"]])[:, 0]
    w_vec = np.concatenate(
        [np.full(f_a["n_E"], 1.5, dtype=np.float64), np.full(f_a["n_I"], 2.5, dtype=np.float64)]
    )
    _, acts, _ = model.forward_trace(X_use)
    h_last = acts[-1]
    h_dim = h_last.shape[1]
    Phi = np.hstack([h_last, np.ones((X_use.shape[0], 1), dtype=np.float64)])
    w0 = np.concatenate([model.weights[-1][0], model.biases[-1]])
    sw = np.sqrt(w_vec)[:, None]
    A = sw * Phi
    rhs = sw[:, 0] * (Y_use - Phi @ w0)
    gram = A.T @ A + lam_reg * X_use.shape[0] * np.eye(h_dim + 1, dtype=np.float64)
    dw = np.linalg.solve(gram, A.T @ rhs)
    w_new = w0 + dw

    edited = model.copy()
    edited.weights[-1] = w_new[:h_dim][None, :].copy()
    edited.biases[-1] = np.array([w_new[h_dim]], dtype=np.float64)
    return edited, {
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "grad_evals": 0,
        "param_l2_change": float(np.linalg.norm(dw)),
    }


def apply_deep_ft_replay(
    model: DeepReLUMLP,
    target_normal: np.ndarray,
    target_offset: float,
    delta_slope: float,
    steps: int = 250,
    lr: float = 0.01,
    data_seed: int = 888501,
) -> tuple[DeepReLUMLP, dict[str, Any]]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(data_seed)
    X_p = rng.uniform(-1.0, 1.0, size=(2500, model.layer_dims[0]))
    f_p = freeze_deep_eib(model, target_normal, target_offset, delta_slope, X_p, 0.04)
    X_E, Y_E, X_I, Y_I = f_p["X_E"], f_p["target_E"], f_p["X_I"], f_p["target_I"]
    dims = model.layer_dims

    def grad_batch(m: DeepReLUMLP, Xb: np.ndarray, Yb: np.ndarray) -> np.ndarray:
        L = m.num_hidden_layers
        pres, acts, y = m.forward_trace(Xb)
        dy = (y - Yb) / Xb.shape[0]
        dW = [np.zeros_like(W) for W in m.weights]
        db = [np.zeros_like(b) for b in m.biases]
        dW[L] = dy.T @ acts[L - 1]
        db[L] = np.sum(dy, axis=0)
        dh = dy @ m.weights[L]
        for l in range(L - 1, -1, -1):
            dz = dh * (pres[l] > 0.0)
            h_prev = Xb if l == 0 else acts[l - 1]
            dW[l] = dz.T @ h_prev
            db[l] = np.sum(dz, axis=0)
            if l > 0:
                dh = dz @ m.weights[l]
        parts: list[np.ndarray] = []
        for gW, gb in zip(dW, db):
            parts.append(gW.ravel())
            parts.append(gb.ravel())
        return np.concatenate(parts)

    th0 = model.flatten()
    th = th0.copy()
    ma, va = np.zeros_like(th), np.zeros_like(th)
    for step in range(1, steps + 1):
        mc = DeepReLUMLP.unflatten(th, dims)
        g = grad_batch(mc, X_E, Y_E) + 1.5 * grad_batch(mc, X_I, Y_I)
        ma = 0.9 * ma + 0.1 * g
        va = 0.999 * va + 0.001 * (g * g)
        th -= lr * (ma / (1.0 - 0.9**step)) / (np.sqrt(va / (1.0 - 0.999**step)) + 1e-8)

    edited = DeepReLUMLP.unflatten(th, dims)
    return edited, {
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "grad_evals": steps * 2,
        "param_l2_change": float(np.linalg.norm(th - th0)),
    }


def evaluate_deep_on_frozen(
    orig: DeepReLUMLP, edited: DeepReLUMLP, frozen: dict[str, Any], tol: float = 0.05
) -> dict[str, Any]:
    mae_e = (
        float(np.mean(np.abs(edited.forward(frozen["X_E"]) - frozen["target_E"])))
        if frozen["n_E"] > 0
        else 0.0
    )
    mae_i = (
        float(np.mean(np.abs(edited.forward(frozen["X_I"]) - orig.forward(frozen["X_I"]))))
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
