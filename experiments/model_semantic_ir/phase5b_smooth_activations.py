"""Phase 5b: Smooth non-ReLU activations (Softplus beta-continuum, GELU, SiLU).

Investigates what breaks and what generalizes when exact ReLU hinges disappear:
  1. Symmetry shrinkage: S_H permutation remains exact, while R_+^* positive scaling
     symmetry breaks — ||w1||_2 becomes a physical sharpness (inverse width) parameter gamma.
  2. Exact MathematicallyDead disappears; replaced by provably sound l1-hypercube
     interval bounds [z_min, z_max] incorporating exact non-monotonic extrema z* for
     GELU and SiLU -> epsilon-certified quasi-dead(D, eps).
  3. Exact 0.0 invariance leakage on I transitions to bounded tail leakage governed by
     sharpness gamma and boundary margin eps.
  4. Sharpness-controlled epsilon-quasi-dead allocation: using gamma_alloc = ||w1||_2 as
     an analytic sharpness dial to drive tail leakage in Softplus/SiLU/GELU exponentially
     toward zero at a quantified weight-norm tradeoff.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf

from phase4a_strict_ir import unrounded_metric


# ---------------------------------------------------------------------------
# 1. Exact Smooth Activation Definitions, Derivatives, and Global Extrema
# ---------------------------------------------------------------------------

# Exact unique global minimum z* of SiLU(z) = z * sigmoid(z) and GELU(z) = z * Phi(z)
# Solved to full float64 precision:
#   SiLU: 1 + exp(-z*) + z* exp(-z*) = 0  =>  z* = -1.2784645427610738
#   GELU: Phi(z*) + z* phi(z*) = 0        =>  z* = -0.7517915241098409
SILU_MIN_Z = -1.2784645427610738
GELU_MIN_Z = -0.7517915241098409


@dataclass(frozen=True)
class ActivationSpec:
    name: str
    fn: Callable[[np.ndarray], np.ndarray]
    deriv: Callable[[np.ndarray], np.ndarray]
    is_positively_homogeneous: bool
    has_exact_zero_dead: bool
    critical_z: float | None  # Unique interior extremum for non-monotonic activations

    def sup_abs_on_interval(self, z_min: float, z_max: float) -> float:
        """Provably sound exact supremum of |phi(z)| over z in [z_min, z_max]."""
        pts = [z_min, z_max]
        if self.critical_z is not None and z_min <= self.critical_z <= z_max:
            pts.append(self.critical_z)
        vals = np.abs(self.fn(np.array(pts, dtype=np.float64)))
        return float(np.max(vals))

    def sup_linear_gap_on_interval(self, z_min: float, z_max: float) -> float:
        """Exact real-arithmetic supremum of |phi(z) - z| over [z_min, z_max] for z_min >= 0.

        Analytic critical points on z >= 0:
          - ReLU: phi(z) - z == 0 identically.
          - Softplus_beta: phi(z) - z = log(1 + exp(-beta*z))/beta is strictly decreasing -> max at z_min.
          - SiLU: z - z*sigmoid(z) = z*sigmoid(-z) = -SiLU(-z) has unique interior max at z = +|SILU_MIN_Z|.
          - GELU: z - z*Phi(z) = z*Phi(-z) = -GELU(-z) has unique interior max at z = +|GELU_MIN_Z|.
        """
        if self.name == "relu" and z_min >= 0.0:
            return 0.0
        pts = [z_min, z_max]
        if self.critical_z is not None:
            pos_crit = abs(self.critical_z)
            if z_min <= pos_crit <= z_max:
                pts.append(pos_crit)
            if z_min <= self.critical_z <= z_max:
                pts.append(self.critical_z)
        arr = np.array(pts, dtype=np.float64)
        return float(np.max(np.abs(self.fn(arr) - arr)))


def _relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def _relu_deriv(z: np.ndarray) -> np.ndarray:
    return (z > 0.0).astype(np.float64)


def _make_softplus(beta: float) -> ActivationSpec:
    def fn(z: np.ndarray) -> np.ndarray:
        return np.logaddexp(0.0, beta * z) / beta

    def deriv(z: np.ndarray) -> np.ndarray:
        bz = np.clip(beta * z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-bz))

    return ActivationSpec(
        name=f"softplus_b{int(beta) if beta == int(beta) else beta}",
        fn=fn,
        deriv=deriv,
        is_positively_homogeneous=False,
        has_exact_zero_dead=False,
        critical_z=None,
    )


def _silu(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -500.0, 500.0)
    sig = 1.0 / (1.0 + np.exp(-zc))
    return z * sig


def _silu_deriv(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -500.0, 500.0)
    sig = 1.0 / (1.0 + np.exp(-zc))
    return sig * (1.0 + z * (1.0 - sig))


def _gelu(z: np.ndarray) -> np.ndarray:
    return 0.5 * z * (1.0 + erf(z / math.sqrt(2.0)))


def _gelu_deriv(z: np.ndarray) -> np.ndarray:
    cdf = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return cdf + z * pdf


def get_activation_spec(name: str) -> ActivationSpec:
    if name == "relu":
        return ActivationSpec(
            name="relu",
            fn=_relu,
            deriv=_relu_deriv,
            is_positively_homogeneous=True,
            has_exact_zero_dead=True,
            critical_z=None,
        )
    if name.startswith("softplus_b"):
        beta = float(name[len("softplus_b") :])
        return _make_softplus(beta)
    if name == "silu":
        return ActivationSpec(
            name="silu",
            fn=_silu,
            deriv=_silu_deriv,
            is_positively_homogeneous=False,
            has_exact_zero_dead=False,
            critical_z=SILU_MIN_Z,
        )
    if name == "gelu":
        return ActivationSpec(
            name="gelu",
            fn=_gelu,
            deriv=_gelu_deriv,
            is_positively_homogeneous=False,
            has_exact_zero_dead=False,
            critical_z=GELU_MIN_Z,
        )
    raise ValueError(f"Unknown activation: {name}")


# ---------------------------------------------------------------------------
# 2. Smooth 1-Hidden-Layer MLP & Canonical Smooth Semantic IR
# ---------------------------------------------------------------------------


@dataclass
class SmoothMLP:
    W1: np.ndarray  # (H, d)
    b1: np.ndarray  # (H,)
    W2: np.ndarray  # (D_out, H)
    b2: np.ndarray  # (D_out,)
    activation: ActivationSpec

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

    def copy(self) -> SmoothMLP:
        return SmoothMLP(
            self.W1.copy(),
            self.b1.copy(),
            self.W2.copy(),
            self.b2.copy(),
            self.activation,
        )

    def forward(self, X: np.ndarray) -> np.ndarray:
        pre = X @ self.W1.T + self.b1[None, :]
        act = self.activation.fn(pre)
        return act @ self.W2.T + self.b2[None, :]

    def flatten(self) -> np.ndarray:
        return np.concatenate([self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()])

    @classmethod
    def unflatten(
        cls, vec: np.ndarray, h: int, d: int, d_out: int, activation: ActivationSpec
    ) -> SmoothMLP:
        idx = 0
        W1 = vec[idx : idx + h * d].reshape(h, d).copy()
        idx += h * d
        b1 = vec[idx : idx + h].copy()
        idx += h
        W2 = vec[idx : idx + d_out * h].reshape(d_out, h).copy()
        idx += d_out * h
        b2 = vec[idx : idx + d_out].copy()
        return cls(W1, b1, W2, b2, activation)


def apply_permutation_only(m: SmoothMLP, perm: np.ndarray) -> SmoothMLP:
    return SmoothMLP(
        W1=m.W1[perm].copy(),
        b1=m.b1[perm].copy(),
        W2=m.W2[:, perm].copy(),
        b2=m.b2.copy(),
        activation=m.activation,
    )


def apply_positive_scaling_only(m: SmoothMLP, scales: np.ndarray) -> SmoothMLP:
    s = np.asarray(scales, dtype=np.float64)
    return SmoothMLP(
        W1=m.W1 * s[:, None],
        b1=m.b1 * s,
        W2=m.W2 / s[None, :],
        b2=m.b2.copy(),
        activation=m.activation,
    )


@dataclass
class SmoothUnitRecord:
    raw_unit_index: int
    state: str
    # States:
    #   mathematically_dead (ReLU only, exact 0)
    #   epsilon_quasi_dead (smooth, z_max < 0 and analytic_sup_contrib <= eps_dead)
    #   constant_active (||w1||_2 == 0, ||w2|| > 0)
    #   exact_zero_output (||w2|| == 0)
    #   quasi_always_on (z_min > 0 and linear gap <= eps_dead)
    #   active_transition
    normal: np.ndarray  # unit vector (zeros if constant_active)
    offset: float  # c = b1 / gamma (0 if constant_active)
    sharpness_gamma: float  # ||w1||_2 (physical sharpness!)
    asymptotic_slope_vec: np.ndarray  # v = w2 * gamma
    raw_w2_vec: np.ndarray
    z_min: float
    z_max: float
    analytic_sup_contrib: float  # Provable sup_{x in D} |w2 * phi(w1.x + b1)|


@dataclass
class SmoothBundle:
    bundle_id: str
    normal: np.ndarray
    offset: float
    mean_sharpness_gamma: float
    total_asymptotic_slope_vec: np.ndarray
    members: list[SmoothUnitRecord]


@dataclass
class SmoothSemanticIR:
    activation: ActivationSpec
    input_dim: int
    domain_radius: float
    eps_dead: float
    base_bias: np.ndarray
    units: list[SmoothUnitRecord]
    active_units: list[SmoothUnitRecord]
    bundles: list[SmoothBundle]
    state_counts: dict[str, int]
    quasi_dead_indices: list[int]
    quasi_dead_error_upper_bound: float
    symmetry_group: str  # "S_H x R_+^*" for ReLU, "S_H_only" for smooth

    def evaluate_exact_ir(self, X: np.ndarray) -> np.ndarray:
        """Exact smooth evaluation using all non-zero units (permutation-canonicalized)."""
        out = np.broadcast_to(self.base_bias[None, :], (X.shape[0], self.base_bias.shape[0])).copy()
        for u in self.units:
            if u.state == "exact_zero_output" or u.state == "mathematically_dead":
                continue
            if u.state == "constant_active":
                val = float(self.activation.fn(np.array([u.z_min]))[0])
                out += val * u.raw_w2_vec[None, :]
                continue
            z = u.sharpness_gamma * (X @ u.normal + u.offset)
            out += self.activation.fn(z)[:, None] * u.raw_w2_vec[None, :]
        return out

    def evaluate_pruned_ir(self, X: np.ndarray) -> np.ndarray:
        """Pruned IR omitting epsilon_quasi_dead units (bounded by quasi_dead_error_upper_bound)."""
        out = np.broadcast_to(self.base_bias[None, :], (X.shape[0], self.base_bias.shape[0])).copy()
        for u in self.units:
            if u.state in ("exact_zero_output", "mathematically_dead", "epsilon_quasi_dead"):
                continue
            if u.state == "constant_active":
                val = float(self.activation.fn(np.array([u.z_min]))[0])
                out += val * u.raw_w2_vec[None, :]
                continue
            z = u.sharpness_gamma * (X @ u.normal + u.offset)
            out += self.activation.fn(z)[:, None] * u.raw_w2_vec[None, :]
        return out

    def canonical_signature(self) -> list[tuple[Any, ...]]:
        """Permutation-invariant canonical signature of active units."""
        sig = []
        for u in self.active_units:
            if self.activation.is_positively_homogeneous:
                # ReLU: (n, c, v) invariant under S_H x R_+^*
                sig.append(
                    (
                        tuple(np.round(u.normal, 7).tolist()),
                        round(u.offset, 7),
                        tuple(np.round(u.asymptotic_slope_vec, 7).tolist()),
                    )
                )
            else:
                # Smooth: (n, c, gamma, v) invariant under S_H ONLY
                sig.append(
                    (
                        tuple(np.round(u.normal, 7).tolist()),
                        round(u.offset, 7),
                        round(u.sharpness_gamma, 7),
                        tuple(np.round(u.asymptotic_slope_vec, 7).tolist()),
                    )
                )
        return sig


def extract_smooth_semantic_ir(
    model: SmoothMLP,
    domain_radius: float = 1.0,
    eps_dead: float = 1e-3,
    bundle_cos_tol: float = 0.98,
    bundle_off_tol: float = 0.12,
) -> SmoothSemanticIR:
    """Extract Smooth Semantic IR with exact l1-hypercube bounds & non-monotonic extrema."""
    act = model.activation
    d = model.input_dim
    h = model.hidden_dim

    units: list[SmoothUnitRecord] = []
    state_counts = {
        "mathematically_dead": 0,
        "epsilon_quasi_dead": 0,
        "constant_active": 0,
        "exact_zero_output": 0,
        "quasi_always_on": 0,
        "active_transition": 0,
    }
    quasi_dead_indices: list[int] = []
    quasi_dead_bound = 0.0

    for i in range(h):
        w = model.W1[i]
        b = float(model.b1[i])
        v_raw = model.W2[:, i].copy()
        v_raw_norm = float(np.linalg.norm(v_raw))
        l1 = float(np.sum(np.abs(w)))
        gamma = float(np.linalg.norm(w))

        z_min = -domain_radius * l1 + b
        z_max = domain_radius * l1 + b
        sup_phi = act.sup_abs_on_interval(z_min, z_max)
        sup_contrib = v_raw_norm * sup_phi

        if gamma == 0.0:
            if v_raw_norm == 0.0 or sup_contrib == 0.0:
                state = "exact_zero_output"
            else:
                state = "constant_active"
            normal = np.zeros(d, dtype=np.float64)
            offset = 0.0
            v_asym = np.zeros_like(v_raw)
        elif v_raw_norm == 0.0:
            state = "exact_zero_output"
            normal = w / gamma
            offset = b / gamma
            v_asym = np.zeros_like(v_raw)
        else:
            normal = w / gamma
            offset = b / gamma
            v_asym = v_raw * gamma
            if act.has_exact_zero_dead and z_max <= 0.0:
                state = "mathematically_dead"
                quasi_dead_indices.append(i)
            elif z_max <= 0.0 and sup_contrib <= eps_dead:
                state = "epsilon_quasi_dead"
                quasi_dead_indices.append(i)
                quasi_dead_bound += sup_contrib
            elif z_min >= 0.0 and (v_raw_norm * act.sup_linear_gap_on_interval(z_min, z_max) <= eps_dead):
                state = "quasi_always_on"
            else:
                state = "active_transition"

        state_counts[state] += 1
        units.append(
            SmoothUnitRecord(
                raw_unit_index=i,
                state=state,
                normal=normal,
                offset=offset,
                sharpness_gamma=gamma,
                asymptotic_slope_vec=v_asym,
                raw_w2_vec=v_raw,
                z_min=z_min,
                z_max=z_max,
                analytic_sup_contrib=sup_contrib,
            )
        )

    # Canonical sort of active_transition units (removes S_H permutation symmetry)
    active = [u for u in units if u.state == "active_transition"]
    active.sort(
        key=lambda u: (
            tuple(np.round(u.normal, 6).tolist()),
            round(u.offset, 6),
            round(u.sharpness_gamma, 6) if not act.is_positively_homogeneous else 0.0,
            round(float(np.linalg.norm(u.asymptotic_slope_vec)), 6),
        )
    )

    # Group aligned active_transition units into bundles
    used = [False] * len(active)
    bundles: list[SmoothBundle] = []
    for i, u in enumerate(active):
        if used[i]:
            continue
        used[i] = True
        grp = [u]
        for j in range(i + 1, len(active)):
            if used[j]:
                continue
            q = active[j]
            if float(np.dot(u.normal, q.normal)) >= bundle_cos_tol and abs(u.offset - q.offset) <= bundle_off_tol:
                used[j] = True
                grp.append(q)
        ws = np.array([max(float(np.linalg.norm(m.asymptotic_slope_vec)), 1e-12) for m in grp])
        n_avg = np.sum([wi * m.normal for wi, m in zip(ws, grp)], axis=0) / np.sum(ws)
        n_avg = n_avg / np.linalg.norm(n_avg)
        c_avg = float(np.sum([wi * m.offset for wi, m in zip(ws, grp)]) / np.sum(ws))
        g_avg = float(np.sum([wi * m.sharpness_gamma for wi, m in zip(ws, grp)]) / np.sum(ws))
        v_tot = np.sum([m.asymptotic_slope_vec for m in grp], axis=0)
        bundles.append(
            SmoothBundle(
                bundle_id=f"SB{len(bundles)}",
                normal=n_avg,
                offset=c_avg,
                mean_sharpness_gamma=g_avg,
                total_asymptotic_slope_vec=v_tot,
                members=grp,
            )
        )

    return SmoothSemanticIR(
        activation=act,
        input_dim=d,
        domain_radius=domain_radius,
        eps_dead=eps_dead,
        base_bias=model.b2.copy(),
        units=units,
        active_units=active,
        bundles=bundles,
        state_counts=state_counts,
        quasi_dead_indices=quasi_dead_indices,
        quasi_dead_error_upper_bound=quasi_dead_bound,
        symmetry_group="S_H x R_+^*" if act.is_positively_homogeneous else "S_H_only",
    )


# ---------------------------------------------------------------------------
# 3. Training Smooth MLPs & Editing / Tail-Leakage Verification
# ---------------------------------------------------------------------------


def make_2d_3hinge_oracle() -> dict[str, Any]:
    """Standard 2D 3-hinge ground truth (matches Task B from Phases 1-4)."""
    normals = [
        np.array([1.0, 0.0], dtype=np.float64),
        np.array([-1.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0], dtype=np.float64),
    ]
    offsets = [-0.20, -0.30, -0.15]
    slopes = [1.5, -1.2, 1.0]
    bias = 0.25

    def oracle_fn(X: np.ndarray) -> np.ndarray:
        y = np.full(X.shape[0], bias, dtype=np.float64)
        for n, c, s in zip(normals, offsets, slopes):
            y += s * np.maximum(0.0, X @ n + c)
        return y[:, None]

    return {
        "normals": normals,
        "offsets": offsets,
        "slopes": slopes,
        "bias": bias,
        "oracle_fn": oracle_fn,
    }


def train_smooth_mlp_2d(
    activation: ActivationSpec,
    h: int,
    seed: int,
    n_train: int = 2500,
    l2_reg: float = 1e-4,
    adam_steps: int = 300,
    lbfgs_maxiter: int = 350,
) -> tuple[SmoothMLP, dict[str, Any]]:
    truth = make_2d_3hinge_oracle()
    rng = np.random.default_rng(seed)
    X_train = rng.uniform(-1.0, 1.0, size=(n_train, 2))
    Y_train = truth["oracle_fn"](X_train)
    X_val = np.random.default_rng(seed + 88881).uniform(-1.0, 1.0, size=(2000, 2))
    Y_val = truth["oracle_fn"](X_val)

    W1 = rng.normal(0.0, 1.0, size=(h, 2))
    b1 = rng.uniform(-0.3, 0.3, size=(h,))
    W2 = rng.normal(0.0, np.sqrt(1.0 / h), size=(1, h))
    b2 = np.zeros(1, dtype=np.float64)
    theta = SmoothMLP(W1, b1, W2, b2, activation).flatten()

    def obj_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        m = SmoothMLP.unflatten(th, h, 2, 1, activation)
        pre = X_train @ m.W1.T + m.b1[None, :]
        act = activation.fn(pre)
        y = act @ m.W2.T + m.b2[None, :]
        diff = y - Y_train
        loss = 0.5 * float(np.mean(diff**2)) + 0.5 * l2_reg * float(np.sum(th**2))
        dy = diff / n_train
        dW2 = dy.T @ act
        db2 = np.sum(dy, axis=0)
        dpre = (dy @ m.W2) * activation.deriv(pre)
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
    model = SmoothMLP.unflatten(res.x, h, 2, 1, activation)
    val_mae = float(np.mean(np.abs(model.forward(X_val) - Y_val)))
    return model, {"val_mae": val_mae, "nit": int(res.nit)}


def freeze_hard_hinge_eib_2d(
    ir: SmoothSemanticIR,
    target_normal: np.ndarray,
    target_offset: float,
    delta_slope: float,
    X: np.ndarray,
    margin_eps: float = 0.04,
) -> dict[str, Any]:
    """Freeze (E, I, B) for the human hard-hinge semantic intent +delta_slope * ReLU(n.x + c)."""
    z = X @ target_normal + target_offset
    dists = np.abs(z)
    in_m = dists < margin_eps
    orig_v = ir.evaluate_exact_ir(X)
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


def apply_smooth_bundle_scale_patch(
    model: SmoothMLP,
    ir: SmoothSemanticIR,
    target_normal: np.ndarray,
    target_offset: float,
    delta_slope: float,
) -> tuple[SmoothMLP, dict[str, Any]]:
    """Direct bundle patch on SmoothSemanticIR: adjusts W2 proportionally to asymptotic slope."""
    t_norm = target_normal / np.linalg.norm(target_normal)
    matched: list[SmoothBundle] = []
    best_cos = -1.0
    for b in ir.bundles:
        cos = float(np.dot(b.normal, t_norm))
        best_cos = max(best_cos, cos)
        if cos >= 0.90 and abs(b.offset - target_offset) <= 0.22 and float(np.linalg.norm(b.total_asymptotic_slope_vec)) >= 0.08:
            matched.append(b)

    edited = model.copy()
    members = [m for b in matched for m in b.members]
    if members:
        ws = np.array([max(abs(float(m.asymptotic_slope_vec[0])), 1e-9) for m in members])
        ws = ws / np.sum(ws)
        for m, share in zip(members, ws):
            # Since asymptotic slope is w2 * gamma, adding delta_slope*share means dW2 = delta_slope*share / gamma
            edited.W2[0, m.raw_unit_index] += (delta_slope * float(share)) / m.sharpness_gamma

    mean_gamma = float(np.mean([m.sharpness_gamma for m in members])) if members else 0.0
    return edited, {
        "matched_count": len(matched),
        "member_count": len(members),
        "best_cos": float(best_cos),
        "mean_matched_gamma": mean_gamma,
    }


def apply_smooth_stage1_5_readout(
    model: SmoothMLP,
    ir: SmoothSemanticIR,
    target_normal: np.ndarray,
    target_offset: float,
    delta_slope: float,
    n_anchors: int = 2500,
    anchor_seed: int = 777001,
    margin_eps: float = 0.04,
    lam_reg: float = 1e-4,
) -> tuple[SmoothMLP, dict[str, Any]]:
    """Freeze Layer 1 (W1, b1) of smooth MLP and solve closed-form ridge regression for (W2, b2)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(anchor_seed)
    X_a = rng.uniform(-1.0, 1.0, size=(n_anchors, model.input_dim))
    f_a = freeze_hard_hinge_eib_2d(ir, target_normal, target_offset, delta_slope, X_a, margin_eps)
    X_use = np.vstack([f_a["X_E"], f_a["X_I"]])
    Y_use = np.vstack([f_a["target_E"], f_a["target_I"]])[:, 0]
    w_vec = np.concatenate(
        [np.full(f_a["n_E"], 1.5, dtype=np.float64), np.full(f_a["n_I"], 2.5, dtype=np.float64)]
    )
    act = model.activation.fn(X_use @ model.W1.T + model.b1[None, :])
    Phi = np.hstack([act, np.ones((X_use.shape[0], 1), dtype=np.float64)])
    w0 = np.concatenate([model.W2[0], model.b2])
    sw = np.sqrt(w_vec)[:, None]
    A = sw * Phi
    rhs = sw[:, 0] * (Y_use - Phi @ w0)
    gram = A.T @ A + lam_reg * X_use.shape[0] * np.eye(model.hidden_dim + 1, dtype=np.float64)
    dw = np.linalg.solve(gram, A.T @ rhs)
    w_new = w0 + dw
    edited = model.copy()
    edited.W2 = w_new[: model.hidden_dim][None, :].copy()
    edited.b2 = np.array([w_new[model.hidden_dim]], dtype=np.float64)
    return edited, {
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "param_l2_change": float(np.linalg.norm(dw)),
    }


def apply_smooth_ft_replay(
    model: SmoothMLP,
    ir: SmoothSemanticIR,
    target_normal: np.ndarray,
    target_offset: float,
    delta_slope: float,
    steps: int = 250,
    lr: float = 0.015,
    data_seed: int = 777501,
) -> tuple[SmoothMLP, dict[str, Any]]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(data_seed)
    X_p = rng.uniform(-1.0, 1.0, size=(2500, model.input_dim))
    f_p = freeze_hard_hinge_eib_2d(ir, target_normal, target_offset, delta_slope, X_p, 0.04)
    X_E, Y_E, X_I, Y_I = f_p["X_E"], f_p["target_E"], f_p["X_I"], f_p["target_I"]
    h, d, d_out = model.hidden_dim, model.input_dim, model.output_dim
    act_spec = model.activation

    def grad_batch(m: SmoothMLP, Xb: np.ndarray, Yb: np.ndarray) -> np.ndarray:
        pre = Xb @ m.W1.T + m.b1[None, :]
        a = act_spec.fn(pre)
        y = a @ m.W2.T + m.b2[None, :]
        dy = (y - Yb) / Xb.shape[0]
        dW2 = dy.T @ a
        db2 = np.sum(dy, axis=0)
        dpre = (dy @ m.W2) * act_spec.deriv(pre)
        dW1 = dpre.T @ Xb
        db1 = np.sum(dpre, axis=0)
        return np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])

    th0 = model.flatten()
    th = th0.copy()
    ma, va = np.zeros_like(th), np.zeros_like(th)
    for step in range(1, steps + 1):
        mc = SmoothMLP.unflatten(th, h, d, d_out, act_spec)
        g = grad_batch(mc, X_E, Y_E) + 1.5 * grad_batch(mc, X_I, Y_I)
        ma = 0.9 * ma + 0.1 * g
        va = 0.999 * va + 0.001 * (g * g)
        th -= lr * (ma / (1.0 - 0.9**step)) / (np.sqrt(va / (1.0 - 0.999**step)) + 1e-8)

    edited = SmoothMLP.unflatten(th, h, d, d_out, act_spec)
    return edited, {
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        "param_l2_change": float(np.linalg.norm(th - th0)),
    }


def apply_sharpness_controlled_quasi_dead_alloc(
    model: SmoothMLP,
    ir: SmoothSemanticIR,
    target_normal: np.ndarray,
    target_offset: float,
    delta_slope: float,
    gamma_alloc: float,
    margin_eps: float = 0.04,
) -> tuple[SmoothMLP | None, dict[str, Any]]:
    """Allocate an epsilon-certified quasi-dead unit with explicit sharpness dial gamma_alloc.

    Sets: W1[d0] = gamma_alloc * n, b1[d0] = gamma_alloc * c, W2[0, d0] = delta_slope / gamma_alloc.
    Computes exact analytic upper bound on injected tail leakage for all x in I (n.x + c <= -margin_eps).
    """
    if not ir.quasi_dead_indices:
        return None, {"applicable": False, "reason": "no_quasi_dead_unit"}
    d0 = ir.quasi_dead_indices[0]
    u0 = ir.units[d0]
    n = target_normal / np.linalg.norm(target_normal)

    edited = model.copy()
    edited.W1[d0] = gamma_alloc * n
    edited.b1[d0] = gamma_alloc * target_offset
    edited.W2[0, d0] = delta_slope / gamma_alloc

    # Analytic upper bound on |delta_y(x)| for all x in I (where n.x + c <= -margin_eps):
    #   |new_unit(x) - old_unit(x)| <= |delta_slope/gamma| * sup_{z <= -gamma*eps} |phi(z)| + u0.analytic_sup_contrib
    z_upper_I = -gamma_alloc * margin_eps
    z_lower_I = -gamma_alloc * (ir.domain_radius * float(np.sum(np.abs(n))) - target_offset)
    z_lo = min(z_lower_I, z_upper_I - 1.0)
    sup_tail = model.activation.sup_abs_on_interval(z_lo, z_upper_I)
    injected_tail_bound = abs(delta_slope / gamma_alloc) * sup_tail
    total_I_bound = injected_tail_bound + u0.analytic_sup_contrib

    return edited, {
        "applicable": True,
        "allocated_unit": d0,
        "gamma_alloc": float(gamma_alloc),
        "old_unit_sup_contrib": float(u0.analytic_sup_contrib),
        "analytic_injected_I_bound": float(injected_tail_bound),
        "analytic_total_I_bound": float(total_I_bound),
        "param_l2_change": float(np.linalg.norm(edited.flatten() - model.flatten())),
    }


def evaluate_smooth_on_frozen(
    orig: SmoothMLP, edited: SmoothMLP, frozen: dict[str, Any], tol: float = 0.05
) -> dict[str, Any]:
    diff_e = np.abs(edited.forward(frozen["X_E"]) - frozen["target_E"]) if frozen["n_E"] > 0 else np.zeros(1)
    diff_i = np.abs(edited.forward(frozen["X_I"]) - orig.forward(frozen["X_I"])) if frozen["n_I"] > 0 else np.zeros(1)
    mae_e = float(np.mean(diff_e))
    max_e = float(np.max(diff_e))
    mae_i = float(np.mean(diff_i))
    max_i = float(np.max(diff_i))
    passed = (frozen["n_E"] > 0) and (frozen["n_I"] > 0) and (mae_e <= tol) and (mae_i <= tol)
    return {
        "passed": bool(passed),
        "mae_E": unrounded_metric(mae_e, tol),
        "max_E": unrounded_metric(max_e, tol),
        "mae_I": unrounded_metric(mae_i, tol),
        "max_I": unrounded_metric(max_i, tol),
        "n_E": frozen["n_E"],
        "n_I": frozen["n_I"],
        "n_B": frozen["n_B"],
    }
