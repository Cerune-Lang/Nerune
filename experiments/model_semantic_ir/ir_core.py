"""Core ReLU MLP representation, symmetry transforms, and Model Semantic IR v0.

All numerical operations use float64 NumPy arrays for deterministic reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ReLUMLP:
    """Single-hidden-layer ReLU MLP: y = W2 @ ReLU(W1 @ x + b1) + b2."""

    W1: np.ndarray  # shape (H, D_in)
    b1: np.ndarray  # shape (H,)
    W2: np.ndarray  # shape (D_out, H)
    b2: np.ndarray  # shape (D_out,)

    def __post_init__(self) -> None:
        self.W1 = np.asarray(self.W1, dtype=np.float64)
        self.b1 = np.asarray(self.b1, dtype=np.float64)
        self.W2 = np.asarray(self.W2, dtype=np.float64)
        self.b2 = np.asarray(self.b2, dtype=np.float64)
        h, d_in = self.W1.shape
        d_out, h2 = self.W2.shape
        if h != h2 or self.b1.shape != (h,) or self.b2.shape != (d_out,):
            raise ValueError(
                f"Inconsistent MLP shapes: W1={self.W1.shape}, b1={self.b1.shape}, "
                f"W2={self.W2.shape}, b2={self.b2.shape}"
            )
        if d_in != 2:
            raise ValueError(f"Phase 1 supports D_in=2, got {d_in}")

    @property
    def hidden_dim(self) -> int:
        return int(self.W1.shape[0])

    @property
    def input_dim(self) -> int:
        return int(self.W1.shape[1])

    @property
    def output_dim(self) -> int:
        return int(self.W2.shape[0])

    def copy(self) -> ReLUMLP:
        return ReLUMLP(
            W1=self.W1.copy(),
            b1=self.b1.copy(),
            W2=self.W2.copy(),
            b2=self.b2.copy(),
        )

    def pre_activations(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W1.T + self.b1[None, :]

    def hidden_activations(self, X: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, self.pre_activations(X))

    def forward(self, X: np.ndarray) -> np.ndarray:
        return self.hidden_activations(X) @ self.W2.T + self.b2[None, :]

    def predict_class(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(X), axis=1)

    def activation_patterns(self, X: np.ndarray, tol: float = 0.0) -> np.ndarray:
        return self.pre_activations(X) > tol

    def flatten(self) -> np.ndarray:
        return np.concatenate(
            [self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()]
        )

    @classmethod
    def unflatten(
        cls, vec: np.ndarray, hidden_dim: int, input_dim: int, output_dim: int
    ) -> ReLUMLP:
        idx = 0
        n_w1 = hidden_dim * input_dim
        W1 = vec[idx : idx + n_w1].reshape(hidden_dim, input_dim)
        idx += n_w1
        b1 = vec[idx : idx + hidden_dim].copy()
        idx += hidden_dim
        n_w2 = output_dim * hidden_dim
        W2 = vec[idx : idx + n_w2].reshape(output_dim, hidden_dim)
        idx += n_w2
        b2 = vec[idx : idx + output_dim].copy()
        return cls(W1=W1, b1=b1, W2=W2, b2=b2)

    def param_l2_distance(self, other: ReLUMLP) -> float:
        return float(np.linalg.norm(self.flatten() - other.flatten()))


def apply_symmetry_transform(
    model: ReLUMLP, seed: int
) -> tuple[ReLUMLP, dict[str, Any]]:
    """Apply an exact function-preserving hidden permutation and positive scaling."""
    rng = np.random.default_rng(seed)
    h = model.hidden_dim
    perm = rng.permutation(h)
    scales = rng.uniform(0.35, 3.2, size=h)

    W1_new = model.W1[perm] * scales[:, None]
    b1_new = model.b1[perm] * scales
    W2_new = model.W2[:, perm] / scales[None, :]
    b2_new = model.b2.copy()

    transformed = ReLUMLP(W1=W1_new, b1=b1_new, W2=W2_new, b2=b2_new)
    info = {
        "seed": seed,
        "permutation": perm.tolist(),
        "scales": [round(float(s), 6) for s in scales],
    }
    return transformed, info


def canonicalize_mlp(
    model: ReLUMLP, domain_probe: np.ndarray, norm_tol: float = 1e-9
) -> tuple[ReLUMLP, dict[str, Any]]:
    """Canonicalize hidden units by removing positive-scaling and permutation symmetry.

    Active boundary units are normalized so ||w_i||_2 = 1 and sorted canonically.
    Always-on and dead units are kept in deterministic canonical order so the
    resulting MLP computes the exact same function as `model` while eliminating
    arbitrary unit ordering and scaling.
    """
    pre = model.pre_activations(domain_probe)
    active_frac = np.mean(pre > 0.0, axis=0)
    norms = np.linalg.norm(model.W1, axis=1)

    records: list[tuple[tuple[Any, ...], int, float, np.ndarray, float, np.ndarray]] = []
    for i in range(model.hidden_dim):
        nrm = float(norms[i])
        frac = float(active_frac[i])
        if nrm < norm_tol or frac == 0.0:
            role = 2  # dead
            w_hat = np.zeros_like(model.W1[i])
            b_hat = -1.0
            v_hat = np.zeros_like(model.W2[:, i])
            scale_used = 1.0
            sort_key = (role, 0.0, 0.0, 0.0, 0.0)
        elif frac == 1.0:
            role = 1  # always_on
            scale_used = nrm
            w_hat = model.W1[i] / nrm
            b_hat = float(model.b1[i] / nrm)
            v_hat = model.W2[:, i] * nrm
            sort_key = (
                role,
                round(float(w_hat[0]), 6),
                round(float(w_hat[1]), 6),
                round(b_hat, 6),
                round(float(np.linalg.norm(v_hat)), 6),
            )
        else:
            role = 0  # boundary
            scale_used = nrm
            w_hat = model.W1[i] / nrm
            b_hat = float(model.b1[i] / nrm)
            v_hat = model.W2[:, i] * nrm
            sort_key = (
                role,
                round(float(w_hat[0]), 6),
                round(float(w_hat[1]), 6),
                round(b_hat, 6),
                round(float(np.linalg.norm(v_hat)), 6),
            )
        records.append((sort_key, i, scale_used, w_hat, b_hat, v_hat))

    records.sort(key=lambda r: r[0])

    W1_c = np.stack([r[3] for r in records], axis=0)
    b1_c = np.array([r[4] for r in records], dtype=np.float64)
    W2_c = np.stack([r[5] for r in records], axis=1)
    b2_c = model.b2.copy()

    canon = ReLUMLP(W1=W1_c, b1=b1_c, W2=W2_c, b2=b2_c)
    meta = {
        "orig_indices": [r[1] for r in records],
        "orig_scales": [r[2] for r in records],
    }
    return canon, meta


@dataclass
class BoundaryPlane:
    plane_id: str
    raw_unit_index: int
    raw_weight_norm: float
    normal: np.ndarray  # unit vector shape (2,)
    offset: float  # plane equation: normal . x + offset = 0, active when > 0
    output_vector: np.ndarray  # shape (D_out,), scaled so v * ReLU(n . x + offset)
    active_fraction: float
    active_region_ids: list[str]
    active_classes: list[int]  # populated for classification tasks

    def to_dict(self) -> dict[str, Any]:
        return {
            "plane_id": self.plane_id,
            "raw_unit_index": self.raw_unit_index,
            "raw_weight_norm": round(self.raw_weight_norm, 6),
            "normal": [round(float(x), 6) for x in self.normal],
            "offset": round(self.offset, 6),
            "output_vector": [round(float(x), 6) for x in self.output_vector],
            "output_norm": round(float(np.linalg.norm(self.output_vector)), 6),
            "active_fraction": round(self.active_fraction, 6),
            "active_region_ids": list(self.active_region_ids),
            "active_classes": list(self.active_classes),
        }


@dataclass
class LinearRegionRule:
    rule_id: str
    pattern_bits: str  # length == len(boundary_planes), '1' active, '0' inactive
    local_A: np.ndarray  # shape (D_out, 2)
    local_b: np.ndarray  # shape (D_out,)
    support_fraction: float
    centroid: np.ndarray  # shape (2,)
    dominant_class: int | None
    support_status: str  # "observed" | "empty" | "unknown"
    shared_plane_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "pattern_bits": self.pattern_bits,
            "local_A": [[round(float(v), 6) for v in row] for row in self.local_A],
            "local_b": [round(float(v), 6) for v in self.local_b],
            "support_fraction": round(self.support_fraction, 6),
            "centroid": [round(float(v), 6) for v in self.centroid],
            "dominant_class": self.dominant_class,
            "support_status": self.support_status,
            "shared_plane_ids": list(self.shared_plane_ids),
        }


@dataclass
class ModelSemanticIR:
    task_kind: str  # "classification" | "regression"
    domain_bounds: tuple[float, float]
    model_spec: dict[str, Any]
    provenance: dict[str, Any]
    global_A: np.ndarray  # shape (D_out, 2) from always-on units
    global_b: np.ndarray  # shape (D_out,) from b2 + always-on units
    boundary_planes: list[BoundaryPlane]
    regions: list[LinearRegionRule]
    unit_summary: dict[str, int]

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate the IR independently from raw MLP weights."""
        out = X @ self.global_A.T + self.global_b[None, :]
        for plane in self.boundary_planes:
            act = np.maximum(0.0, X @ plane.normal + plane.offset)
            out = out + act[:, None] * plane.output_vector[None, :]
        return out

    def predict_class(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.evaluate(X), axis=1)

    def canonical_signature(self, decimals: int = 4) -> dict[str, Any]:
        """Symmetry-invariant canonical signature (independent of raw_unit_index)."""
        return {
            "global_A": np.round(self.global_A, decimals).tolist(),
            "global_b": np.round(self.global_b, decimals).tolist(),
            "boundary_planes": [
                {
                    "normal": np.round(p.normal, decimals).tolist(),
                    "offset": round(float(p.offset), decimals),
                    "output_vector": np.round(p.output_vector, decimals).tolist(),
                    "active_fraction": round(float(p.active_fraction), 3),
                }
                for p in self.boundary_planes
            ],
            "num_observed_regions": len(self.regions),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_kind": self.task_kind,
            "domain_bounds": list(self.domain_bounds),
            "model_spec": self.model_spec,
            "provenance": self.provenance,
            "unit_summary": self.unit_summary,
            "global_affine": {
                "A": [[round(float(v), 6) for v in row] for row in self.global_A],
                "b": [round(float(v), 6) for v in self.global_b],
            },
            "boundary_planes": [p.to_dict() for p in self.boundary_planes],
            "num_observed_regions": len(self.regions),
            "top_regions": [r.to_dict() for r in self.regions[:12]],
        }


def make_probe_grid(
    bounds: tuple[float, float] = (-1.0, 1.0), steps: int = 81
) -> np.ndarray:
    lin = np.linspace(bounds[0], bounds[1], steps, dtype=np.float64)
    gx, gy = np.meshgrid(lin, lin, indexing="xy")
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def extract_model_semantic_ir(
    model: ReLUMLP,
    task_kind: str,
    provenance: dict[str, Any],
    domain_bounds: tuple[float, float] = (-1.0, 1.0),
    probe_steps: int = 81,
    norm_tol: float = 1e-9,
    output_tol: float = 1e-7,
) -> ModelSemanticIR:
    """Extract canonicalized Model Semantic IR v0 from a ReLU MLP."""
    X_probe = make_probe_grid(domain_bounds, probe_steps)
    pre = model.pre_activations(X_probe)
    active_mask = pre > 0.0
    active_frac = np.mean(active_mask, axis=0)
    norms = np.linalg.norm(model.W1, axis=1)

    global_A = np.zeros((model.output_dim, model.input_dim), dtype=np.float64)
    global_b = model.b2.copy()

    dead_count = 0
    always_on_count = 0
    zero_out_count = 0
    raw_planes: list[tuple[tuple[float, ...], BoundaryPlane]] = []

    for i in range(model.hidden_dim):
        nrm = float(norms[i])
        frac = float(active_frac[i])
        v_raw = model.W2[:, i]
        v_eff_norm = float(np.linalg.norm(v_raw) * nrm)

        if nrm < norm_tol or frac == 0.0:
            dead_count += 1
            continue
        if v_eff_norm < output_tol:
            zero_out_count += 1
            continue
        if frac == 1.0:
            always_on_count += 1
            global_A += np.outer(v_raw, model.W1[i])
            global_b += v_raw * model.b1[i]
            continue

        n_hat = model.W1[i] / nrm
        c_hat = float(model.b1[i] / nrm)
        v_hat = v_raw * nrm
        sort_key = (
            round(float(n_hat[0]), 6),
            round(float(n_hat[1]), 6),
            round(c_hat, 6),
            round(float(np.linalg.norm(v_hat)), 6),
        )
        plane = BoundaryPlane(
            plane_id="",
            raw_unit_index=i,
            raw_weight_norm=nrm,
            normal=n_hat,
            offset=c_hat,
            output_vector=v_hat,
            active_fraction=frac,
            active_region_ids=[],
            active_classes=[],
        )
        raw_planes.append((sort_key, plane))

    raw_planes.sort(key=lambda item: item[0])
    boundary_planes: list[BoundaryPlane] = []
    for idx, (_, plane) in enumerate(raw_planes):
        plane.plane_id = f"P{idx}"
        boundary_planes.append(plane)

    # Extract feasible linear regions observed on the probe grid
    n_pts = X_probe.shape[0]
    if boundary_planes:
        canon_acts = np.stack(
            [(X_probe @ p.normal + p.offset) > 0.0 for p in boundary_planes], axis=1
        )
    else:
        canon_acts = np.zeros((n_pts, 0), dtype=bool)

    pattern_to_indices: dict[str, list[int]] = {}
    for pt_idx in range(n_pts):
        bits = "".join("1" if b else "0" for b in canon_acts[pt_idx])
        pattern_to_indices.setdefault(bits, []).append(pt_idx)

    y_probe = model.forward(X_probe)
    y_cls = np.argmax(y_probe, axis=1) if task_kind == "classification" else None

    regions: list[LinearRegionRule] = []
    sorted_patterns = sorted(
        pattern_to_indices.items(), key=lambda kv: (-len(kv[1]), kv[0])
    )
    for r_idx, (bits, pt_indices) in enumerate(sorted_patterns):
        rule_id = f"R{r_idx}"
        local_A = global_A.copy()
        local_b = global_b.copy()
        active_planes: list[str] = []
        for k, bit in enumerate(bits):
            if bit == "1":
                p = boundary_planes[k]
                local_A += np.outer(p.output_vector, p.normal)
                local_b += p.output_vector * p.offset
                active_planes.append(p.plane_id)
                p.active_region_ids.append(rule_id)

        pts = X_probe[pt_indices]
        centroid = np.mean(pts, axis=0)
        dom_cls: int | None = None
        if y_cls is not None:
            vals, counts = np.unique(y_cls[pt_indices], return_counts=True)
            dom_cls = int(vals[int(np.argmax(counts))])
            for k, bit in enumerate(bits):
                if bit == "1":
                    p = boundary_planes[k]
                    for c_val in vals.tolist():
                        if c_val not in p.active_classes:
                            p.active_classes.append(int(c_val))

        regions.append(
            LinearRegionRule(
                rule_id=rule_id,
                pattern_bits=bits,
                local_A=local_A,
                local_b=local_b,
                support_fraction=len(pt_indices) / n_pts,
                centroid=centroid,
                dominant_class=dom_cls,
                support_status="observed",
                shared_plane_ids=active_planes,
            )
        )

    for p in boundary_planes:
        p.active_classes.sort()

    return ModelSemanticIR(
        task_kind=task_kind,
        domain_bounds=domain_bounds,
        model_spec={
            "input_dim": model.input_dim,
            "hidden_dim": model.hidden_dim,
            "output_dim": model.output_dim,
            "activation": "relu",
        },
        provenance=provenance,
        global_A=global_A,
        global_b=global_b,
        boundary_planes=boundary_planes,
        regions=regions,
        unit_summary={
            "total": model.hidden_dim,
            "boundary": len(boundary_planes),
            "always_on": always_on_count,
            "dead": dead_count,
            "zero_output": zero_out_count,
        },
    )


def compare_canonical_signatures(
    sig_a: dict[str, Any], sig_b: dict[str, Any], atol: float = 1e-3
) -> tuple[bool, float]:
    """Compare two canonical IR signatures and return (matched, max_abs_diff)."""
    if len(sig_a["boundary_planes"]) != len(sig_b["boundary_planes"]):
        return False, float("inf")

    diffs: list[float] = [
        float(np.max(np.abs(np.asarray(sig_a["global_A"]) - np.asarray(sig_b["global_A"])))),
        float(np.max(np.abs(np.asarray(sig_a["global_b"]) - np.asarray(sig_b["global_b"])))),
    ]
    for pa, pb in zip(sig_a["boundary_planes"], sig_b["boundary_planes"]):
        diffs.append(float(np.max(np.abs(np.asarray(pa["normal"]) - np.asarray(pb["normal"])))))
        diffs.append(abs(float(pa["offset"]) - float(pb["offset"])))
        diffs.append(
            float(
                np.max(
                    np.abs(np.asarray(pa["output_vector"]) - np.asarray(pb["output_vector"]))
                )
            )
        )

    max_diff = max(diffs) if diffs else 0.0
    return max_diff <= atol, max_diff
