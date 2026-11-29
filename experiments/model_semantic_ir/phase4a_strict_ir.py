"""Phase 4a (IR v2): Strict unit classification, unrounded error tiers,
Cerune-aligned metadata contracts, and independent 2-layer region-table evaluation.

Addresses external review findings 1-1, 1-2, and 1-3 without modifying any
frozen Phase 1-3 scripts or observation files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ir_core import make_probe_grid
from phase2_ir_v1 import TwoLayerReLUMLP, canonicalize_two_layer_mlp
from phase3_highdim import NDReLUMLP


def classify_error_tier(val: float, tol: float) -> str:
    """Explicitly separate exact float zero, machine precision, tolerance match, and failure."""
    v = float(val)
    if v == 0.0:
        return "exact_zero"
    if v <= 1e-12:
        return "machine_precision"
    if v <= tol:
        return "within_tolerance"
    return "exceeds_tolerance"


def unrounded_metric(val: float, tol: float) -> dict[str, Any]:
    """Store unrounded IEEE 754 float64 value alongside explicit precision tier."""
    v = float(val)
    return {
        "value": v,
        "tier": classify_error_tier(v, tol),
    }


@dataclass
class StrictUnitRecord:
    raw_unit_index: int
    state: str
    # States:
    #   "mathematically_dead"
    #   "constant_active"
    #   "mathematically_always_on"
    #   "exact_zero_output"
    #   "negligible_contrib"
    #   "empirically_unobserved_rare_corner"
    #   "observed_boundary"
    max_pre_on_domain: float
    min_pre_on_domain: float
    max_output_contrib_bound: float
    empirical_active_fraction: float


@dataclass
class StrictNDBoundaryPlane:
    plane_id: str
    raw_unit_index: int
    raw_weight_norm: float
    normal: np.ndarray
    offset: float
    output_vector: np.ndarray
    state: str  # "observed_boundary" | "empirically_unobserved_rare_corner"
    empirical_active_fraction: float


@dataclass
class StrictNDPlaneBundle:
    bundle_id: str
    normal: np.ndarray
    offset: float
    total_output_vector: np.ndarray
    members: list[StrictNDBoundaryPlane]
    max_cos_spread: float
    max_offset_spread: float


@dataclass
class StrictNDSemanticIRv2:
    """IR v2 with explicit 5-category unit separation, Cerune metadata, and region-table eval."""

    input_dim: int
    task_kind: str
    domain_radius: float
    global_A: np.ndarray
    global_b: np.ndarray
    boundary_planes: list[StrictNDBoundaryPlane]
    bundles: list[StrictNDPlaneBundle]
    unit_records: list[StrictUnitRecord]
    # Exact region lookup table built strictly from probe samples: pattern_bytes -> (A_r, b_r)
    region_table: dict[bytes, tuple[np.ndarray, np.ndarray]]
    # Cerune-aligned 5 mandatory contract metadata blocks
    domain: dict[str, Any]
    assumptions: dict[str, Any]
    guarantee_level: dict[str, str]
    uncertainty: dict[str, Any]
    provenance: dict[str, Any]

    def state_indices(self, state: str) -> list[int]:
        return [u.raw_unit_index for u in self.unit_records if u.state == state]

    def state_counts(self) -> dict[str, int]:
        keys = (
            "mathematically_dead",
            "constant_active",
            "mathematically_always_on",
            "exact_zero_output",
            "negligible_contrib",
            "empirically_unobserved_rare_corner",
            "observed_boundary",
        )
        return {k: sum(1 for u in self.unit_records if u.state == k) for k in keys}

    def evaluate_canonical_planes(self, X: np.ndarray) -> np.ndarray:
        """Evaluate from canonicalized global_affine + active boundary planes."""
        out = X @ self.global_A.T + self.global_b[None, :]
        for p in self.boundary_planes:
            act = np.maximum(0.0, X @ p.normal + p.offset)
            out = out + act[:, None] * p.output_vector[None, :]
        return out

    def evaluate_region_table(self, X: np.ndarray) -> dict[str, Any]:
        """Strictly independent region-table lookup (NEVER falls back silently to model weights)."""
        n = X.shape[0]
        d_out = self.global_b.shape[0]
        preds = np.full((n, d_out), np.nan, dtype=np.float64)
        hit_mask = np.zeros(n, dtype=bool)

        if self.boundary_planes:
            acts = np.stack([(X @ p.normal + p.offset) > 0.0 for p in self.boundary_planes], axis=1)
        else:
            acts = np.zeros((n, 0), dtype=bool)

        for idx in range(n):
            key = acts[idx].tobytes()
            entry = self.region_table.get(key)
            if entry is not None:
                A_r, b_r = entry
                preds[idx] = A_r @ X[idx] + b_r
                hit_mask[idx] = True

        hits = int(np.sum(hit_mask))
        misses = int(n - hits)
        return {
            "predictions": preds,
            "hit_mask": hit_mask,
            "hit_count": hits,
            "unknown_region_count": misses,
            "unknown_region_rate": float(misses / n) if n > 0 else 0.0,
        }


def extract_strict_nd_ir_v2(
    model: NDReLUMLP,
    task_kind: str,
    domain_radius: float = 1.0,
    probe_samples: int = 4096,
    probe_seed: int = 314159,
    contrib_tol: float = 1e-7,
) -> StrictNDSemanticIRv2:
    """Extract IR v2 with strict separation of mathematical deadness, constant units,
    exact zero outputs, negligible numerical approximations, and rare-corner units.
    """
    rng = np.random.default_rng(probe_seed)
    X_probe = rng.uniform(-domain_radius, domain_radius, size=(probe_samples, model.input_dim))
    pre_probe = model.pre_activations(X_probe)
    emp_frac = np.mean(pre_probe > 0.0, axis=0)

    l1_norms = np.sum(np.abs(model.W1), axis=1)
    l2_norms = np.linalg.norm(model.W1, axis=1)

    global_A = np.zeros((model.output_dim, model.input_dim), dtype=np.float64)
    global_b = model.b2.copy()

    unit_records: list[StrictUnitRecord] = []
    raw_planes: list[tuple[tuple[Any, ...], StrictNDBoundaryPlane]] = []
    negligible_bound_sum = 0.0

    for i in range(model.hidden_dim):
        n2 = float(l2_norms[i])
        l1 = float(l1_norms[i])
        b_i = float(model.b1[i])
        v_raw = model.W2[:, i]
        v_norm = float(np.linalg.norm(v_raw))

        max_pre = float(domain_radius * l1 + b_i)
        min_pre = float(-domain_radius * l1 + b_i)
        max_contrib = float(v_norm * max(0.0, max_pre))
        ef = float(emp_frac[i])

        # 1. Exact mathematical deadness on D = [-R, R]^d (valid even when w == 0 and b <= 0)
        if max_pre <= 0.0:
            unit_records.append(
                StrictUnitRecord(i, "mathematically_dead", max_pre, min_pre, 0.0, ef)
            )
            continue

        # 2. Exact constant-active unit (w == 0 and b > 0): fixes Phase 3 latent bug!
        if n2 == 0.0:
            if v_norm == 0.0:
                unit_records.append(
                    StrictUnitRecord(i, "exact_zero_output", max_pre, min_pre, 0.0, ef)
                )
            else:
                global_b = global_b + v_raw * b_i
                unit_records.append(
                    StrictUnitRecord(i, "constant_active", max_pre, min_pre, max_contrib, ef)
                )
            continue

        # 3. Exact zero output vector (unit activates on D, but W2[:, i] == 0 identically)
        if v_norm == 0.0:
            unit_records.append(
                StrictUnitRecord(i, "exact_zero_output", max_pre, min_pre, 0.0, ef)
            )
            continue

        # 4. Mathematically always-on on D = [-R, R]^d: exact linear fold into global affine
        if min_pre >= 0.0:
            global_A = global_A + np.outer(v_raw, model.W1[i])
            global_b = global_b + v_raw * b_i
            unit_records.append(
                StrictUnitRecord(i, "mathematically_always_on", max_pre, min_pre, max_contrib, ef)
            )
            continue

        # 5. Numerical negligible approximation (explicitly tracked, NEVER called mathematically dead)
        if max_contrib < contrib_tol:
            negligible_bound_sum += max_contrib
            unit_records.append(
                StrictUnitRecord(i, "negligible_contrib", max_pre, min_pre, max_contrib, ef)
            )
            continue

        # 6. Active boundary plane cutting D: separate empirically observed vs rare-corner unknown
        state = "empirically_unobserved_rare_corner" if ef == 0.0 else "observed_boundary"
        unit_records.append(
            StrictUnitRecord(i, state, max_pre, min_pre, max_contrib, ef)
        )
        n_hat = model.W1[i] / n2
        c_hat = float(b_i / n2)
        v_hat = v_raw * n2
        sort_key = (
            tuple(round(float(x), 5) for x in n_hat),
            round(c_hat, 5),
            round(float(np.linalg.norm(v_hat)), 5),
        )
        raw_planes.append(
            (
                sort_key,
                StrictNDBoundaryPlane(
                    plane_id="",
                    raw_unit_index=i,
                    raw_weight_norm=n2,
                    normal=n_hat,
                    offset=c_hat,
                    output_vector=v_hat,
                    state=state,
                    empirical_active_fraction=ef,
                ),
            )
        )

    raw_planes.sort(key=lambda item: item[0])
    boundary_planes: list[StrictNDBoundaryPlane] = []
    for idx, (_, p) in enumerate(raw_planes):
        p.plane_id = f"P{idx}"
        boundary_planes.append(p)

    # Build canonical PlaneBundles
    used = [False] * len(boundary_planes)
    raw_bundles: list[tuple[tuple[Any, ...], StrictNDPlaneBundle]] = []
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
        w = np.array([max(float(np.linalg.norm(m.output_vector)), 1e-12) for m in group])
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
                StrictNDPlaneBundle(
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
    bundles: list[StrictNDPlaneBundle] = []
    for idx, (_, b) in enumerate(raw_bundles):
        b.bundle_id = f"B{idx}"
        bundles.append(b)

    # Build independent probe region table: pattern_bytes -> (A_r, b_r)
    region_table: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
    if boundary_planes:
        acts = np.stack([(X_probe @ p.normal + p.offset) > 0.0 for p in boundary_planes], axis=1)
    else:
        acts = np.zeros((X_probe.shape[0], 0), dtype=bool)
    for idx in range(X_probe.shape[0]):
        key = acts[idx].tobytes()
        if key not in region_table:
            A_r = global_A.copy()
            b_r = global_b.copy()
            for k, is_on in enumerate(acts[idx]):
                if is_on:
                    p = boundary_planes[k]
                    A_r = A_r + np.outer(p.output_vector, p.normal)
                    b_r = b_r + p.output_vector * p.offset
            region_table[key] = (A_r, b_r)

    counts = {
        k: sum(1 for u in unit_records if u.state == k)
        for k in (
            "mathematically_dead",
            "constant_active",
            "mathematically_always_on",
            "exact_zero_output",
            "negligible_contrib",
            "empirically_unobserved_rare_corner",
            "observed_boundary",
        )
    }

    return StrictNDSemanticIRv2(
        input_dim=model.input_dim,
        task_kind=task_kind,
        domain_radius=domain_radius,
        global_A=global_A,
        global_b=global_b,
        boundary_planes=boundary_planes,
        bundles=bundles,
        unit_records=unit_records,
        region_table=region_table,
        domain={
            "kind": "hypercube",
            "radius": domain_radius,
            "dim": model.input_dim,
            "outside_status": "unknown",
        },
        assumptions={
            "architecture": "1-hidden-layer ReLU MLP",
            "activation": "relu",
            "dtype": "float64",
            "probe_samples": probe_samples,
            "probe_seed": probe_seed,
            "negligible_contrib_tol": contrib_tol,
        },
        guarantee_level={
            "unit_dead_and_always_on": "analytic_exact",
            "canonical_plane_evaluation": (
                "machine_precision" if negligible_bound_sum == 0.0 else "within_tolerance"
            ),
            "region_table_coverage": "empirical_probe",
        },
        uncertainty={
            "unit_state_counts": counts,
            "rare_corner_units": counts["empirically_unobserved_rare_corner"],
            "negligible_error_upper_bound": float(negligible_bound_sum),
            "num_probe_observed_regions": len(region_table),
        },
        provenance={
            "plane_to_raw_unit": {p.plane_id: p.raw_unit_index for p in boundary_planes},
            "bundle_to_raw_units": {
                b.bundle_id: [m.raw_unit_index for m in b.members] for b in bundles
            },
        },
    )


# ---------------------------------------------------------------------------
# Strict 2-Hidden-Layer IR v2: Separate Canon Model vs Region-Table Evaluation
# ---------------------------------------------------------------------------


@dataclass
class StrictTwoLayerSemanticIRv2:
    """Separates canonicalized-model equivalence from independent region-table evaluation."""

    task_kind: str
    domain_radius: float
    canon_model: TwoLayerReLUMLP
    # Exact region table: (sigma1_bytes, sigma2_bytes) -> (A_r, b_r)
    region_table: dict[tuple[bytes, bytes], tuple[np.ndarray, np.ndarray]]
    domain: dict[str, Any]
    assumptions: dict[str, Any]
    guarantee_level: dict[str, str]
    uncertainty: dict[str, Any]
    provenance: dict[str, Any]

    def evaluate_canon_model(self, X: np.ndarray) -> np.ndarray:
        """Symmetry-canonicalized model evaluation (tests canonicalization equivalence ONLY)."""
        return self.canon_model.forward(X)

    def evaluate_region_table(self, X: np.ndarray) -> dict[str, Any]:
        """Independent region-table evaluation (reports unknown_region misses explicitly)."""
        z1, _, z2, _, _ = self.canon_model.forward_details(X)
        m1 = z1 > 0.0
        m2 = z2 > 0.0
        n = X.shape[0]
        d_out = self.canon_model.output_dim
        preds = np.full((n, d_out), np.nan, dtype=np.float64)
        hit_mask = np.zeros(n, dtype=bool)

        for idx in range(n):
            key = (m1[idx].tobytes(), m2[idx].tobytes())
            entry = self.region_table.get(key)
            if entry is not None:
                A_r, b_r = entry
                preds[idx] = A_r @ X[idx] + b_r
                hit_mask[idx] = True

        hits = int(np.sum(hit_mask))
        misses = int(n - hits)
        return {
            "predictions": preds,
            "hit_mask": hit_mask,
            "hit_count": hits,
            "unknown_region_count": misses,
            "unknown_region_rate": float(misses / n) if n > 0 else 0.0,
        }


def extract_strict_two_layer_ir_v2(
    model: TwoLayerReLUMLP,
    task_kind: str,
    domain_radius: float = 1.0,
    probe_steps: int = 81,
) -> StrictTwoLayerSemanticIRv2:
    X_probe = make_probe_grid((-domain_radius, domain_radius), steps=probe_steps)
    canon = canonicalize_two_layer_mlp(model, X_probe)
    z1, _, z2, _, _ = canon.forward_details(X_probe)
    m1 = z1 > 0.0
    m2 = z2 > 0.0

    region_table: dict[tuple[bytes, bytes], tuple[np.ndarray, np.ndarray]] = {}
    for idx in range(X_probe.shape[0]):
        key = (m1[idx].tobytes(), m2[idx].tobytes())
        if key not in region_table:
            d1 = m1[idx].astype(np.float64)
            d2 = m2[idx].astype(np.float64)
            M21 = canon.W2 * d1[None, :]
            A_r = (canon.W3 * d2[None, :]) @ M21 @ canon.W1
            b_r = (canon.W3 * d2[None, :]) @ (M21 @ canon.b1 + canon.b2) + canon.b3
            region_table[key] = (A_r, b_r)

    return StrictTwoLayerSemanticIRv2(
        task_kind=task_kind,
        domain_radius=domain_radius,
        canon_model=canon,
        region_table=region_table,
        domain={
            "kind": "hypercube",
            "radius": domain_radius,
            "dim": 2,
            "outside_status": "unknown",
        },
        assumptions={
            "architecture": f"2-hidden-layer ReLU MLP (2->{canon.h1}->{canon.h2}->{canon.output_dim})",
            "activation": "relu",
            "dtype": "float64",
            "probe_grid_steps": probe_steps,
            "probe_points": int(X_probe.shape[0]),
        },
        guarantee_level={
            "canon_model_equivalence": "machine_precision",
            "region_table_on_hits": "machine_precision",
            "region_table_coverage": "empirical_probe",
        },
        uncertainty={
            "num_observed_regions": len(region_table),
            "outside_probe_regions": "explicit_unknown_region",
        },
        provenance={
            "layer1_width": canon.h1,
            "layer2_width": canon.h2,
            "output_dim": canon.output_dim,
        },
    )
