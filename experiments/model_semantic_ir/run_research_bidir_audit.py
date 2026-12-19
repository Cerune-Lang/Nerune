#!/usr/bin/env python3
"""
Model Semantic IR & Bidirectional Compiler Literature-Grounded Empirical Audit
============================================================================

Reproducible, pure-Python + NumPy validation of three research frontiers directly
connecting recent 2020-2026 literature to Nerune's bidirectional compiler:

  R1. Continuous-Domain Differential Translation Validation
      (ReluDiff ICSE 2020 / VeryDiff TACAS 2025 / TorchLean 2026 + Nerune Theorem T8)
      - Naive Independent IBP vs Coupled Differential IBP vs Differential Zonotope + BnB
      - Margin-Certified Top-1 Classification Equivalence & Counterexample Refutation
      - Cross-language parity with Rust `nerune-neir` CLI when built locally

  R2. Deep ReLU Local Parameter Identifiability & Hidden Symmetries (OPEN-5)
      (Phuong & Lampert ICLR 2020 / Bona-Pellissier et al. NeurIPS 2022 /
       Grigsby, Lindsey & Rolnick ICML 2023)
      - Batch Functional Dimension `rank(D_theta f_theta(X))` across depth L = 1..4
        and bottleneck vs wide architectures
      - Explicit 2-hidden-layer Hidden-Symmetry Witness Pair (functionally identical
        everywhere on R, non-equivalent under layerwise S_H x R_+^*)

  R3. Null-Space Constrained Sequential Editing vs Certified Dead-Lane / Read-Only Slots
      (ROME NeurIPS 2022 / AlphaEdit ICLR 2025 vs Nerune Read-Only / Dead-Lane Allocation)
      - Sequential edits t = 1..8 across varying preserved-knowledge rank n_0 in {8, 16, 28, 32}
      - Quantifies exact complementary boundaries:
          * AlphaEdit: exact ~1e-15 preservation on span(K_0), BUT leaks on OOD x_ood _|_ K_0
            and hits a capacity cliff as rank(K_0) -> d.
          * Nerune Read-Only / Dead-Lane: exact 0.0 leakage on BOTH span(K_0) and OOD I-region
            even at full-rank rank(K_0) = d, at the explicit cost of +1 slot per rule and
            certified domain scope D (CE1).

Outputs frozen JSON observation record:
  `experiments/model_semantic_ir/observations_research_bidir_audit.json`
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
OBS_PATH = ROOT / "observations_research_bidir_audit.json"
EPS_F64 = float(np.finfo(np.float64).eps)


# ---------------------------------------------------------------------------
# Minimal Deep ReLU MLP Representation (matching Rust `DeepReLUMLP`)
# ---------------------------------------------------------------------------

@dataclass
class DenseLayer:
    weight: np.ndarray  # (out_dim, in_dim), float64
    bias: np.ndarray    # (out_dim,), float64
    is_relu: bool


@dataclass
class DeepReLUMLP:
    layers: list[DenseLayer]

    @property
    def d_in(self) -> int:
        return int(self.layers[0].weight.shape[1])

    @property
    def d_out(self) -> int:
        return int(self.layers[-1].weight.shape[0])

    @property
    def hidden_depth(self) -> int:
        return len(self.layers) - 1

    @property
    def total_params(self) -> int:
        return sum(int(l.weight.size + l.bias.size) for l in self.layers)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Batch forward: X shape (N, d_in) -> (N, d_out)."""
        cur = np.asarray(X, dtype=np.float64)
        for lay in self.layers:
            pre = cur @ lay.weight.T + lay.bias
            cur = np.maximum(0.0, pre) if lay.is_relu else pre
        return cur


# ---------------------------------------------------------------------------
# R1: Continuous-Domain Differential Verification (Naive IBP / Diff-IBP / Zonotope)
# ---------------------------------------------------------------------------

def t8_row_margin(w_row: np.ndarray, b: float, lo: np.ndarray, hi: np.ndarray) -> float:
    abs_dot = float(np.sum(np.abs(w_row) * np.maximum(np.abs(lo), np.abs(hi))))
    return (len(w_row) + 2) * EPS_F64 * (abs_dot + abs(float(b)))


def ibp_bounds(model: DeepReLUMLP, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cur_lo = lo.astype(np.float64).copy()
    cur_hi = hi.astype(np.float64).copy()
    for lay in model.layers:
        w_pos = np.maximum(lay.weight, 0.0)
        w_neg = np.minimum(lay.weight, 0.0)
        n_lo = w_pos @ cur_lo + w_neg @ cur_hi + lay.bias
        n_hi = w_pos @ cur_hi + w_neg @ cur_lo + lay.bias
        margins = np.array(
            [t8_row_margin(lay.weight[r], lay.bias[r], cur_lo, cur_hi) for r in range(lay.weight.shape[0])],
            dtype=np.float64,
        )
        n_lo -= margins
        n_hi += margins
        if lay.is_relu:
            cur_lo = np.maximum(0.0, n_lo)
            cur_hi = np.maximum(0.0, n_hi)
        else:
            cur_lo, cur_hi = n_lo, n_hi
    return cur_lo, cur_hi


def naive_independent_ibp_diff(a: DeepReLUMLP, b: DeepReLUMLP, lo: np.ndarray, hi: np.ndarray) -> float:
    la, ua = ibp_bounds(a, lo, hi)
    lb, ub = ibp_bounds(b, lo, hi)
    return float(np.max(np.maximum(np.abs(ua - lb), np.abs(ub - la))))


def coupled_diff_ibp(a: DeepReLUMLP, b: DeepReLUMLP, lo: np.ndarray, hi: np.ndarray) -> float:
    la, ua = lo.astype(np.float64).copy(), hi.astype(np.float64).copy()
    lb, ub = lo.astype(np.float64).copy(), hi.astype(np.float64).copy()
    dl = np.zeros_like(la)
    du = np.zeros_like(ua)
    for lay_a, lay_b in zip(a.layers, b.layers):
        out_d = lay_a.weight.shape[0]
        n_la = np.zeros(out_d)
        n_ua = np.zeros(out_d)
        n_lb = np.zeros(out_d)
        n_ub = np.zeros(out_d)
        n_dl = np.zeros(out_d)
        n_du = np.zeros(out_d)
        for r in range(out_d):
            wa, wb = lay_a.weight[r], lay_b.weight[r]
            ba, bb = float(lay_a.bias[r]), float(lay_b.bias[r])
            dw = wa - wb
            la_r = float(np.sum(np.where(wa >= 0, wa * la, wa * ua)) + ba)
            ua_r = float(np.sum(np.where(wa >= 0, wa * ua, wa * la)) + ba)
            lb_r = float(np.sum(np.where(wb >= 0, wb * lb, wb * ub)) + bb)
            ub_r = float(np.sum(np.where(wb >= 0, wb * ub, wb * lb)) + bb)
            ma = t8_row_margin(wa, ba, la, ua)
            mb = t8_row_margin(wb, bb, lb, ub)
            la_r, ua_r = la_r - ma, ua_r + ma
            lb_r, ub_r = lb_r - mb, ub_r + mb

            if np.array_equal(wa, wb) and ba == bb and np.all((wa == 0.0) | ((dl == 0.0) & (du == 0.0))):
                dlo_r, dhi_r = 0.0, 0.0
            else:
                dl1 = float(np.sum(np.where(dw >= 0, dw * la, dw * ua)) + np.sum(np.where(wb >= 0, wb * dl, wb * du)) + (ba - bb))
                du1 = float(np.sum(np.where(dw >= 0, dw * ua, dw * la)) + np.sum(np.where(wb >= 0, wb * du, wb * dl)) + (ba - bb))
                dl2 = float(np.sum(np.where(dw >= 0, dw * lb, dw * ub)) + np.sum(np.where(wa >= 0, wa * dl, wa * du)) + (ba - bb))
                du2 = float(np.sum(np.where(dw >= 0, dw * ub, dw * lb)) + np.sum(np.where(wa >= 0, wa * du, wa * dl)) + (ba - bb))
                dlo_r = max(dl1, dl2, la_r - ub_r) - (ma + mb)
                dhi_r = min(du1, du2, ua_r - lb_r) + (ma + mb)

            if lay_a.is_relu:
                n_la[r], n_ua[r] = max(0.0, la_r), max(0.0, ua_r)
                n_lb[r], n_ub[r] = max(0.0, lb_r), max(0.0, ub_r)
                if ua_r <= 0.0 and ub_r <= 0.0:
                    n_dl[r], n_du[r] = 0.0, 0.0
                elif la_r >= 0.0 and lb_r >= 0.0:
                    n_dl[r], n_du[r] = dlo_r, dhi_r
                else:
                    lip_l, lip_u = min(0.0, dlo_r), max(0.0, dhi_r)
                    ind_l = max(0.0, la_r) - max(0.0, ub_r)
                    ind_u = max(0.0, ua_r) - max(0.0, lb_r)
                    lo_i, hi_i = max(lip_l, ind_l), min(lip_u, ind_u)
                    n_dl[r], n_du[r] = (lo_i, hi_i) if lo_i <= hi_i else (lip_l, lip_u)
            else:
                n_la[r], n_ua[r] = la_r, ua_r
                n_lb[r], n_ub[r] = lb_r, ub_r
                n_dl[r], n_du[r] = dlo_r, dhi_r
        la, ua, lb, ub, dl, du = n_la, n_ua, n_lb, n_ub, n_dl, n_du
    return float(np.max(np.maximum(np.abs(dl), np.abs(du))))


@dataclass
class ZonoVec:
    center: np.ndarray  # (n,)
    gens: np.ndarray    # (n, k)
    err: np.ndarray     # (n,)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        rad = np.sum(np.abs(self.gens), axis=1) + self.err
        return self.center - rad, self.center + rad


def _pad_gens(g: np.ndarray, k: int) -> np.ndarray:
    if g.shape[1] == k:
        return g
    out = np.zeros((g.shape[0], k), dtype=np.float64)
    out[:, : g.shape[1]] = g
    return out


def propagate_zonotope_pair(
    a: DeepReLUMLP, b: DeepReLUMLP, lo: np.ndarray, hi: np.ndarray
) -> tuple[ZonoVec, ZonoVec]:
    d = len(lo)
    c0 = 0.5 * (lo + hi)
    r0 = 0.5 * (hi - lo)
    g0 = np.diag(r0)
    e0 = np.zeros(d, dtype=np.float64)

    same_arch = (
        len(a.layers) == len(b.layers)
        and all(la.weight.shape == lb.weight.shape and la.is_relu == lb.is_relu for la, lb in zip(a.layers, b.layers))
    )

    def affine_step(z: ZonoVec, lay: DenseLayer) -> ZonoVec:
        zlo, zhi = z.bounds()
        c = lay.weight @ z.center + lay.bias
        g = lay.weight @ z.gens
        e = np.abs(lay.weight) @ z.err + np.array(
            [t8_row_margin(lay.weight[r], lay.bias[r], zlo, zhi) for r in range(lay.weight.shape[0])],
            dtype=np.float64,
        )
        return ZonoVec(c, g, e)

    if same_arch:
        za = ZonoVec(c0.copy(), g0.copy(), e0.copy())
        zb = ZonoVec(c0.copy(), g0.copy(), e0.copy())
        for lay_a, lay_b in zip(a.layers, b.layers):
            pa = affine_step(za, lay_a)
            pb = affine_step(zb, lay_b)
            if not lay_a.is_relu:
                za, zb = pa, pb
                continue
            la, ua = pa.bounds()
            lb, ub = pb.bounds()
            out_d = lay_a.weight.shape[0]
            k_cur = max(pa.gens.shape[1], pb.gens.shape[1])
            ga = _pad_gens(pa.gens, k_cur)
            gb = _pad_gens(pb.gens, k_cur)
            extra_a: list[tuple[int, float]] = []
            extra_b: list[tuple[int, float]] = []
            ca, cb = pa.center.copy(), pb.center.copy()
            ea, eb = pa.err.copy(), pb.err.copy()
            next_sym = k_cur
            for r in range(out_d):
                identical = (
                    ca[r] == cb[r]
                    and ea[r] == eb[r]
                    and np.array_equal(ga[r], gb[r])
                )
                if identical:
                    if ua[r] <= 0.0:
                        ca[r] = cb[r] = 0.0
                        ga[r, :] = gb[r, :] = 0.0
                        ea[r] = eb[r] = 0.0
                    elif la[r] < 0.0 < ua[r]:
                        lam = ua[r] / (ua[r] - la[r])
                        mu = (-la[r] * ua[r]) / (2.0 * (ua[r] - la[r]))
                        ca[r] = cb[r] = lam * ca[r] + mu
                        ga[r, :] *= lam
                        gb[r, :] *= lam
                        ea[r] = eb[r] = lam * ea[r]
                        extra_a.append((r, mu))
                        extra_b.append((r, mu))
                        next_sym += 1
                else:
                    if ua[r] <= 0.0:
                        ca[r] = 0.0
                        ga[r, :] = 0.0
                        ea[r] = 0.0
                    elif la[r] < 0.0 < ua[r]:
                        lam = ua[r] / (ua[r] - la[r])
                        mu = (-la[r] * ua[r]) / (2.0 * (ua[r] - la[r]))
                        ca[r] = lam * ca[r] + mu
                        ga[r, :] *= lam
                        ea[r] *= lam
                        extra_a.append((r, mu))
                        next_sym += 1
                    if ub[r] <= 0.0:
                        cb[r] = 0.0
                        gb[r, :] = 0.0
                        eb[r] = 0.0
                    elif lb[r] < 0.0 < ub[r]:
                        lam = ub[r] / (ub[r] - lb[r])
                        mu = (-lb[r] * ub[r]) / (2.0 * (ub[r] - lb[r]))
                        cb[r] = lam * cb[r] + mu
                        gb[r, :] *= lam
                        eb[r] *= lam
                        extra_b.append((r, mu))
                        next_sym += 1
            # Rebuild padded generator matrices with exact shared vs distinct symbol indices
            ga_new = np.zeros((out_d, next_sym), dtype=np.float64)
            gb_new = np.zeros((out_d, next_sym), dtype=np.float64)
            ga_new[:, :k_cur] = ga
            gb_new[:, :k_cur] = gb
            col = k_cur
            # Replay symbol assignments cleanly
            ia = ib = 0
            for r in range(out_d):
                identical = (
                    pa.center[r] == pb.center[r]
                    and pa.err[r] == pb.err[r]
                    and np.array_equal(pa.gens[r], pb.gens[r])
                )
                if identical:
                    if la[r] < 0.0 < ua[r]:
                        _, mu = extra_a[ia]
                        ga_new[r, col] = mu
                        gb_new[r, col] = mu
                        ia += 1
                        ib += 1
                        col += 1
                else:
                    if la[r] < 0.0 < ua[r]:
                        _, mu = extra_a[ia]
                        ga_new[r, col] = mu
                        ia += 1
                        col += 1
                    if lb[r] < 0.0 < ub[r]:
                        _, mu = extra_b[ib]
                        gb_new[r, col] = mu
                        ib += 1
                        col += 1
            za = ZonoVec(ca, ga_new, ea)
            zb = ZonoVec(cb, gb_new, eb)
        return za, zb

    # Different-architecture mode: shared input symbols 0..d-1, separate ReLU symbols
    def prop_single(model: DeepReLUMLP, sym_offset: int) -> tuple[ZonoVec, int]:
        z = ZonoVec(c0.copy(), g0.copy(), e0.copy())
        cur_sym = sym_offset
        for lay in model.layers:
            p = affine_step(z, lay)
            if not lay.is_relu:
                z = p
                continue
            lo_p, hi_p = p.bounds()
            out_d = lay.weight.shape[0]
            k_in = p.gens.shape[1]
            c = p.center.copy()
            e = p.err.copy()
            crossing: list[tuple[int, int, float]] = []
            g_scaled = p.gens.copy()
            for r in range(out_d):
                if hi_p[r] <= 0.0:
                    c[r] = 0.0
                    g_scaled[r, :] = 0.0
                    e[r] = 0.0
                elif lo_p[r] < 0.0 < hi_p[r]:
                    lam = hi_p[r] / (hi_p[r] - lo_p[r])
                    mu = (-lo_p[r] * hi_p[r]) / (2.0 * (hi_p[r] - lo_p[r]))
                    c[r] = lam * c[r] + mu
                    g_scaled[r, :] *= lam
                    e[r] *= lam
                    crossing.append((r, cur_sym, mu))
                    cur_sym += 1
            g_new = np.zeros((out_d, max(k_in, cur_sym)), dtype=np.float64)
            g_new[:, :k_in] = g_scaled
            for r, sym_idx, mu in crossing:
                g_new[r, sym_idx] = mu
            z = ZonoVec(c, g_new, e)
        return z, cur_sym

    za, next_s = prop_single(a, d)
    zb, _ = prop_single(b, next_s)
    return za, zb


def diff_zonotope_bnb(
    a: DeepReLUMLP,
    b: DeepReLUMLP,
    lo: np.ndarray,
    hi: np.ndarray,
    eps_tol: float,
    max_boxes: int = 128,
) -> dict[str, Any]:
    import heapq

    def eval_box(blo: np.ndarray, bhi: np.ndarray) -> tuple[float, bool, float | None]:
        za, zb = propagate_zonotope_pair(a, b, blo, bhi)
        k = max(za.gens.shape[1], zb.gens.shape[1])
        ga, gb = _pad_gens(za.gens, k), _pad_gens(zb.gens, k)
        d_out = len(za.center)
        ub_max = 0.0
        for o in range(d_out):
            if za.center[o] == zb.center[o] and za.err[o] == zb.err[o] and np.array_equal(ga[o], gb[o]):
                ub_o = 0.0
            else:
                dc = za.center[o] - zb.center[o]
                rad = float(np.sum(np.abs(ga[o] - gb[o]))) + float(za.err[o] + zb.err[o])
                ub_o = max(abs(dc - rad), abs(dc + rad))
            ub_max = max(ub_max, ub_o)
        top1_ok = False
        min_margin = None
        if d_out >= 2:
            best_c = int(np.argmax(za.center))
            min_m = float("inf")
            for c in range(d_out):
                if c == best_c:
                    continue
                mc = float(za.center[best_c] - za.center[c])
                mrad = float(np.sum(np.abs(ga[best_c] - ga[c]))) + float(za.err[best_c] + za.err[c])
                min_m = min(min_m, mc - mrad)
            min_margin = min_m
            top1_ok = min_m > 2.0 * ub_max and min_m > 0.0
        return ub_max, top1_ok, min_margin

    ub0, t1_0, m0 = eval_box(lo, hi)
    heap: list[tuple[float, int, np.ndarray, np.ndarray, bool, float | None]] = [
        (-ub0, 0, lo.copy(), hi.copy(), t1_0, m0)
    ]
    boxes = 1
    uid = 1
    while heap and (-heap[0][0]) > eps_tol and boxes + 2 <= max_boxes:
        neg_ub, _, blo, bhi, _, _ = heapq.heappop(heap)
        mid_pt = 0.5 * (blo + bhi)
        ya = a.forward(mid_pt[None, :])[0]
        yb = b.forward(mid_pt[None, :])[0]
        if float(np.max(np.abs(ya - yb))) > eps_tol:
            return {
                "status": "refuted_with_counterexample",
                "max_diff_ub": -neg_ub,
                "boxes_evaluated": boxes,
                "counterexample_diff": float(np.max(np.abs(ya - yb))),
                "top1_certified": False,
            }
        dim = int(np.argmax(bhi - blo))
        mid = 0.5 * (blo[dim] + bhi[dim])
        lo1, hi1 = blo.copy(), bhi.copy()
        hi1[dim] = mid
        lo2, hi2 = blo.copy(), bhi.copy()
        lo2[dim] = mid
        for clo, chi in ((lo1, hi1), (lo2, hi2)):
            cub, ct1, cm = eval_box(clo, chi)
            heapq.heappush(heap, (-cub, uid, clo, chi, ct1, cm))
            uid += 1
            boxes += 1

    worst_ub = max(-item[0] for item in heap)
    all_t1 = all(item[4] for item in heap) and a.d_out >= 2
    margins = [item[5] for item in heap if item[5] is not None]
    return {
        "status": "verified_equivalent" if worst_ub <= eps_tol else "inconclusive_within_budget",
        "max_diff_ub": float(worst_ub),
        "boxes_evaluated": boxes,
        "top1_certified": bool(all_t1),
        "min_margin_a": float(min(margins)) if margins else None,
    }


def run_experiment_r1() -> dict[str, Any]:
    rng = np.random.default_rng(20261219)
    # 3-layer 2D -> 6 -> 6 -> 3 classifier with clear margin on [0.2, 1.0] x [-0.5, 0.5]
    l0 = DenseLayer(
        weight=np.array(
            [[1.2, 0.3], [-0.5, 1.1], [0.8, -0.7], [-1.0, -0.4], [0.6, 0.9], [0.0, 0.0]],
            dtype=np.float64,
        ),
        bias=np.array([-0.1, 0.2, -0.25, 0.15, -0.3, -50.0], dtype=np.float64),
        is_relu=True,
    )
    l1 = DenseLayer(
        weight=np.array(
            [
                [0.9, -0.4, 0.5, 0.2, -0.3, 0.0],
                [-0.3, 0.8, 0.4, -0.5, 0.6, 0.0],
                [0.5, 0.6, -0.7, 0.3, 0.2, 0.0],
                [-0.6, 0.2, 0.8, 0.7, -0.4, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        bias=np.array([0.1, -0.1, 0.2, -0.15, -50.0], dtype=np.float64),
        is_relu=True,
    )
    l2 = DenseLayer(
        weight=np.array(
            [
                [1.1, 0.4, 0.5, -0.3, 0.0],
                [-0.5, 0.7, -0.4, 0.6, 0.0],
                [-0.4, -0.6, 0.3, 0.5, 0.0],
            ],
            dtype=np.float64,
        ),
        bias=np.array([3.2, -0.6, -1.1], dtype=np.float64),
        is_relu=False,
    )
    base = DeepReLUMLP([l0, l1, l2])

    lo_full = np.array([-1.0, -1.0])
    hi_full = np.array([1.0, 1.0])

    # R1a: Identical models (wrapping explosion check)
    r1a = {
        "naive_independent_ibp_ub": naive_independent_ibp_diff(base, base, lo_full, hi_full),
        "coupled_diff_ibp_ub": coupled_diff_ibp(base, base, lo_full, hi_full),
        "diff_zonotope_1box": diff_zonotope_bnb(base, base, lo_full, hi_full, 1e-9, max_boxes=1),
    }

    # R1b: Localized dead-lane patch on invariant sub-box I = [-1.0, 0.2] x [-1.0, 1.0]
    # Patch activates only for x0 > 0.4 via reserved dead chain [5, 4]
    patched = DeepReLUMLP(
        [
            DenseLayer(l0.weight.copy(), l0.bias.copy(), True),
            DenseLayer(l1.weight.copy(), l1.bias.copy(), True),
            DenseLayer(l2.weight.copy(), l2.bias.copy(), False),
        ]
    )
    patched.layers[0].weight[5] = np.array([1.0, 0.0])
    patched.layers[0].bias[5] = -0.4
    patched.layers[1].weight[4, 5] = 1.0
    patched.layers[1].bias[4] = 0.0
    patched.layers[2].weight[0, 4] = 2.0
    lo_inv = np.array([-1.0, -1.0])
    hi_inv = np.array([0.35, 1.0])  # Strictly inside invariant region x0 <= 0.35 < 0.4
    r1b = {
        "invariant_box": [lo_inv.tolist(), hi_inv.tolist()],
        "naive_independent_ibp_ub": naive_independent_ibp_diff(base, patched, lo_inv, hi_inv),
        "coupled_diff_ibp_ub": coupled_diff_ibp(base, patched, lo_inv, hi_inv),
        "diff_zonotope_1box": diff_zonotope_bnb(base, patched, lo_inv, hi_inv, 1e-9, max_boxes=1),
        "full_box_refutation": diff_zonotope_bnb(base, patched, lo_full, hi_full, 1e-6, max_boxes=32),
    }

    # R1c: Small perturbation (1e-3) -> Tightness comparison + VeryDiff Margin-Certified Top-1
    pert = DeepReLUMLP(
        [
            DenseLayer(l0.weight + 1e-3 * rng.standard_normal(l0.weight.shape), l0.bias.copy(), True),
            DenseLayer(l1.weight + 1e-3 * rng.standard_normal(l1.weight.shape), l1.bias.copy(), True),
            DenseLayer(l2.weight + 1e-3 * rng.standard_normal(l2.weight.shape), l2.bias.copy(), False),
        ]
    )
    lo_cls = np.array([0.2, -0.5])
    hi_cls = np.array([1.0, 0.5])
    naive_c = naive_independent_ibp_diff(base, pert, lo_cls, hi_cls)
    diff_ibp_c = coupled_diff_ibp(base, pert, lo_cls, hi_cls)
    zono_c = diff_zonotope_bnb(base, pert, lo_cls, hi_cls, 0.1, max_boxes=64)
    r1c = {
        "naive_independent_ibp_ub": naive_c,
        "coupled_diff_ibp_ub": diff_ibp_c,
        "diff_zonotope_bnb": zono_c,
        "tightness_gain_diff_ibp_vs_naive": naive_c / max(diff_ibp_c, 1e-15),
        "tightness_gain_zonotope_vs_naive": naive_c / max(zono_c["max_diff_ub"], 1e-15),
    }

    # R1d: Hidden-Symmetry Witness Pair (different L0 breakpoints x=-1 vs x=+3!)
    net_a, net_b = make_hidden_symmetry_pair()
    r1d = {
        "naive_independent_ibp_ub": naive_independent_ibp_diff(net_a, net_b, np.array([-4.0]), np.array([4.0])),
        "diff_zonotope_bnb": diff_zonotope_bnb(net_a, net_b, np.array([-4.0]), np.array([4.0]), 1e-11, max_boxes=64),
    }

    return {"R1a_identical": r1a, "R1b_dead_lane_invariant": r1b, "R1c_perturbed_top1": r1c, "R1d_hidden_symmetry": r1d}


# ---------------------------------------------------------------------------
# R2: Local Identifiability & Hidden Symmetries (Bona-Pellissier 2022 / Grigsby 2023)
# ---------------------------------------------------------------------------

def make_hidden_symmetry_pair() -> tuple[DeepReLUMLP, DeepReLUMLP]:
    net_a = DeepReLUMLP(
        [
            DenseLayer(np.array([[1.0], [-1.0]]), np.array([1.0, -1.0]), True),
            DenseLayer(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([2.0, 2.0]), True),
            DenseLayer(np.array([[1.0, -1.0]]), np.array([0.0]), False),
        ]
    )
    net_b = DeepReLUMLP(
        [
            DenseLayer(np.array([[1.0], [-1.0]]), np.array([-3.0, 3.0]), True),
            DenseLayer(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([5.0, 1.0]), True),
            DenseLayer(np.array([[1.0, -1.0]]), np.array([0.0]), False),
        ]
    )
    return net_a, net_b


def compute_batch_functional_dim(model: DeepReLUMLP, X: np.ndarray, rtol: float = 1e-9) -> dict[str, Any]:
    """Exact analytical parameter Jacobian D_theta f_theta(X) and SVD rank on smooth points
    (filtering measure-zero ReLU kink points where |pre| <= 1e-12, matching Rust identifiability.rs)."""
    p_total = model.total_params
    n_layers = len(model.layers)
    d_out = model.d_out

    acts_raw = [X]
    pres_raw = []
    smooth_mask = np.ones(X.shape[0], dtype=bool)
    for lay in model.layers:
        pre = acts_raw[-1] @ lay.weight.T + lay.bias
        if lay.is_relu:
            smooth_mask &= np.all(np.abs(pre) > 1e-12, axis=1)
        pres_raw.append(pre)
        acts_raw.append(np.maximum(0.0, pre) if lay.is_relu else pre)

    acts = [a[smooth_mask] for a in acts_raw]
    pres = [p[smooth_mask] for p in pres_raw]
    n = int(acts[0].shape[0])

    offsets = []
    cur = 0
    for lay in model.layers:
        offsets.append((cur, cur + lay.weight.size))
        cur += lay.weight.size + lay.bias.size

    J = np.zeros((n * d_out, p_total), dtype=np.float64)
    for o in range(d_out):
        g = np.zeros((n, d_out), dtype=np.float64)
        g[:, o] = 1.0
        for li in range(n_layers - 1, -1, -1):
            lay = model.layers[li]
            w_off, b_off = offsets[li]
            gp = g * (pres[li] > 0.0) if lay.is_relu else g
            # grad w: (n, out, in) -> flatten (n, out*in)
            gw = (gp[:, :, None] * acts[li][:, None, :]).reshape(n, -1)
            J[o * n : (o + 1) * n, w_off : w_off + lay.weight.size] = gw
            J[o * n : (o + 1) * n, b_off : b_off + lay.bias.size] = gp
            g = gp @ lay.weight

    svals = np.linalg.svd(J, compute_uv=False)
    max_sv = float(svals[0]) if len(svals) else 0.0
    rank = int(np.sum(svals > rtol * max(max_sv, 1.0)))
    trivial_scale_dof = sum(int(l.weight.shape[0]) for l in model.layers[:-1])
    expected_max = p_total - trivial_scale_dof
    dead_units = sum(int(np.sum(np.all(pres[li] <= 0.0, axis=0))) for li in range(n_layers - 1))
    return {
        "total_params": p_total,
        "trivial_scaling_dof": trivial_scale_dof,
        "expected_max_identifiable_dim": expected_max,
        "batch_functional_dim": rank,
        "hidden_symmetry_deficit": int(max(0, expected_max - rank)),
        "has_hidden_symmetry": bool(rank < expected_max),
        "dead_units_on_batch": dead_units,
    }


def run_experiment_r2() -> dict[str, Any]:
    rng = np.random.default_rng(20261220)
    # 1. Explicit Hidden-Symmetry Witness Pair (probe across FULL [-4, 4] so 0 dead units!)
    net_a, net_b = make_hidden_symmetry_pair()
    xs = np.linspace(-4.0, 4.0, 1001)[:, None]
    max_pt_diff = float(np.max(np.abs(net_a.forward(xs) - net_b.forward(xs))))
    id_a = compute_batch_functional_dim(net_a, xs[::8])
    id_b = compute_batch_functional_dim(net_b, xs[::8])

    # 2. Depth & Bottleneck Scaling Sweep (Grigsby et al. ICML 2023 empirical verification)
    # Compare d_in=3 across:
    #   - Wide architectures (width h=4 >= d_in=3) for L = 1, 2, 3, 4
    #   - Bottleneck architectures (width h=2 < d_in=3) for L = 1, 2, 3
    configs = [
        ("wide_L1_3-4-1", 3, [4]),
        ("wide_L2_3-4-4-1", 3, [4, 4]),
        ("wide_L3_3-4-4-4-1", 3, [4, 4, 4]),
        ("wide_L4_3-4-4-4-4-1", 3, [4, 4, 4, 4]),
        ("bottleneck_L1_3-2-1", 3, [2]),
        ("bottleneck_L2_3-2-2-1", 3, [2, 2]),
        ("bottleneck_L3_3-2-2-2-1", 3, [2, 2, 2]),
    ]
    n_trials = 24
    sweep = {}
    for name, d_in, widths in configs:
        X_probe = rng.uniform(-1.5, 1.5, size=(400, d_in))
        deficits = []
        frac_hidden = 0
        mean_dead = []
        for _ in range(n_trials):
            layers = []
            prev = d_in
            for w in widths:
                W = rng.standard_normal((w, prev)) * math.sqrt(2.0 / prev)
                b = rng.uniform(-0.3, 0.3, size=(w,))
                layers.append(DenseLayer(W, b, True))
                prev = w
            layers.append(DenseLayer(rng.standard_normal((1, prev)) * math.sqrt(1.0 / prev), np.zeros(1), False))
            res = compute_batch_functional_dim(DeepReLUMLP(layers), X_probe)
            deficits.append(res["hidden_symmetry_deficit"])
            mean_dead.append(res["dead_units_on_batch"])
            if res["has_hidden_symmetry"]:
                frac_hidden += 1
        sweep[name] = {
            "d_in": d_in,
            "hidden_widths": widths,
            "n_trials": n_trials,
            "expected_max_identifiable_dim": res["expected_max_identifiable_dim"],
            "fraction_with_hidden_symmetry": frac_hidden / n_trials,
            "mean_hidden_symmetry_deficit": float(np.mean(deficits)),
            "max_hidden_symmetry_deficit": int(np.max(deficits)),
            "mean_dead_units": float(np.mean(mean_dead)),
        }

    return {
        "witness_pair": {
            "max_pointwise_diff_1001_pts": max_pt_diff,
            "net_a_identifiability": id_a,
            "net_b_identifiability": id_b,
        },
        "depth_and_width_sweep": sweep,
    }


# ---------------------------------------------------------------------------
# R3: AlphaEdit Null-Space Projection vs ROME Rank-1 vs Nerune Read-Only Dead-Lane
# ---------------------------------------------------------------------------

def run_experiment_r3() -> dict[str, Any]:
    """
    Compares 3 sequential editing mechanisms on an FFN value-projection layer W in R^{d_out x d}
    with d = 32, d_out = 16, across sequential edits t = 1..8 and varying preserved-key rank n_0:
      1. ROME-style unconstrained rank-1 update: dW = ((v* - W k) k^T) / ||k||^2
      2. AlphaEdit-style null-space projected update (Fang et al. ICLR 2025):
         P_null = I - U_0 U_0^T (exact orthogonal projector onto null space of K_0)
         k_proj = P_null k; dW = ((v* - W k) k_proj^T) / (k_proj^T k)  (if ||k_proj|| > 1e-9)
         For sequential edits, AlphaEdit accumulates previous edited keys into K_prev or projects
         onto null(K_0); we measure BOTH preservation on K_0, retention of prior edits, AND
         unseen OOD leakage on K_ood _|_ span(K_0)!
      3. Nerune Read-Only / Certified Dead-Lane Slot Allocation:
         Base W is 100% Read-Only; each edit t allocates 1 localized ReLU slot
         `delta_v_t * ReLU(u_t^T x - tau_t) / (1 - tau_t)` with unit trigger `u_t = k_t / ||k_t||`
         and margin `tau_t = max_{x in K_0 U K_ood U prev} (u_t^T x) + 0.02` (certified disjoint!).
    """
    rng = np.random.default_rng(20261221)
    d = 32
    d_out = 16
    n_edits = 8

    # Fixed orthonormal basis Q in R^{d x d}
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    W_base = rng.standard_normal((d_out, d)) * 0.25

    results_by_rank: dict[str, Any] = {}
    for n0 in (8, 16, 28, 32):
        # Preserved knowledge keys K_0 occupy span(Q[:, :n0])
        K0 = Q[:, :n0]  # (d, n0)
        Y0_base = W_base @ K0

        # Unseen OOD control keys live in the orthogonal complement when n0 < d, or mixed unit vectors when n0 == d
        if n0 < d:
            n_ood = min(8, d - n0)
            # Mix 50% span(K0) + 50% orthogonal complement so K_ood is NOT in span(K0)
            K_ood_cols = []
            for j in range(n_ood):
                v = 0.6 * Q[:, j % n0] + 0.8 * Q[:, n0 + j]
                v /= np.linalg.norm(v)
                K_ood_cols.append(v)
            K_ood = np.column_stack(K_ood_cols)
        else:
            K_ood = rng.standard_normal((d, 8))
            K_ood /= np.linalg.norm(K_ood, axis=0, keepdims=True)
        Y_ood_base = W_base @ K_ood

        # Sequential edit keys K_edit (8 unit vectors having nonzero overlap with both K_0 and complement)
        K_edit = np.zeros((d, n_edits))
        V_target = np.zeros((d_out, n_edits))
        for t in range(n_edits):
            if n0 < d:
                # 50% along K0 + 50% along null space (so AlphaEdit has nonzero projection!)
                v = 0.5 * Q[:, t % n0] + 0.8660254 * Q[:, n0 + (t % (d - n0))]
                # Add slight distinct component to separate the 8 edit triggers
                v += 0.15 * rng.standard_normal(d)
            else:
                v = rng.standard_normal(d)
            v /= np.linalg.norm(v)
            K_edit[:, t] = v
            V_target[:, t] = rng.standard_normal(d_out)

        # Projector onto null(K_0^T): P_null = I - K0 K0^T (since K0 columns are orthonormal!)
        P_null = np.eye(d) - K0 @ K0.T

        # Method 1: ROME-style unconstrained sequential rank-1 edits
        W_rome = W_base.copy()
        for t in range(n_edits):
            kt = K_edit[:, t]
            residual = V_target[:, t] - W_rome @ kt
            W_rome += np.outer(residual, kt) / float(kt @ kt)

        # Method 2a: AlphaEdit-style null-space projected edits (fixed P_null(K_0))
        W_alpha = W_base.copy()
        alpha_applied = 0
        for t in range(n_edits):
            kt = K_edit[:, t]
            k_proj = P_null @ kt
            denom = float(k_proj @ kt)
            if denom > 1e-9:
                residual = V_target[:, t] - W_alpha @ kt
                W_alpha += np.outer(residual, k_proj) / denom
                alpha_applied += 1

        # Method 2b: AlphaEdit sequential null-space expansion (appends each edited k_t into K_pres
        # so prior edits are ALSO preserved exactly until rank(K_pres) hits d!)
        W_alpha_seq = W_base.copy()
        K_pres = K0.copy()
        alpha_seq_applied = 0
        for t in range(n_edits):
            kt = K_edit[:, t]
            # Orthonormal basis of current K_pres
            U_pres, s_pres, _ = np.linalg.svd(K_pres, full_matrices=False)
            r_pres = int(np.sum(s_pres > 1e-10))
            U_pres = U_pres[:, :r_pres]
            k_proj = kt - U_pres @ (U_pres.T @ kt)
            denom = float(k_proj @ kt)
            if denom > 1e-9:
                residual = V_target[:, t] - W_alpha_seq @ kt
                W_alpha_seq += np.outer(residual, k_proj) / denom
                K_pres = np.column_stack([K_pres, kt])
                alpha_seq_applied += 1

        # Method 3: Nerune Read-Only Base + Localized Certified Dead-Lane Slots
        # W_base is NEVER modified; each edit t adds 1 ReLU slot active only near k_t.
        all_non_edit = np.column_stack([K0, K_ood])
        slots = []
        for t in range(n_edits):
            kt = K_edit[:, t]
            other_edits = np.delete(K_edit, t, axis=1)
            neg_mat = np.column_stack([all_non_edit, other_edits])
            max_neg_cos = float(np.max(kt @ neg_mat))
            # Margin tau strictly separates trigger kt (cos=1.0) from all preserved/OOD/other-edit keys
            tau = min(0.995, 0.5 * (1.0 + max_neg_cos))
            gain = (V_target[:, t] - W_base @ kt) / (1.0 - tau)
            slots.append((kt, tau, gain))

        def eval_nerune(X_cols: np.ndarray) -> np.ndarray:
            Y = W_base @ X_cols
            for u_t, tau_t, g_t in slots:
                act = np.maximum(0.0, u_t @ X_cols - tau_t)  # (N,)
                Y = Y + np.outer(g_t, act)
            return Y

        def metrics_for(Y_edit: np.ndarray, Y_k0: np.ndarray, Y_ood: np.ndarray) -> dict[str, float]:
            return {
                "edit_retention_max_err": float(np.max(np.abs(Y_edit - V_target))),
                "edit_retention_mae": float(np.mean(np.abs(Y_edit - V_target))),
                "preserved_K0_max_err": float(np.max(np.abs(Y_k0 - Y0_base))),
                "preserved_K0_mae": float(np.mean(np.abs(Y_k0 - Y0_base))),
                "unseen_K_ood_max_err": float(np.max(np.abs(Y_ood - Y_ood_base))),
                "unseen_K_ood_mae": float(np.mean(np.abs(Y_ood - Y_ood_base))),
            }

        results_by_rank[f"rank_K0_{n0}_of_{d}"] = {
            "d": d,
            "preserved_rank_n0": n0,
            "nullspace_dim": d - n0,
            "n_sequential_edits": n_edits,
            "rome_unconstrained": metrics_for(W_rome @ K_edit, W_rome @ K0, W_rome @ K_ood),
            "alphaedit_nullspace": {
                "edits_applied": alpha_applied,
                **metrics_for(W_alpha @ K_edit, W_alpha @ K0, W_alpha @ K_ood),
            },
            "alphaedit_sequential_expanding_nullspace": {
                "edits_applied": alpha_seq_applied,
                **metrics_for(W_alpha_seq @ K_edit, W_alpha_seq @ K0, W_alpha_seq @ K_ood),
            },
            "nerune_readonly_slots": {
                "base_weights_modified": False,
                "added_slots": len(slots),
                **metrics_for(eval_nerune(K_edit), eval_nerune(K0), eval_nerune(K_ood)),
            },
        }

    return results_by_rank


# ---------------------------------------------------------------------------
# Experiment R4: Smooth Activations (Softplus / SiLU / tanh-GELU) &
#                Read-Only SwiGLU Residual Overlay Differential Verification
# ---------------------------------------------------------------------------

def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))


def smooth_eval(act: str, z: float, beta: float = 2.0) -> float:
    if act == "softplus":
        bz = beta * z
        if bz > 35.0:
            return bz / beta
        if bz < -35.0:
            return math.exp(bz) / beta
        return (bz + math.log1p(math.exp(-bz))) / beta if bz >= 0.0 else math.log1p(math.exp(bz)) / beta
    if act == "silu":
        return z * _sigmoid(z)
    if act == "gelu":
        c = 0.79788456080286535587989211986876
        u = c * (z + 0.044715 * z * z * z)
        return 0.5 * z * (1.0 + math.tanh(u))
    raise ValueError(act)


def smooth_deriv(act: str, z: float, beta: float = 2.0) -> float:
    if act == "softplus":
        return _sigmoid(beta * z)
    if act == "silu":
        s = _sigmoid(z)
        return s * (1.0 + z * (1.0 - s))
    if act == "gelu":
        c = 0.79788456080286535587989211986876
        u = c * (z + 0.044715 * z * z * z)
        t = math.tanh(u)
        du = c * (1.0 + 3.0 * 0.044715 * z * z)
        return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * du
    raise ValueError(act)


def smooth_eval_interval(act: str, lo: float, hi: float, beta: float = 2.0) -> tuple[float, float]:
    a, b = min(lo, hi), max(lo, hi)
    vals = [smooth_eval(act, a, beta), smooth_eval(act, b, beta)]
    z_star = {"silu": -1.2784645427610738, "gelu": -0.75246142121225545}.get(act)
    if z_star is not None and a <= z_star <= b:
        vals.append(smooth_eval(act, z_star, beta))
    y_lo, y_hi = min(vals), max(vals)
    slack = 1e-13 * (1.0 + max(abs(y_lo), abs(y_hi)))
    return y_lo - slack, y_hi + slack


def smooth_deriv_interval(act: str, lo: float, hi: float, beta: float = 2.0) -> tuple[float, float]:
    a, b = min(lo, hi), max(lo, hi)
    vals = [smooth_deriv(act, a, beta), smooth_deriv(act, b, beta)]
    infs = {"silu": (-2.399357280515467, 2.399357280515467), "gelu": (-1.4185040087908285, 1.4185040087908285)}.get(act, ())
    for zi in infs:
        if a <= zi <= b:
            vals.append(smooth_deriv(act, zi, beta))
    s_lo, s_hi = min(vals), max(vals)
    slack = 1e-13 * (1.0 + max(abs(s_lo), abs(s_hi)))
    return s_lo - slack, s_hi + slack


def _interval_mul(al: float, ah: float, bl: float, bh: float) -> tuple[float, float]:
    prods = (al * bl, al * bh, ah * bl, ah * bh)
    lo, hi = min(prods), max(prods)
    slack = 4.0 * 2.220446049250313e-16 * max(abs(lo), abs(hi))
    return lo - slack, hi + slack


def _smooth_ibp_layers(layers: list[tuple[np.ndarray, np.ndarray, str | None]], lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cur_lo = lo.copy()
    cur_hi = hi.copy()
    for W, b, act in layers:
        w_pos = np.maximum(W, 0.0)
        w_neg = np.minimum(W, 0.0)
        zl = w_pos @ cur_lo + w_neg @ cur_hi + b
        zu = w_pos @ cur_hi + w_neg @ cur_lo + b
        mag = np.maximum(np.abs(cur_lo), np.abs(cur_hi))
        margin = (W.shape[1] + 2) * 2.220446049250313e-16 * (np.abs(W) @ mag + np.abs(b))
        zl -= margin
        zu += margin
        if act is None:
            cur_lo, cur_hi = zl, zu
        else:
            nl = np.empty_like(zl)
            nh = np.empty_like(zu)
            for r in range(W.shape[0]):
                nl[r], nh[r] = smooth_eval_interval(act, float(zl[r]), float(zu[r]))
            cur_lo, cur_hi = nl, nh
    return cur_lo, cur_hi


def _coupled_smooth_diff_ibp(
    layers_a: list[tuple[np.ndarray, np.ndarray, str | None]],
    layers_b: list[tuple[np.ndarray, np.ndarray, str | None]],
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    al, ah = lo.copy(), hi.copy()
    bl, bh = lo.copy(), hi.copy()
    dl, dh = np.zeros_like(lo), np.zeros_like(hi)
    for (Wa, ba, act), (Wb, bb, _) in zip(layers_a, layers_b):
        wa_p, wa_n = np.maximum(Wa, 0.0), np.minimum(Wa, 0.0)
        wb_p, wb_n = np.maximum(Wb, 0.0), np.minimum(Wb, 0.0)
        dW = Wa - Wb
        db = ba - bb
        dw_p, dw_n = np.maximum(dW, 0.0), np.minimum(dW, 0.0)

        za_l = wa_p @ al + wa_n @ ah + ba
        za_u = wa_p @ ah + wa_n @ al + ba
        zb_l = wb_p @ bl + wb_n @ bh + bb
        zb_u = wb_p @ bh + wb_n @ bl + bb
        zd_l = wa_p @ dl + wa_n @ dh + dw_p @ bl + dw_n @ bh + db
        zd_u = wa_p @ dh + wa_n @ dl + dw_p @ bh + dw_n @ bl + db

        m_a = (Wa.shape[1] + 2) * 2.220446049250313e-16 * (np.abs(Wa) @ np.maximum(np.abs(al), np.abs(ah)) + np.abs(ba))
        m_b = (Wb.shape[1] + 2) * 2.220446049250313e-16 * (np.abs(Wb) @ np.maximum(np.abs(bl), np.abs(bh)) + np.abs(bb))
        za_l -= m_a
        za_u += m_a
        zb_l -= m_b
        zb_u += m_b

        exact_zero = (np.all(dW == 0.0, axis=1) & (db == 0.0)) & (np.all(dl == 0.0) and np.all(dh == 0.0))
        m_d = (Wa.shape[1] + 2) * 2.220446049250313e-16 * (
            np.abs(Wa) @ np.maximum(np.abs(dl), np.abs(dh))
            + np.abs(dW) @ np.maximum(np.abs(bl), np.abs(bh))
            + np.abs(db)
        )
        zd_l = np.where(exact_zero, 0.0, zd_l - m_d)
        zd_u = np.where(exact_zero, 0.0, zd_u + m_d)

        if act is None:
            al, ah, bl, bh, dl, dh = za_l, za_u, zb_l, zb_u, zd_l, zd_u
        else:
            nal, nah, nbl, nbh, ndl, ndh = (np.empty_like(za_l) for _ in range(6))
            for r in range(Wa.shape[0]):
                nal[r], nah[r] = smooth_eval_interval(act, float(za_l[r]), float(za_u[r]))
                nbl[r], nbh[r] = smooth_eval_interval(act, float(zb_l[r]), float(zb_u[r]))
                if zd_l[r] == 0.0 and zd_u[r] == 0.0:
                    ndl[r], ndh[r] = 0.0, 0.0
                else:
                    sl, sh = smooth_deriv_interval(act, min(float(za_l[r]), float(zb_l[r])), max(float(za_u[r]), float(zb_u[r])))
                    ml, mu = _interval_mul(sl, sh, float(zd_l[r]), float(zd_u[r]))
                    hl, hu = nal[r] - nbh[r], nah[r] - nbl[r]
                    ol, ou = max(ml, hl), min(mu, hu)
                    ndl[r], ndh[r] = (ol, ou) if ol <= ou else (ml, mu)
            al, ah, bl, bh, dl, dh = nal, nah, nbl, nbh, ndl, ndh
    return float(np.max(np.maximum(np.abs(dl), np.abs(dh)))), al, ah


def run_experiment_r4() -> dict:
    """R4: Smooth Activation (Softplus/SiLU/tanh-GELU) MVT Coupled Diff-IBP &
    Read-Only SwiGLU Residual Overlay Cancellation + 3x BOS Norm-Spike Audit."""
    W1 = np.array([[1.2, -0.7], [-0.9, 1.1], [0.8, 0.6], [-1.1, -0.5]], dtype=np.float64)
    b1 = np.array([0.1, -0.2, 0.3, -0.1], dtype=np.float64)
    W2 = np.array([
        [0.9, -0.5, 0.4, 0.3],
        [-0.6, 1.0, 0.2, -0.4],
        [0.5, 0.6, -0.8, 0.3],
        [-0.3, 0.4, 0.7, 0.8],
    ], dtype=np.float64)
    b2 = np.array([-0.1, 0.2, -0.15, 0.05], dtype=np.float64)
    W3 = np.array([
        [1.1, -0.4, 0.5, 0.2],
        [-0.7, 0.8, -0.3, 0.6],
        [0.3, -0.5, -0.6, 0.9],
    ], dtype=np.float64)
    b3 = np.array([5.0, -0.5, -1.0], dtype=np.float64)

    dW1 = np.array([[1e-3, -1e-3], [1e-3, -1e-3], [1e-3, -1e-3], [1e-3, -1e-3]], dtype=np.float64)
    dW3 = np.array([
        [-5e-4, 5e-4, -5e-4, 5e-4],
        [-5e-4, 5e-4, -5e-4, 5e-4],
        [-5e-4, 5e-4, -5e-4, 5e-4],
    ], dtype=np.float64)

    lo = np.array([-1.0, -1.0], dtype=np.float64)
    hi = np.array([1.0, 1.0], dtype=np.float64)

    r4a_smooth_models = {}
    for act in ("softplus", "silu", "gelu"):
        base_l = [(W1, b1, act), (W2, b2, act), (W3, b3, None)]
        pert_l = [(W1 + dW1, b1, act), (W2, b2, act), (W3 + dW3, b3, None)]

        la_id, ha_id = _smooth_ibp_layers(base_l, lo, hi)
        naive_id = float(np.max(ha_id - la_id))
        coupled_id, _, _ = _coupled_smooth_diff_ibp(base_l, base_l, lo, hi)

        la_p, ha_p = _smooth_ibp_layers(base_l, lo, hi)
        lb_p, hb_p = _smooth_ibp_layers(pert_l, lo, hi)
        naive_p = float(np.max(np.maximum(np.abs(ha_p - lb_p), np.abs(hb_p - la_p))))
        coupled_p, out_la, out_ha = _coupled_smooth_diff_ibp(base_l, pert_l, lo, hi)
        min_margin = float(min(out_la[0] - out_ha[1], out_la[0] - out_ha[2]))
        top1_cert = min_margin > 2.0 * coupled_p

        r4a_smooth_models[act] = {
            "identical_naive_ibp_ub": naive_id,
            "identical_coupled_mvt_diff_ibp_ub": coupled_id,
            "perturbed_naive_ibp_ub": naive_p,
            "perturbed_coupled_mvt_diff_ibp_ub": coupled_p,
            "tightness_gain_vs_naive": naive_p / coupled_p if coupled_p > 0.0 else float("inf"),
            "min_margin_class0": min_margin,
            "top1_certified": bool(top1_cert),
        }

    # R4b: Read-Only SwiGLU Residual Overlay Cancellation vs Naive IBP (Qwen2.5/SmolLM2 block)
    Wg = np.array([
        [0.8, -0.5, 0.3, 0.4], [-0.6, 0.9, 0.2, -0.3], [0.5, 0.4, -0.7, 0.6],
        [-0.4, -0.6, 0.8, 0.5], [0.7, 0.2, 0.5, -0.8], [-0.3, 0.7, -0.4, 0.9],
    ], dtype=np.float64)
    Wu = np.array([
        [0.6, 0.4, -0.5, 0.3], [0.5, -0.7, 0.4, 0.2], [-0.4, 0.8, 0.6, -0.3],
        [0.7, 0.3, -0.2, 0.8], [-0.5, 0.6, 0.7, 0.4], [0.4, -0.5, 0.8, -0.6],
    ], dtype=np.float64)
    Wd = np.array([
        [0.5, -0.4, 0.6, -0.3, 0.7, 0.2],
        [-0.3, 0.8, -0.5, 0.4, -0.2, 0.6],
        [0.4, 0.3, 0.5, -0.7, 0.6, -0.4],
        [-0.6, 0.5, 0.2, 0.8, -0.4, 0.5],
    ], dtype=np.float64)

    def swiglu_base_ibp(blo: np.ndarray, bhi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hl = np.empty(6)
        hh = np.empty(6)
        for j in range(6):
            gl = float(np.maximum(Wg[j], 0.0) @ blo + np.minimum(Wg[j], 0.0) @ bhi)
            gu = float(np.maximum(Wg[j], 0.0) @ bhi + np.minimum(Wg[j], 0.0) @ blo)
            ul = float(np.maximum(Wu[j], 0.0) @ blo + np.minimum(Wu[j], 0.0) @ bhi)
            uu = float(np.maximum(Wu[j], 0.0) @ bhi + np.minimum(Wu[j], 0.0) @ blo)
            al, au = smooth_eval_interval("silu", gl, gu)
            hl[j], hh[j] = _interval_mul(al, au, ul, uu)
        ol = blo + np.maximum(Wd, 0.0) @ hl + np.minimum(Wd, 0.0) @ hh
        oh = bhi + np.maximum(Wd, 0.0) @ hh + np.minimum(Wd, 0.0) @ hl
        return ol, oh

    def slot_delta_ub(wg: np.ndarray, bg: float, w_down: np.ndarray, blo: np.ndarray, bhi: np.ndarray) -> tuple[float, float]:
        gl = float(np.maximum(wg, 0.0) @ blo + np.minimum(wg, 0.0) @ bhi + bg)
        gu = float(np.maximum(wg, 0.0) @ bhi + np.minimum(wg, 0.0) @ blo + bg)
        al, au = smooth_eval_interval("silu", gl, gu)
        return float(np.max(np.abs(w_down)) * max(abs(al), abs(au))), gu

    wg_homog = np.array([20.0, 0.0, 0.0, 0.0])
    wd_slot = np.array([0.0, 0.8, -0.6, 0.0])
    inv_lo = np.array([-1.0, -1.0, -1.0, -1.0])
    inv_hi = np.array([-0.6, 1.0, 1.0, 1.0])
    base_lo, base_hi = swiglu_base_ibp(inv_lo, inv_hi)
    cancelled_ub, _ = slot_delta_ub(wg_homog, 0.0, wd_slot, inv_lo, inv_hi)
    naive_swiglu_ub = float(np.max(base_hi - base_lo)) + cancelled_ub

    # R4c: 3x BOS norm-spike contrast (SmolLM2-135M mechanism)
    sp_h_lo, sp_h_hi = np.array([-0.6, -0.5, -0.5, -0.5]), np.array([-0.5, 0.5, 0.5, 0.5])
    homog_1x_ub, homog_1x_gu = slot_delta_ub(wg_homog, 0.0, wd_slot, sp_h_lo, sp_h_hi)
    homog_3x_ub, homog_3x_gu = slot_delta_ub(wg_homog, 0.0, wd_slot, 3.0 * sp_h_lo, 3.0 * sp_h_hi)

    wg_bias = np.array([10.0, 0.0, 0.0, 0.0])
    sp_b_lo, sp_b_hi = np.array([0.6, -0.5, -0.5, -0.5]), np.array([0.7, 0.5, 0.5, 0.5])
    bias_1x_ub, bias_1x_gu = slot_delta_ub(wg_bias, -8.0, wd_slot, sp_b_lo, sp_b_hi)
    bias_3x_ub, bias_3x_gu = slot_delta_ub(wg_bias, -8.0, wd_slot, 3.0 * sp_b_lo, 3.0 * sp_b_hi)

    # R4d: CE20 witness — SiLU and tanh-GELU exceed ReLU's [0, 1] derivative range
    gelu_diff_12_16 = smooth_eval("gelu", 1.6) - smooth_eval("gelu", 1.2)
    silu_diff_22_26 = smooth_eval("silu", 2.6) - smooth_eval("silu", 2.2)

    return {
        "R4a_deep_smooth_mvt_diff_ibp": r4a_smooth_models,
        "R4b_readonly_swiglu_overlay_cancellation": {
            "naive_independent_ibp_ub": naive_swiglu_ub,
            "cancelled_diff_ub": cancelled_ub,
            "tightness_gain_vs_naive": naive_swiglu_ub / cancelled_ub,
        },
        "R4c_bos_norm_spike_3x_contrast": {
            "bias_free_homogeneous": {
                "gate_upper_1x": homog_1x_gu,
                "gate_upper_3x": homog_3x_gu,
                "delta_ub_1x": homog_1x_ub,
                "delta_ub_3x": homog_3x_ub,
                "stayed_nonpositive": homog_3x_gu <= 0.0,
            },
            "additive_bias": {
                "gate_upper_1x": bias_1x_gu,
                "gate_upper_3x": bias_3x_gu,
                "delta_ub_1x": bias_1x_ub,
                "delta_ub_3x": bias_3x_ub,
                "stayed_nonpositive": bias_3x_gu <= 0.0,
            },
        },
        "R4d_ce20_unit_slope_refutation": {
            "gelu_diff_on_1p2_to_1p6": gelu_diff_12_16,
            "exceeds_unit_lip_0p4": gelu_diff_12_16 > 0.4,
            "silu_diff_on_2p2_to_2p6": silu_diff_22_26,
            "silu_exceeds_unit_lip_0p4": silu_diff_22_26 > 0.4,
            "gelu_max_deriv_at_z_inf": smooth_deriv("gelu", 1.4185040087908285),
            "silu_max_deriv_at_z_inf": smooth_deriv("silu", 2.399357280515467),
        },
    }


def _looped_diff_ibp(
    PW: np.ndarray, pb: np.ndarray,
    Win_a: np.ndarray, bin_a: np.ndarray, Wout_a: np.ndarray, bout_a: np.ndarray,
    Win_b: np.ndarray, bin_b: np.ndarray, Wout_b: np.ndarray, bout_b: np.ndarray,
    CW: np.ndarray, cb: np.ndarray,
    alpha: float, has_residual: bool, act: str,
    lo: np.ndarray, hi: np.ndarray, loops: int,
) -> dict:
    d_s = PW.shape[0]
    d_inj = Win_a.shape[1] - d_s
    d_h = Win_a.shape[0]
    eps = 2.220446049250313e-16

    def aff_ibp(W: np.ndarray, b: np.ndarray, xl: np.ndarray, xu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        wp, wn = np.maximum(W, 0.0), np.minimum(W, 0.0)
        zl = wp @ xl + wn @ xu + b
        zu = wp @ xu + wn @ xl + b
        m = (W.shape[1] + 2) * eps * (np.abs(W) @ np.maximum(np.abs(xl), np.abs(xu)) + np.abs(b))
        return zl - m, zu + m

    ha_l, ha_u = aff_ibp(PW, pb, lo, hi)
    hb_l, hb_u = ha_l.copy(), ha_u.copy()
    dh_l, dh_u = np.zeros(d_s), np.zeros(d_s)
    max_step_lip = 0.0
    max_step_delta = 0.0

    for _ in range(loops):
        ia_l = np.concatenate([ha_l, lo]) if d_inj > 0 else ha_l
        ia_u = np.concatenate([ha_u, hi]) if d_inj > 0 else ha_u
        ib_l = np.concatenate([hb_l, lo]) if d_inj > 0 else hb_l
        ib_u = np.concatenate([hb_u, hi]) if d_inj > 0 else hb_u
        di_l = np.concatenate([dh_l, np.zeros(d_inj)]) if d_inj > 0 else dh_l
        di_u = np.concatenate([dh_u, np.zeros(d_inj)]) if d_inj > 0 else dh_u

        pla, pua = aff_ibp(Win_a, bin_a, ia_l, ia_u)
        plb, pub = aff_ibp(Win_b, bin_b, ib_l, ib_u)
        dWin = Win_a - Win_b
        dbin = bin_a - bin_b
        exact_in = (np.all(dWin == 0.0, axis=1) & (dbin == 0.0)) & (np.all(di_l == 0.0) and np.all(di_u == 0.0))
        t1l, t1u = aff_ibp(Win_a, dbin, di_l, di_u)
        t2l, t2u = aff_ibp(dWin, np.zeros(d_h), ib_l, ib_u)
        zdl = np.where(exact_in, 0.0, t1l + t2l)
        zdu = np.where(exact_in, 0.0, t1u + t2u)

        dw_bl, dw_bu = aff_ibp(dWin, dbin, ib_l, ib_u)
        d_in_abs = np.maximum(np.abs(dw_bl), np.abs(dw_bu))

        za_l, za_u, zb_l, zb_u, da_l, da_u, s_max = (np.empty(d_h) for _ in range(7))
        for j in range(d_h):
            if act == "relu":
                za_l[j], za_u[j] = max(0.0, float(pla[j])), max(0.0, float(pua[j]))
                zb_l[j], zb_u[j] = max(0.0, float(plb[j])), max(0.0, float(pub[j]))
                s_max[j] = 0.0 if max(float(pua[j]), float(pub[j])) <= 0.0 else 1.0
                if pua[j] <= 0.0 and pub[j] <= 0.0:
                    da_l[j], da_u[j] = 0.0, 0.0
                elif pla[j] >= 0.0 and plb[j] >= 0.0:
                    da_l[j], da_u[j] = zdl[j], zdu[j]
                else:
                    ll, lu = min(0.0, float(zdl[j])), max(0.0, float(zdu[j]))
                    hl, hu = za_l[j] - zb_u[j], za_u[j] - zb_l[j]
                    il, iu = max(ll, hl), min(lu, hu)
                    da_l[j], da_u[j] = (il, iu) if il <= iu else (ll, lu)
            else:
                za_l[j], za_u[j] = smooth_eval_interval(act, float(pla[j]), float(pua[j]))
                zb_l[j], zb_u[j] = smooth_eval_interval(act, float(plb[j]), float(pub[j]))
                sl, sh = smooth_deriv_interval(act, min(float(pla[j]), float(plb[j])), max(float(pua[j]), float(pub[j])))
                s_max[j] = max(abs(sl), abs(sh))
                if zdl[j] == 0.0 and zdu[j] == 0.0:
                    da_l[j], da_u[j] = 0.0, 0.0
                else:
                    ml, mu = _interval_mul(sl, sh, float(zdl[j]), float(zdu[j]))
                    hl, hu = za_l[j] - zb_u[j], za_u[j] - zb_l[j]
                    il, iu = max(ml, hl), min(mu, hu)
                    da_l[j], da_u[j] = (il, iu) if il <= iu else (ml, mu)

        Oa = alpha * Wout_a
        Ob = alpha * Wout_b
        boa = alpha * bout_a
        bob = alpha * bout_b
        step_mat = (np.abs(Oa) * s_max[None, :]) @ np.abs(Win_a[:, :d_s])
        if has_residual:
            step_mat = step_mat + np.eye(d_s)
        max_step_lip = max(max_step_lip, float(np.max(np.sum(step_mat, axis=1))))

        dWo = Oa - Ob
        dbo = boa - bob
        pert_vec = np.abs(dbo) + np.abs(Oa) @ (s_max * d_in_abs) + np.abs(dWo) @ np.maximum(np.abs(zb_l), np.abs(zb_u))
        max_step_delta = max(max_step_delta, float(np.max(pert_vec)))

        fal, fau = aff_ibp(Oa, boa, za_l, za_u)
        fbl, fbu = aff_ibp(Ob, bob, zb_l, zb_u)
        exact_out = (np.all(dWo == 0.0, axis=1) & (dbo == 0.0)) & (np.all(da_l == 0.0) and np.all(da_u == 0.0))
        if has_residual:
            exact_out = exact_out & (dh_l == 0.0) & (dh_u == 0.0)
        o1l, o1u = aff_ibp(Oa, dbo, da_l, da_u)
        o2l, o2u = aff_ibp(dWo, np.zeros(d_s), zb_l, zb_u)
        ndh_l = np.where(exact_out, 0.0, (dh_l if has_residual else 0.0) + o1l + o2l)
        ndh_u = np.where(exact_out, 0.0, (dh_u if has_residual else 0.0) + o1u + o2u)
        ha_l, ha_u = (ha_l + fal, ha_u + fau) if has_residual else (fal, fau)
        hb_l, hb_u = (hb_l + fbl, hb_u + fbu) if has_residual else (fbl, fbu)
        dh_l, dh_u = ndh_l, ndh_u

    yal, yau = aff_ibp(CW, cb, ha_l, ha_u)
    ybl, ybu = aff_ibp(CW, cb, hb_l, hb_u)
    naive_ub = float(np.max(np.maximum(np.abs(yau - ybl), np.abs(ybu - yal))))
    exact_c = np.all(dh_l == 0.0) and np.all(dh_u == 0.0)
    dyl, dyu = aff_ibp(CW, np.zeros_like(cb), dh_l, dh_u)
    coupled_ub = 0.0 if exact_c else float(np.max(np.maximum(np.abs(dyl), np.abs(dyu))))
    coda_lip = float(np.max(np.sum(np.abs(CW), axis=1)))
    geom_sum = sum(max_step_lip ** k for k in range(loops))
    geom_ub = coda_lip * max_step_delta * geom_sum
    uniform_ub = (coda_lip * max_step_delta / (1.0 - max_step_lip)) if max_step_lip < 1.0 else None

    return {
        "loops": loops,
        "naive_ibp_ub": naive_ub,
        "coupled_loop_diff_ibp_ub": coupled_ub,
        "tightness_gain_vs_naive": naive_ub / coupled_ub if coupled_ub > 0.0 else float("inf"),
        "step_lipschitz_ub": max_step_lip,
        "geometric_lipschitz_bound": geom_ub,
        "is_banach_contraction": max_step_lip < 1.0,
        "uniform_all_depth_bound": uniform_ub,
    }


def run_experiment_r5() -> dict:
    """R5: Looped / Recurrent-Depth Transformer (Huginn/Ouro/LoopFormer/DeepLoop)
    & Verified-iWSP CEGIS Continuous-Refutation Benchmark."""
    PW = np.array([[0.5, -0.3], [0.2, 0.4]], dtype=np.float64)
    pb = np.array([0.1, -0.1], dtype=np.float64)
    Win = np.array([[0.6, -0.2, 0.3, 0.1], [-0.3, 0.5, 0.1, 0.4]], dtype=np.float64)
    bin_v = np.array([0.0, 0.0], dtype=np.float64)
    Wout = np.array([[0.5, 0.3], [-0.2, 0.6]], dtype=np.float64)
    bout = np.array([0.0, 0.0], dtype=np.float64)
    CW = np.array([[1.0, -0.5]], dtype=np.float64)
    cb = np.array([0.2], dtype=np.float64)
    lo = np.array([-1.0, -1.0], dtype=np.float64)
    hi = np.array([1.0, 1.0], dtype=np.float64)

    Win_p = Win.copy()
    Win_p[0, 0] += 1e-3
    bout_p = bout.copy()
    bout_p[0] -= 5e-4

    # R5a: Depth sweep r in {1, 2, 4, 8, 16} (contractive SiLU looped transformer)
    r5a_depth_sweep = [
        _looped_diff_ibp(PW, pb, Win, bin_v, Wout, bout, Win_p, bin_v, Wout, bout_p, CW, cb, 0.25, False, "silu", lo, hi, r)
        for r in (1, 2, 4, 8, 16)
    ]

    # R5b: DeepLoop residual-scaling stability contrast across r in {1, 4, 8, 16, 32}
    r5b_deeploop = []
    for r in (1, 4, 8, 16, 32):
        # h_{t+1} = (1 + alpha) * h_t with h_0 = 1.0 (ReLU positive trajectory)
        alpha_dl = (8.0 * r) ** (-0.5)
        alpha_inv = 1.0 / r
        r5b_deeploop.append({
            "loops": r,
            "unscaled_alpha1_h_max": float((1.0 + 1.0) ** r),
            "deeploop_beta_8r_h_max": float((1.0 + alpha_dl) ** r),
            "mean_step_inv_r_h_max": float((1.0 + alpha_inv) ** r),
        })

    # R5c: Ouro / LoopFormer dynamic exit-gate early halting at eta=1e-5
    def run_exit(x: np.ndarray, max_loops: int = 16, eta: float = 1e-5) -> tuple[int, float]:
        h = PW @ x + pb
        h_ref = h.copy()
        for _ in range(max_loops):
            z = Win @ np.concatenate([h_ref, x]) + bin_v
            a = np.array([smooth_eval("silu", float(v)) for v in z])
            h_ref = 0.25 * (Wout @ a + bout)
        executed = 0
        for _ in range(max_loops):
            z = Win @ np.concatenate([h, x]) + bin_v
            a = np.array([smooth_eval("silu", float(v)) for v in z])
            hn = 0.25 * (Wout @ a + bout)
            delta = float(np.max(np.abs(hn - h)))
            h = hn
            executed += 1
            if delta <= eta:
                break
        err = float(np.max(np.abs((CW @ h + cb) - (CW @ h_ref + cb))))
        return executed, err

    probe_pts = [np.array([x0, x1]) for x0 in np.linspace(-1.0, 1.0, 5) for x1 in np.linspace(-1.0, 1.0, 5)]
    exits = [run_exit(p) for p in probe_pts]
    r5c_exit_gate = {
        "max_loops": 16,
        "eta": 1e-5,
        "mean_executed_loops": float(np.mean([e[0] for e in exits])),
        "max_executed_loops": int(max(e[0] for e in exits)),
        "max_output_err_vs_full_r16": float(max(e[1] for e in exits)),
    }

    # R5d: Verified-iWSP (CE22) — finite-grid {-1, 0, 1} passes 100%, continuous witness catches interior error!
    def hat_pulse(x: float) -> float:
        return max(0.0, 1.0 - abs(2.0 * x - 1.0))

    grid_pts = [-1.0, 0.0, 1.0]
    grid_max_err = max(abs(hat_pulse(x)) for x in grid_pts)
    interior_err = abs(hat_pulse(0.5))
    r5d_verified_iwsp = {
        "finite_grid_points": grid_pts,
        "finite_grid_max_err": grid_max_err,
        "finite_grid_claims_pass": grid_max_err == 0.0,
        "continuous_witness_x": 0.5,
        "continuous_witness_err": interior_err,
        "cegis_verifier_refutes": interior_err > 0.0,
    }

    return {
        "R5a_contractive_silu_depth_sweep": r5a_depth_sweep,
        "R5b_deeploop_residual_scaling": r5b_deeploop,
        "R5c_dynamic_exit_gate": r5c_exit_gate,
        "R5d_verified_iwsp_ce22_separation": r5d_verified_iwsp,
    }


def main() -> int:
    obs = {
        "schema": "nerune-research-bidir-audit-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "R1_differential_verification": run_experiment_r1(),
        "R2_identifiability_and_hidden_symmetries": run_experiment_r2(),
        "R3_alphaedit_vs_nerune_sequential_editing": run_experiment_r3(),
        "R4_smooth_and_swiglu_differential_verification": run_experiment_r4(),
        "R5_looped_transformer_and_verified_iwsp": run_experiment_r5(),
    }
    OBS_PATH.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OBS_PATH}")
    print(json.dumps(obs, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
