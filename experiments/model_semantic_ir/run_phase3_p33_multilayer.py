"""Phase 3 (P3-3): Multi-layer (2-hidden-layer) edit-site ablation & cross-layer dead-unit channels.

Compares 5 edit-site strategies on trained 2-hidden-layer ReLU MLPs (2 -> 6 -> 6 -> out)
for both Task A (classification) and Task B (regression), evaluated on BOTH ID ([-1, 1]^2)
and OOD ([-2, 2]^2 \\ [-1, 1]^2):
  1. layer1_only: update (W1, b1) only
  2. layer2_only: update (W2, b2) only
  3. layer3_readout_only: update (W3, b3) only (strictly convex!)
  4. full_network: update all 3 layers jointly
  5. dead_channel_alloc (regression):
     - If both L1 and L2 have enough provably-dead units: allocate isolated L1->L2->out dead channel(s).
     - Else if L2 has dead unit(s) and L1 already has an aligned boundary unit: tap L1 unit -> L2 dead unit -> out!
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.optimize import minimize

from ir_core import make_probe_grid
from phase2_ir_v1 import (
    TwoLayerReLUMLP,
    TwoLayerSemanticIR,
    extract_two_layer_ir,
    train_two_layer_mlp,
)
from run_phase3_p32_ood import sample_ood_shell
from tasks import SemanticEditSpec, freeze_heldout_sets, get_task_a_edits, get_task_b_edits
from writeback import _softmax


def find_two_layer_dead_units(
    model: TwoLayerReLUMLP, probe_steps: int = 81
) -> tuple[list[int], list[int]]:
    """Find provably/probe-dead units in Layer 1 and Layer 2 on [-1, 1]^2."""
    X_probe = make_probe_grid((-1.0, 1.0), steps=probe_steps)
    z1, a1, z2, _, _ = model.forward_details(X_probe)

    l1_l1norm = np.sum(np.abs(model.W1), axis=1)
    dead_l1 = [
        i
        for i in range(model.h1)
        if np.linalg.norm(model.W1[i]) < 1e-9
        or float(l1_l1norm[i] + model.b1[i]) <= 0.0
        or float(np.max(z1[:, i])) <= 0.0
    ]
    dead_l2 = [
        j
        for j in range(model.h2)
        if np.linalg.norm(model.W2[j]) < 1e-9
        or np.linalg.norm(model.W3[:, j]) < 1e-9
        or float(np.max(z2[:, j])) <= 0.0
    ]
    _ = a1
    return dead_l1, dead_l2


def apply_two_layer_dead_channel(
    model: TwoLayerReLUMLP, edit: SemanticEditSpec
) -> tuple[TwoLayerReLUMLP | None, dict[str, Any]]:
    """Allocate a zero-leakage 2-layer dead channel or cross-layer L1-tap -> L2-dead channel."""
    if edit.task_kind != "regression":
        return None, {"applicable": False, "reason": "regression_only"}

    dead_l1, dead_l2 = find_two_layer_dead_units(model)
    t_norm = np.asarray(edit.params["target_normal"], dtype=np.float64)
    t_norm = t_norm / np.linalg.norm(t_norm)
    old_off = float(edit.params["old_hinge_offset"])

    needed = 1 if edit.op_type == "scale_slope" else 2 if edit.op_type == "shift_boundary" else 0
    if needed == 0:
        return None, {"applicable": False, "reason": "unsupported_op"}

    # Mode A: Paired isolated (L1 dead -> L2 dead -> out) channel
    if len(dead_l1) >= needed and len(dead_l2) >= needed:
        edited = model.copy()
        if edit.op_type == "scale_slope":
            d1, d2 = dead_l1[0], dead_l2[0]
            edited.W1[d1] = t_norm
            edited.b1[d1] = old_off
            # Isolate d1 from all existing L2 units, connect solely to d2
            edited.W2[:, d1] = 0.0
            edited.W2[d2, :] = 0.0
            edited.W2[d2, d1] = 1.0
            edited.b2[d2] = 0.0
            edited.W3[0, d2] = float(edit.params["delta_slope"])
        else:
            delta_off = float(edit.params["delta_offset"])
            for k, (off_val, slope_val) in enumerate(((old_off + delta_off, +1.0), (old_off, -1.0))):
                d1, d2 = dead_l1[k], dead_l2[k]
                edited.W1[d1] = t_norm
                edited.b1[d1] = off_val
                edited.W2[:, d1] = 0.0
                edited.W2[d2, :] = 0.0
                edited.W2[d2, d1] = 1.0
                edited.b2[d2] = 0.0
                edited.W3[0, d2] = slope_val
        return edited, {
            "applicable": True,
            "mode": "paired_l1_l2_dead_channel",
            "dead_l1": len(dead_l1),
            "dead_l2": len(dead_l2),
        }

    # Mode B: Cross-layer tap (existing aligned L1 unit -> L2 dead unit -> out) for scale_slope
    if edit.op_type == "scale_slope" and len(dead_l2) >= 1:
        best_i = -1
        best_score = -1.0
        for i in range(model.h1):
            nrm = float(np.linalg.norm(model.W1[i]))
            if nrm < 1e-9:
                continue
            n_hat = model.W1[i] / nrm
            c_hat = float(model.b1[i] / nrm)
            cos = float(np.dot(n_hat, t_norm))
            if cos >= 0.99 and abs(c_hat - old_off) <= 0.08:
                if cos > best_score:
                    best_score = cos
                    best_i = i
        if best_i >= 0:
            edited = model.copy()
            d2 = dead_l2[0]
            nrm = float(np.linalg.norm(model.W1[best_i]))
            edited.W2[d2, :] = 0.0
            edited.W2[d2, best_i] = 1.0 / nrm
            edited.b2[d2] = 0.0
            edited.W3[0, d2] = float(edit.params["delta_slope"])
            return edited, {
                "applicable": True,
                "mode": "cross_layer_l1_tap_to_l2_dead",
                "tapped_l1_unit": best_i,
                "l2_dead_unit": d2,
                "cos": round(best_score, 6),
            }

    return None, {
        "applicable": False,
        "reason": "insufficient_dead_channels",
        "dead_l1": len(dead_l1),
        "dead_l2": len(dead_l2),
    }


def apply_two_layer_site_solver(
    ir: TwoLayerSemanticIR,
    edit: SemanticEditSpec,
    site: str,  # "layer1_only" | "layer2_only" | "layer3_readout_only" | "full_network"
    anchor_steps: int = 41,
    margin_eps: float = 0.04,
    max_iter: int = 350,
) -> tuple[TwoLayerReLUMLP, dict[str, Any]]:
    """Edit ONLY the specified layer(s) of a 2-hidden-layer MLP using leak-free IR anchors."""
    canon = ir.canon_model.copy()
    theta0 = canon.flatten()
    h1, h2, d_out = canon.h1, canon.h2, canon.output_dim

    n_l1 = h1 * 2 + h1
    n_l2 = h2 * h1 + h2
    s_l1 = slice(0, n_l1)
    s_l2 = slice(n_l1, n_l1 + n_l2)
    s_l3 = slice(n_l1 + n_l2, theta0.size)

    mask_grad = np.zeros_like(theta0)
    if site == "layer1_only":
        mask_grad[s_l1] = 1.0
    elif site == "layer2_only":
        mask_grad[s_l2] = 1.0
    elif site == "layer3_readout_only":
        mask_grad[s_l3] = 1.0
    elif site == "full_network":
        mask_grad[:] = 1.0
    else:
        raise ValueError(f"Unknown site: {site}")

    X_anchor = make_probe_grid(ir.domain_bounds, steps=anchor_steps)
    in_margin = edit.boundary_distance(X_anchor) < margin_eps
    if edit.task_kind == "classification":
        orig_cls = ir.predict_class(X_anchor)
        edited_cls = edit.predict_edited_output(ir, X_anchor)  # type: ignore[arg-type]
        mE = (~in_margin) & (edited_cls != orig_cls)
        mI = (~in_margin) & (edited_cls == orig_cls)
        X_aE, Y_aE = X_anchor[mE], np.eye(d_out, dtype=np.float64)[edited_cls[mE]]
        X_aI, Y_aI = X_anchor[mI], np.eye(d_out, dtype=np.float64)[orig_cls[mI]]
        lam_E, lam_I, lam_norm, lam_reg = 15.0, 30.0, 0.05, 1e-2
    else:
        orig_v = ir.evaluate(X_anchor)
        edited_v = edit.predict_edited_output(ir, X_anchor)  # type: ignore[arg-type]
        chg = np.abs(edited_v[:, 0] - orig_v[:, 0]) > 1e-3
        mE = (~in_margin) & chg
        mI = (~in_margin) & (~chg)
        X_aE, Y_aE = X_anchor[mE], edited_v[mE]
        X_aI, Y_aI = X_anchor[mI], orig_v[mI]
        lam_E, lam_I, lam_norm, lam_reg = 30.0, 50.0, 0.0, 1e-4

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        m = TwoLayerReLUMLP.unflatten(theta, h1, h2, d_out)
        loss = 0.0
        dW1, db1 = np.zeros_like(m.W1), np.zeros_like(m.b1)
        dW2, db2 = np.zeros_like(m.W2), np.zeros_like(m.b2)
        dW3, db3 = np.zeros_like(m.W3), np.zeros_like(m.b3)

        for X_b, Y_b, lam in ((X_aE, Y_aE, lam_E), (X_aI, Y_aI, lam_I)):
            if X_b.shape[0] == 0:
                continue
            z1, a1, z2, a2, y = m.forward_details(X_b)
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
            dW3 += dy.T @ a2
            db3 += np.sum(dy, axis=0)
            dz2 = (dy @ m.W3) * (z2 > 0.0)
            dW2 += dz2.T @ a1
            db2 += np.sum(dz2, axis=0)
            dz1 = (dz2 @ m.W2) * (z1 > 0.0)
            dW1 += dz1.T @ X_b
            db1 += np.sum(dz1, axis=0)

        delta = theta - theta0
        loss += 0.5 * lam_reg * float(np.sum((delta * mask_grad) ** 2))
        grad = np.concatenate(
            [dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel(), dW3.ravel(), db3.ravel()]
        )
        grad = (grad + lam_reg * delta) * mask_grad
        return loss, grad

    theta_cur = theta0.copy()
    if site != "layer3_readout_only":
        m_a = np.zeros_like(theta_cur)
        v_a = np.zeros_like(theta_cur)
        for step in range(1, 141):
            _, g = obj_and_grad(theta_cur)
            m_a = 0.9 * m_a + 0.1 * g
            v_a = 0.999 * v_a + 0.001 * (g * g)
            theta_cur -= (
                0.02 * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)
            ) * mask_grad

    res = minimize(
        obj_and_grad,
        theta_cur,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-12},
    )
    edited = TwoLayerReLUMLP.unflatten(res.x, h1, h2, d_out)
    return edited, {
        "site": site,
        "trainable_params": int(np.sum(mask_grad)),
        "param_l2_change": round(float(np.linalg.norm(res.x - theta0)), 6),
    }


def eval_2l(
    m0: TwoLayerReLUMLP, m1: TwoLayerReLUMLP, frozen: Any, task_kind: str
) -> dict[str, Any]:
    if task_kind == "classification":
        eff = float(np.mean(m1.predict_class(frozen.X_E) == frozen.target_E))
        loc = float(np.mean(m1.predict_class(frozen.X_I) == m0.predict_class(frozen.X_I)))
        return {
            "passed": eff >= 0.95 and loc >= 0.95,
            "efficacy_E": round(eff, 6),
            "locality_I": round(loc, 6),
        }
    mae_e = float(np.mean(np.abs(m1.forward(frozen.X_E) - frozen.target_E)))
    mae_i = float(np.mean(np.abs(m1.forward(frozen.X_I) - m0.forward(frozen.X_I))))
    return {
        "passed": mae_e <= 0.05 and mae_i <= 0.05,
        "mae_E": round(mae_e, 6),
        "mae_I": round(mae_i, 6),
    }


def run_p33() -> dict[str, Any]:
    rng_id = np.random.default_rng(20261600)
    X_id_a = rng_id.uniform(-1.0, 1.0, size=(4000, 2))
    X_ood_a = sample_ood_shell(2, 4000, seed=20261601)
    X_id_b = rng_id.uniform(-1.0, 1.0, size=(4000, 2))
    X_ood_b = sample_ood_shell(2, 4000, seed=20261602)

    sites = ("layer1_only", "layer2_only", "layer3_readout_only", "full_network")
    summary: dict[str, Any] = {}
    details: dict[str, Any] = {}

    for task_kind, X_id, X_ood, edits in (
        ("classification", X_id_a, X_ood_a, get_task_a_edits()),
        ("regression", X_id_b, X_ood_b, get_task_b_edits()),
    ):
        site_stats: dict[str, list[dict[str, Any]]] = {s: [] for s in sites}
        dead_stats: list[dict[str, Any]] = []
        model_recs: list[dict[str, Any]] = []

        for seed in (101, 202, 303):
            m, meta = train_two_layer_mlp(task_kind=task_kind, h1=6, h2=6, seed=seed)
            ir = extract_two_layer_ir(m, task_kind=task_kind)
            dead_l1, dead_l2 = find_two_layer_dead_units(m)
            e_recs = []
            for edit in edits:
                fr_id = freeze_heldout_sets(ir, edit, X_id, margin_eps=0.04)  # type: ignore[arg-type]
                fr_ood = freeze_heldout_sets(ir, edit, X_ood, margin_eps=0.04)  # type: ignore[arg-type]
                per_site: dict[str, Any] = {}
                for site in sites:
                    m1, diag = apply_two_layer_site_solver(ir, edit, site=site)
                    ev_id = eval_2l(m, m1, fr_id, task_kind)
                    ev_ood = eval_2l(m, m1, fr_ood, task_kind)
                    per_site[site] = {"id": ev_id, "ood": ev_ood, **diag}
                    site_stats[site].append({"id": ev_id, "ood": ev_ood, "l2": diag["param_l2_change"]})

                dc_rec = None
                if task_kind == "regression":
                    md, dd = apply_two_layer_dead_channel(m, edit)
                    if md is not None:
                        evd_id = eval_2l(m, md, fr_id, task_kind)
                        evd_ood = eval_2l(m, md, fr_ood, task_kind)
                        dc_rec = {"status": dd, "id": evd_id, "ood": evd_ood}
                        dead_stats.append({"mode": dd["mode"], "id": evd_id, "ood": evd_ood})
                    else:
                        dc_rec = {"status": dd, "id": None, "ood": None}

                e_recs.append({"edit_id": edit.edit_id, "sites": per_site, "dead_channel": dc_rec})
            model_recs.append(
                {
                    "model_id": f"2L_{task_kind[:3]}_h6x6_s{seed}",
                    "train_meta": meta,
                    "dead_l1": dead_l1,
                    "dead_l2": dead_l2,
                    "edits": e_recs,
                }
            )

        task_sum: dict[str, Any] = {}
        for site in sites:
            rows = site_stats[site]
            n = len(rows)
            p_id = sum(1 for r in rows if r["id"]["passed"])
            if task_kind == "classification":
                task_sum[site] = {
                    "id_pass_rate": f"{p_id}/{n}",
                    "mean_eff_id_vs_ood": [
                        round(float(np.mean([r["id"]["efficacy_E"] for r in rows])), 4),
                        round(float(np.mean([r["ood"]["efficacy_E"] for r in rows])), 4),
                    ],
                    "mean_loc_id_vs_ood": [
                        round(float(np.mean([r["id"]["locality_I"] for r in rows])), 4),
                        round(float(np.mean([r["ood"]["locality_I"] for r in rows])), 4),
                    ],
                    "mean_l2_change": round(float(np.mean([r["l2"] for r in rows])), 4),
                }
            else:
                task_sum[site] = {
                    "id_pass_rate": f"{p_id}/{n}",
                    "mean_mae_E_id_vs_ood": [
                        round(float(np.mean([r["id"]["mae_E"] for r in rows])), 5),
                        round(float(np.mean([r["ood"]["mae_E"] for r in rows])), 5),
                    ],
                    "mean_mae_I_id_vs_ood": [
                        round(float(np.mean([r["id"]["mae_I"] for r in rows])), 5),
                        round(float(np.mean([r["ood"]["mae_I"] for r in rows])), 5),
                    ],
                    "mean_l2_change": round(float(np.mean([r["l2"] for r in rows])), 4),
                }
        if task_kind == "regression":
            task_sum["dead_channel_alloc"] = {
                "applicable_cases": f"{len(dead_stats)}/9",
                "id_pass_rate": f"{sum(1 for r in dead_stats if r['id']['passed'])}/{len(dead_stats)}",
                "modes": [r["mode"] for r in dead_stats],
                "mean_mae_E_id_vs_ood": [
                    round(float(np.mean([r["id"]["mae_E"] for r in dead_stats])), 6) if dead_stats else None,
                    round(float(np.mean([r["ood"]["mae_E"] for r in dead_stats])), 6) if dead_stats else None,
                ],
                "mean_mae_I_id_vs_ood": [
                    round(float(np.mean([r["id"]["mae_I"] for r in dead_stats])), 6) if dead_stats else None,
                    round(float(np.mean([r["ood"]["mae_I"] for r in dead_stats])), 6) if dead_stats else None,
                ],
            }

        summary[task_kind] = task_sum
        details[task_kind] = model_recs

    return {
        "experiment": "model_semantic_ir_phase3_p33_multilayer_sites",
        "issue": "https://github.com/Cerune-Lang/Nerune/issues/1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "summary": summary,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 P3-3 multi-layer edit-site analysis.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "observations_phase3_p33_multilayer.json",
    )
    args = parser.parse_args()
    results = run_p33()
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved P3-3 observations to: {args.out}")
    print(json.dumps(results["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
