"""Phase 3 (P3-2): Out-of-Distribution (OOD) extrapolation safety & epistemic domain audit.

Evaluates what happens outside the training/anchor hypercube D_ID = [-1, 1]^d on
the outer OOD shell D_OOD = [-2, 2]^d \\ [-1, 1]^d (in both d=2 and d=16):
  1. Compares ID vs OOD Efficacy and Locality across Bundle Stage 1, Dead-Unit
     Allocation, Stage 1.5 (Readout-Only), and Stage 2 (Full-Network Solver).
  2. Audits whether units certified `provably_dead` on D_ID (||w||_1 + b <= 0)
     remain dead on D_OOD (2*||w||_1 + b <= 0) or wake up in OOD, measuring the
     exact OOD leakage when an ID-only dead unit is overwritten.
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

from phase3_highdim import (
    NDReLUMLP,
    apply_nd_bundle_stage1,
    apply_nd_dead_unit_alloc,
    apply_nd_mc_solver,
    evaluate_nd_edit,
    extract_nd_semantic_ir,
    freeze_nd_heldout,
    get_nd_edits,
    train_nd_mlp,
)


def sample_ood_shell(
    d: int, n_samples: int, seed: int, inner_radius: float = 1.0, outer_radius: float = 2.0
) -> np.ndarray:
    """Sample uniformly from the OOD shell [-outer, outer]^d \\ [-inner, inner]^d."""
    rng = np.random.default_rng(seed)
    collected: list[np.ndarray] = []
    total = 0
    while total < n_samples:
        batch = rng.uniform(-outer_radius, outer_radius, size=(n_samples * 2, d))
        mask = np.max(np.abs(batch), axis=1) > inner_radius
        valid = batch[mask]
        collected.append(valid)
        total += valid.shape[0]
    return np.concatenate(collected, axis=0)[:n_samples]


def audit_dead_units_ood(
    model: NDReLUMLP, id_radius: float = 1.0, ood_radius: float = 2.0
) -> dict[str, Any]:
    """Classify dead units by whether deadness holds on ID only or also on OOD."""
    l1 = np.sum(np.abs(model.W1), axis=1)
    l2 = np.linalg.norm(model.W1, axis=1)
    out_n = np.linalg.norm(model.W2, axis=0)

    id_dead_and_ood_dead: list[int] = []
    id_dead_wakes_in_ood: list[int] = []
    for i in range(model.hidden_dim):
        if l2[i] < 1e-9 or out_n[i] < 1e-9:
            id_dead_and_ood_dead.append(i)
            continue
        max_id = float(id_radius * l1[i] + model.b1[i])
        max_ood = float(ood_radius * l1[i] + model.b1[i])
        if max_id <= 0.0:
            if max_ood <= 0.0:
                id_dead_and_ood_dead.append(i)
            else:
                id_dead_wakes_in_ood.append(i)
    return {
        "id_dead_and_ood_dead": id_dead_and_ood_dead,
        "id_dead_wakes_in_ood": id_dead_wakes_in_ood,
    }


def run_p32_ood() -> dict[str, Any]:
    dims = (2, 16)
    seeds = (101, 202, 303)
    hidden_dim = 12

    by_dim: dict[str, Any] = {}
    summary: dict[str, Any] = {}

    for d in dims:
        rng_id = np.random.default_rng(20261300 + d)
        X_id_a = rng_id.uniform(-1.0, 1.0, size=(4000, d))
        X_ood_a = sample_ood_shell(d, 4000, seed=20261400 + d)
        X_id_b = rng_id.uniform(-1.0, 1.0, size=(4000, d))
        X_ood_b = sample_ood_shell(d, 4000, seed=20261500 + d)

        dim_rec: dict[str, Any] = {"classification": [], "regression": []}

        # --- Classification ID vs OOD ---
        edits_a = get_nd_edits(d, "classification")
        s15_id_loc, s15_ood_loc = [], []
        s15_id_eff, s15_ood_eff = [], []
        s2_id_loc, s2_ood_loc = [], []
        s2_id_eff, s2_ood_eff = [], []

        for seed in seeds:
            m, _ = train_nd_mlp(d, "classification", hidden_dim=hidden_dim, seed=seed)
            ir = extract_nd_semantic_ir(m, "classification")
            dead_audit = audit_dead_units_ood(m)
            e_recs = []
            for edit in edits_a:
                fr_id = freeze_nd_heldout(ir, edit, X_id_a)
                fr_ood = freeze_nd_heldout(ir, edit, X_ood_a)

                m15, _ = apply_nd_mc_solver(m, ir, edit, head_only=True)
                ev15_id = evaluate_nd_edit(m, m15, fr_id, "classification")
                ev15_ood = evaluate_nd_edit(m, m15, fr_ood, "classification")

                m2, _ = apply_nd_mc_solver(m, ir, edit, head_only=False)
                ev2_id = evaluate_nd_edit(m, m2, fr_id, "classification")
                ev2_ood = evaluate_nd_edit(m, m2, fr_ood, "classification")

                s15_id_eff.append(ev15_id["efficacy_E"])
                s15_ood_eff.append(ev15_ood["efficacy_E"])
                s15_id_loc.append(ev15_id["locality_I_vs_orig"])
                s15_ood_loc.append(ev15_ood["locality_I_vs_orig"])
                s2_id_eff.append(ev2_id["efficacy_E"])
                s2_ood_eff.append(ev2_ood["efficacy_E"])
                s2_id_loc.append(ev2_id["locality_I_vs_orig"])
                s2_ood_loc.append(ev2_ood["locality_I_vs_orig"])

                e_recs.append(
                    {
                        "edit_id": edit.edit_id,
                        "stage1_5": {"id": ev15_id, "ood": ev15_ood},
                        "stage2": {"id": ev2_id, "ood": ev2_ood},
                    }
                )
            dim_rec["classification"].append(
                {
                    "model_id": f"A_d{d}_h{hidden_dim}_s{seed}",
                    "dead_audit": dead_audit,
                    "edits": e_recs,
                }
            )

        # --- Regression ID vs OOD ---
        edits_b = get_nd_edits(d, "regression")
        b1_id_i, b1_ood_i, b1_id_e, b1_ood_e = [], [], [], []
        du_id_i, du_ood_i, du_id_e, du_ood_e = [], [], [], []
        s2b_id_i, s2b_ood_i, s2b_id_e, s2b_ood_e = [], [], [], []
        total_id_dead_ood_dead = 0
        total_id_dead_wakes_ood = 0

        for seed in seeds:
            m, _ = train_nd_mlp(d, "regression", hidden_dim=hidden_dim, seed=seed)
            ir = extract_nd_semantic_ir(m, "regression")
            dead_audit = audit_dead_units_ood(m)
            total_id_dead_ood_dead += len(dead_audit["id_dead_and_ood_dead"])
            total_id_dead_wakes_ood += len(dead_audit["id_dead_wakes_in_ood"])

            e_recs = []
            for edit in edits_b:
                fr_id = freeze_nd_heldout(ir, edit, X_id_b)
                fr_ood = freeze_nd_heldout(ir, edit, X_ood_b)

                m1, _ = apply_nd_bundle_stage1(m, ir, edit)
                ev1_id = evaluate_nd_edit(m, m1, fr_id, "regression")
                ev1_ood = evaluate_nd_edit(m, m1, fr_ood, "regression")
                b1_id_e.append(ev1_id["mae_E"])
                b1_ood_e.append(ev1_ood["mae_E"])
                b1_id_i.append(ev1_id["mae_I_vs_orig"])
                b1_ood_i.append(ev1_ood["mae_I_vs_orig"])

                md, dd = apply_nd_dead_unit_alloc(m, ir, edit)
                evd_pair = None
                if md is not None:
                    evd_id = evaluate_nd_edit(m, md, fr_id, "regression")
                    evd_ood = evaluate_nd_edit(m, md, fr_ood, "regression")
                    evd_pair = {"id": evd_id, "ood": evd_ood}
                    du_id_e.append(evd_id["mae_E"])
                    du_ood_e.append(evd_ood["mae_E"])
                    du_id_i.append(evd_id["mae_I_vs_orig"])
                    du_ood_i.append(evd_ood["mae_I_vs_orig"])

                m2, _ = apply_nd_mc_solver(m, ir, edit, head_only=False)
                ev2_id = evaluate_nd_edit(m, m2, fr_id, "regression")
                ev2_ood = evaluate_nd_edit(m, m2, fr_ood, "regression")
                s2b_id_e.append(ev2_id["mae_E"])
                s2b_ood_e.append(ev2_ood["mae_E"])
                s2b_id_i.append(ev2_id["mae_I_vs_orig"])
                s2b_ood_i.append(ev2_ood["mae_I_vs_orig"])

                e_recs.append(
                    {
                        "edit_id": edit.edit_id,
                        "bundle_stage1": {"id": ev1_id, "ood": ev1_ood},
                        "dead_unit_alloc": {"status": dd, "eval": evd_pair},
                        "stage2": {"id": ev2_id, "ood": ev2_ood},
                    }
                )
            dim_rec["regression"].append(
                {
                    "model_id": f"B_d{d}_h{hidden_dim}_s{seed}",
                    "dead_audit": dead_audit,
                    "edits": e_recs,
                }
            )

        by_dim[f"d{d}"] = dim_rec
        summary[f"d{d}"] = {
            "classification": {
                "stage1_5_mean_eff_id_vs_ood": [round(float(np.mean(s15_id_eff)), 4), round(float(np.mean(s15_ood_eff)), 4)],
                "stage1_5_mean_loc_id_vs_ood": [round(float(np.mean(s15_id_loc)), 4), round(float(np.mean(s15_ood_loc)), 4)],
                "stage2_mean_eff_id_vs_ood": [round(float(np.mean(s2_id_eff)), 4), round(float(np.mean(s2_ood_eff)), 4)],
                "stage2_mean_loc_id_vs_ood": [round(float(np.mean(s2_id_loc)), 4), round(float(np.mean(s2_ood_loc)), 4)],
            },
            "regression": {
                "id_dead_and_ood_dead_units": total_id_dead_ood_dead,
                "id_dead_wakes_in_ood_units": total_id_dead_wakes_ood,
                "bundle_stage1_mae_E_id_vs_ood": [round(float(np.mean(b1_id_e)), 5), round(float(np.mean(b1_ood_e)), 5)],
                "bundle_stage1_mae_I_id_vs_ood": [round(float(np.mean(b1_id_i)), 5), round(float(np.mean(b1_ood_i)), 5)],
                "dead_alloc_mae_E_id_vs_ood": [
                    round(float(np.mean(du_id_e)), 5) if du_id_e else None,
                    round(float(np.mean(du_ood_e)), 5) if du_ood_e else None,
                ],
                "dead_alloc_mae_I_id_vs_ood": [
                    round(float(np.mean(du_id_i)), 5) if du_id_i else None,
                    round(float(np.mean(du_ood_i)), 5) if du_ood_i else None,
                ],
                "stage2_mae_E_id_vs_ood": [round(float(np.mean(s2b_id_e)), 5), round(float(np.mean(s2b_ood_e)), 5)],
                "stage2_mae_I_id_vs_ood": [round(float(np.mean(s2b_id_i)), 5), round(float(np.mean(s2b_ood_i)), 5)],
            },
        }

    return {
        "experiment": "model_semantic_ir_phase3_p32_ood",
        "issue": "https://github.com/Cerune-Lang/Nerune/issues/1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "summary": summary,
        "by_dim": by_dim,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 P3-2 OOD safety experiment.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "observations_phase3_p32_ood.json",
    )
    args = parser.parse_args()
    results = run_p32_ood()
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved P3-2 observations to: {args.out}")
    print(json.dumps(results["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
