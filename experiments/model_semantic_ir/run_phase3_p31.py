"""Phase 3 (P3-1) runner: High-dimensional scaling experiment (d = 8, 16, 32)."""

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
    apply_nd_bundle_stage1,
    apply_nd_dead_unit_alloc,
    apply_nd_mc_solver,
    apply_nd_symmetry_transform,
    compare_nd_signatures,
    evaluate_nd_edit,
    extract_nd_semantic_ir,
    freeze_nd_heldout,
    get_nd_edits,
    make_nd_task_a_handcrafted,
    make_nd_task_b_handcrafted,
    train_nd_mlp,
)


def run_p31() -> dict[str, Any]:
    dims = (8, 16, 32)
    seeds = (101, 202, 303)
    hidden_dim = 12

    by_dim: dict[str, Any] = {}
    summary: dict[str, Any] = {}

    for d in dims:
        rng_eval = np.random.default_rng(20261200 + d)
        X_heldout_a = rng_eval.uniform(-1.0, 1.0, size=(5000, d))
        X_heldout_b = rng_eval.uniform(-1.0, 1.0, size=(5000, d))

        dim_rec: dict[str, Any] = {"classification": [], "regression": []}

        # --- Task A-ND (Classification) ---
        edits_a = get_nd_edits(d, "classification")
        oracle_a = make_nd_task_a_handcrafted(d)
        a_sym_ok = 0
        a_s15_pass = 0
        a_s2_pass = 0
        a_total_edits = 0
        a_oracle_accs: list[float] = []
        a_rare_corners = 0

        for seed in seeds:
            m, meta = train_nd_mlp(d, "classification", hidden_dim=hidden_dim, seed=seed)
            ir = extract_nd_semantic_ir(m, "classification")
            ir_diff = float(np.max(np.abs(m.forward(X_heldout_a) - ir.evaluate(X_heldout_a))))
            oracle_acc = float(np.mean(m.predict_class(X_heldout_a) == oracle_a.predict_class(X_heldout_a)))
            a_oracle_accs.append(oracle_acc)
            a_rare_corners += ir.unit_summary["empirically_dead_rare_corner"]

            sym_m, _ = apply_nd_symmetry_transform(m, seed=7000 + d * 10 + seed)
            sym_ir = extract_nd_semantic_ir(sym_m, "classification")
            sym_ok, sym_diff = compare_nd_signatures(ir.canonical_signature(), sym_ir.canonical_signature())
            a_sym_ok += int(sym_ok)

            edit_recs = []
            for edit in edits_a:
                a_total_edits += 1
                frozen = freeze_nd_heldout(ir, edit, X_heldout_a)
                m15, d15 = apply_nd_mc_solver(m, ir, edit, head_only=True)
                ev15 = evaluate_nd_edit(m, m15, frozen, "classification")
                m2, d2 = apply_nd_mc_solver(m, ir, edit, head_only=False)
                ev2 = evaluate_nd_edit(m, m2, frozen, "classification")
                a_s15_pass += int(ev15["passed"])
                a_s2_pass += int(ev2["passed"])
                edit_recs.append(
                    {
                        "edit_id": edit.edit_id,
                        "sets": {"n_E": frozen["n_E"], "n_I": frozen["n_I"], "n_B": frozen["n_B"]},
                        "stage1_5_mc_readout": {**ev15, **d15},
                        "stage2_mc_solver": {**ev2, **d2},
                    }
                )
            dim_rec["classification"].append(
                {
                    "model_id": f"A_d{d}_h{hidden_dim}_s{seed}",
                    "train_meta": meta,
                    "oracle_heldout_accuracy": round(oracle_acc, 6),
                    "ir_max_diff": round(ir_diff, 12),
                    "unit_summary": ir.unit_summary,
                    "num_bundles": len(ir.bundles),
                    "observed_regions_probe": ir.num_observed_regions_probe,
                    "symmetry_matched": sym_ok,
                    "symmetry_sig_diff": round(sym_diff, 8),
                    "edits": edit_recs,
                }
            )

        # --- Task B-ND (Regression) ---
        edits_b = get_nd_edits(d, "regression")
        oracle_b = make_nd_task_b_handcrafted(d)
        b_sym_ok = 0
        b_s1_pass = 0
        b_s1_fn = 0
        b_dead_app = 0
        b_dead_pass = 0
        b_s2_pass = 0
        b_total_edits = 0
        b_oracle_maes: list[float] = []
        b_rare_corners = 0

        for seed in seeds:
            m, meta = train_nd_mlp(d, "regression", hidden_dim=hidden_dim, seed=seed)
            ir = extract_nd_semantic_ir(m, "regression")
            ir_diff = float(np.max(np.abs(m.forward(X_heldout_b) - ir.evaluate(X_heldout_b))))
            oracle_mae = float(np.mean(np.abs(m.forward(X_heldout_b) - oracle_b.forward(X_heldout_b))))
            b_oracle_maes.append(oracle_mae)
            b_rare_corners += ir.unit_summary["empirically_dead_rare_corner"]

            sym_m, _ = apply_nd_symmetry_transform(m, seed=8000 + d * 10 + seed)
            sym_ir = extract_nd_semantic_ir(sym_m, "regression")
            sym_ok, sym_diff = compare_nd_signatures(ir.canonical_signature(), sym_ir.canonical_signature())
            b_sym_ok += int(sym_ok)

            edit_recs = []
            for edit in edits_b:
                b_total_edits += 1
                frozen = freeze_nd_heldout(ir, edit, X_heldout_b)

                m1, d1 = apply_nd_bundle_stage1(m, ir, edit)
                ev1 = evaluate_nd_edit(m, m1, frozen, "regression")
                b_s1_pass += int(ev1["passed"])
                if (not ev1["passed"]) and (not d1["conflict_predicted"]):
                    b_s1_fn += 1

                md, dd = apply_nd_dead_unit_alloc(m, ir, edit)
                evd = None
                if md is not None:
                    evd = evaluate_nd_edit(m, md, frozen, "regression")
                    b_dead_app += 1
                    b_dead_pass += int(evd["passed"])

                m2, d2 = apply_nd_mc_solver(m, ir, edit, head_only=False)
                ev2 = evaluate_nd_edit(m, m2, frozen, "regression")
                b_s2_pass += int(ev2["passed"])

                edit_recs.append(
                    {
                        "edit_id": edit.edit_id,
                        "sets": {"n_E": frozen["n_E"], "n_I": frozen["n_I"], "n_B": frozen["n_B"]},
                        "bundle_stage1": {**ev1, **d1},
                        "provably_dead_alloc": {"status": dd, "eval": evd},
                        "stage2_mc_solver": {**ev2, **d2},
                    }
                )
            dim_rec["regression"].append(
                {
                    "model_id": f"B_d{d}_h{hidden_dim}_s{seed}",
                    "train_meta": meta,
                    "oracle_heldout_mae": round(oracle_mae, 6),
                    "ir_max_diff": round(ir_diff, 12),
                    "unit_summary": ir.unit_summary,
                    "num_bundles": len(ir.bundles),
                    "observed_regions_probe": ir.num_observed_regions_probe,
                    "symmetry_matched": sym_ok,
                    "symmetry_sig_diff": round(sym_diff, 8),
                    "edits": edit_recs,
                }
            )

        by_dim[f"d{d}"] = dim_rec
        summary[f"d{d}"] = {
            "classification": {
                "mean_oracle_acc": round(float(np.mean(a_oracle_accs)), 4),
                "symmetry_matches": f"{a_sym_ok}/{len(seeds)}",
                "rare_corner_units_total": a_rare_corners,
                "stage1_5_mc_readout_pass": f"{a_s15_pass}/{a_total_edits}",
                "stage2_mc_solver_pass": f"{a_s2_pass}/{a_total_edits}",
            },
            "regression": {
                "mean_oracle_mae": round(float(np.mean(b_oracle_maes)), 5),
                "symmetry_matches": f"{b_sym_ok}/{len(seeds)}",
                "rare_corner_units_total": b_rare_corners,
                "bundle_stage1_pass": f"{b_s1_pass}/{b_total_edits}",
                "bundle_stage1_unwarned_FN": b_s1_fn,
                "provably_dead_alloc": f"{b_dead_pass}/{b_dead_app}",
                "stage2_mc_solver_pass": f"{b_s2_pass}/{b_total_edits}",
            },
        }

    return {
        "experiment": "model_semantic_ir_phase3_p31_highdim",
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
    parser = argparse.ArgumentParser(description="Run Phase 3 P3-1 high-dimensional scaling experiment.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "observations_phase3_p31.json",
    )
    args = parser.parse_args()
    results = run_p31()
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved P3-1 observations to: {args.out}")
    print(json.dumps(results["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
