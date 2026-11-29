"""Phase 1 experiment runner for Nerune Issue #1 (Model Semantic IR).

Runs Task A (2D Piecewise Region Classification) and Task B (2D Piecewise Linear Regression)
across three model families:
  1. Handcrafted baseline (known ground-truth structure)
  2. Trained MLPs (multiple hidden widths and random seeds)
  3. Symmetry-transformed controls (hidden-unit permutation + positive scaling)

Evaluates:
  - IR extraction fidelity on an independent held-out set
  - Canonical IR invariance under symmetry transforms
  - Bidirectional edit verification on pre-frozen (E, I, B) held-out sets
    comparing Stage 1 (Analytical Direct Patch) and Stage 2 (IR-Constrained Solver).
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

from ir_core import (
    ReLUMLP,
    apply_symmetry_transform,
    compare_canonical_signatures,
    extract_model_semantic_ir,
    make_probe_grid,
)
from tasks import (
    SemanticEditSpec,
    freeze_heldout_sets,
    get_task_a_edits,
    get_task_b_edits,
    make_task_a_handcrafted,
    make_task_b_handcrafted,
    task_a_oracle_labels,
    task_b_oracle_values,
    train_classification_mlp,
    train_regression_mlp,
)
from writeback import (
    apply_stage1_analytical_patch,
    apply_stage2_constrained_solver,
    evaluate_writeback,
)


def evaluate_extraction_fidelity(
    model: ReLUMLP, ir: Any, X_eval: np.ndarray, task_kind: str
) -> dict[str, Any]:
    """Compare raw MLP output vs independent IR evaluation on held-out inputs."""
    y_model = model.forward(X_eval)
    y_ir = ir.evaluate(X_eval)
    max_raw_diff = float(np.max(np.abs(y_model - y_ir)))
    if task_kind == "classification":
        cls_model = np.argmax(y_model, axis=1)
        cls_ir = np.argmax(y_ir, axis=1)
        cls_oracle = task_a_oracle_labels(X_eval)
        return {
            "ir_vs_model_agreement": round(float(np.mean(cls_model == cls_ir)), 6),
            "ir_vs_model_max_logit_diff": round(max_raw_diff, 10),
            "model_vs_oracle_accuracy": round(float(np.mean(cls_model == cls_oracle)), 6),
        }
    else:
        y_oracle = task_b_oracle_values(X_eval)
        return {
            "ir_vs_model_mae": round(float(np.mean(np.abs(y_model - y_ir))), 10),
            "ir_vs_model_max_diff": round(max_raw_diff, 10),
            "model_vs_oracle_mae": round(float(np.mean(np.abs(y_model - y_oracle))), 6),
            "model_vs_oracle_max_err": round(float(np.max(np.abs(y_model - y_oracle))), 6),
        }


def run_model_suite(
    model_id: str,
    family: str,
    model: ReLUMLP,
    task_kind: str,
    edits: list[SemanticEditSpec],
    X_heldout: np.ndarray,
    provenance: dict[str, Any],
    symmetry_seed: int,
) -> dict[str, Any]:
    """Run full extraction, symmetry control, and 2-stage bidirectional tests for one model."""
    probe_grid = make_probe_grid((-1.0, 1.0), steps=81)

    # 1. Extract IR for original model
    ir = extract_model_semantic_ir(model, task_kind=task_kind, provenance=provenance)
    fidelity = evaluate_extraction_fidelity(model, ir, X_heldout, task_kind=task_kind)

    # 2. Construct symmetry-transformed control and verify canonical IR invariance
    sym_model, sym_info = apply_symmetry_transform(model, seed=symmetry_seed)
    sym_func_diff = float(np.max(np.abs(model.forward(X_heldout) - sym_model.forward(X_heldout))))
    sym_ir = extract_model_semantic_ir(
        sym_model,
        task_kind=task_kind,
        provenance={**provenance, "symmetry_transform": sym_info},
    )
    sym_match, sym_sig_diff = compare_canonical_signatures(
        ir.canonical_signature(), sym_ir.canonical_signature()
    )

    # 3. For each semantic edit: freeze (E, I, B) BEFORE write-back, run Stage 1 & Stage 2
    edit_results: list[dict[str, Any]] = []
    for edit in edits:
        frozen = freeze_heldout_sets(ir, edit, X_heldout, margin_eps=0.04)
        frozen_sym = freeze_heldout_sets(sym_ir, edit, X_heldout, margin_eps=0.04)

        # Stage 1: Analytical patch (original + symmetry control)
        wb1 = apply_stage1_analytical_patch(model, ir, edit, probe_grid=probe_grid)
        ev1 = evaluate_writeback(model, wb1, frozen, task_kind=task_kind)

        wb1_sym = apply_stage1_analytical_patch(sym_model, sym_ir, edit, probe_grid=probe_grid)
        ev1_sym = evaluate_writeback(sym_model, wb1_sym, frozen_sym, task_kind=task_kind)
        stage1_sym_out_diff = float(
            np.max(
                np.abs(
                    wb1.edited_model.forward(X_heldout)
                    - wb1_sym.edited_model.forward(X_heldout)
                )
            )
        )

        # Stage 2: IR-constrained minimal-change solver (original + symmetry control)
        wb2 = apply_stage2_constrained_solver(model, ir, edit, anchor_steps=41, margin_eps=0.04)
        ev2 = evaluate_writeback(model, wb2, frozen, task_kind=task_kind)

        wb2_sym = apply_stage2_constrained_solver(
            sym_model, sym_ir, edit, anchor_steps=41, margin_eps=0.04
        )
        ev2_sym = evaluate_writeback(sym_model, wb2_sym, frozen_sym, task_kind=task_kind)
        stage2_sym_out_diff = float(
            np.max(
                np.abs(
                    wb2.edited_model.forward(X_heldout)
                    - wb2_sym.edited_model.forward(X_heldout)
                )
            )
        )

        edit_results.append(
            {
                "edit_id": edit.edit_id,
                "op_type": edit.op_type,
                "description": edit.description,
                "frozen_sets": frozen.summary(),
                "stage1": ev1,
                "stage1_symmetry_control": {
                    "passed": ev1_sym["passed"],
                    "max_output_diff_vs_orig_edit": round(stage1_sym_out_diff, 10),
                },
                "stage2": ev2,
                "stage2_symmetry_control": {
                    "passed": ev2_sym["passed"],
                    "max_output_diff_vs_orig_edit": round(stage2_sym_out_diff, 10),
                },
            }
        )

    return {
        "model_id": model_id,
        "family": family,
        "provenance": provenance,
        "extraction_fidelity": fidelity,
        "ir_summary": {
            "unit_summary": ir.unit_summary,
            "num_boundary_planes": len(ir.boundary_planes),
            "num_observed_regions": len(ir.regions),
            "boundary_planes": [p.to_dict() for p in ir.boundary_planes],
        },
        "symmetry_control": {
            "symmetry_seed": symmetry_seed,
            "raw_function_max_diff": round(sym_func_diff, 12),
            "canonical_ir_matched": sym_match,
            "canonical_signature_max_diff": round(sym_sig_diff, 8),
        },
        "edits": edit_results,
    }


def summarize_task(task_records: list[dict[str, Any]], task_kind: str) -> dict[str, Any]:
    """Compute concise aggregate tables across families and stages."""
    summary: dict[str, Any] = {}
    for family in ("handcrafted", "trained"):
        recs = [r for r in task_records if r["family"] == family]
        n_edits = sum(len(r["edits"]) for r in recs)
        s1_pass = sum(1 for r in recs for e in r["edits"] if e["stage1"]["passed"])
        s2_pass = sum(1 for r in recs for e in r["edits"] if e["stage2"]["passed"])
        sym_ir_match = sum(1 for r in recs if r["symmetry_control"]["canonical_ir_matched"])
        s1_sym_max = max(
            (e["stage1_symmetry_control"]["max_output_diff_vs_orig_edit"] for r in recs for e in r["edits"]),
            default=0.0,
        )
        s2_sym_max = max(
            (e["stage2_symmetry_control"]["max_output_diff_vs_orig_edit"] for r in recs for e in r["edits"]),
            default=0.0,
        )

        # Calibration counts for Stage 1
        cal_counts: dict[str, int] = {}
        fail_counts: dict[str, int] = {}
        for r in recs:
            for e in r["edits"]:
                c = e["stage1"]["calibration_outcome"]
                cal_counts[c] = cal_counts.get(c, 0) + 1
                for fm in e["stage1"]["failure_modes"]:
                    fail_counts[fm] = fail_counts.get(fm, 0) + 1

        if task_kind == "classification":
            s1_eff = [e["stage1"]["metrics"]["efficacy_E"] for r in recs for e in r["edits"]]
            s1_loc = [e["stage1"]["metrics"]["locality_I_vs_orig"] for r in recs for e in r["edits"]]
            s2_eff = [e["stage2"]["metrics"]["efficacy_E"] for r in recs for e in r["edits"]]
            s2_loc = [e["stage2"]["metrics"]["locality_I_vs_orig"] for r in recs for e in r["edits"]]
            metric_means = {
                "stage1_mean_efficacy_E": round(float(np.mean(s1_eff)), 4),
                "stage1_mean_locality_I": round(float(np.mean(s1_loc)), 4),
                "stage2_mean_efficacy_E": round(float(np.mean(s2_eff)), 4),
                "stage2_mean_locality_I": round(float(np.mean(s2_loc)), 4),
            }
        else:
            s1_e = [e["stage1"]["metrics"]["mae_E"] for r in recs for e in r["edits"]]
            s1_i = [e["stage1"]["metrics"]["mae_I_vs_orig"] for r in recs for e in r["edits"]]
            s2_e = [e["stage2"]["metrics"]["mae_E"] for r in recs for e in r["edits"]]
            s2_i = [e["stage2"]["metrics"]["mae_I_vs_orig"] for r in recs for e in r["edits"]]
            metric_means = {
                "stage1_mean_mae_E": round(float(np.mean(s1_e)), 4),
                "stage1_mean_mae_I": round(float(np.mean(s1_i)), 4),
                "stage2_mean_mae_E": round(float(np.mean(s2_e)), 4),
                "stage2_mean_mae_I": round(float(np.mean(s2_i)), 4),
            }

        summary[family] = {
            "num_models": len(recs),
            "num_edit_cases": n_edits,
            "canonical_ir_symmetry_matches": f"{sym_ir_match}/{len(recs)}",
            "stage1_pass_rate": f"{s1_pass}/{n_edits}",
            "stage2_pass_rate": f"{s2_pass}/{n_edits}",
            "stage1_symmetry_max_output_diff": round(float(s1_sym_max), 10),
            "stage2_symmetry_max_output_diff": round(float(s2_sym_max), 10),
            "stage1_calibration": cal_counts,
            "stage1_failure_modes": fail_counts,
            **metric_means,
        }
    return summary


def run_all_phase1() -> dict[str, Any]:
    """Execute the complete Phase 1 suite for Task A and Task B."""
    # Independent held-out evaluation pool (strictly disjoint from training & solver anchors)
    rng_eval = np.random.default_rng(20261129)
    X_heldout_A = rng_eval.uniform(-1.0, 1.0, size=(4000, 2))
    X_heldout_B = rng_eval.uniform(-1.0, 1.0, size=(4000, 2))

    # --- Task A: 2D Piecewise Region Classification ---
    edits_A = get_task_a_edits()
    records_A: list[dict[str, Any]] = []

    hc_A = make_task_a_handcrafted()
    records_A.append(
        run_model_suite(
            model_id="A_handcrafted_h3",
            family="handcrafted",
            model=hc_A,
            task_kind="classification",
            edits=edits_A,
            X_heldout=X_heldout_A,
            provenance={"kind": "handcrafted", "hidden_dim": 3},
            symmetry_seed=9101,
        )
    )

    for hidden_dim in (6, 12):
        for seed in (101, 202, 303):
            m, meta = train_classification_mlp(hidden_dim=hidden_dim, seed=seed)
            records_A.append(
                run_model_suite(
                    model_id=f"A_trained_h{hidden_dim}_s{seed}",
                    family="trained",
                    model=m,
                    task_kind="classification",
                    edits=edits_A,
                    X_heldout=X_heldout_A,
                    provenance={"kind": "trained", **meta},
                    symmetry_seed=9000 + hidden_dim * 100 + seed,
                )
            )

    # --- Task B: 2D Piecewise Linear Regression ---
    edits_B = get_task_b_edits()
    records_B: list[dict[str, Any]] = []

    hc_B = make_task_b_handcrafted()
    records_B.append(
        run_model_suite(
            model_id="B_handcrafted_h3",
            family="handcrafted",
            model=hc_B,
            task_kind="regression",
            edits=edits_B,
            X_heldout=X_heldout_B,
            provenance={"kind": "handcrafted", "hidden_dim": 3},
            symmetry_seed=9201,
        )
    )

    for hidden_dim in (6, 12):
        for seed in (101, 202, 303):
            m, meta = train_regression_mlp(hidden_dim=hidden_dim, seed=seed)
            records_B.append(
                run_model_suite(
                    model_id=f"B_trained_h{hidden_dim}_s{seed}",
                    family="trained",
                    model=m,
                    task_kind="regression",
                    edits=edits_B,
                    X_heldout=X_heldout_B,
                    provenance={"kind": "trained", **meta},
                    symmetry_seed=9500 + hidden_dim * 100 + seed,
                )
            )

    return {
        "experiment": "model_semantic_ir_phase1",
        "issue": "https://github.com/Cerune-Lang/Nerune/issues/1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "protocol": {
            "domain": [-1.0, 1.0],
            "heldout_pool_size": 4000,
            "heldout_seed": 20261129,
            "boundary_margin_eps": 0.04,
            "probe_grid_steps": 81,
            "stage2_anchor_steps": 41,
            "classification_pass_threshold": 0.95,
            "regression_pass_mae_threshold": 0.05,
        },
        "summary": {
            "task_a_classification": summarize_task(records_A, "classification"),
            "task_b_regression": summarize_task(records_B, "regression"),
        },
        "task_a_classification": records_A,
        "task_b_regression": records_B,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Nerune Issue #1 Phase 1 experiment.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "observations_phase1.json",
        help="Path to save observation JSON.",
    )
    args = parser.parse_args()

    results = run_all_phase1()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Saved observations to: {args.out}")
    print(json.dumps(results["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
