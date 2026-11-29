"""Phase 2 experiment runner for Nerune Issue #1 (Model Semantic IR v1, H1-H4).

Tests:
  - H1: Decision-boundary IR + Stage 1.5 readout-only patch on Task A classifiers
  - H2: Plane-Bundle normalization + Bundle Stage 1 on Task B regressors
  - H3a: Dead-unit reactivation on Task B regressors (including B_trained_h6_s202)
  - H3b: KL/logit-stabilized Stage 2 solver + symmetry stability on Task A classifiers
  - H4a: Sequential 3-edit retention and joint invariance (E1 -> E2 -> E3)
  - H4b: Two-hidden-layer ReLU MLP (2 -> 6 -> 6 -> out) IR extraction, symmetry, and write-back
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
    extract_model_semantic_ir,
    make_probe_grid,
)
from phase2_ir_v1 import (
    TwoLayerReLUMLP,
    apply_dead_unit_allocation_patch,
    apply_stage1_5_readout_patch,
    apply_stage1_bundle_patch,
    apply_stage2_stabilized_solver,
    apply_two_layer_stage2_solver,
    apply_two_layer_symmetry_transform,
    build_plane_bundles,
    compare_two_layer_signatures,
    extract_pairwise_decision_boundaries,
    extract_two_layer_ir,
    train_two_layer_mlp,
)
from tasks import (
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
from writeback import evaluate_writeback


def run_h1_and_h3b_task_a(
    models_a: list[tuple[str, str, ReLUMLP]], X_heldout: np.ndarray
) -> dict[str, Any]:
    edits_a = get_task_a_edits()
    records: list[dict[str, Any]] = []
    s15_pass = 0
    s2s_pass = 0
    s2s_sym_cls_agree: list[float] = []
    s2s_sym_logit_diffs: list[float] = []
    s15_by_edit: dict[str, list[bool]] = {e.edit_id: [] for e in edits_a}

    for idx, (model_id, family, m) in enumerate(models_a):
        ir = extract_model_semantic_ir(m, "classification", {"model_id": model_id})
        boundaries = extract_pairwise_decision_boundaries(ir)
        sym_m, _ = apply_symmetry_transform(m, seed=9100 + idx)
        sym_ir = extract_model_semantic_ir(sym_m, "classification", {"model_id": f"{model_id}_sym"})

        edit_recs: list[dict[str, Any]] = []
        for edit in edits_a:
            frozen = freeze_heldout_sets(ir, edit, X_heldout, margin_eps=0.04)
            wb15 = apply_stage1_5_readout_patch(m, ir, edit)
            ev15 = evaluate_writeback(m, wb15, frozen, "classification")

            wb2s = apply_stage2_stabilized_solver(m, ir, edit)
            ev2s = evaluate_writeback(m, wb2s, frozen, "classification")

            wb2s_sym = apply_stage2_stabilized_solver(sym_m, sym_ir, edit)
            ev2s_sym = evaluate_writeback(sym_m, wb2s_sym, frozen, "classification")

            cls_agree = float(
                np.mean(
                    wb2s.edited_model.predict_class(X_heldout)
                    == wb2s_sym.edited_model.predict_class(X_heldout)
                )
            )
            logit_diff = float(
                np.max(
                    np.abs(
                        wb2s.edited_model.forward(X_heldout)
                        - wb2s_sym.edited_model.forward(X_heldout)
                    )
                )
            )

            if family == "trained":
                s15_pass += int(ev15["passed"])
                s2s_pass += int(ev2s["passed"])
                s15_by_edit[edit.edit_id].append(bool(ev15["passed"]))
                s2s_sym_cls_agree.append(cls_agree)
                s2s_sym_logit_diffs.append(logit_diff)

            edit_recs.append(
                {
                    "edit_id": edit.edit_id,
                    "stage1_5_readout_only": ev15,
                    "stage2_stabilized": ev2s,
                    "stage2_stabilized_symmetry": {
                        "passed": ev2s_sym["passed"],
                        "class_agreement": round(cls_agree, 6),
                        "max_logit_diff": round(logit_diff, 6),
                    },
                }
            )
        records.append(
            {
                "model_id": model_id,
                "family": family,
                "num_pairwise_decision_boundaries": len(boundaries),
                "edits": edit_recs,
            }
        )

    return {
        "summary_trained": {
            "num_edit_cases": 18,
            "stage1_5_readout_only_pass_rate": f"{s15_pass}/18",
            "stage1_5_pass_by_edit": {
                k: f"{sum(v)}/{len(v)}" for k, v in s15_by_edit.items()
            },
            "stage2_stabilized_pass_rate": f"{s2s_pass}/18",
            "stage2_stabilized_sym_min_class_agreement": round(min(s2s_sym_cls_agree), 6),
            "stage2_stabilized_sym_mean_class_agreement": round(float(np.mean(s2s_sym_cls_agree)), 6),
            "stage2_stabilized_sym_max_logit_diff": round(max(s2s_sym_logit_diffs), 6),
        },
        "models": records,
    }


def run_h2_and_h3a_task_b(
    models_b: list[tuple[str, str, ReLUMLP]], X_heldout: np.ndarray
) -> dict[str, Any]:
    edits_b = get_task_b_edits()
    probe_grid = make_probe_grid((-1.0, 1.0), steps=81)
    records: list[dict[str, Any]] = []

    bundle_pass = 0
    bundle_cal: dict[str, int] = {}
    dead_applicable = 0
    dead_pass = 0
    hybrid_pass = 0
    dead_sym_max_diff = 0.0

    for idx, (model_id, family, m) in enumerate(models_b):
        ir = extract_model_semantic_ir(m, "regression", {"model_id": model_id})
        bundles = build_plane_bundles(ir)
        sym_m, _ = apply_symmetry_transform(m, seed=9400 + idx)
        sym_ir = extract_model_semantic_ir(sym_m, "regression", {"model_id": f"{model_id}_sym"})

        edit_recs: list[dict[str, Any]] = []
        for edit in edits_b:
            frozen = freeze_heldout_sets(ir, edit, X_heldout, margin_eps=0.04)

            # H2: Bundle Stage 1
            wb_b = apply_stage1_bundle_patch(m, ir, edit, probe_grid=probe_grid)
            ev_b = evaluate_writeback(m, wb_b, frozen, "regression")

            # H3a: Dead-unit reactivation
            wb_d, d_status = apply_dead_unit_allocation_patch(m, ir, edit)
            ev_d: dict[str, Any] | None = None
            sym_diff_d: float | None = None
            if wb_d is not None:
                ev_d = evaluate_writeback(m, wb_d, frozen, "regression")
                wb_d_sym, _ = apply_dead_unit_allocation_patch(sym_m, sym_ir, edit)
                if wb_d_sym is not None:
                    sym_diff_d = float(
                        np.max(
                            np.abs(
                                wb_d.edited_model.forward(X_heldout)
                                - wb_d_sym.edited_model.forward(X_heldout)
                            )
                        )
                    )
                    dead_sym_max_diff = max(dead_sym_max_diff, sym_diff_d)

            # Hybrid policy: use Bundle Stage 1 if clean, else Dead-Unit Alloc if applicable, else Stage 2
            if not ev_b["conflict_predicted"]:
                hybrid_choice = "bundle_stage1"
                hybrid_ev = ev_b
            elif ev_d is not None:
                hybrid_choice = "dead_unit_alloc"
                hybrid_ev = ev_d
            else:
                wb_s2 = apply_stage2_stabilized_solver(m, ir, edit)
                hybrid_choice = "stage2_fallback"
                hybrid_ev = evaluate_writeback(m, wb_s2, frozen, "regression")

            if family == "trained":
                bundle_pass += int(ev_b["passed"])
                c = ev_b["calibration_outcome"]
                bundle_cal[c] = bundle_cal.get(c, 0) + 1
                if ev_d is not None:
                    dead_applicable += 1
                    dead_pass += int(ev_d["passed"])
                hybrid_pass += int(hybrid_ev["passed"])

            edit_recs.append(
                {
                    "edit_id": edit.edit_id,
                    "h2_bundle_stage1": ev_b,
                    "h3a_dead_unit_status": d_status,
                    "h3a_dead_unit_eval": ev_d,
                    "h3a_dead_unit_sym_max_diff": round(sym_diff_d, 12)
                    if sym_diff_d is not None
                    else None,
                    "hybrid_choice": hybrid_choice,
                    "hybrid_eval": hybrid_ev,
                }
            )
        records.append(
            {
                "model_id": model_id,
                "family": family,
                "raw_boundary_planes": len(ir.boundary_planes),
                "plane_bundles": len(bundles),
                "dead_units": ir.unit_summary["dead"],
                "edits": edit_recs,
            }
        )

    return {
        "summary_trained": {
            "num_edit_cases": 18,
            "h2_bundle_stage1_pass_rate": f"{bundle_pass}/18",
            "h2_bundle_stage1_calibration": bundle_cal,
            "h3a_dead_unit_applicable": f"{dead_applicable}/18",
            "h3a_dead_unit_pass_among_applicable": f"{dead_pass}/{dead_applicable}",
            "h3a_dead_unit_sym_max_diff": round(dead_sym_max_diff, 12),
            "hybrid_pass_rate": f"{hybrid_pass}/18",
        },
        "models": records,
    }


def run_h4a_sequential_editing(
    models_a: list[tuple[str, str, ReLUMLP]],
    models_b: list[tuple[str, str, ReLUMLP]],
    X_heldout_a: np.ndarray,
    X_heldout_b: np.ndarray,
) -> dict[str, Any]:
    """Apply E1 -> E2 -> E3 sequentially on the SAME model and test retention + joint invariance."""
    edits_a = get_task_a_edits()
    edits_b = get_task_b_edits()
    probe_grid = make_probe_grid((-1.0, 1.0), steps=81)

    seq_a: list[dict[str, Any]] = []
    # Run on handcrafted + 3 representative trained models
    selected_a = [m for m in models_a if m[0] in ("A_handcrafted_h3", "A_trained_h6_s101", "A_trained_h12_s101", "A_trained_h12_s303")]
    for model_id, family, m0 in selected_a:
        cur = m0.copy()
        ir0 = extract_model_semantic_ir(m0, "classification", {"step": 0})
        orig_cls_all = m0.predict_class(X_heldout_a)

        # Compute composed cumulative ground-truth prediction sequentially on IR0
        # Edit 1: A1, Edit 2: A2, Edit 3: A3
        step_targets: list[np.ndarray] = []
        step_changed_masks: list[np.ndarray] = []
        step_margin_masks: list[np.ndarray] = []

        # Track cumulative expected class by applying edits in order to predicted labels
        cum_cls = ir0.predict_class(X_heldout_a)
        for edit in edits_a:
            ir_cur = extract_model_semantic_ir(cur, "classification", {"step": edit.edit_id})
            frozen = freeze_heldout_sets(ir_cur, edit, X_heldout_a, margin_eps=0.04)
            wb = apply_stage2_stabilized_solver(cur, ir_cur, edit)
            cur = wb.edited_model

            # Update cumulative expected class on X_heldout_a using symbolic rule on cum_cls
            margin = edit.boundary_distance(X_heldout_a) < 0.04
            step_margin_masks.append(margin)
            prev_cls = cum_cls.copy()
            if edit.edit_id == "A1_shift_right_boundary":
                flip = ((prev_cls == 1) | (prev_cls == 3)) & (X_heldout_a[:, 0] > 0.15) & (
                    (X_heldout_a[:, 0] - 0.10) > (X_heldout_a[:, 1] - 0.35)
                )
                cum_cls = prev_cls.copy()
                cum_cls[flip] = 2
            elif edit.edit_id == "A2_shift_left_boundary":
                flip = (prev_cls == 0) & (X_heldout_a[:, 0] > -0.55)
                cum_cls = prev_cls.copy()
                cum_cls[flip & (X_heldout_a[:, 1] <= 0.40)] = 1
                cum_cls[flip & (X_heldout_a[:, 1] > 0.40)] = 3
            elif edit.edit_id == "A3_relabel_top_to_left":
                cum_cls = prev_cls.copy()
                cum_cls[prev_cls == 3] = 0
            step_changed_masks.append((~margin) & (cum_cls != prev_cls))
            step_targets.append(cum_cls.copy())
            _ = frozen

        final_cls = cur.predict_class(X_heldout_a)
        any_margin = np.logical_or.reduce(step_margin_masks)
        any_changed = np.logical_or.reduce(step_changed_masks)
        joint_I = (~any_margin) & (~any_changed)

        # Retention of each edit's target on its non-overwritten effect region
        retentions: dict[str, float] = {}
        for i, edit in enumerate(edits_a):
            # Points affected by edit i and NOT subsequently overwritten by later edits
            later_changed = np.zeros_like(any_changed)
            for j in range(i + 1, len(edits_a)):
                later_changed |= step_changed_masks[j]
            m_i = step_changed_masks[i] & (~later_changed) & (~any_margin)
            retentions[edit.edit_id] = round(
                float(np.mean(final_cls[m_i] == cum_cls[m_i])) if np.any(m_i) else 1.0, 6
            )

        joint_inv = round(float(np.mean(final_cls[joint_I] == orig_cls_all[joint_I])), 6)
        overall_non_margin = round(
            float(np.mean(final_cls[~any_margin] == cum_cls[~any_margin])), 6
        )
        seq_a.append(
            {
                "model_id": model_id,
                "family": family,
                "method": "sequential_stage2_stabilized",
                "edit_retentions_on_M3": retentions,
                "joint_invariance_I_all": joint_inv,
                "overall_non_margin_accuracy": overall_non_margin,
                "passed_all": all(v >= 0.95 for v in retentions.values()) and joint_inv >= 0.95,
            }
        )

    seq_b: list[dict[str, Any]] = []
    selected_b = [m for m in models_b if m[0] in ("B_handcrafted_h3", "B_trained_h6_s101", "B_trained_h6_s202", "B_trained_h12_s303")]
    for model_id, family, m0 in selected_b:
        orig_y = m0.forward(X_heldout_b)
        # Exact cumulative expected delta for B1 + B2 + B3
        d1 = 1.5 * np.maximum(0.0, X_heldout_b[:, 0] - 0.20)[:, None]
        d2 = 1.0 * (
            np.maximum(0.0, X_heldout_b[:, 1] + 0.15) - np.maximum(0.0, X_heldout_b[:, 1] - 0.15)
        )[:, None]
        d3 = 2.0 * np.maximum(0.0, -X_heldout_b[:, 0] - 0.30)[:, None]
        expected_final_y = orig_y + d1 + d2 + d3

        margins = [e.boundary_distance(X_heldout_b) < 0.04 for e in edits_b]
        any_margin = np.logical_or.reduce(margins)
        eff_masks = [
            (~any_margin) & (np.abs(d[:, 0]) > 1e-3) for d in (d1, d2, d3)
        ]
        joint_I = (~any_margin) & (np.abs(d1[:, 0]) <= 1e-3) & (np.abs(d2[:, 0]) <= 1e-3) & (np.abs(d3[:, 0]) <= 1e-3)

        for method in ("sequential_stage2", "sequential_hybrid"):
            cur = m0.copy()
            choices: list[str] = []
            for edit in edits_b:
                ir_cur = extract_model_semantic_ir(cur, "regression", {"step": edit.edit_id})
                if method == "sequential_stage2":
                    wb = apply_stage2_stabilized_solver(cur, ir_cur, edit)
                    choices.append("stage2")
                else:
                    wb_b = apply_stage1_bundle_patch(cur, ir_cur, edit, probe_grid=probe_grid)
                    if not wb_b.conflict_predicted:
                        wb = wb_b
                        choices.append("bundle_stage1")
                    else:
                        wb_d, _ = apply_dead_unit_allocation_patch(cur, ir_cur, edit)
                        if wb_d is not None:
                            wb = wb_d
                            choices.append("dead_unit_alloc")
                        else:
                            wb = apply_stage2_stabilized_solver(cur, ir_cur, edit)
                            choices.append("stage2_fallback")
                cur = wb.edited_model

            final_y = cur.forward(X_heldout_b)
            err_all = np.abs(final_y - expected_final_y)
            ret_maes = {
                edit.edit_id: round(float(np.mean(err_all[m_i])), 6)
                for edit, m_i in zip(edits_b, eff_masks)
            }
            joint_I_mae = round(float(np.mean(np.abs(final_y[joint_I] - orig_y[joint_I]))), 6)
            overall_mae = round(float(np.mean(err_all[~any_margin])), 6)
            seq_b.append(
                {
                    "model_id": model_id,
                    "family": family,
                    "method": method,
                    "step_choices": choices,
                    "edit_retention_maes_on_M3": ret_maes,
                    "joint_invariance_I_mae": joint_I_mae,
                    "overall_non_margin_mae": overall_mae,
                    "passed_all": all(v <= 0.05 for v in ret_maes.values()) and joint_I_mae <= 0.05,
                }
            )

    return {
        "task_a_sequential": seq_a,
        "task_b_sequential": seq_b,
    }


def run_h4b_two_layer_mlp(
    X_heldout_a: np.ndarray, X_heldout_b: np.ndarray
) -> dict[str, Any]:
    """Evaluate 2-hidden-layer ReLU MLPs (2 -> 6 -> 6 -> out) on Task A and Task B."""
    results: dict[str, Any] = {}
    for task_kind, X_eval, edits in (
        ("classification", X_heldout_a, get_task_a_edits()),
        ("regression", X_heldout_b, get_task_b_edits()),
    ):
        recs: list[dict[str, Any]] = []
        sym_matches = 0
        s2_pass = 0
        total_edits = 0
        for seed in (101, 202, 303):
            m, meta = train_two_layer_mlp(task_kind=task_kind, h1=6, h2=6, seed=seed)
            ir = extract_two_layer_ir(m, task_kind=task_kind)
            ir_diff = float(np.max(np.abs(m.forward(X_eval) - ir.evaluate(X_eval))))

            if task_kind == "classification":
                oracle_metric = {
                    "model_vs_oracle_accuracy": round(
                        float(np.mean(m.predict_class(X_eval) == task_a_oracle_labels(X_eval))), 6
                    )
                }
            else:
                oracle_metric = {
                    "model_vs_oracle_mae": round(
                        float(np.mean(np.abs(m.forward(X_eval) - task_b_oracle_values(X_eval)))), 6
                    )
                }

            sym_m, _ = apply_two_layer_symmetry_transform(m, seed=8800 + seed)
            sym_func_diff = float(np.max(np.abs(m.forward(X_eval) - sym_m.forward(X_eval))))
            sym_ir = extract_two_layer_ir(sym_m, task_kind=task_kind)
            sym_ok, sym_sig_diff = compare_two_layer_signatures(
                ir.canonical_signature(), sym_ir.canonical_signature()
            )
            sym_matches += int(sym_ok)

            edit_recs: list[dict[str, Any]] = []
            for edit in edits:
                total_edits += 1
                frozen = freeze_heldout_sets(ir, edit, X_eval, margin_eps=0.04)  # type: ignore[arg-type]
                m1, diag = apply_two_layer_stage2_solver(m, ir, edit)

                if task_kind == "classification":
                    eff = float(np.mean(m1.predict_class(frozen.X_E) == frozen.target_E))
                    loc = float(np.mean(m1.predict_class(frozen.X_I) == m.predict_class(frozen.X_I)))
                    passed = eff >= 0.95 and loc >= 0.95
                    metrics = {"efficacy_E": round(eff, 6), "locality_I_vs_orig": round(loc, 6)}
                else:
                    mae_e = float(np.mean(np.abs(m1.forward(frozen.X_E) - frozen.target_E)))
                    mae_i = float(np.mean(np.abs(m1.forward(frozen.X_I) - m.forward(frozen.X_I))))
                    passed = mae_e <= 0.05 and mae_i <= 0.05
                    metrics = {"mae_E": round(mae_e, 6), "mae_I_vs_orig": round(mae_i, 6)}

                s2_pass += int(passed)
                edit_recs.append(
                    {
                        "edit_id": edit.edit_id,
                        "passed": passed,
                        "metrics": metrics,
                        "diagnostics": diag,
                    }
                )

            recs.append(
                {
                    "model_id": f"2L_{task_kind[:3]}_h6x6_s{seed}",
                    "train_meta": meta,
                    "ir_vs_model_max_diff": round(ir_diff, 12),
                    **oracle_metric,
                    "layer1_units": ir.layer1_unit_summary,
                    "layer2_units": ir.layer2_unit_summary,
                    "num_composed_regions": len(ir.regions),
                    "symmetry_control": {
                        "raw_function_max_diff": round(sym_func_diff, 12),
                        "canonical_ir_matched": sym_ok,
                        "canonical_signature_max_diff": round(sym_sig_diff, 8),
                    },
                    "edits": edit_recs,
                }
            )
        results[task_kind] = {
            "summary": {
                "num_models": len(recs),
                "two_layer_symmetry_matches": f"{sym_matches}/{len(recs)}",
                "stage2_pass_rate": f"{s2_pass}/{total_edits}",
            },
            "models": recs,
        }
    return results


def run_all_phase2() -> dict[str, Any]:
    rng_eval = np.random.default_rng(20261129)
    X_heldout_a = rng_eval.uniform(-1.0, 1.0, size=(4000, 2))
    X_heldout_b = rng_eval.uniform(-1.0, 1.0, size=(4000, 2))

    # Recreate exact same Phase 1 model fixtures deterministically
    models_a: list[tuple[str, str, ReLUMLP]] = [
        ("A_handcrafted_h3", "handcrafted", make_task_a_handcrafted())
    ]
    for hidden_dim in (6, 12):
        for seed in (101, 202, 303):
            m, _ = train_classification_mlp(hidden_dim=hidden_dim, seed=seed)
            models_a.append((f"A_trained_h{hidden_dim}_s{seed}", "trained", m))

    models_b: list[tuple[str, str, ReLUMLP]] = [
        ("B_handcrafted_h3", "handcrafted", make_task_b_handcrafted())
    ]
    for hidden_dim in (6, 12):
        for seed in (101, 202, 303):
            m, _ = train_regression_mlp(hidden_dim=hidden_dim, seed=seed)
            models_b.append((f"B_trained_h{hidden_dim}_s{seed}", "trained", m))

    h1_h3b = run_h1_and_h3b_task_a(models_a, X_heldout_a)
    h2_h3a = run_h2_and_h3a_task_b(models_b, X_heldout_b)
    h4a = run_h4a_sequential_editing(models_a, models_b, X_heldout_a, X_heldout_b)
    h4b = run_h4b_two_layer_mlp(X_heldout_a, X_heldout_b)

    return {
        "experiment": "model_semantic_ir_phase2",
        "issue": "https://github.com/Cerune-Lang/Nerune/issues/1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "summary": {
            "h1_h3b_task_a": h1_h3b["summary_trained"],
            "h2_h3a_task_b": h2_h3a["summary_trained"],
            "h4a_sequential": {
                "task_a_pass": f"{sum(r['passed_all'] for r in h4a['task_a_sequential'])}/{len(h4a['task_a_sequential'])}",
                "task_b_stage2_pass": f"{sum(r['passed_all'] for r in h4a['task_b_sequential'] if r['method']=='sequential_stage2')}/{sum(1 for r in h4a['task_b_sequential'] if r['method']=='sequential_stage2')}",
                "task_b_hybrid_pass": f"{sum(r['passed_all'] for r in h4a['task_b_sequential'] if r['method']=='sequential_hybrid')}/{sum(1 for r in h4a['task_b_sequential'] if r['method']=='sequential_hybrid')}",
            },
            "h4b_two_layer": {
                "classification": h4b["classification"]["summary"],
                "regression": h4b["regression"]["summary"],
            },
        },
        "h1_h3b_task_a": h1_h3b,
        "h2_h3a_task_b": h2_h3a,
        "h4a_sequential": h4a,
        "h4b_two_layer": h4b,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Nerune Issue #1 Phase 2 experiment (H1-H4).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "observations_phase2.json",
        help="Path to save Phase 2 observation JSON.",
    )
    args = parser.parse_args()

    results = run_all_phase2()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Saved Phase 2 observations to: {args.out}")
    print(json.dumps(results["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
