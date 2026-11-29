"""Phase 4c runner (Issue #1 RQ5):
Compares Model Semantic IR (Direct Hybrid / Stage 1.5 / Stage 2) against
FT_target_only, FT_with_replay, Full_retrain, and BlackBox_residual across:
  - Suite 1: 2D Classification (ID & OOD)
  - Suite 2: 2D Regression (ID & OOD)
  - Suite 3: 16D Regression (ID & OOD)
  - Suite 4: Sequential 3-Edit Stress Test (2D Regression: B1 -> B2 -> B3)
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
    NDEditSpec,
    NDReLUMLP,
    extract_nd_semantic_ir,
    freeze_nd_heldout,
    get_nd_edits,
    make_semantic_basis,
    train_nd_mlp,
)
from phase4c_baselines import (
    run_blackbox_residual_baseline,
    run_finetune_baseline,
    run_full_retrain_baseline,
    run_ir_direct_or_stage15,
    run_ir_stage2_timed,
)
from run_phase3_p32_ood import sample_ood_shell


def _eval_any(orig: NDReLUMLP, edited: Any, fr: dict[str, Any], task_kind: str) -> dict[str, Any]:
    if task_kind == "classification":
        eff = float(np.mean(edited.predict_class(fr["X_E"]) == fr["target_E"]))
        loc = float(np.mean(edited.predict_class(fr["X_I"]) == orig.predict_class(fr["X_I"])))
        return {"passed": eff >= 0.95 and loc >= 0.95, "eff_E": eff, "loc_I": loc}
    mae_e = float(np.mean(np.abs(edited.forward(fr["X_E"]) - fr["target_E"])))
    mae_i = float(np.mean(np.abs(edited.forward(fr["X_I"]) - orig.forward(fr["X_I"]))))
    return {"passed": mae_e <= 0.05 and mae_i <= 0.05, "mae_E": mae_e, "mae_I": mae_i}


def run_benchmark_suite(d: int, task_kind: str, seeds: tuple[int, ...]) -> dict[str, Any]:
    rng = np.random.default_rng(430000 + d * 10 + (1 if task_kind == "classification" else 2))
    X_id = rng.uniform(-1.0, 1.0, size=(4000, d))
    X_ood = sample_ood_shell(d, 4000, seed=440000 + d * 10 + (1 if task_kind == "classification" else 2))
    edits = get_nd_edits(d, task_kind)

    method_keys = (
        "ft_target_only",
        "ft_with_replay",
        "full_retrain",
        "blackbox_residual",
        "ir_direct_or_s15",
        "ir_stage2",
    )
    agg: dict[str, list[dict[str, Any]]] = {k: [] for k in method_keys}
    per_model = []

    for seed in seeds:
        m, _ = train_nd_mlp(d, task_kind, hidden_dim=12, seed=seed)
        ir = extract_nd_semantic_ir(m, task_kind)
        e_recs = []
        for e_idx, edit in enumerate(edits):
            fr_id = freeze_nd_heldout(ir, edit, X_id)
            fr_ood = freeze_nd_heldout(ir, edit, X_ood)
            d_seed = 555000 + seed * 10 + e_idx

            runners = {
                "ft_target_only": lambda: run_finetune_baseline(m, ir, edit, use_replay=False, data_seed=d_seed),
                "ft_with_replay": lambda: run_finetune_baseline(m, ir, edit, use_replay=True, data_seed=d_seed),
                "full_retrain": lambda: run_full_retrain_baseline(m, ir, edit, retrain_seed=777000 + seed, data_seed=d_seed),
                "blackbox_residual": lambda: run_blackbox_residual_baseline(m, ir, edit, adapter_seed=888000 + seed, data_seed=d_seed),
                "ir_direct_or_s15": lambda: run_ir_direct_or_stage15(m, ir, edit),
                "ir_stage2": lambda: run_ir_stage2_timed(m, ir, edit),
            }
            m_res: dict[str, Any] = {}
            for mk, fn in runners.items():
                ed_model, meta = fn()
                ev_id = _eval_any(m, ed_model, fr_id, task_kind)
                ev_ood = _eval_any(m, ed_model, fr_ood, task_kind)
                row = {"id": ev_id, "ood": ev_ood, **meta}
                m_res[mk] = row
                agg[mk].append(row)
            e_recs.append({"edit_id": edit.edit_id, "methods": m_res})
        per_model.append({"seed": seed, "edits": e_recs})

    summary: dict[str, Any] = {}
    for mk in method_keys:
        rows = agg[mk]
        n = len(rows)
        id_pass = sum(1 for r in rows if r["id"]["passed"])
        ood_pass = sum(1 for r in rows if r["ood"]["passed"])
        mean_ms = float(np.mean([r["elapsed_ms"] for r in rows]))
        mean_l2 = float(np.mean([r["param_l2_change"] for r in rows]))
        extra_p = int(rows[0]["extra_params"])
        if task_kind == "classification":
            summary[mk] = {
                "id_pass": f"{id_pass}/{n}",
                "ood_pass": f"{ood_pass}/{n}",
                "mean_eff_id_vs_ood": [
                    float(np.mean([r["id"]["eff_E"] for r in rows])),
                    float(np.mean([r["ood"]["eff_E"] for r in rows])),
                ],
                "mean_loc_id_vs_ood": [
                    float(np.mean([r["id"]["loc_I"] for r in rows])),
                    float(np.mean([r["ood"]["loc_I"] for r in rows])),
                ],
                "mean_elapsed_ms": mean_ms,
                "mean_param_l2": mean_l2,
                "extra_params": extra_p,
            }
        else:
            summary[mk] = {
                "id_pass": f"{id_pass}/{n}",
                "ood_pass": f"{ood_pass}/{n}",
                "mean_mae_E_id_vs_ood": [
                    float(np.mean([r["id"]["mae_E"] for r in rows])),
                    float(np.mean([r["ood"]["mae_E"] for r in rows])),
                ],
                "mean_mae_I_id_vs_ood": [
                    float(np.mean([r["id"]["mae_I"] for r in rows])),
                    float(np.mean([r["ood"]["mae_I"] for r in rows])),
                ],
                "mean_elapsed_ms": mean_ms,
                "mean_param_l2": mean_l2,
                "extra_params": extra_p,
            }
    return {"summary": summary, "models": per_model}


def run_sequential_baseline_comparison() -> dict[str, Any]:
    """Sequential 3-edit stress test (B1 -> B2 -> B3 on 2D Regression, 3 seeds)."""
    d = 2
    u1, u2 = make_semantic_basis(d)
    rng = np.random.default_rng(450001)
    X_eval = rng.uniform(-1.0, 1.0, size=(4000, d))
    X_ood = sample_ood_shell(d, 4000, seed=450002)

    # Define 3 sequential edits (B1, B2, plus B3 on -u1)
    edits_3 = get_nd_edits(d, "regression") + [
        NDEditSpec(
            edit_id="B3_nd_invert_left_slope",
            task_kind="regression",
            op_type="scale_slope",
            target_normal=-u1,
            old_hinge_offset=-0.30,
            params={"delta_slope": +2.0},
            predict_edited_output=lambda ir, X: ir.evaluate(X)
            + 2.0 * np.maximum(0.0, X @ (-u1) - 0.30)[:, None],
            boundary_distance=lambda X: np.abs(X @ (-u1) - 0.30),
        )
    ]

    d1_id = 1.5 * np.maximum(0.0, X_eval @ u1 - 0.20)[:, None]
    d2_id = (np.maximum(0.0, X_eval @ u2 + 0.15) - np.maximum(0.0, X_eval @ u2 - 0.15))[:, None]
    d3_id = 2.0 * np.maximum(0.0, X_eval @ (-u1) - 0.30)[:, None]
    margins_id = np.logical_or.reduce([e.boundary_distance(X_eval) < 0.04 for e in edits_3])
    joint_I_id = (~margins_id) & (np.abs(d1_id[:, 0]) <= 1e-3) & (np.abs(d2_id[:, 0]) <= 1e-3) & (np.abs(d3_id[:, 0]) <= 1e-3)

    d1_ood = 1.5 * np.maximum(0.0, X_ood @ u1 - 0.20)[:, None]
    d2_ood = (np.maximum(0.0, X_ood @ u2 + 0.15) - np.maximum(0.0, X_ood @ u2 - 0.15))[:, None]
    d3_ood = 2.0 * np.maximum(0.0, X_ood @ (-u1) - 0.30)[:, None]
    margins_ood = np.logical_or.reduce([e.boundary_distance(X_ood) < 0.04 for e in edits_3])

    methods = ("ft_target_only", "ft_with_replay", "ir_direct_hybrid", "ir_stage2")
    agg: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}

    for seed in (101, 202, 303):
        m0, _ = train_nd_mlp(d, "regression", hidden_dim=12, seed=seed)
        y0_id = m0.forward(X_eval)
        y_exp_id = y0_id + d1_id + d2_id + d3_id
        y_exp_ood = m0.forward(X_ood) + d1_ood + d2_ood + d3_ood

        for mk in methods:
            cur = m0.copy()
            total_ms = 0.0
            for e_idx, edit in enumerate(edits_3):
                ir_cur = extract_nd_semantic_ir(cur, "regression")
                d_seed = 660000 + seed * 10 + e_idx
                if mk == "ft_target_only":
                    cur, meta = run_finetune_baseline(cur, ir_cur, edit, use_replay=False, data_seed=d_seed)
                elif mk == "ft_with_replay":
                    cur, meta = run_finetune_baseline(cur, ir_cur, edit, use_replay=True, data_seed=d_seed)
                elif mk == "ir_direct_hybrid":
                    cur, meta = run_ir_direct_or_stage15(cur, ir_cur, edit)
                else:
                    cur, meta = run_ir_stage2_timed(cur, ir_cur, edit)
                total_ms += meta["elapsed_ms"]

            y_fin_id = cur.forward(X_eval)
            y_fin_ood = cur.forward(X_ood)
            overall_id_mae = float(np.mean(np.abs(y_fin_id[~margins_id] - y_exp_id[~margins_id])))
            joint_I_mae = float(np.mean(np.abs(y_fin_id[joint_I_id] - y0_id[joint_I_id])))
            overall_ood_mae = float(np.mean(np.abs(y_fin_ood[~margins_ood] - y_exp_ood[~margins_ood])))
            passed = overall_id_mae <= 0.05 and joint_I_mae <= 0.05
            agg[mk].append(
                {
                    "seed": seed,
                    "passed": passed,
                    "overall_id_mae": overall_id_mae,
                    "joint_I_id_mae": joint_I_mae,
                    "overall_ood_mae": overall_ood_mae,
                    "total_elapsed_ms": total_ms,
                }
            )

    summary = {
        mk: {
            "pass_rate": f"{sum(r['passed'] for r in rows)}/{len(rows)}",
            "mean_overall_id_mae": float(np.mean([r["overall_id_mae"] for r in rows])),
            "mean_joint_I_id_mae": float(np.mean([r["joint_I_id_mae"] for r in rows])),
            "mean_overall_ood_mae": float(np.mean([r["overall_ood_mae"] for r in rows])),
            "mean_total_elapsed_ms": float(np.mean([r["total_elapsed_ms"] for r in rows])),
        }
        for mk, rows in agg.items()
    }
    return {"summary": summary, "details": agg}


def run_all_phase4c() -> dict[str, Any]:
    s1 = run_benchmark_suite(d=2, task_kind="classification", seeds=(101, 202, 303))
    s2 = run_benchmark_suite(d=2, task_kind="regression", seeds=(101, 202, 303))
    s3 = run_benchmark_suite(d=16, task_kind="regression", seeds=(101, 202, 303))
    s4 = run_sequential_baseline_comparison()
    return {
        "experiment": "model_semantic_ir_phase4c_rq5_baselines",
        "issue": "https://github.com/Cerune-Lang/Nerune/issues/1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "summary": {
            "suite1_2d_classification": s1["summary"],
            "suite2_2d_regression": s2["summary"],
            "suite3_16d_regression": s3["summary"],
            "suite4_sequential_3edit_2d_reg": s4["summary"],
        },
        "suite1_2d_classification": s1,
        "suite2_2d_regression": s2,
        "suite3_16d_regression": s3,
        "suite4_sequential_3edit_2d_reg": s4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4c RQ5 external baseline comparison.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "observations_phase4c.json",
    )
    args = parser.parse_args()
    results = run_all_phase4c()
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved Phase 4c observations to: {args.out}")
    print(json.dumps(results["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
