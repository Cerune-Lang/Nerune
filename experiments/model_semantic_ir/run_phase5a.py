"""Run Phase 5a: Observation noise sweep & non-piecewise-linear curved tabular tasks.

Saves unrounded float64 observations to observations_phase5a.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from phase3_highdim import extract_nd_semantic_ir
from phase4a_strict_ir import extract_strict_nd_ir_v2
from phase4b_generic_blind import (
    blind_discover_rules_1layer,
    score_blind_discovery_against_sealed_truth,
)
from phase4c_baselines import run_finetune_baseline
from phase5a_noisy_curved import (
    analyze_bundle_shattering,
    apply_nd_stage1_5_readout_reg,
    apply_strict_bundle_stage1,
    apply_strict_math_dead_alloc,
    evaluate_nd_reg_on_frozen,
    freeze_nd_eib,
    make_4hinge_d6_truth,
    make_curved_risk_tabular_d6,
    make_friedman1_tabular_d6,
    sample_ood_shell_nd,
    train_noisy_nd_regression,
    verify_generic_self_consistency,
)


def _calibration_label(conflict_predicted: bool, passed: bool) -> str:
    if not conflict_predicted and passed:
        return "TN_clean_and_passed"
    if conflict_predicted and not passed:
        return "TP_warned_and_failed"
    if conflict_predicted and passed:
        return "FP_warned_but_passed"
    return "FN_unwarned_failure"


def run_part_a_noise_sweep() -> dict[str, Any]:
    """Part A: Noise sigma in {0.0, 0.02, 0.05, 0.10, 0.20} on d=6 4-hinge MSE."""
    truth = make_4hinge_d6_truth(basis_seed=2026501)
    d = truth["d"]
    sigmas = [0.0, 0.02, 0.05, 0.10, 0.20]
    seeds = [5101, 5102, 5103]

    X_id = np.random.default_rng(20265101).uniform(-1.0, 1.0, size=(3000, d))
    X_ood = sample_ood_shell_nd(3000, d=d, seed=20265102)

    by_sigma: list[dict[str, Any]] = []
    for sigma in sigmas:
        runs: list[dict[str, Any]] = []
        cal_counts = {
            "TN_clean_and_passed": 0,
            "TP_warned_and_failed": 0,
            "FP_warned_but_passed": 0,
            "FN_unwarned_failure": 0,
        }
        for seed in seeds:
            model, train_info = train_noisy_nd_regression(
                oracle_fn=truth["oracle_fn"],
                d=d,
                h=16,
                seed=seed + int(round(sigma * 1000)),
                noise_sigma=sigma,
                n_train=3000,
                l2_reg=1e-4,
            )
            disc = blind_discover_rules_1layer(
                model, task_kind="regression", domain_radius=1.0, min_sig_output_norm=0.25
            )
            ir_strict = disc["ir"]
            # Legacy IR wrapper only needed for run_finetune_baseline which calls ir.evaluate
            ir_compat = extract_nd_semantic_ir(model, "regression")
            blind_score = score_blind_discovery_against_sealed_truth(
                disc["discovered_rules"], truth["normals"], truth["offsets"]
            )
            shattering = analyze_bundle_shattering(ir_strict)
            self_cons = verify_generic_self_consistency(model, ir_strict, X_id, X_ood)

            edit_records: list[dict[str, Any]] = []
            for e_idx, edit in enumerate(truth["edits"]):
                f_id = freeze_nd_eib(ir_strict, edit, X_id)
                f_ood = freeze_nd_eib(ir_strict, edit, X_ood)

                # 1. Direct Bundle Stage 1
                m_b1, meta_b1 = apply_strict_bundle_stage1(model, ir_strict, edit)
                r_b1_id = evaluate_nd_reg_on_frozen(model, m_b1, f_id)
                r_b1_ood = evaluate_nd_reg_on_frozen(model, m_b1, f_ood)
                cal = _calibration_label(meta_b1["conflict_predicted"], r_b1_id["passed"])
                cal_counts[cal] += 1

                # 2. Certified MathematicallyDead Allocation
                m_dead, meta_dead = apply_strict_math_dead_alloc(model, ir_strict, edit)
                if m_dead is not None:
                    r_dead_id = evaluate_nd_reg_on_frozen(model, m_dead, f_id)
                    r_dead_ood = evaluate_nd_reg_on_frozen(model, m_dead, f_ood)
                else:
                    r_dead_id = None
                    r_dead_ood = None

                # 3. Stage 1.5 Readout-Only Ridge
                m_s15, meta_s15 = apply_nd_stage1_5_readout_reg(
                    model, ir_strict, edit, anchor_seed=666100 + seed + e_idx
                )
                r_s15_id = evaluate_nd_reg_on_frozen(model, m_s15, f_id)
                r_s15_ood = evaluate_nd_reg_on_frozen(model, m_s15, f_ood)

                # 4. FT with replay baseline
                m_ft, meta_ft = run_finetune_baseline(
                    model, ir_compat, edit, use_replay=True, data_seed=555100 + seed + e_idx
                )
                r_ft_id = evaluate_nd_reg_on_frozen(model, m_ft, f_id)
                r_ft_ood = evaluate_nd_reg_on_frozen(model, m_ft, f_ood)

                edit_records.append(
                    {
                        "edit_id": edit.edit_id,
                        "calibration": cal,
                        "bundle_stage1": {
                            "meta": meta_b1,
                            "id": r_b1_id,
                            "ood": r_b1_ood,
                        },
                        "math_dead_alloc": {
                            "meta": meta_dead,
                            "id": r_dead_id,
                            "ood": r_dead_ood,
                        },
                        "stage1_5_readout": {
                            "meta": meta_s15,
                            "id": r_s15_id,
                            "ood": r_s15_ood,
                        },
                        "ft_with_replay": {
                            "meta": meta_ft,
                            "id": r_ft_id,
                            "ood": r_ft_ood,
                        },
                    }
                )

            runs.append(
                {
                    "seed": seed,
                    "train_info": train_info,
                    "blind_discovery": blind_score,
                    "shattering": shattering,
                    "algebraic_self_consistency": self_cons,
                    "edits": edit_records,
                }
            )

        all_edits = [er for r in runs for er in r["edits"]]
        dead_appl = [er for er in all_edits if er["math_dead_alloc"]["id"] is not None]
        summary = {
            "sigma": sigma,
            "mean_clean_val_mae": float(np.mean([r["train_info"]["clean_val_mae"] for r in runs])),
            "mean_blind_precision": float(np.mean([r["blind_discovery"]["precision"] for r in runs])),
            "mean_blind_recall": float(np.mean([r["blind_discovery"]["recall"] for r in runs])),
            "mean_false_discoveries": float(
                np.mean([r["blind_discovery"]["false_discoveries"] for r in runs])
            ),
            "mean_n_bundles": float(np.mean([r["shattering"]["n_bundles"] for r in runs])),
            "mean_effective_bundles": float(
                np.mean([r["shattering"]["effective_bundle_count"] for r in runs])
            ),
            "self_consistency_pass": int(
                sum(
                    1
                    for r in runs
                    if r["algebraic_self_consistency"]["results"]["scale"]["id"]["passed"]
                    and r["algebraic_self_consistency"]["results"]["shift"]["ood"]["passed"]
                )
            ),
            "bundle_stage1_id_pass": int(sum(1 for er in all_edits if er["bundle_stage1"]["id"]["passed"])),
            "bundle_stage1_ood_pass": int(sum(1 for er in all_edits if er["bundle_stage1"]["ood"]["passed"])),
            "bundle_stage1_total": len(all_edits),
            "calibration": cal_counts,
            "math_dead_applicable": len(dead_appl),
            "math_dead_id_pass": int(sum(1 for er in dead_appl if er["math_dead_alloc"]["id"]["passed"])),
            "math_dead_ood_pass": int(sum(1 for er in dead_appl if er["math_dead_alloc"]["ood"]["passed"])),
            "stage1_5_id_pass": int(sum(1 for er in all_edits if er["stage1_5_readout"]["id"]["passed"])),
            "stage1_5_ood_pass": int(sum(1 for er in all_edits if er["stage1_5_readout"]["ood"]["passed"])),
            "ft_replay_id_pass": int(sum(1 for er in all_edits if er["ft_with_replay"]["id"]["passed"])),
            "ft_replay_ood_pass": int(sum(1 for er in all_edits if er["ft_with_replay"]["ood"]["passed"])),
            "ft_replay_mean_ood_mae_I": float(
                np.mean([er["ft_with_replay"]["ood"]["mae_I"]["value"] for er in all_edits])
            ),
        }
        print(
            f"[Part A sigma={sigma:.2f}] val_mae={summary['mean_clean_val_mae']:.4f} "
            f"Prec={summary['mean_blind_precision']:.3f} Rec={summary['mean_blind_recall']:.3f} "
            f"FP={summary['mean_false_discoveries']:.1f} bundles={summary['mean_n_bundles']:.1f} "
            f"B1={summary['bundle_stage1_id_pass']}/{summary['bundle_stage1_total']} "
            f"(FN={cal_counts['FN_unwarned_failure']}) "
            f"Dead={summary['math_dead_id_pass']}/{summary['math_dead_applicable']} "
            f"S1.5={summary['stage1_5_id_pass']}/{summary['bundle_stage1_total']} "
            f"FT={summary['ft_replay_id_pass']}/{summary['bundle_stage1_total']} "
            f"(OOD_FT={summary['ft_replay_ood_pass']}/{summary['bundle_stage1_total']})"
        )
        by_sigma.append({"summary": summary, "runs": runs})

    return {"by_sigma": by_sigma}


def run_part_b_curved_tabular() -> dict[str, Any]:
    """Part B: Correlated smooth risk model & Friedman #1 non-linear tabular benchmark."""
    tasks = [make_curved_risk_tabular_d6(), make_friedman1_tabular_d6()]
    seeds = [5201, 5202, 5203]

    task_results: list[dict[str, Any]] = []
    for t_idx, task in enumerate(tasks):
        d = task["d"]
        X_id = task["sampler"](3000, 20265201 + t_idx * 10)
        X_ood = sample_ood_shell_nd(3000, d=d, seed=20265202 + t_idx * 10)
        edit = task["semantic_edit"]

        runs: list[dict[str, Any]] = []
        cal_counts = {
            "TN_clean_and_passed": 0,
            "TP_warned_and_failed": 0,
            "FP_warned_but_passed": 0,
            "FN_unwarned_failure": 0,
        }
        for seed in seeds:
            model, train_info = train_noisy_nd_regression(
                oracle_fn=task["oracle_fn"],
                d=d,
                h=24,
                seed=seed + t_idx * 100,
                noise_sigma=task["noise_sigma"],
                n_train=3000,
                l2_reg=1e-4,
                sampler=task["sampler"],
            )
            ir_strict = extract_strict_nd_ir_v2(model, "regression", domain_radius=1.0)
            ir_compat = extract_nd_semantic_ir(model, "regression")
            shattering = analyze_bundle_shattering(ir_strict)
            self_cons = verify_generic_self_consistency(model, ir_strict, X_id, X_ood)

            f_id = freeze_nd_eib(ir_strict, edit, X_id)
            f_ood = freeze_nd_eib(ir_strict, edit, X_ood)

            # 1. Direct single-bundle patch
            m_b1, meta_b1 = apply_strict_bundle_stage1(model, ir_strict, edit)
            r_b1_id = evaluate_nd_reg_on_frozen(model, m_b1, f_id)
            r_b1_ood = evaluate_nd_reg_on_frozen(model, m_b1, f_ood)
            cal = _calibration_label(meta_b1["conflict_predicted"], r_b1_id["passed"])
            cal_counts[cal] += 1

            # 2. Certified MathematicallyDead allocation
            m_dead, meta_dead = apply_strict_math_dead_alloc(model, ir_strict, edit)
            r_dead_id = evaluate_nd_reg_on_frozen(model, m_dead, f_id) if m_dead is not None else None
            r_dead_ood = evaluate_nd_reg_on_frozen(model, m_dead, f_ood) if m_dead is not None else None

            # 3. Stage 1.5 Readout-only Ridge (leverages shattered spline basis!)
            m_s15, meta_s15 = apply_nd_stage1_5_readout_reg(
                model, ir_strict, edit, anchor_seed=666200 + seed + t_idx * 10
            )
            r_s15_id = evaluate_nd_reg_on_frozen(model, m_s15, f_id)
            r_s15_ood = evaluate_nd_reg_on_frozen(model, m_s15, f_ood)

            # 4. FT with replay
            m_ft, meta_ft = run_finetune_baseline(
                model, ir_compat, edit, use_replay=True, data_seed=555200 + seed + t_idx * 10
            )
            r_ft_id = evaluate_nd_reg_on_frozen(model, m_ft, f_id)
            r_ft_ood = evaluate_nd_reg_on_frozen(model, m_ft, f_ood)

            runs.append(
                {
                    "seed": seed,
                    "train_info": train_info,
                    "shattering": shattering,
                    "algebraic_self_consistency": self_cons,
                    "semantic_edit_id": edit.edit_id,
                    "calibration": cal,
                    "bundle_stage1": {"meta": meta_b1, "id": r_b1_id, "ood": r_b1_ood},
                    "math_dead_alloc": {"meta": meta_dead, "id": r_dead_id, "ood": r_dead_ood},
                    "stage1_5_readout": {"meta": meta_s15, "id": r_s15_id, "ood": r_s15_ood},
                    "ft_with_replay": {"meta": meta_ft, "id": r_ft_id, "ood": r_ft_ood},
                }
            )

        dead_appl = [r for r in runs if r["math_dead_alloc"]["id"] is not None]
        summary = {
            "task_name": task["name"],
            "noise_sigma": task["noise_sigma"],
            "mean_clean_val_mae": float(np.mean([r["train_info"]["clean_val_mae"] for r in runs])),
            "mean_observed_units": float(np.mean([r["shattering"]["n_observed_units"] for r in runs])),
            "mean_n_bundles": float(np.mean([r["shattering"]["n_bundles"] for r in runs])),
            "mean_compression_ratio": float(
                np.mean([r["shattering"]["compression_ratio"] for r in runs])
            ),
            "mean_effective_bundles": float(
                np.mean([r["shattering"]["effective_bundle_count"] for r in runs])
            ),
            "mean_top4_energy_share": float(
                np.mean([r["shattering"]["top4_energy_share"] for r in runs])
            ),
            "self_consistency_pass": int(
                sum(
                    1
                    for r in runs
                    if r["algebraic_self_consistency"]["results"]["scale"]["id"]["passed"]
                    and r["algebraic_self_consistency"]["results"]["shift"]["ood"]["passed"]
                )
            ),
            "calibration": cal_counts,
            "bundle_stage1_id_pass": int(sum(1 for r in runs if r["bundle_stage1"]["id"]["passed"])),
            "math_dead_applicable": len(dead_appl),
            "math_dead_id_pass": int(sum(1 for r in dead_appl if r["math_dead_alloc"]["id"]["passed"])),
            "math_dead_ood_pass": int(sum(1 for r in dead_appl if r["math_dead_alloc"]["ood"]["passed"])),
            "stage1_5_id_pass": int(sum(1 for r in runs if r["stage1_5_readout"]["id"]["passed"])),
            "stage1_5_ood_pass": int(sum(1 for r in runs if r["stage1_5_readout"]["ood"]["passed"])),
            "stage1_5_mean_id_mae_E": float(
                np.mean([r["stage1_5_readout"]["id"]["mae_E"]["value"] for r in runs])
            ),
            "stage1_5_mean_id_mae_I": float(
                np.mean([r["stage1_5_readout"]["id"]["mae_I"]["value"] for r in runs])
            ),
            "ft_replay_id_pass": int(sum(1 for r in runs if r["ft_with_replay"]["id"]["passed"])),
            "ft_replay_ood_pass": int(sum(1 for r in runs if r["ft_with_replay"]["ood"]["passed"])),
            "ft_replay_mean_id_mae_E": float(
                np.mean([r["ft_with_replay"]["id"]["mae_E"]["value"] for r in runs])
            ),
            "ft_replay_mean_id_mae_I": float(
                np.mean([r["ft_with_replay"]["id"]["mae_I"]["value"] for r in runs])
            ),
            "ft_replay_mean_ood_mae_I": float(
                np.mean([r["ft_with_replay"]["ood"]["mae_I"]["value"] for r in runs])
            ),
        }
        print(
            f"[Part B {task['name']}] val_mae={summary['mean_clean_val_mae']:.4f} "
            f"obs={summary['mean_observed_units']:.1f} bundles={summary['mean_n_bundles']:.1f} "
            f"(N_eff={summary['mean_effective_bundles']:.1f}, comp={summary['mean_compression_ratio']:.2f}) "
            f"SelfCons={summary['self_consistency_pass']}/3 "
            f"B1={summary['bundle_stage1_id_pass']}/3 (FN={cal_counts['FN_unwarned_failure']}) "
            f"Dead={summary['math_dead_id_pass']}/{summary['math_dead_applicable']} "
            f"S1.5={summary['stage1_5_id_pass']}/3 (OOD={summary['stage1_5_ood_pass']}/3) "
            f"FT={summary['ft_replay_id_pass']}/3 (OOD={summary['ft_replay_ood_pass']}/3)"
        )
        task_results.append({"summary": summary, "runs": runs})

    return {"tasks": task_results}


def main() -> None:
    print("=== Running Phase 5a: Noise Sweep & Non-Piecewise-Linear Curved Tabular ===")
    part_a = run_part_a_noise_sweep()
    part_b = run_part_b_curved_tabular()

    out = {
        "phase": "5a_noisy_and_curved_tabular",
        "part_a_noise_sweep": part_a,
        "part_b_curved_tabular": part_b,
    }
    out_path = Path(__file__).parent / "observations_phase5a.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved unrounded observations to {out_path}")


if __name__ == "__main__":
    main()
