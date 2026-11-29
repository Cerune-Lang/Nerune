"""Run Phase 5b: Smooth non-ReLU activation continuum (ReLU -> Softplus -> GELU / SiLU).

Saves unrounded float64 observations to observations_phase5b.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from phase5a_noisy_curved import sample_ood_shell_nd
from phase5b_smooth_activations import (
    SmoothMLP,
    apply_permutation_only,
    apply_positive_scaling_only,
    apply_sharpness_controlled_quasi_dead_alloc,
    apply_smooth_bundle_scale_patch,
    apply_smooth_ft_replay,
    apply_smooth_stage1_5_readout,
    evaluate_smooth_on_frozen,
    extract_smooth_semantic_ir,
    freeze_hard_hinge_eib_2d,
    get_activation_spec,
    make_2d_3hinge_oracle,
    train_smooth_mlp_2d,
)


def run_part_a_and_b_continuum() -> dict[str, Any]:
    """Train 2D 3-hinge MLPs across 7 activations and audit symmetry, bounds, and tail leakage."""
    act_names = ["relu", "softplus_b20", "softplus_b10", "softplus_b5", "softplus_b2", "gelu", "silu"]
    seeds = [5301, 5302, 5303]
    truth = make_2d_3hinge_oracle()
    n0, c0 = truth["normals"][0], truth["offsets"][0]
    delta_slope = 1.5

    X_id = np.random.default_rng(20265301).uniform(-1.0, 1.0, size=(3000, 2))
    X_ood = sample_ood_shell_nd(3000, d=2, seed=20265302)
    perm_rng = np.random.default_rng(20265399)
    perm = perm_rng.permutation(12)
    scales = np.linspace(0.5, 2.5, 12)

    results_by_act: list[dict[str, Any]] = []
    for act_name in act_names:
        act = get_activation_spec(act_name)
        runs: list[dict[str, Any]] = []
        for seed in seeds:
            model, train_info = train_smooth_mlp_2d(act, h=12, seed=seed)
            ir = extract_smooth_semantic_ir(model, domain_radius=1.0, eps_dead=1e-3)

            # 1. Extraction fidelity & Symmetry audit (S_H vs R_+^*)
            ext_diff = float(np.max(np.abs(model.forward(X_id) - ir.evaluate_exact_ir(X_id))))
            pruned_diff = float(np.max(np.abs(model.forward(X_id) - ir.evaluate_pruned_ir(X_id))))
            m_perm = apply_permutation_only(model, perm)
            ir_perm = extract_smooth_semantic_ir(m_perm, domain_radius=1.0, eps_dead=1e-3)
            perm_sig_match = ir.canonical_signature() == ir_perm.canonical_signature()

            m_scale = apply_positive_scaling_only(model, scales)
            scale_out_diff = float(np.max(np.abs(model.forward(X_id) - m_scale.forward(X_id))))

            # Soundness check of analytic l1 interval bounds on every unit
            bound_violations = 0
            for u in ir.units:
                emp = float(
                    np.max(
                        np.abs(
                            model.W2[0, u.raw_unit_index]
                            * act.fn(X_id @ model.W1[u.raw_unit_index] + model.b1[u.raw_unit_index])
                        )
                    )
                )
                if emp > u.analytic_sup_contrib + 1e-12:
                    bound_violations += 1

            # 2. Hard-hinge human semantic edit (+1.5 * ReLU(x1 - 0.20))
            f_id = freeze_hard_hinge_eib_2d(ir, n0, c0, delta_slope, X_id, margin_eps=0.04)
            f_ood = freeze_hard_hinge_eib_2d(ir, n0, c0, delta_slope, X_ood, margin_eps=0.04)

            # Margin sweep for Bundle Stage 1 tail leakage (eps = 0.04, 0.15, 0.30)
            m_b1, meta_b1 = apply_smooth_bundle_scale_patch(model, ir, n0, c0, delta_slope)
            r_b1_id = evaluate_smooth_on_frozen(model, m_b1, f_id)
            r_b1_ood = evaluate_smooth_on_frozen(model, m_b1, f_ood)

            margin_sweep = {}
            for eps_m in (0.04, 0.15, 0.30):
                fm = freeze_hard_hinge_eib_2d(ir, n0, c0, delta_slope, X_id, margin_eps=eps_m)
                rm = evaluate_smooth_on_frozen(model, m_b1, fm)
                margin_sweep[str(eps_m)] = {
                    "mae_I": rm["mae_I"]["value"],
                    "max_I": rm["max_I"]["value"],
                    "mae_E": rm["mae_E"]["value"],
                }

            # Stage 1.5 Readout & FT+Replay comparison
            m_s15, meta_s15 = apply_smooth_stage1_5_readout(
                model, ir, n0, c0, delta_slope, anchor_seed=777100 + seed
            )
            r_s15_id = evaluate_smooth_on_frozen(model, m_s15, f_id)
            r_s15_ood = evaluate_smooth_on_frozen(model, m_s15, f_ood)

            m_ft, meta_ft = apply_smooth_ft_replay(
                model, ir, n0, c0, delta_slope, data_seed=777500 + seed
            )
            r_ft_id = evaluate_smooth_on_frozen(model, m_ft, f_id)
            r_ft_ood = evaluate_smooth_on_frozen(model, m_ft, f_ood)

            runs.append(
                {
                    "seed": seed,
                    "train_info": train_info,
                    "symmetry_group": ir.symmetry_group,
                    "ext_diff": ext_diff,
                    "pruned_diff": pruned_diff,
                    "quasi_dead_bound": ir.quasi_dead_error_upper_bound,
                    "perm_sig_match": perm_sig_match,
                    "positive_scale_violation": scale_out_diff,
                    "bound_violations": bound_violations,
                    "state_counts": ir.state_counts,
                    "mean_active_gamma": (
                        float(np.mean([u.sharpness_gamma for u in ir.active_units]))
                        if ir.active_units
                        else 0.0
                    ),
                    "bundle_stage1": {
                        "meta": meta_b1,
                        "id": r_b1_id,
                        "ood": r_b1_ood,
                        "margin_sweep": margin_sweep,
                    },
                    "stage1_5_readout": {"meta": meta_s15, "id": r_s15_id, "ood": r_s15_ood},
                    "ft_with_replay": {"meta": meta_ft, "id": r_ft_id, "ood": r_ft_ood},
                }
            )

        summary = {
            "activation": act_name,
            "mean_val_mae": float(np.mean([r["train_info"]["val_mae"] for r in runs])),
            "perm_match_rate": float(np.mean([1.0 if r["perm_sig_match"] else 0.0 for r in runs])),
            "mean_positive_scale_violation": float(
                np.mean([r["positive_scale_violation"] for r in runs])
            ),
            "total_bound_violations": int(sum(r["bound_violations"] for r in runs)),
            "mean_matched_gamma": float(
                np.mean([r["bundle_stage1"]["meta"]["mean_matched_gamma"] for r in runs])
            ),
            "b1_id_pass": int(sum(1 for r in runs if r["bundle_stage1"]["id"]["passed"])),
            "b1_ood_pass": int(sum(1 for r in runs if r["bundle_stage1"]["ood"]["passed"])),
            "b1_mean_id_mae_E": float(
                np.mean([r["bundle_stage1"]["id"]["mae_E"]["value"] for r in runs])
            ),
            "b1_mean_id_mae_I": float(
                np.mean([r["bundle_stage1"]["id"]["mae_I"]["value"] for r in runs])
            ),
            "b1_mean_id_max_I": float(
                np.mean([r["bundle_stage1"]["id"]["max_I"]["value"] for r in runs])
            ),
            "b1_mean_mae_I_eps015": float(
                np.mean([r["bundle_stage1"]["margin_sweep"]["0.15"]["mae_I"] for r in runs])
            ),
            "b1_mean_mae_I_eps030": float(
                np.mean([r["bundle_stage1"]["margin_sweep"]["0.3"]["mae_I"] for r in runs])
            ),
            "s15_id_pass": int(sum(1 for r in runs if r["stage1_5_readout"]["id"]["passed"])),
            "s15_ood_pass": int(sum(1 for r in runs if r["stage1_5_readout"]["ood"]["passed"])),
            "ft_id_pass": int(sum(1 for r in runs if r["ft_with_replay"]["id"]["passed"])),
            "ft_ood_pass": int(sum(1 for r in runs if r["ft_with_replay"]["ood"]["passed"])),
        }
        print(
            f"[Part A/B {act_name:12s}] val={summary['mean_val_mae']:.4f} "
            f"R+viol={summary['mean_positive_scale_violation']:.3f} "
            f"gamma={summary['mean_matched_gamma']:.2f} "
            f"B1={summary['b1_id_pass']}/3 (E={summary['b1_mean_id_mae_E']:.4f}, "
            f"I@0.04={summary['b1_mean_id_mae_I']:.5f}, I@0.30={summary['b1_mean_mae_I_eps030']:.5f}) "
            f"S1.5={summary['s15_id_pass']}/3(OOD={summary['s15_ood_pass']}/3) "
            f"FT={summary['ft_id_pass']}/3(OOD={summary['ft_ood_pass']}/3)"
        )
        results_by_act.append({"summary": summary, "runs": runs})

    return {"by_activation": results_by_act}


def run_part_c_sharpness_dial() -> dict[str, Any]:
    """Part C: Sharpness-controlled epsilon-quasi-dead allocation across gamma_alloc."""
    X_id = np.random.default_rng(20265311).uniform(-1.0, 1.0, size=(3000, 2))
    X_ood = sample_ood_shell_nd(3000, d=2, seed=20265312)
    n0 = np.array([1.0, 0.0], dtype=np.float64)
    c0 = -0.20
    delta_slope = 1.5
    gammas = [1.0, 2.0, 5.0, 10.0, 25.0, 50.0]

    by_act: list[dict[str, Any]] = []
    for act_name in ("softplus_b2", "silu", "gelu"):
        act = get_activation_spec(act_name)
        # Base smooth model with 3 active units + 1 certified epsilon_quasi_dead unit (b=-15)
        m = SmoothMLP(
            W1=np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float64) * 3.0,
            b1=np.array([-0.6, -0.9, -0.45, -18.0], dtype=np.float64),
            W2=np.array([[0.5, -0.4, 0.33, 1.0]], dtype=np.float64),
            b2=np.array([0.25], dtype=np.float64),
            activation=act,
        )
        ir = extract_smooth_semantic_ir(m, domain_radius=1.0, eps_dead=1e-4)
        f_id = freeze_hard_hinge_eib_2d(ir, n0, c0, delta_slope, X_id, margin_eps=0.04)
        f_ood = freeze_hard_hinge_eib_2d(ir, n0, c0, delta_slope, X_ood, margin_eps=0.04)

        sweep: list[dict[str, Any]] = []
        for g in gammas:
            edited, meta = apply_sharpness_controlled_quasi_dead_alloc(
                m, ir, n0, c0, delta_slope, gamma_alloc=g, margin_eps=0.04
            )
            assert edited is not None
            r_id = evaluate_smooth_on_frozen(m, edited, f_id)
            r_ood = evaluate_smooth_on_frozen(m, edited, f_ood)
            bound_sound = r_id["max_I"]["value"] <= meta["analytic_total_I_bound"] + 1e-12
            sweep.append(
                {
                    "gamma_alloc": g,
                    "meta": meta,
                    "id": r_id,
                    "ood": r_ood,
                    "analytic_bound_sound": bool(bound_sound),
                }
            )
            print(
                f"[Part C {act_name:11s} gamma={g:4.1f}] pass_id={r_id['passed']} "
                f"pass_ood={r_ood['passed']} mae_E={r_id['mae_E']['value']:.6f} "
                f"mae_I={r_id['mae_I']['value']:.3e} max_I={r_id['max_I']['value']:.3e} "
                f"bound_I={meta['analytic_total_I_bound']:.3e} sound={bound_sound}"
            )
        by_act.append({"activation": act_name, "sweep": sweep})

    return {"by_activation": by_act}


def main() -> None:
    print("=== Running Phase 5b: Smooth Non-ReLU Activations (Softplus / GELU / SiLU) ===")
    part_ab = run_part_a_and_b_continuum()
    part_c = run_part_c_sharpness_dial()

    out = {
        "phase": "5b_smooth_non_relu_activations",
        "part_ab_continuum": part_ab,
        "part_c_sharpness_dial": part_c,
    }
    out_path = Path(__file__).parent / "observations_phase5b.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved unrounded observations to {out_path}")


if __name__ == "__main__":
    main()
