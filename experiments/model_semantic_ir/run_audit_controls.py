"""Targeted control experiments motivated by the Phase 1-5c critical audit.

Runs 3 clean controls (without altering frozen Phase 1-5c observation JSONs):
  Control 1 (Phase 5a Paired-Seed Noise Sweep):
    - Identical X_train and initial weights across sigma in {0.0, 0.02, 0.05, 0.10, 0.20},
      varying ONLY the additive label noise sigma * eps_unit.
  Control 2 (Phase 5b Naturally-Trained Smooth Models Quasi-Dead Allocation):
    - Applies sharpness-controlled quasi-dead allocation to ACTUALLY TRAINED GELU, SiLU,
      and Softplus(b=20) models (not handcrafted!) that naturally developed quasi-dead units,
      and audits exact analytic quasi_always_on state counts after the exact-extrema fix.
  Control 3 (Phase 5c Training-Time Reserved Editable IR Lane & Natural Dead OOD Audit):
    - Trains a 4-hidden-layer ReLU MLP from step 0 with a frozen reserved Editable IR Lane
      (separating base params, reserved capacity params, and edit-time extra params = 0).
    - Audits natural IBP-dead units on R=1.0 vs R=2.0 to verify whether ID-dead-wakes-in-OOD
      fully accounts for the 2/5 non-zero OOD leakages observed in Phase 5c.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from phase3_highdim import NDReLUMLP
from phase4b_generic_blind import (
    blind_discover_rules_1layer,
    score_blind_discovery_against_sealed_truth,
)
from phase5a_noisy_curved import (
    analyze_bundle_shattering,
    apply_strict_bundle_stage1,
    evaluate_nd_reg_on_frozen,
    freeze_nd_eib,
    make_4hinge_d6_truth,
    sample_ood_shell_nd,
)
from phase5b_smooth_activations import (
    apply_sharpness_controlled_quasi_dead_alloc,
    evaluate_smooth_on_frozen,
    extract_smooth_semantic_ir,
    freeze_hard_hinge_eib_2d,
    get_activation_spec,
    make_2d_3hinge_oracle,
    train_smooth_mlp_2d,
)
from phase5c_deep_layers import (
    DeepReLUMLP,
    apply_deep_dead_channel_chain,
    audit_deep_ibp_and_regions,
    compute_ibp_bounds,
    evaluate_deep_on_frozen,
    freeze_deep_eib,
    make_2d_tasks_for_depth,
    train_deep_relu_mlp,
)


def run_control_1_paired_noise_sweep() -> dict[str, Any]:
    """Paired-seed noise sweep: fixed X_train and fixed init weights per seed across all sigma."""
    truth = make_4hinge_d6_truth(basis_seed=2026501)
    d, h, n_train, l2_reg = truth["d"], 16, 3000, 1e-4
    sigmas = [0.0, 0.02, 0.05, 0.10, 0.20]
    seeds = [5101, 5102, 5103]

    X_id = np.random.default_rng(20265101).uniform(-1.0, 1.0, size=(3000, d))
    X_ood = sample_ood_shell_nd(3000, d=d, seed=20265102)
    X_clean_val = np.random.default_rng(20265999).uniform(-1.0, 1.0, size=(2000, d))
    Y_clean_val = truth["oracle_fn"](X_clean_val)

    # Pre-generate fixed (X_train, unit_eps, init_theta) per seed
    seed_fixtures = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        X_tr = rng.uniform(-1.0, 1.0, size=(n_train, d))
        Y_cl = truth["oracle_fn"](X_tr)
        eps_unit = np.random.default_rng(seed + 55555).normal(0.0, 1.0, size=Y_cl.shape)
        W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(h, d))
        b1 = rng.uniform(-0.3, 0.3, size=(h,))
        W2 = rng.normal(0.0, np.sqrt(1.0 / h), size=(1, h))
        b2 = np.zeros(1, dtype=np.float64)
        init_th = NDReLUMLP(W1, b1, W2, b2).flatten()
        seed_fixtures[seed] = (X_tr, Y_cl, eps_unit, init_th)

    by_sigma: list[dict[str, Any]] = []
    for sigma in sigmas:
        runs: list[dict[str, Any]] = []
        fn_count = 0
        for seed in seeds:
            X_tr, Y_cl, eps_unit, init_th = seed_fixtures[seed]
            Y_tr = Y_cl + sigma * eps_unit

            def obj_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
                m = NDReLUMLP.unflatten(th, h, d, 1)
                pre = X_tr @ m.W1.T + m.b1[None, :]
                act = np.maximum(0.0, pre)
                y = act @ m.W2.T + m.b2[None, :]
                diff = y - Y_tr
                loss = 0.5 * float(np.mean(diff**2)) + 0.5 * l2_reg * float(np.sum(th**2))
                dy = diff / n_train
                dW2 = dy.T @ act
                db2 = np.sum(dy, axis=0)
                dpre = (dy @ m.W2) * (pre > 0.0)
                dW1 = dpre.T @ X_tr
                db1 = np.sum(dpre, axis=0)
                grad = np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()]) + l2_reg * th
                return loss, grad

            th = init_th.copy()
            ma, va = np.zeros_like(th), np.zeros_like(th)
            for step in range(1, 351):
                _, g = obj_and_grad(th)
                ma = 0.9 * ma + 0.1 * g
                va = 0.999 * va + 0.001 * (g * g)
                th -= 0.02 * (ma / (1.0 - 0.9**step)) / (np.sqrt(va / (1.0 - 0.999**step)) + 1e-8)
            res = minimize(obj_and_grad, th, method="L-BFGS-B", jac=True, options={"maxiter": 350, "ftol": 1e-11})
            model = NDReLUMLP.unflatten(res.x, h, d, 1)

            val_mae = float(np.mean(np.abs(model.forward(X_clean_val) - Y_clean_val)))
            disc = blind_discover_rules_1layer(model, "regression", domain_radius=1.0, min_sig_output_norm=0.25)
            ir = disc["ir"]
            bs = score_blind_discovery_against_sealed_truth(disc["discovered_rules"], truth["normals"], truth["offsets"])
            shat = analyze_bundle_shattering(ir)

            b1_pass_id, b1_pass_ood = 0, 0
            for edit in truth["edits"]:
                f_id = freeze_nd_eib(ir, edit, X_id)
                f_ood = freeze_nd_eib(ir, edit, X_ood)
                m_b1, meta_b1 = apply_strict_bundle_stage1(model, ir, edit)
                r_id = evaluate_nd_reg_on_frozen(model, m_b1, f_id)
                r_ood = evaluate_nd_reg_on_frozen(model, m_b1, f_ood)
                if r_id["passed"]:
                    b1_pass_id += 1
                if r_ood["passed"]:
                    b1_pass_ood += 1
                if (not meta_b1["conflict_predicted"]) and (not r_id["passed"]):
                    fn_count += 1

            runs.append(
                {
                    "seed": seed,
                    "clean_val_mae": val_mae,
                    "blind_precision": bs["precision"],
                    "blind_recall": bs["recall"],
                    "false_discoveries": bs["false_discoveries"],
                    "effective_bundles": shat["effective_bundle_count"],
                    "b1_id_pass": b1_pass_id,
                    "b1_ood_pass": b1_pass_ood,
                }
            )

        summary = {
            "sigma": sigma,
            "mean_val_mae": float(np.mean([r["clean_val_mae"] for r in runs])),
            "mean_precision": float(np.mean([r["blind_precision"] for r in runs])),
            "mean_recall": float(np.mean([r["blind_recall"] for r in runs])),
            "mean_fp": float(np.mean([r["false_discoveries"] for r in runs])),
            "mean_n_eff": float(np.mean([r["effective_bundles"] for r in runs])),
            "b1_id_pass": int(sum(r["b1_id_pass"] for r in runs)),
            "b1_ood_pass": int(sum(r["b1_ood_pass"] for r in runs)),
            "fn_unwarned": fn_count,
        }
        print(
            f"[Control 1 Paired sigma={sigma:.2f}] val={summary['mean_val_mae']:.4f} "
            f"Prec={summary['mean_precision']:.3f} Rec={summary['mean_recall']:.3f} "
            f"FP={summary['mean_fp']:.2f} N_eff={summary['mean_n_eff']:.2f} "
            f"B1={summary['b1_id_pass']}/6(OOD={summary['b1_ood_pass']}/6) FN={fn_count}"
        )
        by_sigma.append({"summary": summary, "runs": runs})
    return {"by_sigma": by_sigma}


def run_control_2_trained_smooth_quasi_dead() -> dict[str, Any]:
    """Run sharpness-controlled quasi-dead allocation on NATURALLY TRAINED smooth models."""
    X_id = np.random.default_rng(20265301).uniform(-1.0, 1.0, size=(3000, 2))
    X_ood = sample_ood_shell_nd(3000, d=2, seed=20265302)
    truth = make_2d_3hinge_oracle()
    n0, c0 = truth["normals"][0], truth["offsets"][0]
    delta_slope = 1.5
    gammas = [1.0, 5.0, 10.0, 25.0, 50.0]

    # Same seeds as Phase 5b that naturally produced epsilon_quasi_dead units
    targets = [("softplus_b20", 5301), ("gelu", 5301), ("silu", 5301)]
    records: list[dict[str, Any]] = []
    for act_name, seed in targets:
        act = get_activation_spec(act_name)
        model, _ = train_smooth_mlp_2d(act, h=12, seed=seed)
        ir = extract_smooth_semantic_ir(model, domain_radius=1.0, eps_dead=1e-3)
        f_id = freeze_hard_hinge_eib_2d(ir, n0, c0, delta_slope, X_id, margin_eps=0.04)
        f_ood = freeze_hard_hinge_eib_2d(ir, n0, c0, delta_slope, X_ood, margin_eps=0.04)

        sweep = []
        for g in gammas:
            edited, meta = apply_sharpness_controlled_quasi_dead_alloc(
                model, ir, n0, c0, delta_slope, gamma_alloc=g, margin_eps=0.04
            )
            assert edited is not None
            r_id = evaluate_smooth_on_frozen(model, edited, f_id)
            r_ood = evaluate_smooth_on_frozen(model, edited, f_ood)
            sound_id = r_id["max_I"]["value"] <= meta["analytic_total_I_bound"] + 1e-12
            sweep.append(
                {
                    "gamma_alloc": g,
                    "id_passed": r_id["passed"],
                    "ood_passed": r_ood["passed"],
                    "id_mae_E": r_id["mae_E"]["value"],
                    "id_mae_I": r_id["mae_I"]["value"],
                    "id_max_I": r_id["max_I"]["value"],
                    "ood_mae_I": r_ood["mae_I"]["value"],
                    "analytic_id_I_bound": meta["analytic_total_I_bound"],
                    "sound_id": bool(sound_id),
                    "param_l2_change": meta["param_l2_change"],
                }
            )
        print(
            f"[Control 2 Trained {act_name:12s} s={seed}] qdead={ir.state_counts['epsilon_quasi_dead']} "
            f"qao_exact={ir.state_counts['quasi_always_on']} "
            f"g=1 id/ood={sweep[0]['id_passed']}/{sweep[0]['ood_passed']} "
            f"g=25 id/ood={sweep[3]['id_passed']}/{sweep[3]['ood_passed']} "
            f"(id_I={sweep[3]['id_mae_I']:.2e}, ood_I={sweep[3]['ood_mae_I']:.2e}, sound={sweep[3]['sound_id']}) "
            f"g=50 id/ood={sweep[4]['id_passed']}/{sweep[4]['ood_passed']} "
            f"(id_I={sweep[4]['id_mae_I']:.2e}, ood_I={sweep[4]['ood_mae_I']:.2e})"
        )
        records.append(
            {
                "activation": act_name,
                "seed": seed,
                "state_counts_after_exact_fix": ir.state_counts,
                "sweep": sweep,
            }
        )
    return {"trained_models": records}


def run_control_3_training_time_lane_and_ood_audit() -> dict[str, Any]:
    """Train a 4-layer MLP FROM STEP 0 with a frozen reserved Editable IR Lane,
    explicitly separating base params, reserved lane params, and edit-time extra params.
    Also audit ID-dead-wakes-in-OOD on natural 4-layer dead chains.
    """
    task = make_2d_tasks_for_depth()[0]  # additive_3hinge
    L = 4
    base_w = 8
    total_w = base_w + 1  # index 8 is the frozen reserved lane from step 0!
    dims = [2] + [total_w] * L + [1]

    base_dims = [2] + [base_w] * L + [1]
    base_param_count = sum(base_dims[i] * base_dims[i + 1] + base_dims[i + 1] for i in range(len(base_dims) - 1))
    total_param_count = sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))
    reserved_param_overhead = total_param_count - base_param_count

    rng = np.random.default_rng(5901)
    X_tr = rng.uniform(-1.0, 1.0, size=(2500, 2))
    Y_tr = task["oracle_fn"](X_tr)
    X_id = np.random.default_rng(20265502).uniform(-1.0, 1.0, size=(3000, 2))
    X_ood = sample_ood_shell_nd(3000, d=2, seed=20265503)

    # Build trainable mask: freeze reserved lane weights/biases at 0 (bias = -50) throughout training!
    weights = []
    biases = []
    masks_w = []
    masks_b = []
    for l in range(L + 1):
        di, do = dims[l], dims[l + 1]
        scale = np.sqrt(2.0 / di) if l < L else np.sqrt(1.0 / di)
        W = rng.normal(0.0, scale, size=(do, di))
        b = rng.uniform(-0.15, 0.15, size=(do,)) if l < L else np.zeros(do, dtype=np.float64)
        mw = np.ones_like(W)
        mb = np.ones_like(b)
        if l < L:
            W[base_w, :] = 0.0
            mw[base_w, :] = 0.0
            b[base_w] = -50.0
            mb[base_w] = 0.0
        if l > 0:
            W[:, base_w] = 0.0
            mw[:, base_w] = 0.0
        weights.append(W)
        biases.append(b)
        masks_w.append(mw)
        masks_b.append(mb)

    m0_init = DeepReLUMLP(weights, biases)
    mask_vec = np.concatenate([x.ravel() for pair in zip(masks_w, masks_b) for x in pair])
    th = m0_init.flatten()

    def obj_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        m = DeepReLUMLP.unflatten(vec, dims)
        pres, acts, y = m.forward_trace(X_tr)
        diff = y - Y_tr
        loss = 0.5 * float(np.mean(diff**2)) + 0.5 * 1e-4 * float(np.sum((vec * mask_vec) ** 2))
        dy = diff / X_tr.shape[0]
        dW = [np.zeros_like(W) for W in m.weights]
        db = [np.zeros_like(b) for b in m.biases]
        dW[L] = dy.T @ acts[L - 1]
        db[L] = np.sum(dy, axis=0)
        dh = dy @ m.weights[L]
        for l in range(L - 1, -1, -1):
            dz = dh * (pres[l] > 0.0)
            hp = X_tr if l == 0 else acts[l - 1]
            dW[l] = dz.T @ hp
            db[l] = np.sum(dz, axis=0)
            if l > 0:
                dh = dz @ m.weights[l]
        g = np.concatenate([x.ravel() for pair in zip(dW, db) for x in pair]) + 1e-4 * (vec * mask_vec)
        return loss, g * mask_vec

    ma, va = np.zeros_like(th), np.zeros_like(th)
    for step in range(1, 351):
        _, g = obj_and_grad(th)
        ma = 0.9 * ma + 0.1 * g
        va = 0.999 * va + 0.001 * (g * g)
        th -= (0.015 * (ma / (1.0 - 0.9**step)) / (np.sqrt(va / (1.0 - 0.999**step)) + 1e-8)) * mask_vec
    res = minimize(obj_and_grad, th, method="L-BFGS-B", jac=True, options={"maxiter": 350, "ftol": 1e-11})
    trained = DeepReLUMLP.unflatten(res.x, dims)

    val_mae = float(np.mean(np.abs(trained.forward(X_id) - task["oracle_fn"](X_id))))
    ibp_r1 = compute_ibp_bounds(trained, domain_radius=1.0)
    ibp_r2 = compute_ibp_bounds(trained, domain_radius=2.0)
    lane_certified_r1 = all(base_w in ibp_r1["ibp_dead_per_layer"][l] for l in range(L))
    lane_certified_r2 = all(base_w in ibp_r2["ibp_dead_per_layer"][l] for l in range(L))

    f_id = freeze_deep_eib(trained, task["edit_normal"], task["edit_offset"], task["delta_slope"], X_id)
    f_ood = freeze_deep_eib(trained, task["edit_normal"], task["edit_offset"], task["delta_slope"], X_ood)
    edited, meta = apply_deep_dead_channel_chain(
        trained, [[base_w] for _ in range(L)], task["edit_normal"], task["edit_offset"], task["delta_slope"]
    )
    assert edited is not None
    r_id = evaluate_deep_on_frozen(trained, edited, f_id)
    r_ood = evaluate_deep_on_frozen(trained, edited, f_ood)

    # Also audit natural dead chains on R=1.0 vs R=2.0 on Phase 5c seed=5501 (L=1) and seed=5502 (L=3)
    ood_wakeup_cases = []
    for L_test, s_test in ((1, 5501), (3, 5502)):
        m_nat, _ = train_deep_relu_mlp(task["oracle_fn"], [2] + [8] * L_test + [1], seed=s_test + L_test * 50)
        b_r1 = compute_ibp_bounds(m_nat, domain_radius=1.0)["ibp_dead_per_layer"]
        b_r2 = compute_ibp_bounds(m_nat, domain_radius=2.0)["ibp_dead_per_layer"]
        wakes = [
            {"layer": l + 1, "id_dead": b_r1[l], "ood_dead": b_r2[l], "woke_in_ood": sorted(set(b_r1[l]) - set(b_r2[l]))}
            for l in range(L_test)
        ]
        ood_wakeup_cases.append({"L": L_test, "seed": s_test, "layers": wakes})

    print(
        f"[Control 3 Train-Time Lane L=4] base_params={base_param_count} "
        f"reserved_overhead=+{reserved_param_overhead} edit_extra=0 "
        f"val_mae={val_mae:.4f} cert_R1={lane_certified_r1} cert_R2={lane_certified_r2} "
        f"id_E={r_id['mae_E']['value']:.2e} id_I={r_id['mae_I']['value']:.1e} "
        f"ood_E={r_ood['mae_E']['value']:.2e} ood_I={r_ood['mae_I']['value']:.1e}"
    )
    print("  OOD wake-up audit for Phase 5c natural dead chains:", ood_wakeup_cases)

    return {
        "training_time_reserved_lane_L4": {
            "base_param_count": base_param_count,
            "reserved_lane_param_overhead": reserved_param_overhead,
            "total_param_count": total_param_count,
            "edit_time_extra_params": 0,
            "val_mae": val_mae,
            "ibp_certified_R1": lane_certified_r1,
            "ibp_certified_R2": lane_certified_r2,
            "id_eval": r_id,
            "ood_eval": r_ood,
        },
        "phase5c_natural_dead_ood_wakeup_audit": ood_wakeup_cases,
    }


def main() -> None:
    print("=== Running Phase 1-5c Audit Control Experiments ===")
    c1 = run_control_1_paired_noise_sweep()
    c2 = run_control_2_trained_smooth_quasi_dead()
    c3 = run_control_3_training_time_lane_and_ood_audit()

    out = {
        "purpose": "Audit-motivated control experiments (paired noise, trained smooth quasi-dead, training-time reserved lane & OOD wakeup)",
        "control_1_paired_noise_sweep": c1,
        "control_2_trained_smooth_quasi_dead": c2,
        "control_3_training_time_lane_and_ood_audit": c3,
    }
    out_path = Path(__file__).parent / "observations_audit_controls.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved control observations to {out_path}")


if __name__ == "__main__":
    main()
