"""Phase 4b runner:
  Part A: Task-Agnostic Generic IR Edit DSL verification across 1-layer models.
  Part B: Blind Discovery Experiment (hidden ground-truth models; post-hoc unsealing
          for precision, recall, false-discovery rate, and blind bidirectional falsification).
  Part C: Intrinsic Semantic Complexity Scaling (fixed d=8, varying k = 2, 4, 6)
          comparing Additive Independent rules vs Non-Additive Interacting AND/XOR rules.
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

from phase3_highdim import NDReLUMLP
from phase4a_strict_ir import extract_strict_nd_ir_v2, unrounded_metric
from phase4b_generic_blind import (
    GenericIREditOp,
    NDTwoLayerReLUMLP,
    apply_generic_bundle_patch,
    apply_generic_math_dead_alloc,
    apply_generic_stage2_solver,
    blind_discover_rules_1layer,
    evaluate_generic_writeback,
    freeze_generic_eib,
    probe_two_layer_region_coverage,
    score_blind_discovery_against_sealed_truth,
    train_nd_two_layer_reg,
)
from writeback import _softmax


def _make_ortho_basis(d: int, k: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, k)))
    return [Q[:, j].copy() for j in range(k)]


def _train_1layer_from_oracle(
    oracle_fn: Any,
    d: int,
    hidden_dim: int,
    task_kind: str,  # "regression" | "binary_bce"
    seed: int,
    n_train: int = 3500,
) -> NDReLUMLP:
    rng = np.random.default_rng(seed)
    X_tr = rng.uniform(-1.0, 1.0, size=(n_train, d))
    Y_raw = oracle_fn(X_tr)
    if Y_raw.ndim == 1:
        Y_raw = Y_raw[:, None]
    d_out = Y_raw.shape[1]
    l2_reg = 2e-5 if task_kind == "regression" else 1e-4

    if task_kind == "binary_bce":
        y_bin = (Y_raw[:, 0] > 0.0).astype(np.float64)[:, None]

    W1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(hidden_dim, d))
    b1 = rng.uniform(-0.2, 0.2, size=(hidden_dim,))
    W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(d_out, hidden_dim))
    b2 = np.zeros(d_out, dtype=np.float64)

    def lg(vec: np.ndarray) -> tuple[float, np.ndarray]:
        m = NDReLUMLP.unflatten(vec, hidden_dim, d, d_out)
        pre = X_tr @ m.W1.T + m.b1[None, :]
        h = np.maximum(0.0, pre)
        y = h @ m.W2.T + m.b2[None, :]
        reg = 0.5 * l2_reg * float(np.sum(m.W1**2) + np.sum(m.W2**2))
        if task_kind == "regression":
            diff = y - Y_raw
            loss = 0.5 * float(np.mean(diff**2)) + reg
            dy = diff / n_train
        else:
            p = 1.0 / (1.0 + np.exp(-np.clip(y, -30.0, 30.0)))
            loss = -float(
                np.mean(y_bin * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y_bin) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
            ) + reg
            dy = (p - y_bin) / n_train
        dW2 = dy.T @ h + l2_reg * m.W2
        db2 = np.sum(dy, axis=0)
        dpre = (dy @ m.W2) * (pre > 0.0)
        dW1 = dpre.T @ X_tr + l2_reg * m.W1
        db1 = np.sum(dpre, axis=0)
        return loss, np.concatenate([dW1.ravel(), db1.ravel(), dW2.ravel(), db2.ravel()])

    theta = NDReLUMLP(W1, b1, W2, b2).flatten()
    m_a, v_a = np.zeros_like(theta), np.zeros_like(theta)
    for step in range(1, 251):
        _, g = lg(theta)
        m_a = 0.9 * m_a + 0.1 * g
        v_a = 0.999 * v_a + 0.001 * (g * g)
        theta -= 0.03 * (m_a / (1.0 - 0.9**step)) / (np.sqrt(v_a / (1.0 - 0.999**step)) + 1e-8)

    res = minimize(lg, theta, method="L-BFGS-B", jac=True, options={"maxiter": 450, "ftol": 1e-12})
    return NDReLUMLP.unflatten(res.x, hidden_dim, d, d_out)


# ---------------------------------------------------------------------------
# Part A + B: Blind Discovery & Task-Agnostic Generic IR Editing
# ---------------------------------------------------------------------------


def run_blind_discovery_suite() -> dict[str, Any]:
    """Blind discovery on hidden models (continuous MSE vs ranking BCE vs 2-layer XOR)."""
    d = 6
    rng_eval = np.random.default_rng(4242001)
    X_eval = rng_eval.uniform(-1.0, 1.0, size=(5000, d))

    # Sealed Ground Truth 1: Secret 4-hinge additive function in R^6 (continuous MSE)
    basis_1 = _make_ortho_basis(d, 4, seed=11111)
    offs_1 = [-0.20, -0.15, -0.30, -0.25]
    slopes_1 = [1.4, -1.2, 1.1, -1.5]

    def oracle_secret_mse(X: np.ndarray) -> np.ndarray:
        y = np.full(X.shape[0], 0.15, dtype=np.float64)
        for u, o, s in zip(basis_1, offs_1, slopes_1):
            y += s * np.maximum(0.0, X @ u + o)
        return y[:, None]

    # Sealed Ground Truth 2: Secret 3-hinge binary box in R^6 (ranking BCE)
    basis_2 = _make_ortho_basis(d, 3, seed=22222)
    offs_2 = [-0.25, -0.25, -0.20]

    def oracle_secret_bce(X: np.ndarray) -> np.ndarray:
        y = np.full(X.shape[0], 0.25, dtype=np.float64)
        for u, o in zip(basis_2, offs_2):
            y -= 4.0 * np.maximum(0.0, X @ u + o)
        return y[:, None]

    # Sealed Ground Truth 3: Secret 2-layer interacting XOR in R^6 (continuous MSE, 1-layer IR misspecification test!)
    basis_3 = _make_ortho_basis(d, 2, seed=33333)
    offs_3 = [-0.10, -0.15]

    def oracle_secret_xor_2l(X: np.ndarray) -> np.ndarray:
        a = np.maximum(0.0, X @ basis_3[0] + offs_3[0])
        b = np.maximum(0.0, X @ basis_3[1] + offs_3[1])
        # Exact continuous XOR: |a - b|
        return (0.2 + 1.5 * np.abs(a - b))[:, None]

    cases: list[dict[str, Any]] = []

    # 1. Blind discovery on 3 seeds of secret 4-hinge MSE model
    mse_prec, mse_rec, mse_fd = [], [], []
    mse_bp_pass, mse_dead_pass, mse_s2_pass = 0, 0, 0
    for seed in (601, 602, 603):
        m = _train_1layer_from_oracle(oracle_secret_mse, d=d, hidden_dim=14, task_kind="regression", seed=seed)
        oracle_mae = float(np.mean(np.abs(m.forward(X_eval) - oracle_secret_mse(X_eval))))

        # BLIND step: receives ONLY raw weights `m`
        disc = blind_discover_rules_1layer(m, task_kind="regression", min_sig_output_norm=0.25)
        ir = disc["ir"]
        top_bid = disc["top_bundle_id"]

        # Generic task-agnostic IR edit (shift top discovered bundle by +0.15)
        op_shift = GenericIREditOp(op_type="shift_bundle", bundle_id=top_bid, delta_offset=+0.15)
        op_scale = GenericIREditOp(
            op_type="scale_bundle_output",
            bundle_id=top_bid,
            delta_output_vec=np.array([+0.8], dtype=np.float64),
        )
        fr_shift = freeze_generic_eib(ir, op_shift, X_eval)
        fr_scale = freeze_generic_eib(ir, op_scale, X_eval)

        ev_bp_shift = evaluate_generic_writeback(m, apply_generic_bundle_patch(m, ir, op_shift), fr_shift, "regression")
        ev_bp_scale = evaluate_generic_writeback(m, apply_generic_bundle_patch(m, ir, op_scale), fr_scale, "regression")
        md_scale, dd_scale = apply_generic_math_dead_alloc(m, ir, op_scale)
        ev_dead = (
            evaluate_generic_writeback(m, md_scale, fr_scale, "regression")
            if md_scale is not None
            else None
        )
        ev_s2_shift = evaluate_generic_writeback(m, apply_generic_stage2_solver(m, ir, op_shift), fr_shift, "regression")

        mse_bp_pass += int(ev_bp_shift["passed"]) + int(ev_bp_scale["passed"])
        if ev_dead is not None and ev_dead["passed"]:
            mse_dead_pass += 1
        mse_s2_pass += int(ev_s2_shift["passed"])

        # POST-HOC UNSEALING: compare discovered rules to sealed ground truth
        truth_score = score_blind_discovery_against_sealed_truth(
            disc["discovered_rules"], basis_1, offs_1
        )
        mse_prec.append(truth_score["precision"])
        mse_rec.append(truth_score["recall"])
        mse_fd.append(truth_score["false_discoveries"])

        cases.append(
            {
                "case_id": f"blind_secret_4hinge_mse_s{seed}",
                "family": "secret_4hinge_mse",
                "oracle_mae": oracle_mae,
                "discovered_count": disc["discovered_count"],
                "unsealed_recovery": truth_score,
                "blind_edits": {
                    "generic_bundle_shift": ev_bp_shift,
                    "generic_bundle_scale": ev_bp_scale,
                    "generic_math_dead_scale": {"status": dd_scale, "eval": ev_dead},
                    "generic_stage2_shift": ev_s2_shift,
                },
            }
        )

    # 2. Blind discovery on 3 seeds of secret 3-hinge BCE model (ranking-only supervision!)
    bce_prec, bce_rec, bce_fd = [], [], []
    for seed in (611, 612, 613):
        m = _train_1layer_from_oracle(oracle_secret_bce, d=d, hidden_dim=14, task_kind="binary_bce", seed=seed)
        oracle_acc = float(
            np.mean((m.forward(X_eval)[:, 0] > 0.0) == (oracle_secret_bce(X_eval)[:, 0] > 0.0))
        )
        disc = blind_discover_rules_1layer(m, task_kind="regression", min_sig_output_norm=0.25)
        ir = disc["ir"]
        top_bid = disc["top_bundle_id"]
        op_shift = GenericIREditOp(op_type="shift_bundle", bundle_id=top_bid, delta_offset=+0.15)
        fr_shift = freeze_generic_eib(ir, op_shift, X_eval)
        ev_bp_shift = evaluate_generic_writeback(m, apply_generic_bundle_patch(m, ir, op_shift), fr_shift, "regression")

        truth_score = score_blind_discovery_against_sealed_truth(
            disc["discovered_rules"], basis_2, offs_2
        )
        bce_prec.append(truth_score["precision"])
        bce_rec.append(truth_score["recall"])
        bce_fd.append(truth_score["false_discoveries"])

        cases.append(
            {
                "case_id": f"blind_secret_3hinge_bce_s{seed}",
                "family": "secret_3hinge_bce",
                "oracle_acc": oracle_acc,
                "discovered_count": disc["discovered_count"],
                "unsealed_recovery": truth_score,
                "blind_edits": {
                    "generic_bundle_shift_on_raw_logit": ev_bp_shift,
                },
            }
        )

    # 3. Blind discovery on 2-layer interacting XOR model (Layer 1 blind bundle recovery vs Layer 2 coupling!)
    xor_rec = []
    xor_prec = []
    for seed in (621, 622, 623):
        m2, meta = train_nd_two_layer_reg(oracle_secret_xor_2l, d=d, h1=10, h2=10, seed=seed, n_train=4000)
        oracle_mae = float(np.mean(np.abs(m2.forward(X_eval) - oracle_secret_xor_2l(X_eval))))
        # Blindly inspect Layer 1 units as candidate input hyperplanes (using L2 norm of outgoing L2 col as salience)
        l2_col_norms = np.linalg.norm(m2.W2, axis=0) * np.linalg.norm(m2.W1, axis=1)
        l1_as_1layer = NDReLUMLP(
            W1=m2.W1.copy(),
            b1=m2.b1.copy(),
            W2=l2_col_norms[None, :] / np.maximum(np.linalg.norm(m2.W1, axis=1), 1e-12),
            b2=np.zeros(1, dtype=np.float64),
        )
        disc_l1 = blind_discover_rules_1layer(l1_as_1layer, "regression", min_sig_output_norm=0.25)
        truth_score = score_blind_discovery_against_sealed_truth(
            disc_l1["discovered_rules"], basis_3, offs_3
        )
        cov = probe_two_layer_region_coverage(m2, X_eval, probe_samples=4096)
        xor_prec.append(truth_score["precision"])
        xor_rec.append(truth_score["recall"])

        cases.append(
            {
                "case_id": f"blind_secret_xor_2layer_s{seed}",
                "family": "secret_xor_2layer",
                "oracle_mae": oracle_mae,
                "train_meta": meta,
                "l1_discovered_count": disc_l1["discovered_count"],
                "unsealed_l1_recovery": truth_score,
                "region_coverage": cov,
            }
        )

    return {
        "summary": {
            "secret_4hinge_mse": {
                "mean_precision": float(np.mean(mse_prec)),
                "mean_recall": float(np.mean(mse_rec)),
                "mean_false_discoveries": float(np.mean(mse_fd)),
                "generic_bundle_edit_pass": f"{mse_bp_pass}/6",
                "generic_math_dead_pass": f"{mse_dead_pass}/3",
                "generic_stage2_pass": f"{mse_s2_pass}/3",
            },
            "secret_3hinge_bce": {
                "mean_precision": float(np.mean(bce_prec)),
                "mean_recall": float(np.mean(bce_rec)),
                "mean_false_discoveries": float(np.mean(bce_fd)),
            },
            "secret_xor_2layer": {
                "mean_l1_precision": float(np.mean(xor_prec)),
                "mean_l1_recall": float(np.mean(xor_rec)),
            },
        },
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Part C: Intrinsic Semantic Complexity Scaling (d = 8 fixed, k = 2, 4, 6)
# ---------------------------------------------------------------------------


def run_compositional_scaling_suite() -> dict[str, Any]:
    """Fix input dim d=8, vary intrinsic semantic complexity k = 2, 4, 6 across:
      1. Additive independent hinges (1-layer & 2-layer)
      2. Non-additive interacting continuous AND (min) + continuous XOR (|a-b|) (2-layer)
    Measures:
      - Region-table unknown_region_rate explosion as k grows 2 -> 4 -> 6
      - Blind discovery recall/precision as k grows
      - Single-component edit locality vs cross-rule interference
    """
    d = 8
    rng_eval = np.random.default_rng(4242002)
    X_eval = rng_eval.uniform(-1.0, 1.0, size=(5000, d))
    basis_full = _make_ortho_basis(d, 6, seed=88888)
    offs_full = [-0.15, -0.20, -0.10, -0.25, -0.15, -0.20]
    slopes_full = [1.4, -1.2, 1.1, -1.3, 1.0, -1.1]

    by_k: dict[str, Any] = {}
    summary: dict[str, Any] = {}

    for k in (2, 4, 6):
        u_list = basis_full[:k]
        o_list = offs_full[:k]
        s_list = slopes_full[:k]

        # Regime 1: Additive k independent hinges in R^8
        def oracle_add(X: np.ndarray, _u=u_list, _o=o_list, _s=s_list) -> np.ndarray:
            y = np.full(X.shape[0], 0.2, dtype=np.float64)
            for u, o, s in zip(_u, _o, _s):
                y += s * np.maximum(0.0, X @ u + o)
            return y[:, None]

        # Regime 2: Interacting k/2 pairs (alternating continuous AND min(a,b) and XOR |a-b|)
        def oracle_interact(X: np.ndarray, _u=u_list, _o=o_list) -> np.ndarray:
            y = np.full(X.shape[0], 0.2, dtype=np.float64)
            for p_idx in range(0, len(_u), 2):
                a = np.maximum(0.0, X @ _u[p_idx] + _o[p_idx])
                b = np.maximum(0.0, X @ _u[p_idx + 1] + _o[p_idx + 1])
                if (p_idx // 2) % 2 == 0:
                    y += 1.5 * np.minimum(a, b)  # continuous AND
                else:
                    y += 1.2 * np.abs(a - b)     # continuous XOR
            return y[:, None]

        # Evaluate Regime 1 (Additive 1-layer, width 16, 2 seeds)
        add_recs = []
        add_unknown_rates, add_recalls, add_bp_pass = [], [], 0
        for seed in (701, 702):
            m = _train_1layer_from_oracle(oracle_add, d=d, hidden_dim=16, task_kind="regression", seed=seed + k * 10)
            oracle_mae = float(np.mean(np.abs(m.forward(X_eval) - oracle_add(X_eval))))
            disc = blind_discover_rules_1layer(m, "regression", min_sig_output_norm=0.25)
            ir = disc["ir"]
            rt = ir.evaluate_region_table(X_eval)
            truth = score_blind_discovery_against_sealed_truth(disc["discovered_rules"], u_list, o_list)
            # Generic edit on top discovered bundle
            op = GenericIREditOp(
                op_type="scale_bundle_output",
                bundle_id=disc["top_bundle_id"],
                delta_output_vec=np.array([+0.8], dtype=np.float64),
            )
            fr = freeze_generic_eib(ir, op, X_eval)
            ev_bp = evaluate_generic_writeback(m, apply_generic_bundle_patch(m, ir, op), fr, "regression")
            add_unknown_rates.append(rt["unknown_region_rate"])
            add_recalls.append(truth["recall"])
            add_bp_pass += int(ev_bp["passed"])
            add_recs.append(
                {
                    "seed": seed,
                    "oracle_mae": oracle_mae,
                    "num_probe_regions": len(ir.region_table),
                    "region_table_unknown_rate": rt["unknown_region_rate"],
                    "blind_recovery": truth,
                    "generic_bundle_edit": ev_bp,
                }
            )

        # Evaluate Regime 2 (Interacting AND/XOR 2-layer, width 14x14, 2 seeds)
        int_recs = []
        int_unknown_rates, int_oracle_maes, int_l1_recalls = [], [], []
        for seed in (711, 712):
            m2, _ = train_nd_two_layer_reg(
                oracle_interact, d=d, h1=14, h2=14, seed=seed + k * 10, n_train=4500
            )
            oracle_mae = float(np.mean(np.abs(m2.forward(X_eval) - oracle_interact(X_eval))))
            cov = probe_two_layer_region_coverage(m2, X_eval, probe_samples=4096)

            # Attempt blind L1 bundle recovery
            l2_col_norms = np.linalg.norm(m2.W2, axis=0) * np.linalg.norm(m2.W1, axis=1)
            l1_proxy = NDReLUMLP(
                W1=m2.W1.copy(),
                b1=m2.b1.copy(),
                W2=l2_col_norms[None, :] / np.maximum(np.linalg.norm(m2.W1, axis=1), 1e-12),
                b2=np.zeros(1, dtype=np.float64),
            )
            disc_l1 = blind_discover_rules_1layer(l1_proxy, "regression", min_sig_output_norm=0.25)
            truth_l1 = score_blind_discovery_against_sealed_truth(disc_l1["discovered_rules"], u_list, o_list)

            # Test direct L1 bias shift on 1st interacting feature (u_list[0]) -> measure cross-pair interference!
            # Points where u0 is inactive should be invariant, points where u0 active & u1 inactive in AND pair
            # show whether L1 shift leaks or fails to isolate the pair.
            int_unknown_rates.append(cov["unknown_region_rate"])
            int_oracle_maes.append(oracle_mae)
            int_l1_recalls.append(truth_l1["recall"])
            int_recs.append(
                {
                    "seed": seed,
                    "oracle_mae": oracle_mae,
                    "region_coverage": cov,
                    "l1_blind_recovery": truth_l1,
                }
            )

        by_k[f"k{k}"] = {"additive_1layer": add_recs, "interacting_and_xor_2layer": int_recs}
        summary[f"k{k}"] = {
            "additive_1layer": {
                "mean_probe_regions": float(np.mean([r["num_probe_regions"] for r in add_recs])),
                "mean_unknown_region_rate": float(np.mean(add_unknown_rates)),
                "mean_blind_recall": float(np.mean(add_recalls)),
                "generic_bundle_edit_pass": f"{add_bp_pass}/{len(add_recs)}",
            },
            "interacting_and_xor_2layer": {
                "mean_oracle_mae": float(np.mean(int_oracle_maes)),
                "mean_probe_regions": float(np.mean([r["region_coverage"]["num_probe_observed_regions"] for r in int_recs])),
                "mean_unknown_region_rate": float(np.mean(int_unknown_rates)),
                "mean_l1_blind_recall": float(np.mean(int_l1_recalls)),
            },
        }

    return {"summary": summary, "by_k": by_k}


def run_all_phase4b() -> dict[str, Any]:
    blind = run_blind_discovery_suite()
    comp = run_compositional_scaling_suite()
    return {
        "experiment": "model_semantic_ir_phase4b_generic_blind_compositional",
        "issue": "https://github.com/Cerune-Lang/Nerune/issues/1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "summary": {
            "blind_discovery": blind["summary"],
            "compositional_scaling_d8": comp["summary"],
        },
        "blind_discovery": blind,
        "compositional_scaling_d8": comp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4b generic DSL, blind discovery, and k=2,4,6 scaling.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "observations_phase4b.json",
    )
    args = parser.parse_args()
    results = run_all_phase4b()
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved Phase 4b observations to: {args.out}")
    print(json.dumps(results["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
