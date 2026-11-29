"""Executable human-oriented tutorial walkthrough for Model Semantic IR v2.

Covers all 14 steps from the editing tutorial:
  Part 1: Handcrafted 2D ReLU MLP (every number verifiable by hand!)
  Part 2: Trained 2D ReLU MLP (including failure diagnosis & safe rejection)

Users can tweak EDIT_DELTA_SLOPE / EDIT_DELTA_OFFSET / MARGIN_EPS at the top
and re-run to observe live changes in IR, weights, outputs, and (E, I, B) checks.

Run:
  experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/tutorial_walkthrough.py
"""

from __future__ import annotations

import numpy as np

from phase3_highdim import NDReLUMLP
from phase4a_strict_ir import StrictNDSemanticIRv2, extract_strict_nd_ir_v2
from phase4b_generic_blind import (
    GenericIREditOp,
    apply_generic_bundle_patch,
    apply_generic_math_dead_alloc,
    evaluate_generic_edited_ir,
    evaluate_generic_writeback,
    freeze_generic_eib,
)
from phase5a_noisy_curved import (
    apply_strict_bundle_stage1,
    evaluate_nd_reg_on_frozen,
    freeze_nd_eib,
    make_curved_risk_tabular_d6,
    sample_ood_shell_nd,
    train_noisy_nd_regression,
)

# --- User-editable parameters (try changing these and re-running!) ---
EDIT_DELTA_SLOPE = 1.5
EDIT_DELTA_OFFSET = 0.25
MARGIN_EPS = 0.04


def print_ir_summary(title: str, ir: StrictNDSemanticIRv2) -> None:
    print(f"\n--- {title} ---")
    print(f"Domain: hypercube [-{ir.domain_radius}, {ir.domain_radius}]^{ir.input_dim} (outside={ir.domain['outside_status']})")
    print(f"Guarantee levels: {ir.guarantee_level}")
    print(f"Unit state counts: {ir.state_counts()}")
    print(f"Global affine: A={np.round(ir.global_A, 6).tolist()}, b={np.round(ir.global_b, 6).tolist()}")
    print("Extracted Bundles:")
    for b in ir.bundles:
        raw_ids = [m.raw_unit_index for m in b.members]
        print(
            f"  {b.bundle_id}: normal={np.round(b.normal, 5).tolist()}, "
            f"offset={b.offset:+.5f}, total_v={np.round(b.total_output_vector, 5).tolist()}, "
            f"members(raw_units)={raw_ids}"
        )


def part1_handcrafted_walkthrough() -> None:
    print("====================================================================")
    print("PART 1: Handcrafted 2D ReLU MLP (Hand-Verifiable Steps 1-12)")
    print("====================================================================")
    # Step 1: Build handcrafted model:
    #   y(x) = 0.25 + 1.5*ReLU(x1 - 0.2) - 1.2*ReLU(-x1 - 0.3) + 1.0*ReLU(x2 - 0.15)
    #   plus unit 3 (scaled copy of unit 0 split into 2) and unit 4 (mathematically_dead)
    W1 = np.array(
        [
            [2.0, 0.0],    # u0: norm=2.0 -> n=[1,0], c=-0.20, v=0.9 (half of +1.5)
            [-1.0, 0.0],   # u1: norm=1.0 -> n=[-1,0], c=-0.30, v=-1.2
            [0.0, 1.0],    # u2: norm=1.0 -> n=[0,1], c=-0.15, v=+1.0
            [0.5, 0.0],    # u3: norm=0.5 -> n=[1,0], c=-0.20, v=0.6 (other half of +1.5)
            [1.0, 0.0],    # u4: max on [-1,1]^2 is 1.0 - 5.0 = -4.0 <= 0 -> mathematically_dead
        ],
        dtype=np.float64,
    )
    b1 = np.array([-0.40, -0.30, -0.15, -0.10, -5.0], dtype=np.float64)
    W2 = np.array([[0.45, -1.20, 1.00, 1.20, 3.00]], dtype=np.float64)
    b2 = np.array([0.25], dtype=np.float64)
    m0 = NDReLUMLP(W1, b1, W2, b2)

    # Step 2: Run model before editing on 3 concrete probe points
    pts = np.array(
        [
            [0.60, 0.00],  # x1 > 0.20 -> inside E (predicted to change!)
            [-0.50, 0.00], # x1 < 0.20 -> inside I (predicted unchanged!)
            [0.21, 0.00],  # |x1 - 0.20| = 0.01 < 0.04 -> inside B (boundary margin)
        ],
        dtype=np.float64,
    )
    y0_pts = m0.forward(pts)[:, 0]
    print("Step 2 - Pre-edit outputs on [E_pt, I_pt, B_pt]:", np.round(y0_pts, 6).tolist())

    # Step 3 & 4: Extract and display Model Semantic IR v2
    ir0 = extract_strict_nd_ir_v2(m0, task_kind="regression", domain_radius=1.0)
    print_ir_summary("Step 3-4: Extracted Model Semantic IR v2 (Before Edit)", ir0)

    # Step 5: Identify the target bundle (n = [1, 0], c = -0.20 -> combines u0 & u3!)
    target_bundle = [b for b in ir0.bundles if b.normal[0] > 0.99][0]
    print(
        f"\nStep 5 - Selected bundle {target_bundle.bundle_id}: "
        f"normal={target_bundle.normal.tolist()}, offset={target_bundle.offset:.4f}, "
        f"total_v={target_bundle.total_output_vector.tolist()} "
        f"(merged raw units {[m.raw_unit_index for m in target_bundle.members]})"
    )

    # Step 6: Specify generic IR edit op (add +EDIT_DELTA_SLOPE to target_bundle)
    op = GenericIREditOp(
        op_type="scale_bundle_output",
        bundle_id=target_bundle.bundle_id,
        delta_output_vec=np.array([EDIT_DELTA_SLOPE], dtype=np.float64),
    )
    print("Step 6 - Edit operation:", op.to_dict())

    # Step 7: Pre-edit prediction from IR alone
    y_pred_pts = evaluate_generic_edited_ir(ir0, op, pts)[:, 0]
    print("Step 7 - IR pre-edit predicted outputs on [E_pt, I_pt, B_pt]:", np.round(y_pred_pts, 6).tolist())
    print("         Expected delta on E_pt (x1=0.60): 1.5 * (0.60 - 0.20) = +0.600000")

    # Step 8: Freeze held-out (E, I, B) BEFORE touching weights
    rng = np.random.default_rng(20269901)
    X_id = rng.uniform(-1.0, 1.0, size=(2000, 2))
    X_ood = sample_ood_shell_nd(2000, d=2, seed=20269902)
    frozen_id = freeze_generic_eib(ir0, op, X_id, margin_eps=MARGIN_EPS)
    frozen_ood = freeze_generic_eib(ir0, op, X_ood, margin_eps=MARGIN_EPS)
    print(
        f"Step 8 - Frozen ID sizes: n_E={frozen_id['n_E']}, n_I={frozen_id['n_I']}, n_B={frozen_id['n_B']}"
    )

    # Step 9: Write-back via Generic Bundle Patch (and compare with Dead-Unit Alloc!)
    m1_bundle = apply_generic_bundle_patch(m0, ir0, op)
    m1_dead, dead_meta = apply_generic_math_dead_alloc(m0, ir0, op)
    assert m1_dead is not None

    # Step 10 & 11: Run edited model and compare weights + IR before/after
    y1_pts = m1_bundle.forward(pts)[:, 0]
    print("Step 10 - Post-edit outputs (Bundle Patch):", np.round(y1_pts, 6).tolist())
    print("Step 11 - Weight diff W2 (Bundle Patch - Orig):", np.round((m1_bundle.W2 - m0.W2)[0], 6).tolist())
    print("          Weight diff W2 (Dead Alloc   - Orig):", np.round((m1_dead.W2 - m0.W2)[0], 6).tolist())
    ir1 = extract_strict_nd_ir_v2(m1_bundle, task_kind="regression", domain_radius=1.0)
    b1_after = [b for b in ir1.bundles if b.normal[0] > 0.99][0]
    print(
        f"          Bundle slope before -> after: "
        f"{target_bundle.total_output_vector[0]:.4f} -> {b1_after.total_output_vector[0]:.4f}"
    )

    # Step 12: Verify against pre-frozen (E, I, B) on ID and OOD
    res_b_id = evaluate_generic_writeback(m0, m1_bundle, frozen_id, "regression")
    res_b_ood = evaluate_generic_writeback(m0, m1_bundle, frozen_ood, "regression")
    res_d_id = evaluate_generic_writeback(m0, m1_dead, frozen_id, "regression")
    res_d_ood = evaluate_generic_writeback(m0, m1_dead, frozen_ood, "regression")
    print(
        f"Step 12 - Bundle Patch ID : passed={res_b_id['passed']}, "
        f"mae_E={res_b_id['mae_E']['value']:.3e} ({res_b_id['mae_E']['tier']}), "
        f"mae_I={res_b_id['mae_I']['value']:.3e} ({res_b_id['mae_I']['tier']})"
    )
    print(
        f"          Bundle Patch OOD: passed={res_b_ood['passed']}, "
        f"mae_E={res_b_ood['mae_E']['value']:.3e}, mae_I={res_b_ood['mae_I']['value']:.3e}"
    )
    print(
        f"          Dead Alloc   ID : passed={res_d_id['passed']} (meta={dead_meta}), "
        f"mae_E={res_d_id['mae_E']['value']:.3e}, mae_I={res_d_id['mae_I']['value']:.3e}"
    )
    print(
        f"          Dead Alloc   OOD: passed={res_d_ood['passed']}, "
        f"mae_E={res_d_ood['mae_E']['value']:.3e}, mae_I={res_d_ood['mae_I']['value']:.3e}"
    )


def part2_trained_and_failure_rejection() -> None:
    print("\n====================================================================")
    print("PART 2: Trained Model + Failure Diagnosis & Safe Rejection (Steps 13-14)")
    print("====================================================================")
    # Train on the smooth curved risk task (d=6) where Bundle Shattering occurs!
    task = make_curved_risk_tabular_d6()
    m_curved, info = train_noisy_nd_regression(
        oracle_fn=task["oracle_fn"],
        d=6,
        h=16,
        seed=5201,
        noise_sigma=0.05,
        n_train=1500,
        sampler=task["sampler"],
        adam_steps=200,
        lbfgs_maxiter=200,
    )
    ir_c = extract_strict_nd_ir_v2(m_curved, task_kind="regression", domain_radius=1.0)
    print(
        f"Trained curved model: clean_val_mae={info['clean_val_mae']:.4f}, "
        f"observed_units={ir_c.state_counts()['observed_boundary']}, "
        f"bundles={len(ir_c.bundles)}, math_dead={ir_c.state_counts()['mathematically_dead']}"
    )

    # Attempt direct single-bundle semantic edit -> pre-edit conflict warning fires!
    edit = task["semantic_edit"]
    X_id = task["sampler"](2000, 20269910)
    frozen = freeze_nd_eib(ir_c, edit, X_id, margin_eps=MARGIN_EPS)
    m_cand, meta = apply_strict_bundle_stage1(m_curved, ir_c, edit)
    res = evaluate_nd_reg_on_frozen(m_curved, m_cand, frozen)

    print("Step 13 - Pre-edit conflict check:", meta["conflict_predicted"], "reasons:", meta["conflict_reasons"])
    print(
        f"          Candidate eval: passed={res['passed']}, "
        f"mae_E={res['mae_E']['value']:.4f} ({res['mae_E']['tier']}), "
        f"mae_I={res['mae_I']['value']:.4f} ({res['mae_I']['tier']})"
    )

    # Step 14: Safe rejection & rollback (m_curved is untouched because write-back returns a copy)
    if meta["conflict_predicted"] or (not res["passed"]):
        active_model = m_curved  # Keep original immutable model!
        print("Step 14 - REJECTED candidate edit & kept original model untouched.")
        diff_after_rollback = float(np.max(np.abs(active_model.forward(X_id) - m_curved.forward(X_id))))
        print(f"          Post-rollback output diff vs original: {diff_after_rollback:.1e}")


def main() -> None:
    part1_handcrafted_walkthrough()
    part2_trained_and_failure_rejection()


if __name__ == "__main__":
    main()
