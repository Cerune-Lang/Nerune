//! Regression & soundness tests for Smooth Activation (`Softplus`, `SiLU`, `tanh-GELU`)
//! and Read-Only `SwiGLU` Residual Overlay continuous-domain differential verification.

use nerune_bidir_exp::diff_verify::DiffVerifyStatus;
use nerune_bidir_exp::smooth_diff_verify::{
    SmoothDiffVerifyMode, audit_swiglu_norm_spike_invariance, coupled_smooth_act_diff_interval,
    verify_readonly_swiglu_overlay_box, verify_smooth_differential_equivalence_box,
};
use nerune_bidir_exp::smooth_model::{
    DeepSmoothMLP, ReadOnlySwiGLUOverlay, SmoothActivation, SmoothLayer, SmoothMLP, SwiGLUFfn,
    SwiGLUSlot, apply_smooth_quasi_dead_patch,
};

#[test]
fn test_smooth_interval_deriv_and_chord_relaxation_soundness() {
    let acts = [
        SmoothActivation::Softplus { beta: 1.0 },
        SmoothActivation::Softplus { beta: 4.0 },
        SmoothActivation::SiLU,
        SmoothActivation::GELU,
    ];
    let intervals = [
        (-5.0, -2.0),
        (-3.5, 0.5),
        (-2.0, 2.0),
        (-0.5, 3.0),
        (1.0, 4.0),
        (-6.0, 6.0),
    ];

    for act in acts {
        for &(lo, hi) in &intervals {
            let (yl, yh) = act.eval_interval(lo, hi);
            let (sl, sh) = act.deriv_interval(lo, hi);
            let (lam, off, rad) = act.chord_relaxation(lo, hi);

            for step in 0..=400 {
                let z = lo + (hi - lo) * (step as f64 / 400.0);
                let y = act.eval(z);
                let d = act.deriv(z);
                assert!(
                    yl <= y && y <= yh,
                    "eval_interval unsound for {:?} on [{lo}, {hi}] at z={z}: y={y} not in [{yl}, {yh}]",
                    act
                );
                assert!(
                    sl <= d && d <= sh,
                    "deriv_interval unsound for {:?} on [{lo}, {hi}] at z={z}: d={d} not in [{sl}, {sh}]",
                    act
                );
                let chord_err = (y - (lam * z + off)).abs();
                assert!(
                    chord_err <= rad,
                    "chord_relaxation unsound for {:?} on [{lo}, {hi}] at z={z}: err={chord_err} > rad={rad}",
                    act
                );
            }
        }
    }

    // Verify why naive ReLU [0, 1] slope assumption is UNSOUND for SiLU and tanh-GELU:
    let (silu_sl, silu_sh) = SmoothActivation::SiLU.deriv_interval(-3.0, 3.0);
    assert!(silu_sl < -0.099 && silu_sh > 1.099);
    let (gelu_sl, gelu_sh) = SmoothActivation::GELU.deriv_interval(-2.0, 2.0);
    assert!(gelu_sl < -0.128 && gelu_sh > 1.128);

    // Concrete MVT coupled test at z_a = 1.6, z_b = 1.2 on tanh-GELU where slope > 1.12 > 1.0!
    let true_diff = SmoothActivation::GELU.eval(1.6) - SmoothActivation::GELU.eval(1.2);
    assert!(
        true_diff > 0.4,
        "tanh-GELU gain exceeds 1.0x on [1.2, 1.6]: diff={true_diff} > 0.4"
    );
    let (_, _, (dl, du)) = coupled_smooth_act_diff_interval(
        SmoothActivation::GELU,
        1.5,
        1.7,
        1.1,
        1.3,
        0.35,
        0.45,
    );
    assert!(dl <= true_diff && true_diff <= du);
}

fn make_3class_deep_smooth_mlp(act: SmoothActivation) -> DeepSmoothMLP {
    DeepSmoothMLP {
        d_in: 2,
        layers: vec![
            SmoothLayer {
                in_dim: 2,
                out_dim: 4,
                weight: vec![1.2, -0.7, -0.9, 1.1, 0.8, 0.6, -1.1, -0.5],
                bias: vec![0.1, -0.2, 0.3, -0.1],
                activation: Some(act),
            },
            SmoothLayer {
                in_dim: 4,
                out_dim: 4,
                weight: vec![
                    0.9, -0.5, 0.4, 0.3, -0.6, 1.0, 0.2, -0.4, 0.5, 0.6, -0.8, 0.3, -0.3, 0.4,
                    0.7, 0.8,
                ],
                bias: vec![-0.1, 0.2, -0.15, 0.05],
                activation: Some(act),
            },
            SmoothLayer {
                in_dim: 4,
                out_dim: 3,
                weight: vec![
                    1.1, -0.4, 0.5, 0.2, -0.7, 0.8, -0.3, 0.6, 0.3, -0.5, -0.6, 0.9,
                ],
                bias: vec![5.0, -0.5, -1.0],
                activation: None,
            },
        ],
    }
}

#[test]
fn test_deep_smooth_identical_and_perturbed_top1_certification() {
    for act in [
        SmoothActivation::Softplus { beta: 2.0 },
        SmoothActivation::SiLU,
        SmoothActivation::GELU,
    ] {
        let model = make_3class_deep_smooth_mlp(act);
        let lo = vec![-1.0, -1.0];
        let hi = vec![1.0, 1.0];

        // 1. Identical model: Naive IBP wraps massively, while Coupled Diff-IBP & Centered Zonotope give EXACT 0.0!
        let naive = verify_smooth_differential_equivalence_box(
            &model,
            &model,
            &lo,
            &hi,
            1e-9,
            SmoothDiffVerifyMode::NaiveIndependentIbp,
            1,
        )
        .unwrap();
        assert!(
            naive.max_diff_upper_bound > 1.0,
            "Expected naive IBP wrapping > 1.0 for {:?}, got {}",
            act,
            naive.max_diff_upper_bound
        );

        let coupled = verify_smooth_differential_equivalence_box(
            &model,
            &model,
            &lo,
            &hi,
            1e-12,
            SmoothDiffVerifyMode::CoupledSmoothDiffIbp,
            1,
        )
        .unwrap();
        assert_eq!(coupled.status, DiffVerifyStatus::VerifiedEquivalent);
        assert_eq!(coupled.max_diff_upper_bound, 0.0);

        let zono = verify_smooth_differential_equivalence_box(
            &model,
            &model,
            &lo,
            &hi,
            1e-12,
            SmoothDiffVerifyMode::CenteredSmoothDiffZonotope,
            1,
        )
        .unwrap();
        assert_eq!(zono.status, DiffVerifyStatus::VerifiedEquivalent);
        assert_eq!(zono.max_diff_upper_bound, 0.0);

        // 2. Perturbed 3-class classifier (1e-3 weight perturbation):
        //    Coupled Diff-IBP & Centered Zonotope give >>10x tighter bounds AND certify Top-1 class 0!
        let mut perturbed = model.clone();
        for (i, w) in perturbed.layers[0].weight.iter_mut().enumerate() {
            *w += if i % 2 == 0 { 1e-3 } else { -1e-3 };
        }
        for (i, w) in perturbed.layers[2].weight.iter_mut().enumerate() {
            *w += if i % 2 == 0 { -5e-4 } else { 5e-4 };
        }

        let naive_p = verify_smooth_differential_equivalence_box(
            &model,
            &perturbed,
            &lo,
            &hi,
            0.25,
            SmoothDiffVerifyMode::NaiveIndependentIbp,
            1,
        )
        .unwrap();
        let coupled_p = verify_smooth_differential_equivalence_box(
            &model,
            &perturbed,
            &lo,
            &hi,
            0.25,
            SmoothDiffVerifyMode::CoupledSmoothDiffIbp,
            1,
        )
        .unwrap();
        let zono_p = verify_smooth_differential_equivalence_box(
            &model,
            &perturbed,
            &lo,
            &hi,
            0.05,
            SmoothDiffVerifyMode::CenteredSmoothDiffZonotope,
            64,
        )
        .unwrap();

        assert_eq!(coupled_p.status, DiffVerifyStatus::VerifiedEquivalent);
        assert!(
            naive_p.max_diff_upper_bound / coupled_p.max_diff_upper_bound > 50.0,
            "Expected >50x gain for {:?}: naive={} coupled={}",
            act,
            naive_p.max_diff_upper_bound,
            coupled_p.max_diff_upper_bound
        );
        assert_eq!(zono_p.status, DiffVerifyStatus::VerifiedEquivalent);
        assert!(
            zono_p.max_diff_upper_bound < coupled_p.max_diff_upper_bound,
            "Expected CenteredSmoothDiffZonotope ({}) tighter than CoupledDiffIbp ({}) for {:?}",
            zono_p.max_diff_upper_bound,
            coupled_p.max_diff_upper_bound,
            act
        );
        assert!(
            zono_p.top1_equivalence_certified && zono_p.certified_top1_class == Some(0),
            "Expected VeryDiff Top-1 class 0 certified for {:?}",
            act
        );
    }
}

#[test]
fn test_smooth_quasi_dead_patch_continuous_invariant_and_edit_refutation() {
    // 1-layer tanh-GELU MLP with 2 active units + 1 quasi-dead unit (unit 2: preact <= -10)
    let base = SmoothMLP {
        d_in: 2,
        hidden_dim: 3,
        activation: SmoothActivation::GELU,
        w1: vec![1.0, 0.5, -0.5, 1.0, 0.1, 0.1],
        b1: vec![0.0, 0.0, -12.0],
        w2: vec![1.0, -0.8, 0.5],
        b2: 0.25,
    };
    let (patched, cert) = apply_smooth_quasi_dead_patch(
        &base,
        2,
        &[1.0, 0.0],
        -0.4,
        1.5,
        45.0,
        0.1,
        1.0,
    )
    .unwrap();
    assert!(cert.analytic_total_i_bound_id < 1e-4);

    let deep_base = DeepSmoothMLP::from_smooth_mlp(&base);
    let deep_patched = DeepSmoothMLP::from_smooth_mlp(&patched);

    // On continuous invariant box I = [-1.0, 0.25] x [-1.0, 1.0] (where x0 - 0.4 <= -0.15):
    // CenteredSmoothDiffZonotope certifies tiny leakage <= 1e-4 while Naive IBP explodes > 1.0!
    let inv_lo = vec![-1.0, -1.0];
    let inv_hi = vec![0.25, 1.0];
    let naive_inv = verify_smooth_differential_equivalence_box(
        &deep_base,
        &deep_patched,
        &inv_lo,
        &inv_hi,
        1e-4,
        SmoothDiffVerifyMode::NaiveIndependentIbp,
        1,
    )
    .unwrap();
    let zono_inv = verify_smooth_differential_equivalence_box(
        &deep_base,
        &deep_patched,
        &inv_lo,
        &inv_hi,
        1e-4,
        SmoothDiffVerifyMode::CenteredSmoothDiffZonotope,
        16,
    )
    .unwrap();
    assert!(naive_inv.max_diff_upper_bound > 1.0);
    assert_eq!(zono_inv.status, DiffVerifyStatus::VerifiedEquivalent);
    assert!(zono_inv.max_diff_upper_bound < 1e-4);

    // On full box [-1, 1]^2 (intersects E where x0 > 0.4): MUST refute with concrete witness!
    let full_rep = verify_smooth_differential_equivalence_box(
        &deep_base,
        &deep_patched,
        &[-1.0, -1.0],
        &[1.0, 1.0],
        1e-4,
        SmoothDiffVerifyMode::CenteredSmoothDiffZonotope,
        16,
    )
    .unwrap();
    assert_eq!(full_rep.status, DiffVerifyStatus::RefutedWithCounterexample);
    let ce = full_rep.counterexample.unwrap();
    assert!(ce.max_abs_diff > 0.5);
}

#[test]
fn test_readonly_swiglu_overlay_cancellation_and_norm_spike_invariance() {
    // Frozen 4-dim SwiGLU FFN base (mirrors Qwen2.5 / SmolLM2 residual FFN block)
    let base_ffn = SwiGLUFfn {
        d_model: 4,
        d_ff: 6,
        w_gate: vec![
            0.8, -0.5, 0.3, 0.4, -0.6, 0.9, 0.2, -0.3, 0.5, 0.4, -0.7, 0.6, -0.4, -0.6, 0.8, 0.5,
            0.7, 0.2, 0.5, -0.8, -0.3, 0.7, -0.4, 0.9,
        ],
        b_gate: vec![0.0; 6],
        w_up: vec![
            0.6, 0.4, -0.5, 0.3, 0.5, -0.7, 0.4, 0.2, -0.4, 0.8, 0.6, -0.3, 0.7, 0.3, -0.2, 0.8,
            -0.5, 0.6, 0.7, 0.4, 0.4, -0.5, 0.8, -0.6,
        ],
        b_up: vec![0.0; 6],
        w_down: vec![
            0.5, -0.4, 0.6, -0.3, 0.7, 0.2, -0.3, 0.8, -0.5, 0.4, -0.2, 0.6, 0.4, 0.3, 0.5, -0.7,
            0.6, -0.4, -0.6, 0.5, 0.2, 0.8, -0.4, 0.5,
        ],
    };

    // 1. Bias-free homogeneous SwiGLU Read-Only slot (Nerune 5-model discovery):
    //    Fires when x0 > 0; deeply suppressed when x0 <= -0.5 (gate = 20 * x0 <= -10 => SiLU(-10) ~ -4.5e-4)
    let homog_overlay = ReadOnlySwiGLUOverlay {
        base: base_ffn.clone(),
        added_slots: vec![SwiGLUSlot {
            w_gate: vec![20.0, 0.0, 0.0, 0.0],
            b_gate: 0.0, // Bias-free homogeneous!
            w_up: vec![0.0, 0.0, 0.0, 0.0],
            b_up: 1.0,
            w_down: vec![0.0, 0.8, -0.6, 0.0],
        }],
    };

    // Invariant box I: x0 in [-1.0, -0.6] => gate in [-20.0, -12.0] => |SiLU(g)| <= 7.4e-5!
    let inv_lo = vec![-1.0, -1.0, -1.0, -1.0];
    let inv_hi = vec![-0.6, 1.0, 1.0, 1.0];
    let rep_inv =
        verify_readonly_swiglu_overlay_box(&homog_overlay, &inv_lo, &inv_hi, 1e-4, 16).unwrap();
    assert_eq!(rep_inv.status, DiffVerifyStatus::VerifiedEquivalent);
    assert!(rep_inv.is_bias_free_homogeneous);
    assert!(rep_inv.naive_independent_ibp_ub > 10.0);
    assert!(rep_inv.cancelled_diff_ub < 1e-4);
    assert!(rep_inv.tightness_gain_vs_naive > 1e5);

    // Trigger box E: x0 in [0.5, 1.0] => MUST refute with concrete witness!
    let trig_lo = vec![0.5, -1.0, -1.0, -1.0];
    let trig_hi = vec![1.0, 1.0, 1.0, 1.0];
    let rep_trig =
        verify_readonly_swiglu_overlay_box(&homog_overlay, &trig_lo, &trig_hi, 1e-4, 16).unwrap();
    assert_eq!(rep_trig.status, DiffVerifyStatus::RefutedWithCounterexample);
    assert!(rep_trig.counterexample.unwrap().max_abs_diff > 5.0);

    // 2. 3x BOS Norm-Spike Contrast (SmolLM2-135M mechanism):
    //    - Bias-free homogeneous gate (`b_gate = 0`): gate on x0 in [-0.6, -0.5] under 3x spike
    //      contracts from [-12, -10] to [-36, -30] (stays non-positive, even deeper in tail!).
    //    - Additive-bias gate (`w_gate=[10, 0, 0, 0], b_gate = -8.0` on x0 in [0.6, 0.7]):
    //      at kappa=1, gate = [10*0.6 - 8, 10*0.7 - 8] = [-2, -1] <= 0 (non-positive);
    //      under 3x spike (kappa=3), gate = [10*1.8 - 8, 10*2.1 - 8] = [+10, +13] >> 0 (Misfires!).
    let spike_homog = audit_swiglu_norm_spike_invariance(
        &homog_overlay,
        &[-0.6, -0.5, -0.5, -0.5],
        &[-0.5, 0.5, 0.5, 0.5],
        3.0,
        3.0,
    )
    .unwrap();
    assert!(spike_homog.is_bias_free_homogeneous);
    assert!(spike_homog.gate_stayed_nonpositive_under_spike);
    assert!(spike_homog.max_gate_upper_spiked < spike_homog.max_gate_upper_base);
    assert!(spike_homog.spiked_box_delta_ub < 1e-10);

    let biased_overlay = ReadOnlySwiGLUOverlay {
        base: base_ffn,
        added_slots: vec![SwiGLUSlot {
            w_gate: vec![10.0, 0.0, 0.0, 0.0],
            b_gate: -8.0, // Additive bias!
            w_up: vec![0.0, 0.0, 0.0, 0.0],
            b_up: 1.0,
            w_down: vec![0.0, 0.8, -0.6, 0.0],
        }],
    };
    let spike_biased = audit_swiglu_norm_spike_invariance(
        &biased_overlay,
        &[0.6, -0.5, -0.5, -0.5],
        &[0.7, 0.5, 0.5, 0.5],
        3.0,
        3.0,
    )
    .unwrap();
    assert!(!spike_biased.is_bias_free_homogeneous);
    assert!(spike_biased.max_gate_upper_base < 0.0);
    assert!(!spike_biased.gate_stayed_nonpositive_under_spike);
    assert!(spike_biased.max_gate_upper_spiked > 10.0);
    assert!(spike_biased.spiked_box_delta_ub > 5.0);
}
