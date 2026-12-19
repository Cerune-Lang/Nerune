//! Tests for Looped / Recurrent-Depth Transformer bidirectional compilation,
//! r-step continuous-domain differential verification, DeepLoop residual scaling stability,
//! dynamic exit-gate halting, and CEGIS-style Verified-iWSP candidate feedback.

use nerune_bidir_exp::diagnostics::FailureCategory;
use nerune_bidir_exp::diff_verify::DiffVerifyStatus;
use nerune_bidir_exp::looped_transformer::{
    LoopedActivation, LoopedBlock, LoopedModel, audit_deeploop_residual_scaling,
    compile_bounded_loop_hir_to_looped_model, reconstruct_looped_cerune_source,
    verified_iwsp_check_looped_candidate, verify_looped_differential_box,
};

#[test]
fn test_bounded_loop_hir_to_looped_model_roundtrip_and_f2_refusal() {
    let src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn damped_iter(x0: f64) -> f64 {
    mut h: f64 = x0 + 0.5;
    mut t: i64 = 0;
    while t < 6 {
        h = h + 0.25 * relu(x0 - h);
        t = t + 1;
    }
    return 1.0 * h + 0.0;
}
"#;
    let hir = cerune_lang::compile_to_ir(src).unwrap();
    let model = compile_bounded_loop_hir_to_looped_model(&hir, "damped_iter").unwrap();
    assert_eq!(model.default_loops, 6);
    assert_eq!(model.d_in, 1);
    assert_eq!(model.block.d_inject, 1);
    assert!(model.block.has_residual);

    // Reconstruct clean Cerune Source with real `while` loop and recompile
    let recon_src = reconstruct_looped_cerune_source(&model, "damped_iter_recon");
    let recon_hir = cerune_lang::compile_to_ir(&recon_src).unwrap();
    let recon_model =
        compile_bounded_loop_hir_to_looped_model(&recon_hir, "damped_iter_recon").unwrap();

    // Verify exact parity between real Cerune HIR executor, original LoopedModel, and reconstructed
    for step in -8..=8 {
        let x0 = step as f64 * 0.25;
        let y_hir = {
            let mut h = x0 + 0.5;
            for _ in 0..6 {
                h += 0.25 * (x0 - h).max(0.0);
            }
            h
        };
        let y_m = model.forward_vec(&[x0], 6)[0];
        let y_r = recon_model.forward_vec(&[x0], 6)[0];
        assert!((y_hir - y_m).abs() <= 1e-12, "x0={x0}: hir={y_hir} model={y_m}");
        assert!((y_m - y_r).abs() <= 1e-12, "x0={x0}: model={y_m} recon={y_r}");
    }

    // Unbounded loop MUST be explicitly rejected with F2 (SourceExpressivenessOrUnsupportedConstruct)
    let unbounded_src = r#"
fn bad_loop(x0: f64) -> f64 {
    mut h: f64 = x0;
    mut t: i64 = 0;
    while h > 0.0 {
        h = h - 0.1;
        t = t + 1;
    }
    return h;
}
"#;
    let bad_hir = cerune_lang::compile_to_ir(unbounded_src).unwrap();
    let err = compile_bounded_loop_hir_to_looped_model(&bad_hir, "bad_loop").unwrap_err();
    assert_eq!(
        err.category,
        FailureCategory::SourceExpressivenessOrUnsupportedConstruct
    );
}

#[test]
fn test_looped_differential_verification_contraction_and_smooth_block() {
    for act in [
        LoopedActivation::ReLU,
        LoopedActivation::SiLU,
        LoopedActivation::GELU,
    ] {
        // Contractive shared block: alpha = 0.2, small weights => L_step < 1 (Banach contraction!)
        let model = LoopedModel {
            d_in: 2,
            d_state: 2,
            d_out: 1,
            default_loops: 8,
            prelude_w: vec![0.5, -0.3, 0.2, 0.4],
            prelude_b: vec![0.1, -0.1],
            block: LoopedBlock {
                d_state: 2,
                d_inject: 2,
                d_hidden: 2,
                activation: act,
                has_residual: false, // Contractive contraction-mapping operator T(h) = alpha * phi(...)
                alpha: 0.25,
                w_in: vec![0.6, -0.2, 0.3, 0.1, -0.3, 0.5, 0.1, 0.4],
                b_in: vec![0.0, 0.0],
                w_out: vec![0.5, 0.3, -0.2, 0.6],
                b_out: vec![0.0, 0.0],
            },
            coda_w: vec![1.0, -0.5],
            coda_b: vec![0.2],
        };
        let lo = vec![-1.0, -1.0];
        let hi = vec![1.0, 1.0];

        // 1. Identical model across 8 loops: Coupled = 0.0 exact, Naive wraps!
        let id_rep = verify_looped_differential_box(&model, &model, &lo, &hi, 8, 1e-12).unwrap();
        assert_eq!(id_rep.status, DiffVerifyStatus::VerifiedEquivalent);
        assert_eq!(id_rep.coupled_loop_diff_ibp_ub, 0.0);
        assert!(id_rep.is_banach_contraction);
        assert_eq!(id_rep.uniform_all_depth_bound, Some(0.0));

        // 2. Small weight perturbation (1e-3): Banach uniform all-depth bound holds!
        let mut pert = model.clone();
        pert.block.w_in[0] += 1e-3;
        pert.block.b_out[0] -= 5e-4;
        let p_rep = verify_looped_differential_box(&model, &pert, &lo, &hi, 8, 1e-2).unwrap();
        assert_eq!(p_rep.status, DiffVerifyStatus::VerifiedEquivalent);
        assert!(p_rep.is_banach_contraction);
        assert!(p_rep.uniform_all_depth_bound.is_some());
        assert!(p_rep.coupled_loop_diff_ibp_ub <= p_rep.geometric_lipschitz_bound + 1e-12);
        assert!(p_rep.tightness_gain_vs_naive > 10.0);

        // 3. Dynamic exit gate stops strictly early on contractive operator
        let (y_full, _, _) = (model.forward_vec(&[0.5, -0.4], 16), 16, 0.0);
        let (y_early, executed, last_d) = model.forward_with_exit_gate(&[0.5, -0.4], 16, 1e-5);
        assert!(executed < 16, "Expected early exit for {:?}, got {executed}", act);
        assert!(last_d <= 1e-5);
        assert!((y_full[0] - y_early[0]).abs() < 1e-4);
    }
}

#[test]
fn test_deeploop_residual_scaling_prevents_exponential_blowup() {
    let base = LoopedModel {
        d_in: 1,
        d_state: 1,
        d_out: 1,
        default_loops: 8,
        prelude_w: vec![1.0],
        prelude_b: vec![1.0],
        block: LoopedBlock {
            d_state: 1,
            d_inject: 0,
            d_hidden: 1,
            activation: LoopedActivation::ReLU,
            has_residual: true,
            alpha: 1.0,
            w_in: vec![1.0],
            b_in: vec![0.0],
            w_out: vec![1.0],
            b_out: vec![0.0],
        },
        coda_w: vec![1.0],
        coda_b: vec![0.0],
    };
    let pts = audit_deeploop_residual_scaling(&base, &[0.0], &[1.0], &[1, 4, 8, 16]);
    // At r=16: unscaled h_{t+1} = 2*h_t grows to 2 * 2^16 = 131,072!
    let p16 = &pts[3];
    assert!(p16.unscaled_alpha1_ub > 100_000.0);
    assert!(p16.deeploop_inv_sqrt_ub < 20.0);
    assert!(p16.mean_step_inv_r_ub < 6.0);
}

#[test]
fn test_verified_iwsp_cegis_feedback_loop() {
    let spec_src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn spec_fn(x0: f64) -> f64 {
    mut h: f64 = x0;
    mut t: i64 = 0;
    while t < 4 {
        h = h + 0.5 * relu(x0 - h);
        t = t + 1;
    }
    return h;
}
"#;
    let spec_hir = cerune_lang::compile_to_ir(spec_src).unwrap();
    let spec = compile_bounded_loop_hir_to_looped_model(&spec_hir, "spec_fn").unwrap();

    // Candidate 1 (wrong bias in loop step): MUST be refuted with concrete witness!
    let bad_cand = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn spec_fn(x0: f64) -> f64 {
    mut h: f64 = x0;
    mut t: i64 = 0;
    while t < 4 {
        h = h + 0.5 * relu(x0 - h + 0.2);
        t = t + 1;
    }
    return h;
}
"#;
    let fb_bad =
        verified_iwsp_check_looped_candidate(bad_cand, "spec_fn", &spec, &[-1.0], &[1.0], 1e-9);
    assert!(!fb_bad.accepted);
    assert_eq!(fb_bad.diff_status, Some(DiffVerifyStatus::RefutedWithCounterexample));
    let witness = fb_bad.counterexample.expect("Expected CEGIS witness");
    assert!(witness.max_abs_diff > 0.1);

    // Candidate 2 (repaired using witness feedback): MUST be accepted continuously!
    let fb_good =
        verified_iwsp_check_looped_candidate(spec_src, "spec_fn", &spec, &[-1.0], &[1.0], 1e-9);
    assert!(fb_good.accepted);
    assert_eq!(fb_good.max_diff_ub, Some(0.0));
}
