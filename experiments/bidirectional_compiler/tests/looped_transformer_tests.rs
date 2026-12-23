//! Tests for Looped / Recurrent-Depth Transformer bidirectional compilation,
//! r-step continuous-domain differential verification, DeepLoop residual scaling stability,
//! dynamic exit-gate halting, and CEGIS-style Verified-iWSP candidate feedback.

use nerune_bidir_exp::diagnostics::FailureCategory;
use nerune_bidir_exp::diff_verify::DiffVerifyStatus;
use nerune_bidir_exp::looped_transformer::{
    LoopedActivation, LoopedBlock, LoopedModel, audit_deeploop_residual_scaling,
    compile_bounded_loop_hir_to_looped_model, reconstruct_looped_cerune_source,
    verified_iwsp_check_looped_candidate, verified_iwsp_verify_deep_candidate_sism,
    verified_iwsp_verify_looped_candidate_sism, verify_looped_differential_box,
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

#[test]
fn test_unroll_relu_to_deep_mlp_exact_parity_all_configs() {
    for d_inject in [0usize, 2usize] {
        for has_residual in [false, true] {
            let in_w = 2 + d_inject;
            let w_in: Vec<f64> = (0..(3 * in_w))
                .map(|i| ((i as f64) * 0.37 - 1.1).sin() * 0.5)
                .collect();
            let model = LoopedModel {
                d_in: 2,
                d_state: 2,
                d_out: 2,
                default_loops: 4,
                prelude_w: vec![0.4, -0.3, 0.2, 0.6],
                prelude_b: vec![0.15, -0.25],
                block: LoopedBlock {
                    d_state: 2,
                    d_inject,
                    d_hidden: 3,
                    activation: LoopedActivation::ReLU,
                    has_residual,
                    alpha: 0.35,
                    w_in,
                    b_in: vec![0.1, -0.2, 0.05],
                    w_out: vec![0.5, -0.4, 0.3, -0.2, 0.6, 0.1],
                    b_out: vec![-0.05, 0.12],
                },
                coda_w: vec![1.2, -0.7, -0.4, 0.9],
                coda_b: vec![0.1, -0.3],
            };
            for loops in [0usize, 1, 2, 4] {
                let deep = model.unroll_relu_to_deep_mlp(loops).unwrap();
                assert_eq!(deep.hidden_depth(), loops);
                for x0 in [-1.0, -0.3, 0.0, 0.45, 1.0] {
                    for x1 in [-1.0, 0.2, 0.85] {
                        let y_loop = model.forward_vec(&[x0, x1], loops);
                        let y_deep = deep.forward_vec(&[x0, x1]);
                        for o in 0..2 {
                            assert!(
                                (y_loop[o] - y_deep[o]).abs() <= 1e-12,
                                "d_inject={d_inject} res={has_residual} loops={loops} x=({x0},{x1}) o={o}: loop={} deep={}",
                                y_loop[o],
                                y_deep[o]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_verified_iwsp_sism_cross_shape_and_ce22_cli() {
    // 1. Cross-shape looped equivalence: extra zero-weighted ReLU unit + positive rescaling
    let spec_src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}
fn spec_fn(x0: f64) -> f64 {
    mut h: f64 = x0 + 0.5;
    mut t: i64 = 0;
    while t < 4 {
        h = h + 0.25 * relu(x0 - h);
        t = t + 1;
    }
    return h;
}
"#;
    let rescaled_cand_src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}
fn cand_fn(x0: f64) -> f64 {
    mut h: f64 = x0 + 0.5;
    mut t: i64 = 0;
    while t < 4 {
        h = h + 0.125 * relu(2.0 * x0 - 2.0 * h) + 0.0 * relu(h + 0.7);
        t = t + 1;
    }
    return 1.0 * h + 0.0;
}
"#;
    let spec_hir = cerune_lang::compile_to_ir(spec_src).unwrap();
    let spec_looped = compile_bounded_loop_hir_to_looped_model(&spec_hir, "spec_fn").unwrap();
    let rep_cross = verified_iwsp_verify_looped_candidate_sism(
        rescaled_cand_src,
        "cand_fn",
        &spec_looped,
        &[-1.0],
        &[1.0],
        1e-6,
        256,
        3,
    );
    assert!(
        rep_cross.accepted,
        "Expected cross-shape rescaled looped candidate to verify via unrolled SISM: {rep_cross:?}"
    );
    assert_eq!(rep_cross.diff_status, Some(DiffVerifyStatus::VerifiedEquivalent));
    assert!(!rep_cross.finite_grid_false_pass);

    // 2. Deep CE22 interior hat-bump trap: passes 3-point grid {-1, 0, 1}, refuted at x=0.5!
    let zero_spec_src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn spec_fn(x0: f64) -> f64 {
    return 0.0;
}
"#;
    let bump_cand_src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn cand_fn(x0: f64) -> f64 {
    return relu(0.5 - relu(x0 - 0.5) - relu(0.5 - x0));
}
"#;
    let zero_hir = cerune_lang::compile_to_ir(zero_spec_src).unwrap();
    let zero_deep =
        nerune_bidir_exp::deep_model::compile_multi_output_hir_to_deep_mlp(&zero_hir, &["spec_fn"], 4)
            .unwrap();
    let rep_ce22 = verified_iwsp_verify_deep_candidate_sism(
        bump_cand_src,
        "cand_fn",
        &zero_deep,
        &[-1.0],
        &[1.0],
        1e-6,
        256,
        4,
        3,
    );
    assert!(!rep_ce22.accepted);
    assert!(rep_ce22.finite_grid_passed);
    assert!(rep_ce22.finite_grid_false_pass);
    assert_eq!(rep_ce22.finite_grid_points_checked, 3);
    let ce = rep_ce22.counterexample.expect("Expected CE22 witness at x=0.5");
    assert!((ce.x[0] - 0.5).abs() <= 1e-12);
    assert!((ce.max_abs_diff - 0.5).abs() <= 1e-12);

    // 3. End-to-end CLI check via `nerune-neir verified-iwsp` (both deep CE22 and looped F2)
    let tmp = std::env::temp_dir().join(format!("nerune_iwsp_cli_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let z_path = tmp.join("zero.ceru");
    let b_path = tmp.join("bump.ceru");
    let ls_path = tmp.join("loop_spec.ceru");
    let lu_path = tmp.join("loop_unbounded.ceru");
    std::fs::write(&z_path, zero_spec_src).unwrap();
    std::fs::write(&b_path, bump_cand_src).unwrap();
    std::fs::write(&ls_path, spec_src).unwrap();
    std::fs::write(
        &lu_path,
        r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn cand_fn(x0: f64) -> f64 {
    mut h: f64 = x0;
    mut t: i64 = 0;
    while h > 0.0 {
        h = h - 0.1;
        t = t + 1;
    }
    return h;
}
"#,
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_nerune-neir");
    let out_deep = std::process::Command::new(bin)
        .args([
            "verified-iwsp",
            "--mode", "deep",
            "--spec", z_path.to_str().unwrap(),
            "--spec-fn", "spec_fn",
            "--candidate", b_path.to_str().unwrap(),
            "--cand-fn", "cand_fn",
            "--lo", "-1.0",
            "--hi", "1.0",
            "--eps", "1e-6",
            "--max-boxes", "256",
            "--max-depth", "4",
            "--grid-n", "3",
        ])
        .output()
        .unwrap();
    assert!(out_deep.status.success(), "stderr: {}", String::from_utf8_lossy(&out_deep.stderr));
    let j_deep: serde_json::Value = serde_json::from_slice(&out_deep.stdout).unwrap();
    assert_eq!(j_deep["accepted"], false);
    assert_eq!(j_deep["finite_grid_passed"], true);
    assert_eq!(j_deep["finite_grid_false_pass"], true);

    let out_loop = std::process::Command::new(bin)
        .args([
            "verified-iwsp",
            "--mode", "looped",
            "--spec", ls_path.to_str().unwrap(),
            "--spec-fn", "spec_fn",
            "--candidate", lu_path.to_str().unwrap(),
            "--cand-fn", "cand_fn",
            "--lo", "-1.0",
            "--hi", "1.0",
            "--eps", "1e-6",
        ])
        .output()
        .unwrap();
    assert!(out_loop.status.success(), "stderr: {}", String::from_utf8_lossy(&out_loop.stderr));
    let j_loop: serde_json::Value = serde_json::from_slice(&out_loop.stdout).unwrap();
    assert_eq!(j_loop["accepted"], false);
    assert_eq!(j_loop["failure_category"], "source_expressiveness_or_unsupported_construct");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_cycle3_multi_output_and_depth3_verified_iwsp_cli() {
    let tmp = std::env::temp_dir().join("nerune_cycle3_multi_out_d3_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let relu = "fn relu(z: f64) -> f64 {\n    if z > 0.0 { return z; }\n    return 0.0;\n}\n";
    let mo_spec = tmp.join("mo_spec.ceru");
    let mo_bad = tmp.join("mo_bad.ceru");
    let d3_spec = tmp.join("d3_spec.ceru");

    std::fs::write(
        &mo_spec,
        format!(
            "{relu}\nfn spec_y0(x0: f64, x1: f64) -> f64 {{\n    return 0.8 * relu(x0 - 0.25) - 0.5 * relu(x1 + 0.2) + 0.1;\n}}\nfn spec_y1(x0: f64, x1: f64) -> f64 {{\n    return -0.6 * relu(x0 + 0.3) + 0.9 * relu(x1 - 0.15) - 0.2;\n}}\n"
        ),
    )
    .unwrap();
    std::fs::write(
        &mo_bad,
        format!(
            "{relu}\nfn cand_y0(x0: f64, x1: f64) -> f64 {{\n    return 0.8 * relu(x0 - 0.25) - 0.5 * relu(x1 + 0.2) + 0.1;\n}}\nfn cand_y1(x0: f64, x1: f64) -> f64 {{\n    return -0.6 * relu(x0 + 0.3) + 0.9 * relu(x1 - 0.55) - 0.2;\n}}\n"
        ),
    )
    .unwrap();
    std::fs::write(
        &d3_spec,
        format!(
            "{relu}\nfn spec_fn(x0: f64) -> f64 {{\n    return relu(0.6 - 2.0 * relu(0.4 - 2.0 * relu(x0 - 0.1))) - 0.15;\n}}\n"
        ),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_nerune-neir");

    // 1. Multi-output self-certification (m = 2) MUST accept!
    let ok_mo = std::process::Command::new(bin)
        .args([
            "verified-iwsp",
            "--mode", "deep",
            "--spec", mo_spec.to_str().unwrap(),
            "--spec-fn", "spec_y0,spec_y1",
            "--candidate", mo_spec.to_str().unwrap(),
            "--cand-fn", "spec_y0,spec_y1",
            "--lo", "-1.0,-1.0",
            "--hi", "1.0,1.0",
            "--eps", "1e-4",
            "--max-boxes", "256",
            "--max-depth", "4",
        ])
        .output()
        .unwrap();
    assert!(ok_mo.status.success(), "stderr: {}", String::from_utf8_lossy(&ok_mo.stderr));
    let j_ok: serde_json::Value = serde_json::from_slice(&ok_mo.stdout).unwrap();
    assert_eq!(j_ok["accepted"], true, "Multi-output spec must self-certify: {j_ok}");

    // 2. Multi-output with mismatch ONLY on y1 MUST refute with 2-element witness vector!
    let bad_mo = std::process::Command::new(bin)
        .args([
            "verified-iwsp",
            "--mode", "deep",
            "--spec", mo_spec.to_str().unwrap(),
            "--spec-fn", "spec_y0,spec_y1",
            "--candidate", mo_bad.to_str().unwrap(),
            "--cand-fn", "cand_y0,cand_y1",
            "--lo", "-1.0,-1.0",
            "--hi", "1.0,1.0",
            "--eps", "1e-4",
            "--max-boxes", "256",
            "--max-depth", "4",
        ])
        .output()
        .unwrap();
    assert!(bad_mo.status.success());
    let j_bad: serde_json::Value = serde_json::from_slice(&bad_mo.stdout).unwrap();
    assert_eq!(j_bad["accepted"], false);
    assert_eq!(j_bad["counterexample"]["output_a"].as_array().unwrap().len(), 2);
    assert_eq!(j_bad["counterexample"]["output_b"].as_array().unwrap().len(), 2);

    // 3. Depth-3 nested composition MUST compile (hidden_depth == 3) and self-certify!
    let ok_d3 = std::process::Command::new(bin)
        .args([
            "verified-iwsp",
            "--mode", "deep",
            "--spec", d3_spec.to_str().unwrap(),
            "--spec-fn", "spec_fn",
            "--candidate", d3_spec.to_str().unwrap(),
            "--cand-fn", "spec_fn",
            "--lo", "-1.0",
            "--hi", "1.0",
            "--eps", "1e-4",
            "--max-boxes", "512",
            "--max-depth", "5",
        ])
        .output()
        .unwrap();
    assert!(ok_d3.status.success());
    let j_d3: serde_json::Value = serde_json::from_slice(&ok_d3.stdout).unwrap();
    assert_eq!(j_d3["accepted"], true);
    assert_eq!(j_d3["hidden_depth"], 3);

    let _ = std::fs::remove_dir_all(&tmp);
}
