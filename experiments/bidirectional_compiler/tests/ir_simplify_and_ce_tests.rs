//! Milestone 1 & 2 Integration Tests:
//!   - M1: Semantic-IR equivalence-preserving simplification (`ir_simplify.rs` / `nerune-neir simplify`)
//!         including the real `qwen2.5-coder:14b` `T5` 141-param -> 22-param depth collapse (`CE23`),
//!         `T5` starter 9-param -> 7-param hat collapse, exact zero collapse, 2D collapse,
//!         and honest Telgarsky sawtooth depth-2 refusal.
//!   - M2: Predicted `CE25` elastic-depth Looped Transformer aliasing (`r=1..4` exact match,
//!         `r>=5` exponential divergence when `L_step > 1`).

use nerune_bidir_exp::deep_model::compile_multi_output_hir_to_deep_mlp;
use nerune_bidir_exp::diff_verify::{
    DiffVerifyMode, DiffVerifyStatus, verify_differential_equivalence,
};
use nerune_bidir_exp::ir_simplify::{
    CanonicalTier, simplify_deep_mlp_certified, simplify_deep_mlp_certified_with_tier,
};
use nerune_bidir_exp::looped_transformer::{
    LoopedActivation, LoopedBlock, LoopedModel, verify_looped_differential_box,
};

const T5_14B_141_SRC: &str = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn cand_fn(x0: f64) -> f64 {
    return relu(0.5 - relu(x0 - 0.5)) - relu(0.5 - relu(x0 + 0.5))
         + relu(0.5 - relu(x0)) - relu(0.5 - relu(-x0))
         - relu(0.5 - relu(x0 - 0.25)) + relu(0.5 - relu(x0 + 0.25))
         - relu(0.5 - relu(x0 - 0.75)) + relu(0.5 - relu(x0 + 0.75))
         - relu(0.5 - relu(x0 - 0.125)) + relu(0.5 - relu(x0 + 0.125));
}
"#;

const ZERO_SPEC_SRC: &str = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn spec_fn(x0: f64) -> f64 {
    return 0.0;
}
"#;

#[test]
fn test_m1_14b_t5_exact_depth_collapse_141_to_22_and_sism_tightening() {
    let hir = cerune_lang::compile_to_ir(T5_14B_141_SRC).unwrap();
    let orig = compile_multi_output_hir_to_deep_mlp(&hir, &["cand_fn"], 4).unwrap();
    assert_eq!(orig.total_params(), 141);
    assert_eq!(orig.hidden_depth(), 2);

    let (simp, rep) =
        simplify_deep_mlp_certified(&orig, &[-1.0], &[1.0], 1e-9, 512, Some("cand_fn"), true)
            .unwrap();

    assert!(rep.certified, "Expected SISM certification: {rep:?}");
    assert!(!rep.fail_closed_reverted);
    assert_eq!(rep.original_params, 141);
    assert_eq!(rep.simplified_params, 22);
    assert_eq!(rep.original_depth, 2);
    assert_eq!(rep.simplified_depth, 1);
    assert!(rep.rewrites.depth_collapse_applied);
    assert_eq!(rep.rewrites.cancelled_knots_removed, 4);
    assert!(rep.max_diff_ub <= 1e-9);

    // CE23: Before simplification: hidden_symmetry_deficit == 97 (local dim 24 >> global dim 9)
    // After simplification: hidden_symmetry_deficit == 0 (locally identifiable!)
    let id_before = rep.identifiability_before.as_ref().unwrap();
    let id_after = rep.identifiability_after.as_ref().unwrap();
    assert_eq!(id_before.hidden_symmetry_deficit, 97);
    assert_eq!(id_before.batch_functional_dim, 24);
    assert_eq!(id_after.hidden_symmetry_deficit, 0);
    assert!(id_after.locally_identifiable_modulo_trivial);

    // SISM Zonotope tightening against zero spec (root single-box comparison!):
    let z_hir = cerune_lang::compile_to_ir(ZERO_SPEC_SRC).unwrap();
    let zero_mlp = compile_multi_output_hir_to_deep_mlp(&z_hir, &["spec_fn"], 4).unwrap();
    let dv_orig = verify_differential_equivalence(
        &zero_mlp,
        &orig,
        &[-1.0],
        &[1.0],
        1e-9,
        DiffVerifyMode::DifferentialZonotope,
        1,
    )
    .unwrap();
    let dv_simp = verify_differential_equivalence(
        &zero_mlp,
        &simp,
        &[-1.0],
        &[1.0],
        1e-9,
        DiffVerifyMode::DifferentialZonotope,
        1,
    )
    .unwrap();
    assert!(
        dv_simp.max_diff_upper_bound < dv_orig.max_diff_upper_bound,
        "Expected simplified SISM bound ({}) < original bloated bound ({})",
        dv_simp.max_diff_upper_bound,
        dv_orig.max_diff_upper_bound
    );

    // Recompile reconstructed simplified Cerune source and verify exact parity!
    let recon_src = rep.reconstructed_cerune_source.as_ref().unwrap();
    let recon_hir = cerune_lang::compile_to_ir(recon_src).unwrap();
    let recon_mlp = compile_multi_output_hir_to_deep_mlp(&recon_hir, &["cand_fn"], 4).unwrap();
    assert_eq!(recon_mlp.hidden_depth(), 1);
    let dv_rt = verify_differential_equivalence(
        &orig,
        &recon_mlp,
        &[-1.0],
        &[1.0],
        1e-9,
        DiffVerifyMode::DifferentialZonotope,
        256,
    )
    .unwrap();
    assert_eq!(dv_rt.status, DiffVerifyStatus::VerifiedEquivalent);
}

#[test]
fn test_m1_t5_starter_hat_collapse_and_exact_zero_cancellation() {
    let starter = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn cand_fn(x0: f64) -> f64 {
    return relu(0.5 - relu(x0 - 0.5) - relu(0.5 - x0));
}
"#;
    let hir = cerune_lang::compile_to_ir(starter).unwrap();
    let orig = compile_multi_output_hir_to_deep_mlp(&hir, &["cand_fn"], 4).unwrap();
    assert_eq!(orig.total_params(), 9);
    assert_eq!(orig.hidden_depth(), 2);

    let (_simp, rep) =
        simplify_deep_mlp_certified(&orig, &[-1.0], &[1.0], 1e-9, 256, Some("cand_fn"), true)
            .unwrap();
    assert!(rep.certified);
    assert_eq!(rep.simplified_depth, 1);
    assert_eq!(rep.simplified_params, 7);
    assert_eq!(rep.rewrites.depth2_hat_collapsed, 1);
    assert_eq!(rep.identifiability_after.as_ref().unwrap().hidden_symmetry_deficit, 0);

    // Exact zero identity via T101: ReLU(0.5 - ReLU(x0)) - (0.5 - ReLU(x0) + ReLU(x0 - 0.5)) == 0
    let zero_cancel = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn cand_fn(x0: f64) -> f64 {
    return relu(0.5 - relu(x0)) - 0.5 + relu(x0) - relu(x0 - 0.5);
}
"#;
    let z_hir = cerune_lang::compile_to_ir(zero_cancel).unwrap();
    let z_orig = compile_multi_output_hir_to_deep_mlp(&z_hir, &["cand_fn"], 4).unwrap();
    assert_eq!(z_orig.hidden_depth(), 2);
    let (z_simp, z_rep) =
        simplify_deep_mlp_certified(&z_orig, &[-1.0], &[1.0], 1e-9, 256, Some("cand_fn"), false)
            .unwrap();
    assert!(z_rep.certified);
    assert_eq!(z_simp.hidden_depth(), 0);
    assert_eq!(z_simp.total_params(), 2); // 1x1 zero weight + 1 zero bias
    assert!(z_simp.forward_one(&[0.37]).abs() <= 1e-12);
}

#[test]
fn test_m1_2d_clipped_and_shifted_depth_collapse() {
    // 1. Axis-aligned 2D depth-2 clipped & shifted ReLU -> exact SISM-certified depth-1 collapse!
    let src_2d_axis = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn cand_fn(x0: f64, x1: f64) -> f64 {
    return relu(0.5 - relu(x0)) + relu(-0.2 + relu(x1));
}
"#;
    let hir = cerune_lang::compile_to_ir(src_2d_axis).unwrap();
    let orig = compile_multi_output_hir_to_deep_mlp(&hir, &["cand_fn"], 4).unwrap();
    assert_eq!(orig.hidden_depth(), 2);

    let (simp, rep) = simplify_deep_mlp_certified(
        &orig,
        &[-1.0, -1.0],
        &[1.0, 1.0],
        1e-9,
        512,
        Some("cand_fn"),
        false,
    )
    .unwrap();
    assert!(rep.certified, "Expected axis-aligned 2D certification: {rep:?}");
    assert_eq!(simp.hidden_depth(), 1);
    assert_eq!(rep.rewrites.depth2_clipped_collapsed, 1);
    assert_eq!(rep.rewrites.depth2_shifted_collapsed, 1);
    assert!(simp.total_params() < orig.total_params());

    // 2. Diagonal 2D depth-2 under tight axis-aligned BnB budget: exercises fail-closed revert!
    //    (Algebraic rewrite is exact, but axis-aligned BnB along diagonal x0+x1=0.5 cannot
    //    close to 1e-9 in 32 boxes, so fail-closed guard safely reverts to original!)
    let src_2d_diag = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn cand_fn(x0: f64, x1: f64) -> f64 {
    return relu(0.5 - relu(x0 + x1)) + relu(-0.2 + relu(x0 - x1));
}
"#;
    let hir_d = cerune_lang::compile_to_ir(src_2d_diag).unwrap();
    let orig_d = compile_multi_output_hir_to_deep_mlp(&hir_d, &["cand_fn"], 4).unwrap();
    let (res_d, rep_d) = simplify_deep_mlp_certified(
        &orig_d,
        &[-1.0, -1.0],
        &[1.0, 1.0],
        1e-9,
        32,
        Some("cand_fn"),
        false,
    )
    .unwrap();
    assert!(!rep_d.certified);
    assert!(rep_d.fail_closed_reverted);
    assert_eq!(res_d, orig_d);
}

#[test]
fn test_m1_telgarsky_sawtooth_honest_depth_collapse_refusal() {
    // Irreducible depth-2 Telgarsky sawtooth: ReLU(2*ReLU(x0) - 4*ReLU(x0 - 0.25) - 0.2)
    let sawtooth = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn cand_fn(x0: f64) -> f64 {
    return relu(2.0 * relu(x0) - 4.0 * relu(x0 - 0.25) - 0.2);
}
"#;
    let hir = cerune_lang::compile_to_ir(sawtooth).unwrap();
    let orig = compile_multi_output_hir_to_deep_mlp(&hir, &["cand_fn"], 4).unwrap();
    assert_eq!(orig.hidden_depth(), 2);

    let (simp, rep) =
        simplify_deep_mlp_certified(&orig, &[-1.0], &[1.0], 1e-9, 256, Some("cand_fn"), false)
            .unwrap();
    assert!(rep.certified);
    assert!(!rep.rewrites.depth_collapse_applied);
    assert!(rep.rewrites.depth_collapse_refused_reason.is_some());
    assert_eq!(simp.hidden_depth(), 2);
}

#[test]
fn test_m2_ce25_elastic_depth_aliasing_and_contraction_guard() {
    // Non-contractive LoopedModel (L_step = 2.0 > 1.0):
    //   spec:  h_{t+1} = 2 * ReLU(h_t)
    //   alias: h_{t+1} = 2 * ReLU(h_t) + 2 * ReLU(h_t - 8.0)
    // On x0 in [-1, 1]: h_0 <= 1, h_1 <= 2, h_2 <= 4, h_3 <= 8 -> IDENTICAL for r = 1, 2, 3, 4!
    // At r = 5 (step t=4): h_4 = 16 > 8 -> alias diverges by +16.0, then +112.0 at r = 6!
    let spec = LoopedModel {
        d_in: 1,
        d_state: 1,
        d_out: 1,
        default_loops: 4,
        prelude_w: vec![1.0],
        prelude_b: vec![0.0],
        block: LoopedBlock {
            d_state: 1,
            d_inject: 0,
            d_hidden: 2,
            activation: LoopedActivation::ReLU,
            has_residual: false,
            alpha: 1.0,
            w_in: vec![1.0, 1.0],
            b_in: vec![0.0, -8.0],
            w_out: vec![2.0, 0.0],
            b_out: vec![0.0],
        },
        coda_w: vec![1.0],
        coda_b: vec![0.0],
    };
    let mut alias = spec.clone();
    alias.block.w_out[1] = 2.0;

    // 1. For r = 1..=4: SISM certifies EXACT equivalence on [-1, 1]!
    for r in 1..=4 {
        let m_s = spec.unroll_relu_to_deep_mlp(r).unwrap();
        let m_a = alias.unroll_relu_to_deep_mlp(r).unwrap();
        let rep = verify_differential_equivalence(
            &m_s,
            &m_a,
            &[-1.0],
            &[1.0],
            1e-9,
            DiffVerifyMode::DifferentialZonotope,
            256,
        )
        .unwrap();
        assert_eq!(
            rep.status,
            DiffVerifyStatus::VerifiedEquivalent,
            "Expected exact aliasing at r={r}, got {rep:?}"
        );
    }

    // 2. Contraction audit warns that L_step = 2.0 > 1.0 (NOT a Banach contraction!)
    let lip_rep = verify_looped_differential_box(&spec, &alias, &[-1.0], &[1.0], 4, 1e-9).unwrap();
    assert!(!lip_rep.is_banach_contraction);
    assert!(lip_rep.step_lipschitz_ub >= 2.0);
    assert!(lip_rep.uniform_all_depth_bound.is_none());

    // 3. At r = 5: dormant threshold activates -> refuted with exact diff 16.0!
    let m_s5 = spec.unroll_relu_to_deep_mlp(5).unwrap();
    let m_a5 = alias.unroll_relu_to_deep_mlp(5).unwrap();
    let rep5 = verify_differential_equivalence(
        &m_s5,
        &m_a5,
        &[-1.0],
        &[1.0],
        1e-9,
        DiffVerifyMode::DifferentialZonotope,
        256,
    )
    .unwrap();
    assert_eq!(rep5.status, DiffVerifyStatus::RefutedWithCounterexample);
    let ce5 = rep5.counterexample.expect("Expected CE25 witness at r=5");
    assert!((ce5.x[0] - 1.0).abs() <= 1e-12);
    assert!((ce5.max_abs_diff - 16.0).abs() <= 1e-12);
    // And at r = 6: exponential amplification (|diff| = 112.0)!
    assert!((alias.forward_vec(&[1.0], 6)[0] - spec.forward_vec(&[1.0], 6)[0] - 112.0).abs() <= 1e-12);
}

#[test]
fn test_m1_cli_nerune_neir_simplify_end_to_end() {
    let tmp = std::env::temp_dir().join(format!("nerune_simplify_cli_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let src_p = tmp.join("t5_14b.ceru");
    let out_src_p = tmp.join("t5_14b_simp.ceru");
    let out_neir_p = tmp.join("t5_14b_simp.neir");
    std::fs::write(&src_p, T5_14B_141_SRC).unwrap();

    let bin = env!("CARGO_BIN_EXE_nerune-neir");
    let out = std::process::Command::new(bin)
        .args([
            "simplify",
            "--input",
            src_p.to_str().unwrap(),
            "--fn",
            "cand_fn",
            "--lo",
            "-1.0",
            "--hi",
            "1.0",
            "--eps",
            "1e-9",
            "--out-source",
            out_src_p.to_str().unwrap(),
            "--out-neir",
            out_neir_p.to_str().unwrap(),
            "--audit-identifiability",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(j["certified"], true);
    assert_eq!(j["original_params"], 141);
    assert_eq!(j["simplified_params"], 22);
    assert_eq!(j["original_depth"], 2);
    assert_eq!(j["simplified_depth"], 1);
    assert!(out_src_p.is_file());
    assert!(out_neir_p.is_file());
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_cycle2_two_tier_t9_preserve_knot_slots_vs_eval_canonical() {
    let t9_starter = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn cand_fn(x0: f64, x1: f64) -> f64 {
    return 1.0 * relu(x0 - 0.0) + 1.0 * relu(0.0 - x0) + 1.0 * relu(x1 - 0.0) + 1.0 * relu(0.0 - x1) - 0.1;
}
"#;
    let hir = cerune_lang::compile_to_ir(t9_starter).unwrap();
    let orig = compile_multi_output_hir_to_deep_mlp(&hir, &["cand_fn"], 4).unwrap();
    assert_eq!(orig.total_params(), 17);

    // Tier 1: EvaluationCanonical elides (0.0) offsets -> CE27 frozen knots
    let (_m_eval, rep_eval) = simplify_deep_mlp_certified_with_tier(
        &orig,
        &[-1.0, -1.0],
        &[1.0, 1.0],
        1e-9,
        512,
        Some("cand_fn"),
        true,
        CanonicalTier::EvaluationCanonical,
    )
    .unwrap();
    assert!(rep_eval.certified);
    assert_eq!(rep_eval.simplified_params, 13);
    assert_eq!(rep_eval.canonical_tier, CanonicalTier::EvaluationCanonical);
    assert_eq!(rep_eval.explicit_knot_slots_preserved, 0);
    let eval_src = rep_eval.reconstructed_cerune_source.as_ref().unwrap();
    assert!(eval_src.contains("relu(x0)") || eval_src.contains("relu(x1)"));

    // Tier 2: ParameterizedCanonical preserves explicit (0.0) offset & (1.0) scale slots (T107)
    let (m_param, rep_param) = simplify_deep_mlp_certified_with_tier(
        &orig,
        &[-1.0, -1.0],
        &[1.0, 1.0],
        1e-9,
        512,
        Some("cand_fn"),
        true,
        CanonicalTier::ParameterizedCanonical,
    )
    .unwrap();
    assert!(rep_param.certified);
    assert_eq!(rep_param.simplified_params, 13);
    assert_eq!(rep_param.canonical_tier, CanonicalTier::ParameterizedCanonical);
    assert_eq!(rep_param.explicit_knot_slots_preserved, 3);
    let param_src = rep_param.reconstructed_cerune_source.as_ref().unwrap();
    assert!(param_src.contains("relu((0.0) + (1.0) * x0)"));
    assert!(param_src.contains("relu((0.0) + (1.0) * x1)"));

    // Recompile ParameterizedCanonical Cerune source and verify exact continuous SISM equivalence
    let hir_p = cerune_lang::compile_to_ir(param_src).unwrap();
    let recomp = compile_multi_output_hir_to_deep_mlp(&hir_p, &["cand_fn"], 4).unwrap();
    let dv = verify_differential_equivalence(
        &orig,
        &recomp,
        &[-1.0, -1.0],
        &[1.0, 1.0],
        1e-9,
        DiffVerifyMode::DifferentialZonotope,
        512,
    )
    .unwrap();
    assert_eq!(dv.status, DiffVerifyStatus::VerifiedEquivalent);
    assert_eq!(m_param.total_params(), 13);
}

#[test]
fn test_cycle2_cli_preserve_knot_slots_on_t9_and_14b_t5() {
    let bin = env!("CARGO_BIN_EXE_nerune-neir");
    let td = std::env::temp_dir().join("nerune_cycle2_two_tier_cli");
    let _ = std::fs::create_dir_all(&td);
    let in_path = td.join("t5_14b.ceru");
    let out_src = td.join("t5_14b_param.ceru");
    std::fs::write(&in_path, T5_14B_141_SRC).unwrap();

    let out = std::process::Command::new(bin)
        .args([
            "simplify",
            "--input",
            in_path.to_str().unwrap(),
            "--fn",
            "cand_fn",
            "--lo",
            "-1.0",
            "--hi",
            "1.0",
            "--audit-identifiability",
            "--preserve-knot-slots",
            "--out-source",
            out_src.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(j["canonical_tier"], "parameterized_canonical");
    assert_eq!(j["simplified_params"], 22);
    assert_eq!(j["explicit_knot_slots_preserved"], 7);
    let src = std::fs::read_to_string(&out_src).unwrap();
    assert!(src.contains("relu((0.0) + (1.0) * x0)"));
    let _ = std::fs::remove_dir_all(&td);
}
