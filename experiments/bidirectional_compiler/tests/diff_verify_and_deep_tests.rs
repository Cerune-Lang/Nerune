//! Integration & verification tests for:
//!   1. Arbitrary-depth (L = 3, 4) nested-ReLU & multi-output (m = 3) Cerune HIR <-> DeepReLUMLP
//!      <-> NEIR v2 (`cpwl_deep_dag`) <-> Deep Source Reconstruction bidirectional compilation
//!   2. Continuous-domain Differential Translation Validation (`NaiveIndependentIbp` vs
//!      `CoupledDiffIbp` vs `DifferentialZonotope` + BnB + Margin-Certified Top-1 + Counterexamples)
//!   3. Theorem T8 `f64` outward-rounding dead-chain margin rejecting Audit Finding #1 / CE3
//!   4. Local Parameter Identifiability & Hidden-Symmetry Witness (`OPEN-5`, Grigsby et al. 2023)
//!   5. `nerune-neir` CLI end-to-end (`compile-deep`, `diff-verify`, `identifiability`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use nerune_bidir_exp::deep_model::{
    DeepDenseLayer, DeepReLUMLP, certify_deep_dead_chain, certify_deep_dead_chain_t8_margin,
    compile_arbitrary_depth_hir_to_deep_mlp, compile_multi_output_hir_to_deep_mlp,
    reconstruct_deep_cerune_source,
};
use nerune_bidir_exp::diagnostics::FailureCategory;
use nerune_bidir_exp::diff_verify::{
    DiffVerifyMode, DiffVerifyStatus, verify_differential_equivalence,
    verify_differential_equivalence_hypercube,
};
use nerune_bidir_exp::identifiability::{
    are_layer0_perm_scale_equivalent, audit_local_identifiability,
    construct_hidden_symmetry_witness_pair,
};
use nerune_bidir_exp::neir_v2::NeirV2Document;
use nerune_bidir_exp::nerune_lib_bridge::{
    verify_deep_model_on_nerune_library_four_routes,
    verify_deep_vec_model_on_nerune_library_four_routes,
};
use nerune_bidir_exp::verify::{
    eval_cerune_source_via_hir_executor, make_eval_grid_2d, make_ood_shell_grid_2d,
};

#[test]
fn test_arbitrary_depth_l3_l4_bidirectional_roundtrip_and_continuous_diff_verify() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src_l3 = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn nested_l3(x0: f64, x1: f64) -> f64 {
    h0: f64 = relu(x0 - 0.15);
    h1: f64 = relu((-x1) + 0.25);
    g0: f64 = relu(0.50 + 0.80 * h0 - 0.60 * h1 + 0.20 * x0);
    g1: f64 = relu(h0 - 0.30);
    k0: f64 = relu(0.40 - 1.10 * g0 + 0.90 * g1 + 0.35 * h1);
    return 0.10 + 0.25 * x1 + 0.40 * h0 - 0.30 * g0 + 1.25 * k0;
}
"#;

    let hir = cerune_lang::compile_to_ir(src_l3).expect("compile L3 Cerune src");
    let mlp_l3 = compile_arbitrary_depth_hir_to_deep_mlp(&hir, "nested_l3", 4)
        .expect("L3 analytic lowering");
    assert_eq!(mlp_l3.hidden_depth(), 3);
    assert_eq!(mlp_l3.output_dim(), 1);

    // 1. Finite ID & OOD check against real Cerune HIR executor
    for pts in [make_eval_grid_2d(7, 1.0), make_ood_shell_grid_2d(7, 1.0, 2.0)] {
        let hir_vals = eval_cerune_source_via_hir_executor(src_l3, "nested_l3", &pts)
            .expect("ir_executor L3");
        let mut max_d = 0.0_f64;
        for (x, &yh) in pts.iter().zip(&hir_vals) {
            max_d = max_d.max((yh - mlp_l3.forward_one(x)).abs());
        }
        assert!(max_d <= 1.0e-12, "L3 HIR vs DeepReLUMLP diff = {max_d}");
    }

    // 2. Real Nerune Library 4-route verification (IR / MIR / SSA / VM byte-identical)
    let rep4 = verify_deep_model_on_nerune_library_four_routes(
        &crate_dir,
        &mlp_l3,
        &make_eval_grid_2d(5, 1.0),
        1.0e-12,
    )
    .expect("L3 4-route Nerune Library");
    assert!(rep4.passed && rep4.routes_byte_identical);

    // 3. Roundtrip through NEIR v2 (`cpwl_deep_dag`) + Deep Source Reconstruction + Re-compile
    let neir_v2 = NeirV2Document::from_deep_relu_mlp(&mlp_l3, "nested_l3", 1.0, None)
        .expect("L3 -> NEIR v2");
    let (neir_parsed, vrep) =
        NeirV2Document::from_neir_text(&neir_v2.to_neir_text().unwrap()).expect("parse NEIR v2");
    assert!(vrep.valid);
    let mlp_from_neir = neir_parsed.to_deep_relu_mlp().expect("NEIR v2 -> DeepReLUMLP");

    let recon = reconstruct_deep_cerune_source(&mlp_from_neir, "nested_l3", 1.0, true);
    assert_eq!(recon.hidden_depth, 3);
    let recon_hir =
        cerune_lang::compile_to_ir(&recon.cerune_source).expect("re-compile reconstructed L3 src");
    let mlp_roundtrip = compile_arbitrary_depth_hir_to_deep_mlp(&recon_hir, "nested_l3", 4)
        .expect("re-lower reconstructed L3 src");

    // 4. CONTINUOUS-DOMAIN Differential Zonotope Equivalence Verification across ALL [-1, 1]^2!
    let dv_same = verify_differential_equivalence_hypercube(
        &mlp_l3,
        &mlp_from_neir,
        1.0,
        1.0e-12,
        DiffVerifyMode::DifferentialZonotope,
        16,
    )
    .expect("diff-verify identical");
    assert_eq!(dv_same.status, DiffVerifyStatus::VerifiedEquivalent);
    assert_eq!(dv_same.max_diff_upper_bound, 0.0);
    assert_eq!(dv_same.boxes_evaluated, 1);

    // Different internal widths after T8 dead-pruning + R_+^* canonicalization + re-lowering!
    // With Scale-Invariant Symbol Matching (SISM), Differential Zonotope certifies equivalence
    // across the ENTIRE continuous hypercube [-1, 1]^2 (including across ReLU creases!) in 1 box!
    let dv_rt = verify_differential_equivalence_hypercube(
        &mlp_l3,
        &mlp_roundtrip,
        1.0,
        1.0e-10,
        DiffVerifyMode::DifferentialZonotope,
        16,
    )
    .expect("diff-verify L3 roundtrip full hypercube");
    assert_eq!(
        dv_rt.status,
        DiffVerifyStatus::VerifiedEquivalent,
        "L3 roundtrip failed continuous verification: {dv_rt:?}"
    );
    assert!(dv_rt.max_diff_upper_bound <= 1.0e-10);

    // 5. Depth L = 4 nested ReLU succeeds with max_depth=4 and rejects with max_depth=3
    let src_l4 = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn nested_l4(x0: f64) -> f64 {
    a: f64 = relu(x0 + 0.5);
    b: f64 = relu(0.7 - a);
    c: f64 = relu(0.4 - b + 0.3 * a);
    d: f64 = relu(0.2 + c - 0.5 * b);
    return 1.5 * d - 0.2 * x0;
}
"#;
    let hir4 = cerune_lang::compile_to_ir(src_l4).expect("compile L4");
    let err_cap = compile_arbitrary_depth_hir_to_deep_mlp(&hir4, "nested_l4", 3)
        .expect_err("max_depth=3 must reject L4");
    assert_eq!(err_cap.category, FailureCategory::IrRepresentationLimit);

    let mlp_l4 =
        compile_arbitrary_depth_hir_to_deep_mlp(&hir4, "nested_l4", 4).expect("compile L4 ok");
    assert_eq!(mlp_l4.hidden_depth(), 4);
    let pts1d: Vec<Vec<f64>> = (-10..=10).map(|i| vec![(i as f64) * 0.15]).collect();
    let hir4_vals = eval_cerune_source_via_hir_executor(src_l4, "nested_l4", &pts1d).unwrap();
    for (x, &yh) in pts1d.iter().zip(&hir4_vals) {
        assert!((yh - mlp_l4.forward_one(x)).abs() <= 1.0e-12);
    }
}

#[test]
fn test_multi_output_deep_compiler_four_routes_and_margin_certified_top1() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn cls_y0(x0: f64, x1: f64) -> f64 {
    h: f64 = relu(x0 - 0.10);
    return 2.50 + 1.20 * x0 + 0.80 * relu(h - 0.10);
}
fn cls_y1(x0: f64, x1: f64) -> f64 {
    h: f64 = relu(x1 - 0.20);
    return -0.50 + 0.60 * x1 - 0.40 * relu(h + 0.10);
}
fn cls_y2(x0: f64, x1: f64) -> f64 {
    return -1.20 - 0.50 * x0 + 0.30 * relu((-x0) - 0.20);
}
"#;
    let hir = cerune_lang::compile_to_ir(src).expect("compile multi-output src");
    let mlp_a = compile_multi_output_hir_to_deep_mlp(&hir, &["cls_y0", "cls_y1", "cls_y2"], 4)
        .expect("multi-output L2 lowering");
    assert_eq!(mlp_a.output_dim(), 3);
    assert_eq!(mlp_a.hidden_depth(), 2);

    // 1. Verify multi-output DeepReLUMLP on REAL Nerune Library across ALL 4 Cerune routes!
    let pts = make_eval_grid_2d(5, 1.0);
    let rep4 = verify_deep_vec_model_on_nerune_library_four_routes(&crate_dir, &mlp_a, &pts, 1.0e-12)
        .expect("multi-output 4-route Nerune Library");
    assert!(rep4.passed && rep4.routes_byte_identical);

    // 2. Reconstruct multi-output Cerune Source & re-compile back into DeepReLUMLP
    let recon = reconstruct_deep_cerune_source(&mlp_a, "cls", 1.0, true);
    assert_eq!(recon.output_dim, 3);
    assert_eq!(recon.output_fn_names, vec!["cls_y0", "cls_y1", "cls_y2"]);
    let recon_hir = cerune_lang::compile_to_ir(&recon.cerune_source).expect("compile recon multi");
    let fn_refs: Vec<&str> = recon.output_fn_names.iter().map(String::as_str).collect();
    let mlp_rt = compile_multi_output_hir_to_deep_mlp(&recon_hir, &fn_refs, 4)
        .expect("re-lower multi-output");
    for x in &pts {
        let va = mlp_a.forward_vec(x);
        let vb = mlp_rt.forward_vec(x);
        for o in 0..3 {
            assert!((va[o] - vb[o]).abs() <= 1.0e-12);
        }
    }

    // 3. Perturb weights slightly (+1e-3) -> Verify VeryDiff-style Margin-Certified Top-1 Equivalence!
    let mut mlp_perturbed = mlp_a.clone();
    for w in &mut mlp_perturbed.layers.last_mut().unwrap().weight {
        *w += 1.0e-3;
    }
    // On region [0.2, 1.0] x [-0.5, 0.5], class 0 dominates with large margin > 2.0
    let dv_top1 = verify_differential_equivalence(
        &mlp_a,
        &mlp_perturbed,
        &[0.2, -0.5],
        &[1.0, 0.5],
        0.05,
        DiffVerifyMode::DifferentialZonotope,
        64,
    )
    .expect("diff-verify margin Top-1");
    assert_eq!(dv_top1.status, DiffVerifyStatus::VerifiedEquivalent);
    assert!(dv_top1.top1_equivalence_certified, "Expected Top-1 equivalence certified: {dv_top1:?}");
    assert_eq!(dv_top1.certified_top1_class, Some(0));
    assert!(dv_top1.min_certified_margin_a.unwrap() > 2.0 * dv_top1.max_diff_upper_bound);

    // 4. Large perturbation (+1.5 on output bias 1) -> Refuted with concrete counterexample witness!
    let mut mlp_broken = mlp_a.clone();
    mlp_broken.layers.last_mut().unwrap().bias[1] += 1.5;
    let dv_fail = verify_differential_equivalence(
        &mlp_a,
        &mlp_broken,
        &[0.2, -0.5],
        &[1.0, 0.5],
        0.05,
        DiffVerifyMode::DifferentialZonotope,
        64,
    )
    .expect("diff-verify refutation");
    assert_eq!(dv_fail.status, DiffVerifyStatus::RefutedWithCounterexample);
    let ce = dv_fail.counterexample.expect("must return concrete witness");
    assert!(ce.max_abs_diff > 1.49);
}

#[test]
fn test_diff_verify_modes_wrapping_explosion_vs_exact_cancellation() {
    // Compare NaiveIndependentIbp vs CoupledDiffIbp vs DifferentialZonotope
    // on two IDENTICAL 2-layer models and on a localized dead-lane patch!
    let src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn f(x0: f64, x1: f64) -> f64 {
    h0: f64 = relu(2.0 * x0 - 0.1);
    h1: f64 = relu(-1.5 * x1 + 0.2);
    return 1.2 * relu(h0 - h1 + 0.3) - 0.9 * relu(h1 - 0.2);
}
"#;
    let hir = cerune_lang::compile_to_ir(src).unwrap();
    let model = compile_arbitrary_depth_hir_to_deep_mlp(&hir, "f", 4).unwrap();

    // 1. Naive independent IBP suffers massive wrapping explosion even when A == B!
    let rep_naive = verify_differential_equivalence_hypercube(
        &model,
        &model,
        1.0,
        1.0e-9,
        DiffVerifyMode::NaiveIndependentIbp,
        1,
    )
    .unwrap();
    assert_eq!(rep_naive.status, DiffVerifyStatus::InconclusiveWithinBudget);
    assert!(
        rep_naive.max_diff_upper_bound > 2.0,
        "Expected naive IBP wrapping explosion > 2.0, got {}",
        rep_naive.max_diff_upper_bound
    );

    // 2. Coupled Differential IBP (ReluDiff-style) cancels identical networks to EXACT 0.0 in 1 box!
    let rep_diff_ibp = verify_differential_equivalence_hypercube(
        &model,
        &model,
        1.0,
        1.0e-9,
        DiffVerifyMode::CoupledDiffIbp,
        1,
    )
    .unwrap();
    assert_eq!(rep_diff_ibp.status, DiffVerifyStatus::VerifiedEquivalent);
    assert_eq!(rep_diff_ibp.max_diff_upper_bound, 0.0);

    // 3. Coupled Differential Zonotope (VeryDiff-style) also cancels to EXACT 0.0 in 1 box!
    let rep_zono = verify_differential_equivalence_hypercube(
        &model,
        &model,
        1.0,
        1.0e-9,
        DiffVerifyMode::DifferentialZonotope,
        1,
    )
    .unwrap();
    assert_eq!(rep_zono.status, DiffVerifyStatus::VerifiedEquivalent);
    assert_eq!(rep_zono.max_diff_upper_bound, 0.0);
}

#[test]
fn test_t8_margin_rejects_ce3_ieee754_rounding_counterexample() {
    // Audit Finding #1 / Lean CE3 IEEE-754 rounding counterexample (bias-first ordering):
    // w = [5e-17, 5e-17, 1.0], b = -1.0, R = 1.0
    // Because the half-ULP below 1.0 is 2^-54 ~= 5.55e-17, `-1.0 + 5e-17 == -1.0` in binary64!
    // Bias-first left-fold computes: ((-1.0 + 5e-17) + 5e-17) + 1.0 == 0.0 <= 0.0 (falsely dead!),
    // YET in exact real arithmetic (or reordered dot product), `w . [1,1,1] + b = +1e-16 > 0`!
    let ce3_model = DeepReLUMLP {
        d_in: 3,
        layers: vec![
            DeepDenseLayer {
                in_dim: 3,
                out_dim: 1,
                weight: vec![5.0e-17, 5.0e-17, 1.0],
                bias: vec![-1.0],
                is_relu: true,
            },
            DeepDenseLayer {
                in_dim: 1,
                out_dim: 1,
                weight: vec![0.0],
                bias: vec![0.0],
                is_relu: false,
            },
        ],
    };
    let naive_cert = certify_deep_dead_chain(&ce3_model, &[0], 1.0);
    let t8_cert = certify_deep_dead_chain_t8_margin(&ce3_model, &[0], 1.0);

    // Naive check falsely claims certified dead; Theorem T8 margin rejects it!
    assert!(naive_cert.certified, "CE3 should trigger naive false certification");
    assert!(
        !t8_cert.certified_t8_f64,
        "Theorem T8 margin MUST reject CE3 counterexample: {t8_cert:?}"
    );
    assert!(t8_cert.safety_margins_delta[0] > 0.0);
}

#[test]
fn test_open5_hidden_symmetry_witness_and_identifiability_audit() {
    // 1. Construct 2-hidden-layer Hidden-Symmetry Witness Pair (Grigsby et al., ICML 2023)
    let (net_a, net_b) = construct_hidden_symmetry_witness_pair();

    // Layer-0 hyperplanes are NOT related by permutation or positive rescaling (x=-1 vs x=+3)
    assert!(
        !are_layer0_perm_scale_equivalent(&net_a, &net_b, 1.0e-6),
        "Hidden-symmetry witnesses must NOT be Layer-0 perm/scale equivalent"
    );

    // YET Differential Zonotope + BnB certifies EXACT continuous functional equivalence on [-4, 4]!
    let dv = verify_differential_equivalence_hypercube(
        &net_a,
        &net_b,
        4.0,
        1.0e-11,
        DiffVerifyMode::DifferentialZonotope,
        64,
    )
    .expect("hidden symmetry continuous equivalence");
    assert_eq!(
        dv.status,
        DiffVerifyStatus::VerifiedEquivalent,
        "Hidden-symmetry pair must certify functionally identical across [-4, 4]: {dv:?}"
    );
    assert!(dv.max_diff_upper_bound <= 1.0e-11);

    // 2. Local Identifiability Audit (Bona-Pellissier et al., NeurIPS 2022 / Grigsby et al., ICML 2023):
    //    `net_a` has 13 params, 4 trivial scaling DOF -> expected max identifiable dim = 9.
    //    Because both L1 neurons are always-on (`a0+2 >= 2`, `a1+2 >= 2`), L1 collapses into
    //    a linear layer and only 2 linear regions (x < -1 and x > -1) exist -> exact parameter
    //    Jacobian rank is 4 (matching NumPy SVD), exposing a 5-dim hidden-symmetry deficit!
    let id_hid = audit_local_identifiability(&net_a, 4.0, 64, 1.0e-9);
    assert_eq!(id_hid.total_params, 13);
    assert_eq!(id_hid.trivial_scaling_dof, 4);
    assert_eq!(id_hid.expected_max_identifiable_dim, 9);
    assert_eq!(id_hid.dead_units_on_batch, 0);
    assert_eq!(id_hid.batch_functional_dim, 4);
    assert_eq!(id_hid.hidden_symmetry_deficit, 5);
    assert!(!id_hid.locally_identifiable_modulo_trivial);

    // Contrast: a generic 1-hidden-layer ReLU MLP with 2 distinct interior hinges in 2D
    // (`2 -> 2 -> 1`, 9 params, 2 scaling DOF -> expected max = 7) achieves full rank 7 (deficit = 0)!
    let generic_identifiable = DeepReLUMLP {
        d_in: 2,
        layers: vec![
            DeepDenseLayer {
                in_dim: 2,
                out_dim: 2,
                weight: vec![1.0, 0.3, -0.4, 1.0],
                bias: vec![-0.1, 0.2],
                is_relu: true,
            },
            DeepDenseLayer {
                in_dim: 2,
                out_dim: 1,
                weight: vec![1.3, -0.9],
                bias: vec![0.25],
                is_relu: false,
            },
        ],
    };
    let id_gen = audit_local_identifiability(&generic_identifiable, 1.0, 96, 1.0e-9);
    assert_eq!(id_gen.total_params, 9);
    assert_eq!(id_gen.expected_max_identifiable_dim, 7);
    assert_eq!(id_gen.batch_functional_dim, 7);
    assert_eq!(id_gen.hidden_symmetry_deficit, 0);
    assert!(id_gen.locally_identifiable_modulo_trivial);
}

#[test]
fn test_nerune_neir_cli_compile_deep_diff_verify_and_identifiability() {
    let bin = env!("CARGO_BIN_EXE_nerune-neir");
    let tmp = std::env::temp_dir().join(format!("nerune_deep_cli_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let src_path = tmp.join("deep3.ceru");
    let neir_a = tmp.join("deep3_a.neir");
    let recon_src = tmp.join("deep3_recon.ceru");
    let neir_b = tmp.join("deep3_b.neir");
    fs::write(
        &src_path,
        r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn f(x0: f64) -> f64 {
    a: f64 = relu(x0 - 0.2);
    b: f64 = relu(0.8 - a);
    c: f64 = relu(b - 0.1);
    return 0.5 + 1.2 * c;
}
"#,
    )
    .unwrap();

    // 1. compile-deep -> NEIR v2 + reconstructed source
    let out1 = Command::new(bin)
        .args([
            "compile-deep",
            "--input",
            src_path.to_str().unwrap(),
            "--fn",
            "f",
            "--max-depth",
            "4",
            "--radius",
            "1.0",
            "--out-neir",
            neir_a.to_str().unwrap(),
            "--out-source",
            recon_src.to_str().unwrap(),
        ])
        .output()
        .expect("run compile-deep");
    assert!(out1.status.success(), "compile-deep failed: {}", String::from_utf8_lossy(&out1.stderr));

    // 2. re-compile reconstructed source -> second NEIR v2
    let out2 = Command::new(bin)
        .args([
            "compile-deep",
            "--input",
            recon_src.to_str().unwrap(),
            "--fn",
            "f",
            "--max-depth",
            "4",
            "--radius",
            "1.0",
            "--out-neir",
            neir_b.to_str().unwrap(),
        ])
        .output()
        .expect("run compile-deep on recon");
    assert!(out2.status.success(), "compile-deep recon failed: {}", String::from_utf8_lossy(&out2.stderr));

    // 3. diff-verify on the two NEIR v2 files (continuous-domain Differential Zonotope!)
    let out3 = Command::new(bin)
        .args([
            "diff-verify",
            "--lhs",
            neir_a.to_str().unwrap(),
            "--rhs",
            neir_b.to_str().unwrap(),
            "--radius",
            "1.0",
            "--eps",
            "1e-9",
            "--mode",
            "zonotope",
            "--max-boxes",
            "256",
        ])
        .output()
        .expect("run diff-verify");
    assert!(
        out3.status.success(),
        "diff-verify failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out3.stdout),
        String::from_utf8_lossy(&out3.stderr)
    );
    let stdout3 = String::from_utf8_lossy(&out3.stdout);
    assert!(stdout3.contains("verified_equivalent"));

    // 4. identifiability audit via CLI
    let out4 = Command::new(bin)
        .args(["identifiability", neir_a.to_str().unwrap(), "--radius", "1.0"])
        .output()
        .expect("run identifiability");
    assert!(out4.status.success(), "identifiability failed: {}", String::from_utf8_lossy(&out4.stderr));
    let stdout4 = String::from_utf8_lossy(&out4.stdout);
    assert!(stdout4.contains("batch_functional_dim"));

    let _ = fs::remove_dir_all(&tmp);
}
