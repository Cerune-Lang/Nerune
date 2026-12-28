//! Integration & regression tests for Nerune's minimal bidirectional compiler harness.

use std::fs;
use std::path::PathBuf;

use nerune_bidir_exp::deep_model::{
    apply_deep_dead_chain_patch, certify_deep_dead_chain, compile_nested_relu_hir_to_deep_mlp,
    evaluate_deep_hinge_eib,
};
use nerune_bidir_exp::diagnostics::FailureCategory;
use nerune_bidir_exp::hir_to_ir::compile_hir_to_semantic_ir;
use nerune_bidir_exp::ir_to_nn::{SingleLayerReLUBackendConfig, lower_ir_to_relu_mlp};
use nerune_bidir_exp::ir_to_source::{SourceEmissionGranularity, reconstruct_cerune_source};
use nerune_bidir_exp::model::ExportedPythonModelFixture;
use nerune_bidir_exp::neir::CERUNE_PINNED_REV;
use nerune_bidir_exp::nerune_lib_bridge::{
    run_cerune_file_four_routes, train_nerune_deep_3layer_model_in_cerune,
    train_nerune_library_model_in_cerune, train_nerune_smooth_gelu_mlp_in_cerune,
    verify_deep_model_on_nerune_library_four_routes, verify_model_on_nerune_library_four_routes,
    verify_smooth_model_on_nerune_library_four_routes,
};
use nerune_bidir_exp::nn_to_ir::extract_ir_from_relu_mlp;
use nerune_bidir_exp::partial_patch::{PartialStrategy, apply_partial_patch, diff_semantic_ir};
use nerune_bidir_exp::smooth_model::{
    SmoothActivation, SmoothMLP, apply_smooth_quasi_dead_patch, evaluate_smooth_hinge_eib,
};
use nerune_bidir_exp::verify::{
    compare_three_way, eval_cerune_source_via_hir_executor, evaluate_prefrozen_eib,
    make_eval_grid_2d, make_ood_shell_grid_2d,
};

#[test]
fn observation_revision_matches_the_cerune_dependency() {
    let source = format!(
        "git+https://github.com/Cerune-Lang/Cerune.git?rev={CERUNE_PINNED_REV}#{CERUNE_PINNED_REV}"
    );
    assert!(include_str!("../Cargo.lock").contains(&source));
}

#[test]
fn test_full_bidirectional_roundtrip_and_partial_patches() {
    let src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn f(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.25 + 0.30 * x0;
    acc = acc + 1.50 * relu(x0 - 0.20);
    acc = acc - 1.20 * relu((-x0) - 0.30);
    acc = acc + 1.00 * relu(x1 - 0.15);
    return acc;
}
"#;
    let edited_src = src.replace("1.50 * relu(x0 - 0.20)", "3.00 * relu(x0 - 0.20)");

    let hir = cerune_lang::compile_to_ir(src).expect("compile src");
    let ir = compile_hir_to_semantic_ir(&hir, "f", 1.0).expect("hir->ir");
    let cfg = SingleLayerReLUBackendConfig {
        max_hidden_units: 16,
        reserved_dead_lanes: 2,
        dead_lane_bias: -50.0,
    };
    let (mlp, rep) = lower_ir_to_relu_mlp(&ir, &cfg).expect("ir->nn");
    assert_eq!(rep.required_hidden_units, 7); // 2 affine + 3 hinges + 2 dead

    let pts_id = make_eval_grid_2d(9, 1.0);
    let pts_ood = make_ood_shell_grid_2d(9, 1.0, 2.0);
    let tw_id = compare_three_way(src, "f", &ir, &mlp, &pts_id, 1.0e-12).expect("3way ID");
    let tw_ood = compare_three_way(src, "f", &ir, &mlp, &pts_ood, 1.0e-12).expect("3way OOD");
    assert!(tw_id.passed);
    assert!(tw_ood.passed);

    // Reverse extraction & Cerune source reconstruction
    let ext_ir = extract_ir_from_relu_mlp(&mlp, "f", Some(vec!["x0".into(), "x1".into()]), 1.0, 1.0e-7);
    assert_eq!(ext_ir.planes.len(), 3);
    assert_eq!(ext_ir.math_dead_indices.len(), 2);
    let recon = reconstruct_cerune_source(&ext_ir, SourceEmissionGranularity::Bundles);
    let tw_recon = compare_three_way(&recon, "f", &ext_ir, &mlp, &pts_id, 1.0e-11).expect("recon");
    assert!(tw_recon.passed);

    // Source edit -> diff -> DirectBundlePatch & CertifiedDeadAlloc -> Pre-frozen (E,I,B)
    let ed_hir = cerune_lang::compile_to_ir(&edited_src).expect("compile edited");
    let ed_ir = compile_hir_to_semantic_ir(&ed_hir, "f", 1.0).expect("ed hir->ir");
    let diff = diff_semantic_ir(&ext_ir, &ed_ir);

    for strat in [PartialStrategy::DirectBundlePatch, PartialStrategy::CertifiedDeadAlloc] {
        let m_ed = apply_partial_patch(&mlp, &ext_ir, &diff, strat).expect("partial patch");
        let id_rep = evaluate_prefrozen_eib("ID", &mlp, &m_ed, &ext_ir, &ed_ir, &diff, &pts_id, 0.04, 1.0e-10);
        let ood_rep = evaluate_prefrozen_eib("OOD", &mlp, &m_ed, &ext_ir, &ed_ir, &diff, &pts_ood, 0.04, 1.0e-10);
        assert!(id_rep.passed);
        assert!(ood_rep.passed);
        assert_eq!(id_rep.mae_i.value, 0.0);
        assert_eq!(ood_rep.mae_i.value, 0.0);
    }
}

#[test]
fn test_python_trained_hinge_reverse_and_curved_refusal() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let pts_id = make_eval_grid_2d(9, 1.0);

    // 1. Python-trained hinge model reconstructs & partial-patches cleanly
    let raw_h = fs::read_to_string(root.join("python_trained_hinge_2d.json")).unwrap();
    let m_h = serde_json::from_str::<ExportedPythonModelFixture>(&raw_h)
        .unwrap()
        .into_model();
    let ir_h = extract_ir_from_relu_mlp(&m_h, "th", Some(vec!["x0".into(), "x1".into()]), 1.0, 1.0e-7);
    let src_h = reconstruct_cerune_source(&ir_h, SourceEmissionGranularity::ExactPlanes);
    let chk_h = compare_three_way(&src_h, "th", &ir_h, &m_h, &pts_id, 1.0e-6).unwrap();
    assert!(chk_h.passed);

    // 2. Python-trained curved model: algebraic recon passes, unaligned direct patch REFUSES!
    let raw_c = fs::read_to_string(root.join("python_trained_curved_2d.json")).unwrap();
    let m_c = serde_json::from_str::<ExportedPythonModelFixture>(&raw_c)
        .unwrap()
        .into_model();
    let ir_c = extract_ir_from_relu_mlp(&m_c, "tc", Some(vec!["x0".into(), "x1".into()]), 1.0, 1.0e-7);
    let src_c = reconstruct_cerune_source(&ir_c, SourceEmissionGranularity::ExactPlanes);
    let chk_c = compare_three_way(&src_c, "tc", &ir_c, &m_c, &pts_id, 1.0e-6).unwrap();
    assert!(chk_c.passed);

    let ed_src_c = src_c.replace(
        "    return acc;\n",
        "    acc = acc + (1.0) * relu(x0 + (-0.15));\n    return acc;\n",
    );
    let ed_hir_c = cerune_lang::compile_to_ir(&ed_src_c).unwrap();
    let ed_ir_c = compile_hir_to_semantic_ir(&ed_hir_c, "tc", 1.0).unwrap();
    let diff_c = diff_semantic_ir(&ir_c, &ed_ir_c);
    let err = apply_partial_patch(&m_c, &ir_c, &diff_c, PartialStrategy::DirectBundlePatch)
        .expect_err("DirectBundlePatch must explicitly refuse unaligned new hinge");
    assert_eq!(err.category, FailureCategory::LoweringFailure);
}

#[test]
fn test_explicit_failure_taxonomy_rejections() {
    // Nonlinear product -> IrRepresentationLimit
    let hir_prod = cerune_lang::compile_to_ir("fn p(x0: f64, x1: f64) -> f64 { return x0 * x1; }\n").unwrap();
    let err_prod = compile_hir_to_semantic_ir(&hir_prod, "p", 1.0).unwrap_err();
    assert_eq!(err_prod.category, FailureCategory::IrRepresentationLimit);

    // Discontinuous step -> MathematicalInexpressibility
    let hir_step = cerune_lang::compile_to_ir("fn s(x0: f64) -> f64 { if x0 > 0.0 { return 1.0; } return 0.0; }\n").unwrap();
    let err_step = compile_hir_to_semantic_ir(&hir_step, "s", 1.0).unwrap_err();
    assert_eq!(err_step.category, FailureCategory::MathematicalInexpressibility);

    // Loop -> SourceExpressivenessOrUnsupportedConstruct
    let hir_loop = cerune_lang::compile_to_ir("fn lp(x0: f64) -> f64 { mut i: i64 = 0; while i < 2 { i = i + 1; } return x0; }\n").unwrap();
    let err_loop = compile_hir_to_semantic_ir(&hir_loop, "lp", 1.0).unwrap_err();
    assert_eq!(err_loop.category, FailureCategory::SourceExpressivenessOrUnsupportedConstruct);

    // Nested ReLU -> IrRepresentationLimit
    let hir_nest = cerune_lang::compile_to_ir(
        "fn relu(z: f64) -> f64 { if z > 0.0 { return z; } return 0.0; }\nfn n(x0: f64) -> f64 { return relu(relu(x0)); }\n",
    ).unwrap();
    let err_nest = compile_hir_to_semantic_ir(&hir_nest, "n", 1.0).unwrap_err();
    assert_eq!(err_nest.category, FailureCategory::IrRepresentationLimit);

    // Backend capacity limit
    let hir_cap = cerune_lang::compile_to_ir(
        "fn relu(z: f64) -> f64 { if z > 0.0 { return z; } return 0.0; }\nfn t(x0: f64, x1: f64) -> f64 { return relu(x0 - 0.1) + relu(-x0 - 0.1) + relu(x1 - 0.1); }\n",
    ).unwrap();
    let ir_cap = compile_hir_to_semantic_ir(&hir_cap, "t", 1.0).unwrap();
    let err_cap = lower_ir_to_relu_mlp(
        &ir_cap,
        &SingleLayerReLUBackendConfig {
            max_hidden_units: 2,
            reserved_dead_lanes: 0,
            dead_lane_bias: -50.0,
        },
    )
    .unwrap_err();
    assert_eq!(err_cap.category, FailureCategory::BackendCapacityLimit);

    // Sequential inline `if` continuous hinges succeed, whereas nested hinge inside `if` fails
    let src_if = r#"
fn two_if(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.1;
    if x0 - 0.2 > 0.0 { acc = acc + 1.5 * (x0 - 0.2); }
    if x1 - 0.1 > 0.0 { acc = acc - 0.8 * (x1 - 0.1); }
    return acc;
}
"#;
    let hir_if = cerune_lang::compile_to_ir(src_if).unwrap();
    let ir_if = compile_hir_to_semantic_ir(&hir_if, "two_if", 1.0).unwrap();
    let (mlp_if, _) =
        lower_ir_to_relu_mlp(&ir_if, &SingleLayerReLUBackendConfig::default()).unwrap();
    let cmp_if =
        compare_three_way(src_if, "two_if", &ir_if, &mlp_if, &make_eval_grid_2d(5, 1.0), 1.0e-9)
            .unwrap();
    assert!(cmp_if.passed);

    // Empty edit region (n_e == 0) must NEVER vacuous-pass
    let src_e0 = "fn relu(z: f64) -> f64 { if z > 0.0 { return z; } return 0.0; }\nfn f(x0: f64, x1: f64) -> f64 { return relu(x0 - 0.1); }\n";
    let src_e1 = "fn relu(z: f64) -> f64 { if z > 0.0 { return z; } return 0.0; }\nfn f(x0: f64, x1: f64) -> f64 { return relu(x0 - 0.1) + relu(x0 - 5.0); }\n";
    let h0 = cerune_lang::compile_to_ir(src_e0).unwrap();
    let ir0 = compile_hir_to_semantic_ir(&h0, "f", 1.0).unwrap();
    let (m0, _) = lower_ir_to_relu_mlp(
        &ir0,
        &SingleLayerReLUBackendConfig {
            max_hidden_units: 16,
            reserved_dead_lanes: 1,
            dead_lane_bias: -50.0,
        },
    )
    .unwrap();
    let ext0 = extract_ir_from_relu_mlp(&m0, "f", None, 1.0, 0.0);
    let h1 = cerune_lang::compile_to_ir(src_e1).unwrap();
    let ir1 = compile_hir_to_semantic_ir(&h1, "f", 1.0).unwrap();
    let diff = diff_semantic_ir(&ext0, &ir1);
    let m1 = apply_partial_patch(&m0, &ext0, &diff, PartialStrategy::CertifiedDeadAlloc).unwrap();
    let eib = evaluate_prefrozen_eib(
        "ID",
        &m0,
        &m1,
        &ext0,
        &ir1,
        &diff,
        &make_eval_grid_2d(5, 1.0),
        0.04,
        1.0e-6,
    );
    assert_eq!(eib.n_e, 0);
    assert!(!eib.passed);
}

#[test]
fn test_compiled_and_patched_models_on_nerune_library_four_routes() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let pts_id = make_eval_grid_2d(5, 1.0);
    let pts_ood = make_ood_shell_grid_2d(5, 1.0, 2.0);

    // 1. Compile Cerune Source -> HIR -> Semantic IR -> ReLUMLP -> run on REAL Nerune Library (src/nn/mlp.ceru)
    //    across all 4 Cerune execution routes (IR / MIR / SSA / VM)
    let src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn f(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.25 + 0.30 * x0;
    acc = acc + 1.50 * relu(x0 - 0.20);
    acc = acc - 1.20 * relu((-x0) - 0.30);
    acc = acc + 1.00 * relu(x1 - 0.15);
    return acc;
}
"#;
    let hir = cerune_lang::compile_to_ir(src).expect("compile src");
    let ir = compile_hir_to_semantic_ir(&hir, "f", 1.0).expect("hir->ir");
    let cfg = SingleLayerReLUBackendConfig {
        max_hidden_units: 16,
        reserved_dead_lanes: 2,
        dead_lane_bias: -50.0,
    };
    let (mlp, _) = lower_ir_to_relu_mlp(&ir, &cfg).expect("ir->nn");

    let rep_id = verify_model_on_nerune_library_four_routes(&crate_dir, &mlp, &pts_id, 1.0e-12)
        .expect("nerune lib 4-route ID");
    assert!(rep_id.passed, "compiled model ID failed: {rep_id:?}");
    assert!(rep_id.model_validated_in_cerune);
    assert!(rep_id.routes_byte_identical);

    let rep_ood = verify_model_on_nerune_library_four_routes(&crate_dir, &mlp, &pts_ood, 1.0e-12)
        .expect("nerune lib 4-route OOD");
    assert!(rep_ood.passed, "compiled model OOD failed: {rep_ood:?}");

    // 2. Partial patch (DirectBundlePatch + CertifiedDeadAlloc) executed on real Nerune Library (4 routes)
    let ext_ir = extract_ir_from_relu_mlp(&mlp, "f", None, 1.0, 0.0);
    let edited_src = src.replace("1.50 * relu(x0 - 0.20)", "3.00 * relu(x0 - 0.20)");
    let ed_hir = cerune_lang::compile_to_ir(&edited_src).expect("compile edited");
    let ed_ir = compile_hir_to_semantic_ir(&ed_hir, "f", 1.0).expect("edited hir->ir");
    let diff = diff_semantic_ir(&ext_ir, &ed_ir);

    for strat in [
        PartialStrategy::DirectBundlePatch,
        PartialStrategy::CertifiedDeadAlloc,
    ] {
        let patched = apply_partial_patch(&mlp, &ext_ir, &diff, strat).expect("partial patch");
        let rep_p =
            verify_model_on_nerune_library_four_routes(&crate_dir, &patched, &pts_id, 1.0e-12)
                .expect("patched 4-route");
        assert!(rep_p.passed, "patched ({strat:?}) failed on Nerune Library: {rep_p:?}");
    }

    // 3. Real Python-trained 12-unit ReLU MLP executed on real Nerune Library across all 4 routes
    let hinge_path = crate_dir.join("fixtures").join("python_trained_hinge_2d.json");
    let hinge_fix: ExportedPythonModelFixture =
        serde_json::from_str(&fs::read_to_string(&hinge_path).unwrap()).unwrap();
    let trained_mlp = hinge_fix.into_model();
    let rep_tr =
        verify_model_on_nerune_library_four_routes(&crate_dir, &trained_mlp, &pts_id, 1.0e-12)
            .expect("trained model 4-route");
    assert!(rep_tr.passed, "Python-trained model failed on Nerune Library: {rep_tr:?}");
}

#[test]
fn test_zero_python_nerune_trained_roundtrip_and_partial_patch() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = crate_dir.parent().unwrap().parent().unwrap();
    let pts_id = make_eval_grid_2d(7, 1.0);
    let pts_ood = make_ood_shell_grid_2d(7, 1.0, 2.0);

    // 1. Verify examples/mlp_train.ceru passes byte-for-byte identically across ALL 4 Cerune routes
    let train_example_out =
        run_cerune_file_four_routes(&repo_root.join("examples").join("mlp_train.ceru"))
            .expect("examples/mlp_train.ceru 4-route");
    assert!(
        train_example_out.contains("ALL_NERUNE_TRAIN_STAGE2_OK:\ntrue"),
        "unexpected mlp_train.ceru output:\n{train_example_out}"
    );

    // 2. Train MLPModel natively inside Nerune Library (src/train/optim.ceru, ZERO Python!)
    let trained =
        train_nerune_library_model_in_cerune(&crate_dir).expect("native Cerune Adam training");
    assert!(trained.loss_after < 0.05 * trained.loss_before);
    assert!(trained.train_mae < 0.05);
    let mlp_trained = trained.model;

    // 3. Extract Model Semantic IR & verify training-time Reserved Editable IR Lane (unit 7) is MathematicallyDead
    let ir_trained = extract_ir_from_relu_mlp(
        &mlp_trained,
        "nerune_trained_2d",
        Some(vec!["x0".into(), "x1".into()]),
        1.0,
        0.0,
    );
    assert!(
        ir_trained.math_dead_indices.contains(&trained.reserved_lane_index),
        "reserved lane {} must be certified MathematicallyDead: {:?}",
        trained.reserved_lane_index,
        ir_trained.math_dead_indices
    );

    // 4. Reconstruct human-readable Cerune Source & verify via real Cerune HIR executor
    let recon_src = reconstruct_cerune_source(&ir_trained, SourceEmissionGranularity::ExactPlanes);
    let recon_chk =
        compare_three_way(&recon_src, "nerune_trained_2d", &ir_trained, &mlp_trained, &pts_id, 1.0e-12)
            .expect("reconstructed source check");
    assert!(recon_chk.passed, "reconstructed Source mismatch: {recon_chk:?}");

    // 5. Human edits the Cerune Source to add a brand-new localized rule not seen in training
    let edited_src = recon_src.replace(
        "    return acc;\n",
        "    acc = acc + (1.5) * relu((-x0) + (-0.3));\n    return acc;\n",
    );
    let edited_hir = cerune_lang::compile_to_ir(&edited_src).expect("compile edited source");
    let edited_ir =
        compile_hir_to_semantic_ir(&edited_hir, "nerune_trained_2d", 1.0).expect("edited hir->ir");
    let diff = diff_semantic_ir(&ir_trained, &edited_ir);

    // 6. Partial-compile into the training-time reserved lane (0 new parameters, 4 weights touched)
    let mlp_patched = apply_partial_patch(
        &mlp_trained,
        &ir_trained,
        &diff,
        PartialStrategy::CertifiedDeadAlloc,
    )
    .expect("CertifiedDeadAlloc into Nerune-trained reserved lane");
    let wdiff = mlp_trained.diff_against(&mlp_patched);
    assert!(wdiff.same_shape);
    // Exact normal [-1.0, 0.0], offset -0.3, slope +1.5 touches only 3 params
    // (w1[14], b1[7], w2[7]); w1[15] remains 0.0!
    assert_eq!(wdiff.changed_param_count, 3);

    // 7. Pre-frozen (E, I, B) verification on BOTH ID and OOD — strictly zero I leakage!
    let id_eib = evaluate_prefrozen_eib(
        "ID",
        &mlp_trained,
        &mlp_patched,
        &ir_trained,
        &edited_ir,
        &diff,
        &pts_id,
        0.04,
        1.0e-12,
    );
    let ood_eib = evaluate_prefrozen_eib(
        "OOD",
        &mlp_trained,
        &mlp_patched,
        &ir_trained,
        &edited_ir,
        &diff,
        &pts_ood,
        0.04,
        1.0e-12,
    );
    assert!(id_eib.passed && ood_eib.passed, "EIB failed: id={id_eib:?} ood={ood_eib:?}");
    assert_eq!(id_eib.mae_i.value, 0.0, "ID I leakage must be strictly 0.0");
    assert_eq!(ood_eib.mae_i.value, 0.0, "OOD I leakage must be strictly 0.0");

    // 8. Re-execute the patched Nerune-trained model back inside REAL Nerune Library across ALL 4 Cerune routes!
    let pts_check = make_eval_grid_2d(5, 1.0);
    let rep_4 =
        verify_model_on_nerune_library_four_routes(&crate_dir, &mlp_patched, &pts_check, 1.0e-12)
            .expect("re-run patched Nerune-trained model across 4 routes");
    assert!(rep_4.passed, "4-route re-execution failed: {rep_4:?}");
    assert!(rep_4.routes_byte_identical);
}

#[test]
fn test_stage3_nested_2layer_relu_hir_to_deep_mlp_four_routes() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn nested_cpwl(x0: f64, x1: f64) -> f64 {
    h0: f64 = relu(x0 - 0.10);
    h1: f64 = relu(x1 + 0.20);
    return 0.25 + 0.30 * x0 + 0.50 * h0 + 1.20 * relu(0.60 - 1.50 * h0 + 0.80 * h1) - 0.70 * relu(h0 - 0.30);
}
"#;
    let hir = cerune_lang::compile_to_ir(src).expect("compile nested_cpwl");
    let deep_mlp =
        compile_nested_relu_hir_to_deep_mlp(&hir, "nested_cpwl").expect("2-layer analytic lowering");
    assert_eq!(deep_mlp.hidden_depth(), 2);

    // 1. Verify original Cerune HIR executor vs compiled 2-layer DeepReLUMLP on ID & OOD
    for pts in [make_eval_grid_2d(7, 1.0), make_ood_shell_grid_2d(7, 1.0, 2.0)] {
        let hir_vals = eval_cerune_source_via_hir_executor(src, "nested_cpwl", &pts)
            .expect("ir_executor nested_cpwl");
        let mut max_diff = 0.0_f64;
        for (x, &yh) in pts.iter().zip(&hir_vals) {
            max_diff = max_diff.max((yh - deep_mlp.forward_one(x)).abs());
        }
        assert!(max_diff <= 1.0e-12, "2-layer HIR vs DeepReLUMLP mismatch: {max_diff}");
    }

    // 2. Verify compiled 2-layer DeepReLUMLP on REAL Nerune Library across ALL 4 Cerune routes!
    let rep = verify_deep_model_on_nerune_library_four_routes(
        &crate_dir,
        &deep_mlp,
        &make_eval_grid_2d(5, 1.0),
        1.0e-12,
    )
    .expect("2-layer Nerune Library 4-route");
    assert!(rep.passed && rep.routes_byte_identical, "2-layer Nerune Library failed: {rep:?}");

    // 3. Explicit rejection of 3-level nesting (>2 hidden layers)
    let src_3 = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn deep3(x0: f64) -> f64 {
    return relu(relu(relu(x0)));
}
"#;
    let hir3 = cerune_lang::compile_to_ir(src_3).unwrap();
    let err3 = compile_nested_relu_hir_to_deep_mlp(&hir3, "deep3").unwrap_err();
    assert_eq!(err3.category, FailureCategory::IrRepresentationLimit);
}

#[test]
fn test_stage3_deep_3layer_zero_python_reserved_chain_patch() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = crate_dir.parent().unwrap().parent().unwrap();
    let pts_id = make_eval_grid_2d(7, 1.0);
    let pts_ood = make_ood_shell_grid_2d(7, 1.0, 2.0);

    // 1. Verify examples/deep_and_smooth_mlp.ceru (Softplus/SiLU/GELU grad checks + 3-layer train)
    //    passes byte-for-byte identically across ALL 4 Cerune routes!
    let out_stage3 =
        run_cerune_file_four_routes(&repo_root.join("examples").join("deep_and_smooth_mlp.ceru"))
            .expect("examples/deep_and_smooth_mlp.ceru 4-route");
    assert!(
        out_stage3.contains("ALL_NERUNE_STAGE3_OK:\ntrue"),
        "unexpected deep_and_smooth_mlp.ceru output:\n{out_stage3}"
    );

    // 2. Train 3-hidden-layer (L=3) ReLU MLP natively inside Nerune Library (ZERO Python!)
    let trained =
        train_nerune_deep_3layer_model_in_cerune(&crate_dir).expect("native 3-layer Adam training");
    assert!(trained.loss_after < 0.05 * trained.loss_before);
    assert!(trained.train_mae < 0.10);
    let deep_orig = trained.model;
    assert_eq!(deep_orig.hidden_depth(), 3);

    // 3. Sound IBP certification of the 3-layer reserved dead chain [5, 5, 5] on ID (R=1) & OOD (R=2)
    let cert_id = certify_deep_dead_chain(&deep_orig, &trained.reserved_chain, 1.0);
    let cert_ood = certify_deep_dead_chain(&deep_orig, &trained.reserved_chain, 2.0);
    assert!(cert_id.certified && cert_ood.certified, "IBP cert failed: {cert_id:?} {cert_ood:?}");

    // 4. Compile localized edit rule from real Cerune HIR -> Model Semantic IR -> 3-layer deep chain patch
    let rule_src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn delta_rule(x0: f64, x1: f64) -> f64 {
    return 1.50 * relu((-x0) - 0.30);
}
"#;
    let rule_hir = cerune_lang::compile_to_ir(rule_src).expect("compile delta_rule");
    let rule_ir = compile_hir_to_semantic_ir(&rule_hir, "delta_rule", 1.0).expect("hir->ir rule");
    assert_eq!(rule_ir.planes.len(), 1);
    let p = &rule_ir.planes[0];

    let deep_patched = apply_deep_dead_chain_patch(
        &deep_orig,
        &trained.reserved_chain,
        &p.normal,
        p.offset,
        p.output_slope,
        2.0,
    )
    .expect("apply 3-layer deep dead-chain patch");
    let wdiff = deep_orig.diff_against(&deep_patched);
    assert!(wdiff.same_shape);
    // 0 new params; touches L0(w[5,0], b[5]) + L1(w[5,5], b[5]) + L2(w[5,5], b[5]) + L3(w[0,5]) = 7 params
    assert_eq!(wdiff.changed_param_count, 7);

    // 5. Pre-frozen (E, I, B) on BOTH ID & OOD: strictly zero I leakage, machine precision E!
    let id_eib = evaluate_deep_hinge_eib(
        "ID",
        &deep_orig,
        &deep_patched,
        &p.normal,
        p.offset,
        p.output_slope,
        &pts_id,
        0.04,
        1.0e-12,
    );
    let ood_eib = evaluate_deep_hinge_eib(
        "OOD",
        &deep_orig,
        &deep_patched,
        &p.normal,
        p.offset,
        p.output_slope,
        &pts_ood,
        0.04,
        1.0e-12,
    );
    assert!(id_eib.passed && ood_eib.passed, "deep EIB failed: {id_eib:?} {ood_eib:?}");
    assert_eq!(id_eib.mae_i.value, 0.0);
    assert_eq!(ood_eib.mae_i.value, 0.0);

    // 6. Re-execute patched 3-hidden-layer model back inside REAL Nerune Library across ALL 4 Cerune routes!
    let rep_4 = verify_deep_model_on_nerune_library_four_routes(
        &crate_dir,
        &deep_patched,
        &make_eval_grid_2d(5, 1.0),
        1.0e-12,
    )
    .expect("re-run patched 3-layer model across 4 routes");
    assert!(rep_4.passed && rep_4.routes_byte_identical, "3-layer 4-route failed: {rep_4:?}");
}

#[test]
fn test_stage4_tape_ce_and_smooth_error_bounded_patch() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = crate_dir.parent().unwrap().parent().unwrap();
    let pts_id = make_eval_grid_2d(9, 1.0);
    let pts_ood = make_ood_shell_grid_2d(7, 1.0, 2.0);

    // 1. Verify examples/tape_and_classification.ceru (Tape AD diamond DAG + Softmax/CE/BCE
    //    grad checks + 3-class CE Adam training to 100% acc) across ALL 4 Cerune routes!
    let out_s4 =
        run_cerune_file_four_routes(&repo_root.join("examples").join("tape_and_classification.ceru"))
            .expect("examples/tape_and_classification.ceru 4-route");
    assert!(
        out_s4.contains("ALL_NERUNE_STAGE4_OK:\ntrue"),
        "unexpected tape_and_classification.ceru output:\n{out_s4}"
    );

    // 2. Train a smooth GELU MLP natively inside Nerune Library (ZERO Python!) with frozen quasi-dead unit 6
    let trained =
        train_nerune_smooth_gelu_mlp_in_cerune(&crate_dir).expect("native Cerune GELU training");
    assert!(trained.loss_after < 0.05 * trained.loss_before);
    let gelu_orig = trained.model;

    // 3. Compile localized rule from real Cerune HIR -> Model Semantic IR
    let rule_src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn delta_rule(x0: f64, x1: f64) -> f64 {
    return 1.50 * relu((-x0) - 0.30);
}
"#;
    let rule_hir = cerune_lang::compile_to_ir(rule_src).expect("compile delta_rule");
    let rule_ir = compile_hir_to_semantic_ir(&rule_hir, "delta_rule", 1.0).expect("hir->ir rule");
    let p = &rule_ir.planes[0];
    let margin_eps = 0.04;

    // 4. Compare low sharpness (gamma=5 < gamma_crit~18.8) vs high sharpness (gamma=30 > gamma_crit)
    let (patched_lo, cert_lo) = apply_smooth_quasi_dead_patch(
        &gelu_orig,
        trained.reserved_unit_index,
        &p.normal,
        p.offset,
        p.output_slope,
        5.0,
        margin_eps,
        1.0,
    )
    .expect("smooth patch gamma=5");
    let (patched_hi, cert_hi) = apply_smooth_quasi_dead_patch(
        &gelu_orig,
        trained.reserved_unit_index,
        &p.normal,
        p.offset,
        p.output_slope,
        80.0,
        margin_eps,
        1.0,
    )
    .expect("smooth patch gamma=80");

    assert!(cert_lo.gamma_crit > 18.0 && cert_lo.gamma_crit < 19.5);
    assert!(cert_hi.analytic_total_i_bound_id < 0.01 * cert_lo.analytic_total_i_bound_id);

    let eib_lo_id = evaluate_smooth_hinge_eib(
        "ID",
        &gelu_orig,
        &patched_lo,
        &p.normal,
        p.offset,
        p.output_slope,
        &pts_id,
        margin_eps,
        0.05,
    );
    let eib_hi_id = evaluate_smooth_hinge_eib(
        "ID",
        &gelu_orig,
        &patched_hi,
        &p.normal,
        p.offset,
        p.output_slope,
        &pts_id,
        margin_eps,
        1.0e-2,
    );
    let eib_hi_ood = evaluate_smooth_hinge_eib(
        "OOD",
        &gelu_orig,
        &patched_hi,
        &p.normal,
        p.offset,
        p.output_slope,
        &pts_ood,
        margin_eps,
        1.0e-2,
    );

    // Soundness assertions: actual ID worst-case errors MUST stay <= provable analytic bounds!
    assert!(
        eib_lo_id.max_i.value <= cert_lo.analytic_total_i_bound_id + 1.0e-12,
        "gamma=5 I bound unsound: actual={} bound={}",
        eib_lo_id.max_i.value,
        cert_lo.analytic_total_i_bound_id
    );
    assert!(
        eib_lo_id.max_e.value <= cert_lo.analytic_total_e_bound_id + 1.0e-12,
        "gamma=5 E bound unsound: actual={} bound={}",
        eib_lo_id.max_e.value,
        cert_lo.analytic_total_e_bound_id
    );
    assert!(
        eib_hi_id.max_i.value <= cert_hi.analytic_total_i_bound_id + 1.0e-12,
        "gamma=30 I bound unsound: actual={} bound={}",
        eib_hi_id.max_i.value,
        cert_hi.analytic_total_i_bound_id
    );
    assert!(
        eib_hi_id.max_e.value <= cert_hi.analytic_total_e_bound_id + 1.0e-12,
        "gamma=30 E bound unsound: actual={} bound={}",
        eib_hi_id.max_e.value,
        cert_hi.analytic_total_e_bound_id
    );
    assert!(eib_hi_id.passed && eib_hi_ood.passed, "gamma=30 EIB failed: {eib_hi_id:?} {eib_hi_ood:?}");
    assert!(
        eib_hi_id.max_i.value < 0.01 * eib_lo_id.max_i.value.max(1.0e-9),
        "gamma=30 should shrink ID I leakage >100x vs gamma=5: hi={} lo={}",
        eib_hi_id.max_i.value,
        eib_lo_id.max_i.value
    );

    // 5. Re-execute patched GELU model inside REAL Nerune Library across ALL 4 Cerune routes!
    let rep_4 = verify_smooth_model_on_nerune_library_four_routes(
        &crate_dir,
        &patched_hi,
        &make_eval_grid_2d(5, 1.0),
        1.0e-12,
    )
    .expect("patched GELU Nerune Library 4-route");
    assert!(rep_4.passed && rep_4.routes_byte_identical, "GELU 4-route failed: {rep_4:?}");

    // 6. Also verify Softplus(beta=10) & SiLU analytic bound soundness
    for act in [SmoothActivation::Softplus { beta: 10.0 }, SmoothActivation::SiLU] {
        let m = SmoothMLP {
            d_in: 2,
            hidden_dim: 2,
            activation: act,
            w1: vec![1.0, 0.0, 0.0, 0.0],
            b1: vec![-0.1, -25.0],
            w2: vec![1.0, 0.0],
            b2: 0.2,
        };
        let (mp, cert) = apply_smooth_quasi_dead_patch(
            &m,
            1,
            &p.normal,
            p.offset,
            p.output_slope,
            40.0,
            margin_eps,
            1.0,
        )
        .unwrap();
        let eib = evaluate_smooth_hinge_eib(
            "ID",
            &m,
            &mp,
            &p.normal,
            p.offset,
            p.output_slope,
            &pts_id,
            margin_eps,
            0.05,
        );
        assert!(eib.passed);
        assert!(eib.max_i.value <= cert.analytic_total_i_bound_id + 1.0e-12);
        assert!(eib.max_e.value <= cert.analytic_total_e_bound_id + 1.0e-12);
    }

    // 7. Audit regression test: deleting a hinge from Source must NOT be silently dropped by diff_semantic_ir
    let del_src0 = r#"
fn relu(z: f64) -> f64 { if z > 0.0 { return z; } return 0.0; }
fn f(x0: f64, x1: f64) -> f64 { return 0.2 + 1.5 * relu(x0 - 0.2) + 1.0 * relu(x1 - 0.15); }
"#;
    let del_src1 = r#"
fn relu(z: f64) -> f64 { if z > 0.0 { return z; } return 0.0; }
fn f(x0: f64, x1: f64) -> f64 { return 0.2 + 1.5 * relu(x0 - 0.2); }
"#;
    let dh0 = cerune_lang::compile_to_ir(del_src0).unwrap();
    let dir0 = compile_hir_to_semantic_ir(&dh0, "f", 1.0).unwrap();
    let (dm0, _) = lower_ir_to_relu_mlp(&dir0, &SingleLayerReLUBackendConfig::default()).unwrap();
    let dext0 = extract_ir_from_relu_mlp(&dm0, "f", None, 1.0, 0.0);
    let dh1 = cerune_lang::compile_to_ir(del_src1).unwrap();
    let dir1 = compile_hir_to_semantic_ir(&dh1, "f", 1.0).unwrap();
    let ddiff = diff_semantic_ir(&dext0, &dir1);
    assert_eq!(ddiff.ops.len(), 1, "deleted hinge must produce a cancel op");
    let dm1 = apply_partial_patch(&dm0, &dext0, &ddiff, PartialStrategy::DirectBundlePatch).unwrap();
    let deib = evaluate_prefrozen_eib("ID", &dm0, &dm1, &dext0, &dir1, &ddiff, &pts_id, 0.04, 1.0e-12);
    assert!(deib.passed && deib.mae_e.value <= 1.0e-12 && deib.mae_i.value == 0.0);
}
