//! Runs the minimal bidirectional compiler experiment suite (success cases, Python-trained
//! reverse-conversion cases, and explicit 5-category failure taxonomy cases) and archives
//! all intermediate artifacts to an observation bundle.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use nerune_bidir_exp::bundle::{
    CaseObservation, EditRunObservation, StageTimingsMs, write_observation_bundle,
};
use nerune_bidir_exp::diagnostics::{CompilerDiagnostic, FailureCategory};
use nerune_bidir_exp::hir_to_ir::compile_hir_to_semantic_ir;
use nerune_bidir_exp::ir_to_nn::{SingleLayerReLUBackendConfig, lower_ir_to_relu_mlp};
use nerune_bidir_exp::ir_to_source::{SourceEmissionGranularity, reconstruct_cerune_source};
use nerune_bidir_exp::model::ExportedPythonModelFixture;
use nerune_bidir_exp::nn_to_ir::extract_ir_from_relu_mlp;
use nerune_bidir_exp::partial_patch::{PartialStrategy, apply_partial_patch, diff_semantic_ir};
use nerune_bidir_exp::verify::{
    compare_three_way, evaluate_prefrozen_eib, make_eval_grid_2d, make_ood_shell_grid_2d,
};

const CERUNE_REV: &str = "d9ff142b1f1882f743fcca953ad175165273318e";

fn empty_timings() -> StageTimingsMs {
    StageTimingsMs {
        source_to_hir_ms: None,
        hir_to_ir_ms: None,
        ir_to_nn_ms: None,
        nn_to_ir_ms: None,
        ir_to_source_ms: None,
        partial_patch_ms: None,
    }
}

fn run_source_roundtrip_and_edit(
    pts_id: &[Vec<f64>],
    pts_ood: &[Vec<f64>],
) -> CaseObservation {
    let source = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn model_fn(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.25 + 0.30 * x0;
    acc = acc + 1.50 * relu(x0 - 0.20);
    acc = acc - 1.20 * relu((-x0) - 0.30);
    acc = acc + 1.00 * relu(x1 - 0.15);
    return acc;
}
"#;
    let edited_source = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn model_fn(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.25 + 0.30 * x0;
    acc = acc + 3.00 * relu(x0 - 0.20);
    acc = acc - 1.20 * relu((-x0) - 0.30);
    acc = acc + 1.00 * relu(x1 - 0.15);
    return acc;
}
"#;

    let mut timings = empty_timings();
    let t0 = Instant::now();
    let hir = cerune_lang::compile_to_ir(source).expect("compile_to_ir S1");
    timings.source_to_hir_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
    let hir_text = cerune_lang::ir::text::emit(&hir);

    let t1 = Instant::now();
    let ir = compile_hir_to_semantic_ir(&hir, "model_fn", 1.0).expect("hir_to_ir S1");
    timings.hir_to_ir_ms = Some(t1.elapsed().as_secs_f64() * 1000.0);

    let cfg = SingleLayerReLUBackendConfig {
        max_hidden_units: 16,
        reserved_dead_lanes: 2,
        dead_lane_bias: -50.0,
    };
    let t2 = Instant::now();
    let (mlp, low_rep) = lower_ir_to_relu_mlp(&ir, &cfg).expect("lower S1");
    timings.ir_to_nn_ms = Some(t2.elapsed().as_secs_f64() * 1000.0);

    let cmp_id = compare_three_way(source, "model_fn", &ir, &mlp, pts_id, 1.0e-9).expect("3way ID");
    let cmp_ood =
        compare_three_way(source, "model_fn", &ir, &mlp, pts_ood, 1.0e-9).expect("3way OOD");

    let t3 = Instant::now();
    let extracted_ir = extract_ir_from_relu_mlp(
        &mlp,
        "model_fn",
        Some(vec!["x0".to_string(), "x1".to_string()]),
        1.0,
        1.0e-7,
    );
    timings.nn_to_ir_ms = Some(t3.elapsed().as_secs_f64() * 1000.0);

    let t4 = Instant::now();
    let recon_src = reconstruct_cerune_source(&extracted_ir, SourceEmissionGranularity::Bundles);
    timings.ir_to_source_ms = Some(t4.elapsed().as_secs_f64() * 1000.0);
    let recon_check =
        compare_three_way(&recon_src, "model_fn", &extracted_ir, &mlp, pts_id, 1.0e-9)
            .expect("recon check");

    let edited_hir = cerune_lang::compile_to_ir(edited_source).expect("compile edited");
    let edited_ir =
        compile_hir_to_semantic_ir(&edited_hir, "model_fn", 1.0).expect("hir_to_ir edited");
    let ir_diff = diff_semantic_ir(&extracted_ir, &edited_ir);

    let mut edit_runs = Vec::new();
    // 1. Full Recompile
    let tr = Instant::now();
    let (m_recomp, _) = lower_ir_to_relu_mlp(&edited_ir, &cfg).expect("full recompile");
    let recomp_ms = tr.elapsed().as_secs_f64() * 1000.0;
    edit_runs.push(EditRunObservation {
        strategy: "full_recompile".to_string(),
        succeeded: true,
        diagnostic: None,
        weight_diff: Some(mlp.diff_against(&m_recomp)),
        id_eib: Some(evaluate_prefrozen_eib(
            "ID", &mlp, &m_recomp, &extracted_ir, &edited_ir, &ir_diff, pts_id, 0.04, 1.0e-6,
        )),
        ood_eib: Some(evaluate_prefrozen_eib(
            "OOD", &mlp, &m_recomp, &extracted_ir, &edited_ir, &ir_diff, pts_ood, 0.04, 1.0e-6,
        )),
        edited_model: Some(m_recomp),
        elapsed_ms: recomp_ms,
    });

    // 2. Partial Patch: DirectBundlePatch & CertifiedDeadAlloc
    for (name, strat) in [
        ("partial_direct_bundle_patch", PartialStrategy::DirectBundlePatch),
        ("partial_certified_dead_alloc", PartialStrategy::CertifiedDeadAlloc),
    ] {
        let tp = Instant::now();
        match apply_partial_patch(&mlp, &extracted_ir, &ir_diff, strat) {
            Ok(m_ed) => {
                let ms = tp.elapsed().as_secs_f64() * 1000.0;
                timings.partial_patch_ms = Some(ms);
                edit_runs.push(EditRunObservation {
                    strategy: name.to_string(),
                    succeeded: true,
                    diagnostic: None,
                    weight_diff: Some(mlp.diff_against(&m_ed)),
                    id_eib: Some(evaluate_prefrozen_eib(
                        "ID", &mlp, &m_ed, &extracted_ir, &edited_ir, &ir_diff, pts_id, 0.04, 1.0e-6,
                    )),
                    ood_eib: Some(evaluate_prefrozen_eib(
                        "OOD", &mlp, &m_ed, &extracted_ir, &edited_ir, &ir_diff, pts_ood, 0.04, 1.0e-6,
                    )),
                    edited_model: Some(m_ed),
                    elapsed_ms: ms,
                });
            }
            Err(diag) => {
                edit_runs.push(EditRunObservation {
                    strategy: name.to_string(),
                    succeeded: false,
                    diagnostic: Some(diag),
                    edited_model: None,
                    weight_diff: None,
                    id_eib: None,
                    ood_eib: None,
                    elapsed_ms: tp.elapsed().as_secs_f64() * 1000.0,
                });
            }
        }
    }

    CaseObservation {
        case_id: "S1_source_to_nn_roundtrip_and_edit".to_string(),
        description: "Full 8-step bidirectional pipeline: Cerune Source -> HIR -> IR -> Analytic ReLU MLP -> Extract IR -> Reconstruct Source -> Source Edit -> Recompile & Partial Patches -> Pre-Frozen (E,I,B) ID/OOD".to_string(),
        expected_outcome: "success".to_string(),
        actual_outcome: "success".to_string(),
        pipeline_route: "source->hir->ir->nn->ir->source->edit->partial_patch".to_string(),
        source_before: Some(source.to_string()),
        hir_text_before: Some(hir_text),
        ir_before: Some(ir),
        lowering_report: Some(low_rep),
        model_before: Some(mlp),
        three_way_id: Some(cmp_id),
        three_way_ood: Some(cmp_ood),
        extracted_ir: Some(extracted_ir),
        reconstructed_source: Some(recon_src),
        reconstructed_source_id_check: Some(recon_check),
        edited_source: Some(edited_source.to_string()),
        edited_ir: Some(edited_ir),
        ir_diff: Some(ir_diff),
        edit_runs,
        diagnostic: None,
        timings_ms: timings,
    }
}

fn run_inline_if_hinge_case(pts_id: &[Vec<f64>], pts_ood: &[Vec<f64>]) -> CaseObservation {
    let source = r#"
fn hinge_if(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.10;
    if x0 - 0.20 > 0.0 {
        acc = acc + 1.50 * (x0 - 0.20);
    }
    if x1 - 0.10 > 0.0 {
        acc = acc - 0.80 * (x1 - 0.10);
    }
    return acc;
}
"#;
    let mut timings = empty_timings();
    let t0 = Instant::now();
    let hir = cerune_lang::compile_to_ir(source).expect("compile S2");
    timings.source_to_hir_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
    let hir_text = cerune_lang::ir::text::emit(&hir);

    let t1 = Instant::now();
    let ir = compile_hir_to_semantic_ir(&hir, "hinge_if", 1.0).expect("hir_to_ir S2");
    timings.hir_to_ir_ms = Some(t1.elapsed().as_secs_f64() * 1000.0);

    let (mlp, low_rep) =
        lower_ir_to_relu_mlp(&ir, &SingleLayerReLUBackendConfig::default()).expect("lower S2");
    let cmp_id = compare_three_way(source, "hinge_if", &ir, &mlp, pts_id, 1.0e-9).expect("3way ID");
    let cmp_ood =
        compare_three_way(source, "hinge_if", &ir, &mlp, pts_ood, 1.0e-9).expect("3way OOD");

    CaseObservation {
        case_id: "S2_inline_if_hinge_source".to_string(),
        description: "Continuous inline `if z > 0.0 { acc = acc + k * z; }` (without explicit relu helper) compiled analytically from Cerune HIR -> ReLU MLP".to_string(),
        expected_outcome: "success".to_string(),
        actual_outcome: "success".to_string(),
        pipeline_route: "source(inline_if)->hir->ir->nn".to_string(),
        source_before: Some(source.to_string()),
        hir_text_before: Some(hir_text),
        ir_before: Some(ir),
        lowering_report: Some(low_rep),
        model_before: Some(mlp),
        three_way_id: Some(cmp_id),
        three_way_ood: Some(cmp_ood),
        extracted_ir: None,
        reconstructed_source: None,
        reconstructed_source_id_check: None,
        edited_source: None,
        edited_ir: None,
        ir_diff: None,
        edit_runs: Vec::new(),
        diagnostic: None,
        timings_ms: timings,
    }
}

fn run_python_trained_hinge_case(
    fixture_path: &PathBuf,
    pts_id: &[Vec<f64>],
    pts_ood: &[Vec<f64>],
) -> CaseObservation {
    let raw = fs::read_to_string(fixture_path).expect("read python_trained_hinge_2d.json");
    let fix: ExportedPythonModelFixture = serde_json::from_str(&raw).expect("parse fixture");
    let mlp = fix.into_model();
    let mut timings = empty_timings();

    let t0 = Instant::now();
    let ir = extract_ir_from_relu_mlp(
        &mlp,
        "trained_hinge_2d",
        Some(vec!["x0".to_string(), "x1".to_string()]),
        1.0,
        1.0e-7,
    );
    timings.nn_to_ir_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);

    let t1 = Instant::now();
    let recon_src = reconstruct_cerune_source(&ir, SourceEmissionGranularity::ExactPlanes);
    timings.ir_to_source_ms = Some(t1.elapsed().as_secs_f64() * 1000.0);
    let recon_check =
        compare_three_way(&recon_src, "trained_hinge_2d", &ir, &mlp, pts_id, 1.0e-6)
            .expect("recon check S3");

    // Edit the strongest bundle (n ~ [1, 0]) in the reconstructed bundle-level IR: slope += 1.5
    let mut edited_ir = ir.clone();
    let target_b = ir
        .bundles
        .iter()
        .find(|b| b.normal[0] > 0.98 && b.total_output_slope.abs() > 0.5)
        .expect("find aligned x0 bundle in trained hinge model");
    for b in &mut edited_ir.bundles {
        if b.bundle_id == target_b.bundle_id {
            b.total_output_slope += 1.5;
        }
    }
    let edited_src = reconstruct_cerune_source(&edited_ir, SourceEmissionGranularity::Bundles);
    let edited_hir = cerune_lang::compile_to_ir(&edited_src).expect("compile edited trained src");
    let edited_ir_from_hir =
        compile_hir_to_semantic_ir(&edited_hir, "trained_hinge_2d", 1.0).expect("hir_to_ir edited");
    let ir_diff = diff_semantic_ir(&ir, &edited_ir_from_hir);

    let mut edit_runs = Vec::new();
    for (name, strat) in [
        ("partial_direct_bundle_patch", PartialStrategy::DirectBundlePatch),
        ("partial_certified_dead_alloc", PartialStrategy::CertifiedDeadAlloc),
    ] {
        let tp = Instant::now();
        match apply_partial_patch(&mlp, &ir, &ir_diff, strat) {
            Ok(m_ed) => {
                let ms = tp.elapsed().as_secs_f64() * 1000.0;
                edit_runs.push(EditRunObservation {
                    strategy: name.to_string(),
                    succeeded: true,
                    diagnostic: None,
                    weight_diff: Some(mlp.diff_against(&m_ed)),
                    id_eib: Some(evaluate_prefrozen_eib(
                        "ID",
                        &mlp,
                        &m_ed,
                        &ir,
                        &edited_ir_from_hir,
                        &ir_diff,
                        pts_id,
                        0.04,
                        0.05,
                    )),
                    ood_eib: Some(evaluate_prefrozen_eib(
                        "OOD",
                        &mlp,
                        &m_ed,
                        &ir,
                        &edited_ir_from_hir,
                        &ir_diff,
                        pts_ood,
                        0.04,
                        0.05,
                    )),
                    edited_model: Some(m_ed),
                    elapsed_ms: ms,
                });
            }
            Err(diag) => {
                edit_runs.push(EditRunObservation {
                    strategy: name.to_string(),
                    succeeded: false,
                    diagnostic: Some(diag),
                    edited_model: None,
                    weight_diff: None,
                    id_eib: None,
                    ood_eib: None,
                    elapsed_ms: tp.elapsed().as_secs_f64() * 1000.0,
                });
            }
        }
    }

    CaseObservation {
        case_id: "S3_python_trained_hinge_reverse_and_edit".to_string(),
        description: "Real Python-trained 2D 3-hinge ReLU MLP (h=12, MSE) -> Extract IR -> Reconstruct Cerune Source -> HIR Executor Check -> Source Edit -> Partial Patch into Trained Weights -> (E,I,B) ID/OOD".to_string(),
        expected_outcome: "success".to_string(),
        actual_outcome: "success".to_string(),
        pipeline_route: "python_trained_nn->ir->source->edit->hir->ir->partial_patch".to_string(),
        source_before: None,
        hir_text_before: None,
        ir_before: None,
        lowering_report: None,
        model_before: Some(mlp),
        three_way_id: None,
        three_way_ood: None,
        extracted_ir: Some(ir),
        reconstructed_source: Some(recon_src),
        reconstructed_source_id_check: Some(recon_check),
        edited_source: Some(edited_src),
        edited_ir: Some(edited_ir_from_hir),
        ir_diff: Some(ir_diff),
        edit_runs,
        diagnostic: None,
        timings_ms: timings,
    }
}

fn run_python_trained_curved_refusal_case(
    fixture_path: &PathBuf,
    pts_id: &[Vec<f64>],
) -> CaseObservation {
    let raw = fs::read_to_string(fixture_path).expect("read python_trained_curved_2d.json");
    let fix: ExportedPythonModelFixture = serde_json::from_str(&raw).expect("parse curved fixture");
    let mlp = fix.into_model();
    let ir = extract_ir_from_relu_mlp(
        &mlp,
        "trained_curved_2d",
        Some(vec!["x0".to_string(), "x1".to_string()]),
        1.0,
        1.0e-7,
    );
    let recon_src = reconstruct_cerune_source(&ir, SourceEmissionGranularity::ExactPlanes);
    let recon_check =
        compare_three_way(&recon_src, "trained_curved_2d", &ir, &mlp, pts_id, 1.0e-6)
            .expect("curved algebraic recon check");

    // Attempt a human semantic edit adding an unaligned hinge `+1.0 * relu(x0 - 0.15)`
    // onto the curved spline model -> DirectBundlePatch MUST explicitly refuse (no silent fallback)!
    let mut edited_src = recon_src.clone();
    edited_src = edited_src.replace(
        "    return acc;\n",
        "    acc = acc + (1.0) * relu(x0 + (-0.15));\n    return acc;\n",
    );
    let edited_hir = cerune_lang::compile_to_ir(&edited_src).expect("compile curved edited");
    let edited_ir =
        compile_hir_to_semantic_ir(&edited_hir, "trained_curved_2d", 1.0).expect("hir_to_ir");
    let ir_diff = diff_semantic_ir(&ir, &edited_ir);

    let tp = Instant::now();
    let patch_res = apply_partial_patch(&mlp, &ir, &ir_diff, PartialStrategy::DirectBundlePatch);
    let ms = tp.elapsed().as_secs_f64() * 1000.0;
    let diag = patch_res.err();
    let edit_run = EditRunObservation {
        strategy: "partial_direct_bundle_patch".to_string(),
        succeeded: diag.is_none(),
        diagnostic: diag.clone(),
        edited_model: None,
        weight_diff: None,
        id_eib: None,
        ood_eib: None,
        elapsed_ms: ms,
    };

    CaseObservation {
        case_id: "S4_python_trained_curved_shattering_refusal".to_string(),
        description: "Real Python-trained curved 2D ReLU MLP (h=16, Bundle Shattering): exact algebraic Source reconstruction succeeds, while DirectBundlePatch explicitly refuses unaligned human hinge addition".to_string(),
        expected_outcome: "expected_failure".to_string(),
        actual_outcome: if diag.is_some() { "failed".to_string() } else { "success".to_string() },
        pipeline_route: "python_trained_curved_nn->ir->source->add_hinge->direct_patch_refused".to_string(),
        source_before: None,
        hir_text_before: None,
        ir_before: None,
        lowering_report: None,
        model_before: Some(mlp),
        three_way_id: None,
        three_way_ood: None,
        extracted_ir: Some(ir),
        reconstructed_source: Some(recon_src),
        reconstructed_source_id_check: Some(recon_check),
        edited_source: Some(edited_src),
        edited_ir: Some(edited_ir),
        ir_diff: Some(ir_diff),
        edit_runs: vec![edit_run],
        diagnostic: diag,
        timings_ms: empty_timings(),
    }
}

fn run_expected_failure_case(
    case_id: &str,
    description: &str,
    source: &str,
    fn_name: &str,
    backend_cfg: SingleLayerReLUBackendConfig,
) -> CaseObservation {
    let mut timings = empty_timings();
    let t0 = Instant::now();
    let hir_res = cerune_lang::compile_to_ir(source);
    timings.source_to_hir_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);

    let hir = match hir_res {
        Ok(h) => h,
        Err(d) => {
            return CaseObservation {
                case_id: case_id.to_string(),
                description: description.to_string(),
                expected_outcome: "expected_failure".to_string(),
                actual_outcome: "failed".to_string(),
                pipeline_route: "source->hir(failed)".to_string(),
                source_before: Some(source.to_string()),
                hir_text_before: None,
                ir_before: None,
                lowering_report: None,
                model_before: None,
                three_way_id: None,
                three_way_ood: None,
                extracted_ir: None,
                reconstructed_source: None,
                reconstructed_source_id_check: None,
                edited_source: None,
                edited_ir: None,
                ir_diff: None,
                edit_runs: Vec::new(),
                diagnostic: Some(CompilerDiagnostic::new(
                    FailureCategory::SourceSyntaxOrTypeError,
                    "source_to_hir",
                    format!("{d:?}"),
                    None,
                    None,
                )),
                timings_ms: timings,
            };
        }
    };
    let hir_text = cerune_lang::ir::text::emit(&hir);

    let t1 = Instant::now();
    let ir = match compile_hir_to_semantic_ir(&hir, fn_name, 1.0) {
        Ok(ir) => {
            timings.hir_to_ir_ms = Some(t1.elapsed().as_secs_f64() * 1000.0);
            ir
        }
        Err(diag) => {
            timings.hir_to_ir_ms = Some(t1.elapsed().as_secs_f64() * 1000.0);
            return CaseObservation {
                case_id: case_id.to_string(),
                description: description.to_string(),
                expected_outcome: "expected_failure".to_string(),
                actual_outcome: "failed".to_string(),
                pipeline_route: "source->hir->ir(failed)".to_string(),
                source_before: Some(source.to_string()),
                hir_text_before: Some(hir_text),
                ir_before: None,
                lowering_report: None,
                model_before: None,
                three_way_id: None,
                three_way_ood: None,
                extracted_ir: None,
                reconstructed_source: None,
                reconstructed_source_id_check: None,
                edited_source: None,
                edited_ir: None,
                ir_diff: None,
                edit_runs: Vec::new(),
                diagnostic: Some(diag),
                timings_ms: timings,
            };
        }
    };

    let t2 = Instant::now();
    let low_res = lower_ir_to_relu_mlp(&ir, &backend_cfg);
    timings.ir_to_nn_ms = Some(t2.elapsed().as_secs_f64() * 1000.0);
    let diag = low_res.err();
    CaseObservation {
        case_id: case_id.to_string(),
        description: description.to_string(),
        expected_outcome: "expected_failure".to_string(),
        actual_outcome: if diag.is_some() { "failed" } else { "success" }.to_string(),
        pipeline_route: "source->hir->ir->nn(failed)".to_string(),
        source_before: Some(source.to_string()),
        hir_text_before: Some(hir_text),
        ir_before: Some(ir),
        lowering_report: None,
        model_before: None,
        three_way_id: None,
        three_way_ood: None,
        extracted_ir: None,
        reconstructed_source: None,
        reconstructed_source_id_check: None,
        edited_source: None,
        edited_ir: None,
        ir_diff: None,
        edit_runs: Vec::new(),
        diagnostic: diag,
        timings_ms: timings,
    }
}

fn run_empty_edit_region_failure_case(pts_id: &[Vec<f64>]) -> CaseObservation {
    let source_before = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn base_fn(x0: f64, x1: f64) -> f64 {
    return 0.2 + 1.0 * relu(x0 - 0.1);
}
"#;
    let source_edited = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn base_fn(x0: f64, x1: f64) -> f64 {
    return 0.2 + 1.0 * relu(x0 - 0.1) + 1.5 * relu(x0 - 5.0);
}
"#;
    let hir0 = cerune_lang::compile_to_ir(source_before).expect("compile F6 before");
    let hir_text = cerune_lang::ir::text::emit(&hir0);
    let ir0 = compile_hir_to_semantic_ir(&hir0, "base_fn", 1.0).expect("ir0 F6");
    let cfg = SingleLayerReLUBackendConfig {
        max_hidden_units: 16,
        reserved_dead_lanes: 1,
        dead_lane_bias: -50.0,
    };
    let (mlp0, low_rep) = lower_ir_to_relu_mlp(&ir0, &cfg).expect("lower F6");
    let ext_ir = extract_ir_from_relu_mlp(&mlp0, "base_fn", None, 1.0, 0.0);

    let hir1 = cerune_lang::compile_to_ir(source_edited).expect("compile F6 edited");
    let ir1 = compile_hir_to_semantic_ir(&hir1, "base_fn", 1.0).expect("ir1 F6");
    let diff = diff_semantic_ir(&ext_ir, &ir1);
    let mlp1 = apply_partial_patch(&mlp0, &ext_ir, &diff, PartialStrategy::CertifiedDeadAlloc)
        .expect("dead alloc F6");
    let id_eib = evaluate_prefrozen_eib("ID", &mlp0, &mlp1, &ext_ir, &ir1, &diff, pts_id, 0.04, 1.0e-6);
    let diag = CompilerDiagnostic::new(
        FailureCategory::UnverifiableOrGuaranteeFailure,
        "verify_eib",
        format!(
            "Pre-frozen (E, I, B) check rejected vacuous pass: n_e={} n_i={} on certified ID domain [-1, 1]^2 (edited boundary x0=5.0 lies completely outside ID)",
            id_eib.n_e, id_eib.n_i
        ),
        None,
        None,
    );

    CaseObservation {
        case_id: "F6_fail_empty_edit_region".to_string(),
        description: "Edit boundary x0=5.0 lies outside certified ID domain [-1, 1]^2 -> n_e=0 rejected explicitly as UnverifiableOrGuaranteeFailure (no vacuous pass)".to_string(),
        expected_outcome: "expected_failure".to_string(),
        actual_outcome: if id_eib.passed { "unexpected_success" } else { "failed" }.to_string(),
        pipeline_route: "source->hir->ir->nn->edit(outside_ID)->eib_verify(failed)".to_string(),
        source_before: Some(source_before.to_string()),
        hir_text_before: Some(hir_text),
        ir_before: Some(ir0),
        lowering_report: Some(low_rep),
        model_before: Some(mlp0),
        three_way_id: None,
        three_way_ood: None,
        extracted_ir: Some(ext_ir),
        reconstructed_source: None,
        reconstructed_source_id_check: None,
        edited_source: Some(source_edited.to_string()),
        edited_ir: Some(ir1),
        ir_diff: Some(diff),
        edit_runs: vec![EditRunObservation {
            strategy: "partial_certified_dead_alloc".to_string(),
            succeeded: false,
            diagnostic: Some(diag.clone()),
            edited_model: Some(mlp1),
            weight_diff: None,
            id_eib: Some(id_eib),
            ood_eib: None,
            elapsed_ms: 0.0,
        }],
        diagnostic: Some(diag),
        timings_ms: empty_timings(),
    }
}

fn main() {
    let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixtures_dir = crate_root.join("fixtures");
    let out_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| crate_root.join("observations_v0"));

    // Deterministic 11x11 ID grid (121 pts) and OOD shell grid (96 pts)
    let pts_id = make_eval_grid_2d(11, 1.0);
    let pts_ood = make_ood_shell_grid_2d(11, 1.0, 2.0);

    let cases = vec![
        run_source_roundtrip_and_edit(&pts_id, &pts_ood),
        run_inline_if_hinge_case(&pts_id, &pts_ood),
        run_python_trained_hinge_case(
            &fixtures_dir.join("python_trained_hinge_2d.json"),
            &pts_id,
            &pts_ood,
        ),
        run_python_trained_curved_refusal_case(
            &fixtures_dir.join("python_trained_curved_2d.json"),
            &pts_id,
        ),
        run_expected_failure_case(
            "F1_fail_syntax_type_error",
            "Type mismatch in Cerune Source rejected by Cerune frontend",
            "fn bad(x0: f64) -> f64 { return true; }\n",
            "bad",
            SingleLayerReLUBackendConfig::default(),
        ),
        run_expected_failure_case(
            "F2_fail_unsupported_loop",
            "Valid Cerune `while` loop rejected as outside pure 1-layer numerical HIR subset",
            "fn looped(x0: f64) -> f64 {\n    mut s: f64 = 0.0;\n    while s < 3.0 { s = s + x0; }\n    return s;\n}\n",
            "looped",
            SingleLayerReLUBackendConfig::default(),
        ),
        run_expected_failure_case(
            "F3_fail_nonlinear_product",
            "Pure bilinear product `x0 * x1` rejected as IrRepresentationLimit for 1-layer CPWL IR",
            "fn prod(x0: f64, x1: f64) -> f64 { return x0 * x1; }\n",
            "prod",
            SingleLayerReLUBackendConfig::default(),
        ),
        run_expected_failure_case(
            "F4_fail_discontinuous_step",
            "Discontinuous step `if x0 > 0.0 { return 1.0; } return 0.0;` rejected as MathematicalInexpressibility",
            "fn step(x0: f64) -> f64 {\n    if x0 > 0.0 { return 1.0; }\n    return 0.0;\n}\n",
            "step",
            SingleLayerReLUBackendConfig::default(),
        ),
        run_expected_failure_case(
            "F5_fail_backend_capacity_limit",
            "Valid 3-hinge IR rejected when target backend has max_hidden_units=2",
            "fn relu(z: f64) -> f64 { if z > 0.0 { return z; } return 0.0; }\nfn three(x0: f64, x1: f64) -> f64 { return relu(x0 - 0.1) + relu(-x0 - 0.1) + relu(x1 - 0.1); }\n",
            "three",
            SingleLayerReLUBackendConfig {
                max_hidden_units: 2,
                reserved_dead_lanes: 0,
                dead_lane_bias: -50.0,
            },
        ),
        run_empty_edit_region_failure_case(&pts_id),
    ];

    write_observation_bundle(&out_dir, CERUNE_REV, &cases).expect("write observation bundle");

    for c in &cases {
        let diag_str = c
            .diagnostic
            .as_ref()
            .map(|d| format!("{:?}", d.category))
            .unwrap_or_else(|| "NONE".to_string());
        println!(
            "[{:44}] expected={:16} actual={:7} diag={}",
            c.case_id, c.expected_outcome, c.actual_outcome, diag_str
        );
        if let Some(tw) = &c.three_way_id {
            println!(
                "    3way ID  : hir_vs_ir={:.2e} ({:?}) ir_vs_nn={:.2e} ({:?}) hir_vs_nn={:.2e} ({:?})",
                tw.hir_vs_ir_max_diff.value,
                tw.hir_vs_ir_max_diff.tier,
                tw.ir_vs_nn_max_diff.value,
                tw.ir_vs_nn_max_diff.tier,
                tw.hir_vs_nn_max_diff.value,
                tw.hir_vs_nn_max_diff.tier
            );
        }
        if let Some(rc) = &c.reconstructed_source_id_check {
            println!(
                "    Recon ID : hir_vs_nn={:.2e} ({:?})",
                rc.hir_vs_nn_max_diff.value, rc.hir_vs_nn_max_diff.tier
            );
        }
        for er in &c.edit_runs {
            if let (Some(id), Some(ood)) = (&er.id_eib, &er.ood_eib) {
                println!(
                    "    Edit {:28}: ok={} ID(pass={}, E={:.2e}, I={:.2e}) OOD(pass={}, E={:.2e}, I={:.2e}) changed_params={}",
                    er.strategy,
                    er.succeeded,
                    id.passed,
                    id.mae_e.value,
                    id.mae_i.value,
                    ood.passed,
                    ood.mae_e.value,
                    ood.mae_i.value,
                    er.weight_diff.as_ref().map(|w| w.changed_param_count).unwrap_or(0)
                );
            } else {
                println!(
                    "    Edit {:28}: ok={} diag={:?}",
                    er.strategy,
                    er.succeeded,
                    er.diagnostic.as_ref().map(|d| d.category)
                );
            }
        }
    }
    println!("Wrote observation bundle to {}", out_dir.display());
}
