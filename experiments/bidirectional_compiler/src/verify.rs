//! Independent verification harness:
//!   1. 3-way execution parity: Cerune HIR Executor vs Independent IR Interpreter vs ReLU MLP Forward.
//!   2. Pre-frozen (E, I, B) bidirectional falsification on ID & OOD (rejects empty E or I).

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::model::ReLUMLP;
use crate::partial_patch::{BundleDiffOp, SemanticIrDiff};
use crate::semantic_ir::{ModelSemanticIR, UnroundedMetric, dot, unrounded_metric};

pub fn make_eval_grid_2d(steps: usize, radius: f64) -> Vec<Vec<f64>> {
    let mut pts = Vec::with_capacity(steps * steps);
    for iy in 0..steps {
        let y = -radius + 2.0 * radius * (iy as f64) / ((steps - 1) as f64);
        for ix in 0..steps {
            let x = -radius + 2.0 * radius * (ix as f64) / ((steps - 1) as f64);
            pts.push(vec![x, y]);
        }
    }
    pts
}

pub fn make_ood_shell_grid_2d(steps: usize, inner_r: f64, outer_r: f64) -> Vec<Vec<f64>> {
    let mut pts = Vec::new();
    for iy in 0..steps {
        let y = -outer_r + 2.0 * outer_r * (iy as f64) / ((steps - 1) as f64);
        for ix in 0..steps {
            let x = -outer_r + 2.0 * outer_r * (ix as f64) / ((steps - 1) as f64);
            if x.abs().max(y.abs()) > inner_r {
                pts.push(vec![x, y]);
            }
        }
    }
    pts
}

/// Execute a pure Cerune function via Cerune's real frontend + official HIR Executor
/// (`cerune_lang::compile_to_ir` + `cerune_lang::ir_executor::run`).
pub fn eval_cerune_source_via_hir_executor(
    source: &str,
    function_name: &str,
    points: &[Vec<f64>],
) -> Result<Vec<f64>, CompilerDiagnostic> {
    let mut harness = String::from(source);
    harness.push_str("\nfn main() -> void {\n");
    for pt in points {
        let args: Vec<String> = pt
            .iter()
            .map(|v| {
                if *v == 0.0 {
                    "0.0".to_string()
                } else {
                    let s = format!("{v:.17}");
                    let t = s.trim_end_matches('0');
                    if t.ends_with('.') {
                        format!("{t}0")
                    } else {
                        t.to_string()
                    }
                }
            })
            .collect();
        harness.push_str(&format!("    print({function_name}({}));\n", args.join(", ")));
    }
    harness.push_str("}\n");

    let program = cerune_lang::compile_to_ir(&harness).map_err(|d| {
        CompilerDiagnostic::new(
            FailureCategory::SourceSyntaxOrTypeError,
            "hir_executor_compile",
            format!("Cerune compile_to_ir failed on harness: {d:?}"),
            None,
            None,
        )
    })?;
    let stdout = cerune_lang::ir_executor::run(&program).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "hir_executor_run",
            format!("Cerune HIR executor failed: {e:?}"),
            None,
            None,
        )
    })?;

    let mut vals = Vec::with_capacity(points.len());
    for line in stdout.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let v: f64 = t.parse().map_err(|_| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "hir_executor_parse",
                format!("Failed to parse HIR executor float output `{t}`"),
                None,
                None,
            )
        })?;
        vals.push(v);
    }
    if vals.len() != points.len() {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "hir_executor_count",
            format!(
                "Expected {} HIR outputs, got {}",
                points.len(),
                vals.len()
            ),
            None,
            None,
        ));
    }
    Ok(vals)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThreeWayComparison {
    pub num_points: usize,
    pub hir_vs_ir_max_diff: UnroundedMetric,
    pub ir_vs_nn_max_diff: UnroundedMetric,
    pub hir_vs_nn_max_diff: UnroundedMetric,
    pub hir_exec_ms: f64,
    pub ir_exec_ms: f64,
    pub nn_exec_ms: f64,
    pub passed: bool,
}

pub fn compare_three_way(
    source: &str,
    function_name: &str,
    ir: &ModelSemanticIR,
    mlp: &ReLUMLP,
    points: &[Vec<f64>],
    tol: f64,
) -> Result<ThreeWayComparison, CompilerDiagnostic> {
    let t0 = Instant::now();
    let y_hir = eval_cerune_source_via_hir_executor(source, function_name, points)?;
    let hir_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let y_ir: Vec<f64> = points.iter().map(|p| ir.evaluate_one(p)).collect();
    let ir_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let y_nn: Vec<f64> = points.iter().map(|p| mlp.forward_one(p)).collect();
    let nn_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let mut max_hi = 0.0_f64;
    let mut max_in = 0.0_f64;
    let mut max_hn = 0.0_f64;
    for i in 0..points.len() {
        max_hi = max_hi.max((y_hir[i] - y_ir[i]).abs());
        max_in = max_in.max((y_ir[i] - y_nn[i]).abs());
        max_hn = max_hn.max((y_hir[i] - y_nn[i]).abs());
    }

    Ok(ThreeWayComparison {
        num_points: points.len(),
        hir_vs_ir_max_diff: unrounded_metric(max_hi, tol),
        ir_vs_nn_max_diff: unrounded_metric(max_in, tol),
        hir_vs_nn_max_diff: unrounded_metric(max_hn, tol),
        hir_exec_ms: hir_ms,
        ir_exec_ms: ir_ms,
        nn_exec_ms: nn_ms,
        passed: max_hi <= tol && max_in <= tol && max_hn <= tol,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EibVerificationReport {
    pub domain_label: String,
    pub margin_eps: f64,
    pub n_e: usize,
    pub n_i: usize,
    pub n_b: usize,
    pub mae_e: UnroundedMetric,
    pub max_e: UnroundedMetric,
    pub mae_i: UnroundedMetric,
    pub max_i: UnroundedMetric,
    pub passed: bool,
}

fn diff_boundary_distance(diff: &SemanticIrDiff, x: &[f64]) -> f64 {
    let mut min_d = f64::INFINITY;
    for op in &diff.ops {
        let d = match op {
            BundleDiffOp::ScaleSlope { normal, offset, .. }
            | BundleDiffOp::AddNewHinge { normal, offset, .. } => (dot(normal, x) + offset).abs(),
            BundleDiffOp::ShiftOffset {
                normal,
                old_offset,
                delta_offset,
                ..
            } => {
                let z = dot(normal, x) + old_offset;
                z.abs().min((z + delta_offset).abs())
            }
        };
        if d < min_d {
            min_d = d;
        }
    }
    min_d
}

/// Pre-frozen (E, I, B) evaluation strictly from `orig_ir` vs `edited_ir` (no leakage).
/// Explicitly fails if `n_e == 0 || n_i == 0` (prevents vacuous passes).
pub fn evaluate_prefrozen_eib(
    domain_label: impl Into<String>,
    orig_model: &ReLUMLP,
    edited_model: &ReLUMLP,
    orig_ir: &ModelSemanticIR,
    edited_ir: &ModelSemanticIR,
    diff: &SemanticIrDiff,
    points: &[Vec<f64>],
    margin_eps: f64,
    pass_tol: f64,
) -> EibVerificationReport {
    let mut n_e = 0usize;
    let mut n_i = 0usize;
    let mut n_b = 0usize;
    let mut sum_e = 0.0_f64;
    let mut max_e = 0.0_f64;
    let mut sum_i = 0.0_f64;
    let mut max_i = 0.0_f64;

    for x in points {
        let dist = diff_boundary_distance(diff, x);
        if dist < margin_eps {
            n_b += 1;
            continue;
        }
        let orig_ir_y = orig_ir.evaluate_one(x);
        let edit_ir_y = edited_ir.evaluate_one(x);
        let y1 = edited_model.forward_one(x);
        if (edit_ir_y - orig_ir_y).abs() > 1.0e-3 {
            n_e += 1;
            // Target delta applied to orig_model (measures faithfulness to IR edit delta)
            let target_y = orig_model.forward_one(x) + (edit_ir_y - orig_ir_y);
            let err = (y1 - target_y).abs();
            sum_e += err;
            max_e = max_e.max(err);
        } else {
            n_i += 1;
            let y0 = orig_model.forward_one(x);
            let err = (y1 - y0).abs();
            sum_i += err;
            max_i = max_i.max(err);
        }
    }

    let mae_e_val = if n_e > 0 { sum_e / (n_e as f64) } else { f64::INFINITY };
    let mae_i_val = if n_i > 0 { sum_i / (n_i as f64) } else { f64::INFINITY };
    let passed = n_e > 0 && n_i > 0 && mae_e_val <= pass_tol && mae_i_val <= pass_tol;

    EibVerificationReport {
        domain_label: domain_label.into(),
        margin_eps,
        n_e,
        n_i,
        n_b,
        mae_e: unrounded_metric(mae_e_val, pass_tol),
        max_e: unrounded_metric(max_e, pass_tol),
        mae_i: unrounded_metric(mae_i_val, pass_tol),
        max_i: unrounded_metric(max_i, pass_tol),
        passed,
    }
}
