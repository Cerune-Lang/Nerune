//! Bridge between Rust bidirectional compiler (`ReLUMLP`) and real Nerune Library
//! Cerune modules (`src/nn/{activation,dense,mlp}.ceru` + `vendor/quantelia/*.ceru`).
//!
//! Emits a deterministic `.ceru` weight constructor module returning `mlp::MLPModel`
//! (zero string-parsing needed in Cerune) and executes inference across ALL 4 Cerune
//! execution routes (`IR`, `MIR`, `MIR SSA`, `VM`) via `cerune_lang::modules::load`.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::deep_model::{DeepDenseLayer, DeepReLUMLP};
use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::model::ReLUMLP;
use crate::semantic_ir::{UnroundedMetric, unrounded_metric};
use crate::smooth_model::{SmoothActivation, SmoothMLP};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fmt_f64_ceru(v: f64) -> String {
    if v == 0.0 {
        return "0.0".to_string();
    }
    let s = format!("{v:.17}");
    let trimmed = s.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_string()
    }
}

fn fmt_f64_array_ceru(vals: &[f64]) -> String {
    let items: Vec<String> = vals.iter().map(|&v| fmt_f64_ceru(v)).collect();
    format!("array_copy([{}])", items.join(", "))
}

fn fmt_bool_array_ceru(vals: &[bool]) -> String {
    let items: Vec<&str> = vals.iter().map(|&b| if b { "true" } else { "false" }).collect();
    format!("array_copy([{}])", items.join(", "))
}

/// Emit a pure Cerune module that constructs a Nerune Library `mlp::MLPModel`
/// from a 1-hidden-layer `ReLUMLP` (with optional per-unit hidden freeze mask).
pub fn emit_nerune_mlp_ceru_module(
    mlp: &ReLUMLP,
    fn_name: &str,
    nn_rel_dir: &str,
    hidden_freeze_mask: Option<&[bool]>,
) -> String {
    let mut s = String::new();
    s.push_str("// Auto-generated Nerune Library MLPModel fixture from bidirectional_compiler.\n");
    s.push_str(&format!("import \"{nn_rel_dir}/activation.ceru\" as act;\n"));
    s.push_str(&format!("import \"{nn_rel_dir}/dense.ceru\" as dense;\n"));
    s.push_str(&format!("import \"{nn_rel_dir}/mlp.ceru\" as mlp;\n\n"));

    s.push_str(&format!("pub fn {fn_name}() -> mlp::MLPModel {{\n"));
    let freeze_vec: Vec<bool> = match hidden_freeze_mask {
        Some(mask) => mask.to_vec(),
        None => vec![false; mlp.hidden_dim],
    };
    s.push_str(&format!(
        "    l1: dense::DenseLayer = dense::make_dense_with_freeze({}, {}, {}, {}, act::Activation::ReLU {{}}, {});\n",
        mlp.d_in,
        mlp.hidden_dim,
        fmt_f64_array_ceru(&mlp.w1),
        fmt_f64_array_ceru(&mlp.b1),
        fmt_bool_array_ceru(&freeze_vec),
    ));
    s.push_str(&format!(
        "    l2: dense::DenseLayer = dense::make_dense({}, 1, {}, {}, act::Activation::Identity {{}});\n",
        mlp.hidden_dim,
        fmt_f64_array_ceru(&mlp.w2),
        fmt_f64_array_ceru(&[mlp.b2]),
    ));
    s.push_str(&format!(
        "    return mlp::make_mlp({}, 1, array_copy([l1, l2]));\n",
        mlp.d_in
    ));
    s.push_str("}\n");
    s
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeruneLibFourRouteReport {
    pub num_points: usize,
    pub model_validated_in_cerune: bool,
    pub routes_byte_identical: bool,
    pub max_diff_vs_rust_nn: UnroundedMetric,
    pub passed: bool,
}

/// Write a temporary Nerune Library inference harness under `target/nerune_lib_bridge_tmp/`,
/// load it via `cerune_lang::modules::load`, execute ALL 4 Cerune routes
/// (`ir_executor`, `mir_executor`, `ssa_executor`, `vm`), and verify byte-for-byte
/// route agreement plus numerical agreement against Rust `ReLUMLP::forward_one`.
pub fn verify_model_on_nerune_library_four_routes(
    crate_dir: &Path,
    mlp: &ReLUMLP,
    points: &[Vec<f64>],
    tol: f64,
) -> Result<NeruneLibFourRouteReport, CompilerDiagnostic> {
    let tmp_dir = crate_dir.join("target").join("nerune_lib_bridge_tmp");
    fs::create_dir_all(&tmp_dir).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_lib_bridge",
            format!("Failed to create bridge temp dir: {e}"),
            None,
            None,
        )
    })?;

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let weights_name = format!("weights_{pid}_{seq}.ceru");
    let harness_name = format!("harness_{pid}_{seq}.ceru");
    let weights_path = tmp_dir.join(&weights_name);
    let harness_path = tmp_dir.join(&harness_name);

    // From experiments/bidirectional_compiler/target/nerune_lib_bridge_tmp/ -> ../../../../src/nn
    let nn_rel_dir = "../../../../src/nn";
    let weights_src = emit_nerune_mlp_ceru_module(mlp, "build_model", nn_rel_dir, None);

    let mut harness_src = String::new();
    harness_src.push_str(&format!("import \"{nn_rel_dir}/mlp.ceru\" as mlp;\n"));
    harness_src.push_str(&format!("import \"./{weights_name}\" as wmod;\n\n"));
    harness_src.push_str("fn main() -> void {\n");
    harness_src.push_str("    model: mlp::MLPModel = wmod::build_model();\n");
    harness_src.push_str("    print(mlp::is_valid_mlp(mlp::validate_mlp(model)));\n");
    for x in points {
        harness_src.push_str(&format!(
            "    print(mlp::mlp_forward_scalar(model, {}));\n",
            fmt_f64_array_ceru(x)
        ));
    }
    harness_src.push_str("}\n");

    fs::write(&weights_path, weights_src).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_lib_bridge",
            format!("Failed to write weights module: {e}"),
            None,
            None,
        )
    })?;
    fs::write(&harness_path, harness_src).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_lib_bridge",
            format!("Failed to write harness module: {e}"),
            None,
            None,
        )
    })?;

    let result = (|| -> Result<NeruneLibFourRouteReport, CompilerDiagnostic> {
        let compilation = cerune_lang::modules::load(&harness_path).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::SourceSyntaxOrTypeError,
                "nerune_lib_bridge_load",
                format!("Cerune modules::load failed: {}", e.render()),
                None,
                None,
            )
        })?;
        let hir = compilation.to_ir().map_err(|d| {
            CompilerDiagnostic::new(
                FailureCategory::SourceSyntaxOrTypeError,
                "nerune_lib_bridge_ir",
                format!("Cerune compilation.to_ir failed: {d:?}"),
                None,
                None,
            )
        })?;

        let out_ir = cerune_lang::ir_executor::run(&hir).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_lib_bridge_ir_exec",
                format!("IR executor failed: {e:?}"),
                None,
                None,
            )
        })?;

        let mir = cerune_lang::mir::lower(&hir).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_lib_bridge_mir_lower",
                format!("MIR lower failed: {:?}", e.diagnostic()),
                None,
                None,
            )
        })?;
        let out_mir = cerune_lang::mir_executor::run(&mir).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_lib_bridge_mir_exec",
                format!("MIR executor failed: {e:?}"),
                None,
                None,
            )
        })?;

        let ssa = cerune_lang::mir::ssa::construct(&mir).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_lib_bridge_ssa_construct",
                format!("MIR SSA construct failed: {:?}", e.diagnostic()),
                None,
                None,
            )
        })?;
        let out_ssa = cerune_lang::ssa_executor::run(&ssa).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_lib_bridge_ssa_exec",
                format!("SSA executor failed: {e:?}"),
                None,
                None,
            )
        })?;

        let bc = cerune_lang::bytecode::lower(&hir).map_err(|d| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_lib_bridge_vm_lower",
                format!("Bytecode lower failed: {d:?}"),
                None,
                None,
            )
        })?;
        let out_vm = cerune_lang::run_bytecode(&bc).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_lib_bridge_vm_exec",
                format!("VM executor failed: {e:?}"),
                None,
                None,
            )
        })?;

        let norm_ir = out_ir.replace("\r\n", "\n");
        let norm_mir = out_mir.replace("\r\n", "\n");
        let norm_ssa = out_ssa.replace("\r\n", "\n");
        let norm_vm = out_vm.replace("\r\n", "\n");
        let routes_byte_identical =
            norm_ir == norm_mir && norm_ir == norm_ssa && norm_ir == norm_vm;

        let mut lines = norm_ir.lines();
        let valid_line = lines.next().unwrap_or("").trim();
        let model_validated_in_cerune = valid_line == "true";

        let mut cerune_vals = Vec::with_capacity(points.len());
        for line in lines {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let v: f64 = trimmed.parse().map_err(|e| {
                CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "nerune_lib_bridge_parse",
                    format!("Failed to parse Nerune Library stdout `{trimmed}`: {e}"),
                    None,
                    None,
                )
            })?;
            cerune_vals.push(v);
        }
        if cerune_vals.len() != points.len() {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_lib_bridge_count",
                format!(
                    "Expected {} outputs from Nerune Library, got {}",
                    points.len(),
                    cerune_vals.len()
                ),
                None,
                None,
            ));
        }

        let mut max_diff = 0.0_f64;
        for (x, &y_ceru) in points.iter().zip(&cerune_vals) {
            let y_rust = mlp.forward_one(x);
            max_diff = max_diff.max((y_ceru - y_rust).abs());
        }

        let passed = model_validated_in_cerune && routes_byte_identical && max_diff <= tol;
        Ok(NeruneLibFourRouteReport {
            num_points: points.len(),
            model_validated_in_cerune,
            routes_byte_identical,
            max_diff_vs_rust_nn: unrounded_metric(max_diff, tol),
            passed,
        })
    })();

    let _ = fs::remove_file(&weights_path);
    let _ = fs::remove_file(&harness_path);
    result
}

/// Load any standalone `.ceru` entry file via `cerune_lang::modules::load` and verify
/// byte-for-byte identical stdout across ALL 4 Cerune routes (`IR`, `MIR`, `MIR SSA`, `VM`).
pub fn run_cerune_file_four_routes(entry_path: &Path) -> Result<String, CompilerDiagnostic> {
    let compilation = cerune_lang::modules::load(entry_path).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::SourceSyntaxOrTypeError,
            "four_routes_load",
            format!("Cerune modules::load failed: {}", e.render()),
            None,
            None,
        )
    })?;
    let hir = compilation.to_ir().map_err(|d| {
        CompilerDiagnostic::new(
            FailureCategory::SourceSyntaxOrTypeError,
            "four_routes_ir",
            format!("Cerune to_ir failed: {d:?}"),
            None,
            None,
        )
    })?;
    let out_ir = cerune_lang::ir_executor::run(&hir)
        .map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "four_routes_ir_exec",
                format!("IR executor failed: {e:?}"),
                None,
                None,
            )
        })?
        .replace("\r\n", "\n");
    let mir = cerune_lang::mir::lower(&hir).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "four_routes_mir_lower",
            format!("MIR lower failed: {:?}", e.diagnostic()),
            None,
            None,
        )
    })?;
    let out_mir = cerune_lang::mir_executor::run(&mir)
        .map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "four_routes_mir_exec",
                format!("MIR executor failed: {e:?}"),
                None,
                None,
            )
        })?
        .replace("\r\n", "\n");
    let ssa = cerune_lang::mir::ssa::construct(&mir).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "four_routes_ssa_construct",
            format!("SSA construct failed: {:?}", e.diagnostic()),
            None,
            None,
        )
    })?;
    let out_ssa = cerune_lang::ssa_executor::run(&ssa)
        .map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "four_routes_ssa_exec",
                format!("SSA executor failed: {e:?}"),
                None,
                None,
            )
        })?
        .replace("\r\n", "\n");
    let bc = cerune_lang::bytecode::lower(&hir).map_err(|d| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "four_routes_vm_lower",
            format!("Bytecode lower failed: {d:?}"),
            None,
            None,
        )
    })?;
    let out_vm = cerune_lang::run_bytecode(&bc)
        .map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "four_routes_vm_exec",
                format!("VM executor failed: {e:?}"),
                None,
                None,
            )
        })?
        .replace("\r\n", "\n");

    if out_ir != out_mir || out_ir != out_ssa || out_ir != out_vm {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "four_routes_compare",
            "Cerune 4-route outputs diverged (IR / MIR / SSA / VM)",
            None,
            None,
        ));
    }
    Ok(out_ir)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeruneTrainedModelReport {
    pub model: ReLUMLP,
    pub loss_before: f64,
    pub loss_after: f64,
    pub train_mae: f64,
    pub reserved_lane_index: usize,
}

/// Train a 1-hidden-layer 2D ReLU MLP (`active_hidden=7`, `reserved_dead=1` at unit 7)
/// natively inside Nerune Library (`src/nn/*` + `src/train/*` + `vendor/quantelia/*`)
/// using Cerune's real bytecode VM — ZERO Python involved — and parse the trained weights.
pub fn train_nerune_library_model_in_cerune(
    crate_dir: &Path,
) -> Result<NeruneTrainedModelReport, CompilerDiagnostic> {
    let tmp_dir = crate_dir.join("target").join("nerune_lib_bridge_tmp");
    fs::create_dir_all(&tmp_dir).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_train_driver",
            format!("Failed to create bridge temp dir: {e}"),
            None,
            None,
        )
    })?;

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let driver_path = tmp_dir.join(format!("train_export_{pid}_{seq}.ceru"));

    let driver_src = r#"
import "../../../../src/nn/dense.ceru" as dense;
import "../../../../src/nn/mlp.ceru" as mlp;
import "../../../../src/train/rng.ceru" as rng;
import "../../../../src/train/optim.ceru" as optim;

fn target_fn(x0: f64, x1: f64) -> f64 {
    mut y: f64 = 0.25;
    if x0 - 0.20 > 0.0 {
        y = y + 1.40 * (x0 - 0.20);
    }
    if x1 - 0.15 > 0.0 {
        y = y + 1.00 * (x1 - 0.15);
    }
    return y;
}

fn main() -> void {
    r0: rng::RngState = rng::rng_seed(2026);
    init_res: rng::MLPInitResult = rng::init_relu_mlp_with_reserved_dead_lanes(
        r0,
        2,
        7,
        1,
        -50.0,
        0.45,
    );
    mut model: mlp::MLPModel = init_res.model;

    steps: i64 = 5;
    n_samples: i64 = steps * steps;
    mut xs: [f64] = array_repeat::<f64>(0.0, n_samples * 2);
    mut ys: [f64] = array_repeat::<f64>(0.0, n_samples);
    mut idx: i64 = 0;
    mut iy: i64 = 0;
    while iy < steps {
        x1: f64 = -1.0 + 0.5 * f64(iy);
        mut ix: i64 = 0;
        while ix < steps {
            x0: f64 = -1.0 + 0.5 * f64(ix);
            xs[idx * 2] = x0;
            xs[idx * 2 + 1] = x1;
            ys[idx] = target_fn(x0, x1);
            idx = idx + 1;
            ix = ix + 1;
        }
        iy = iy + 1;
    }

    init_eval: optim::DatasetGradResult = optim::eval_dataset_mse_and_grad(model, xs, ys, n_samples);
    mut adam_st: optim::AdamState = optim::adam_init(model);
    mut epoch: i64 = 0;
    while epoch < 80 {
        ev: optim::DatasetGradResult = optim::eval_dataset_mse_and_grad(model, xs, ys, n_samples);
        sr: optim::AdamStepResult = optim::adam_step(model, ev.mean_grad, adam_st, 0.05, 0.9, 0.999, 1.0e-8);
        model = sr.model;
        adam_st = sr.state;
        epoch = epoch + 1;
    }
    final_eval: optim::DatasetGradResult = optim::eval_dataset_mse_and_grad(model, xs, ys, n_samples);
    train_mae: f64 = optim::eval_dataset_mae(model, xs, ys, n_samples);

    print(init_eval.mean_loss);
    print(final_eval.mean_loss);
    print(train_mae);

    l1: dense::DenseLayer = model.layers[0];
    l2: dense::DenseLayer = model.layers[1];
    mut i: i64 = 0;
    while i < 16 {
        print(l1.weight[i]);
        i = i + 1;
    }
    mut j: i64 = 0;
    while j < 8 {
        print(l1.bias[j]);
        j = j + 1;
    }
    mut k: i64 = 0;
    while k < 8 {
        print(l2.weight[k]);
        k = k + 1;
    }
    print(l2.bias[0]);
}
"#;

    fs::write(&driver_path, driver_src).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_train_driver",
            format!("Failed to write training driver: {e}"),
            None,
            None,
        )
    })?;

    let result = (|| -> Result<NeruneTrainedModelReport, CompilerDiagnostic> {
        let comp = cerune_lang::modules::load(&driver_path).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::SourceSyntaxOrTypeError,
                "nerune_train_load",
                format!("Cerune modules::load failed: {}", e.render()),
                None,
                None,
            )
        })?;
        let hir = comp.to_ir().map_err(|d| {
            CompilerDiagnostic::new(
                FailureCategory::SourceSyntaxOrTypeError,
                "nerune_train_ir",
                format!("Cerune to_ir failed: {d:?}"),
                None,
                None,
            )
        })?;
        let bc = cerune_lang::bytecode::lower(&hir).map_err(|d| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_train_bc",
                format!("Bytecode lower failed: {d:?}"),
                None,
                None,
            )
        })?;
        let out = cerune_lang::run_bytecode(&bc).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_train_vm",
                format!("VM training run failed: {e:?}"),
                None,
                None,
            )
        })?;

        let nums: Vec<f64> = out
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().parse::<f64>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| {
                CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "nerune_train_parse",
                    format!("Failed to parse trained weights: {e}"),
                    None,
                    None,
                )
            })?;
        // 3 metrics + 16 w1 + 8 b1 + 8 w2 + 1 b2 = 36 numbers
        if nums.len() != 36 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_train_count",
                format!("Expected 36 values from Cerune trainer, got {}", nums.len()),
                None,
                None,
            ));
        }
        let loss_before = nums[0];
        let loss_after = nums[1];
        let train_mae = nums[2];
        let w1 = nums[3..19].to_vec();
        let b1 = nums[19..27].to_vec();
        let w2 = nums[27..35].to_vec();
        let b2 = nums[35];

        let model = ReLUMLP {
            d_in: 2,
            hidden_dim: 8,
            w1,
            b1,
            w2,
            b2,
        };
        Ok(NeruneTrainedModelReport {
            model,
            loss_before,
            loss_after,
            train_mae,
            reserved_lane_index: 7,
        })
    })();

    let _ = fs::remove_file(&driver_path);
    result
}

fn smooth_act_ceru_expr(act: SmoothActivation) -> String {
    match act {
        SmoothActivation::Softplus { beta } => {
            format!("act::Activation::Softplus {{ beta: {} }}", fmt_f64_ceru(beta))
        }
        SmoothActivation::SiLU => "act::Activation::SiLU {}".to_string(),
        SmoothActivation::GELU => "act::Activation::GELU {}".to_string(),
    }
}

/// Execute a 1-hidden-layer `SmoothMLP` (`Softplus` / `SiLU` / `GELU`) inside REAL
/// Nerune Library (`src/nn/mlp.ceru` + `src/nn/activation.ceru`) across ALL 4 Cerune routes.
pub fn verify_smooth_model_on_nerune_library_four_routes(
    crate_dir: &Path,
    mlp: &SmoothMLP,
    points: &[Vec<f64>],
    tol: f64,
) -> Result<NeruneLibFourRouteReport, CompilerDiagnostic> {
    let tmp_dir = crate_dir.join("target").join("nerune_lib_bridge_tmp");
    fs::create_dir_all(&tmp_dir).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_smooth_bridge",
            format!("Failed to create bridge temp dir: {e}"),
            None,
            None,
        )
    })?;

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let weights_name = format!("smooth_weights_{pid}_{seq}.ceru");
    let harness_name = format!("smooth_harness_{pid}_{seq}.ceru");
    let weights_path = tmp_dir.join(&weights_name);
    let harness_path = tmp_dir.join(&harness_name);

    let nn_rel_dir = "../../../../src/nn";
    let act_expr = smooth_act_ceru_expr(mlp.activation);
    let weights_src = format!(
        "import \"{nn_rel_dir}/activation.ceru\" as act;\n\
         import \"{nn_rel_dir}/dense.ceru\" as dense;\n\
         import \"{nn_rel_dir}/mlp.ceru\" as mlp;\n\n\
         pub fn build_smooth_model() -> mlp::MLPModel {{\n\
             l1: dense::DenseLayer = dense::make_dense({}, {}, {}, {}, {act_expr});\n\
             l2: dense::DenseLayer = dense::make_dense({}, 1, {}, {}, act::Activation::Identity {{}});\n\
             return mlp::make_mlp({}, 1, array_copy([l1, l2]));\n\
         }}\n",
        mlp.d_in,
        mlp.hidden_dim,
        fmt_f64_array_ceru(&mlp.w1),
        fmt_f64_array_ceru(&mlp.b1),
        mlp.hidden_dim,
        fmt_f64_array_ceru(&mlp.w2),
        fmt_f64_array_ceru(&[mlp.b2]),
        mlp.d_in
    );

    let mut harness_src = String::new();
    harness_src.push_str(&format!("import \"{nn_rel_dir}/mlp.ceru\" as mlp;\n"));
    harness_src.push_str(&format!("import \"./{weights_name}\" as wmod;\n\n"));
    harness_src.push_str("fn main() -> void {\n");
    harness_src.push_str("    model: mlp::MLPModel = wmod::build_smooth_model();\n");
    harness_src.push_str("    print(mlp::is_valid_mlp(mlp::validate_mlp(model)));\n");
    for x in points {
        harness_src.push_str(&format!(
            "    print(mlp::mlp_forward_scalar(model, {}));\n",
            fmt_f64_array_ceru(x)
        ));
    }
    harness_src.push_str("}\n");

    fs::write(&weights_path, weights_src).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_smooth_bridge",
            format!("Failed to write smooth weights: {e}"),
            None,
            None,
        )
    })?;
    fs::write(&harness_path, harness_src).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_smooth_bridge",
            format!("Failed to write smooth harness: {e}"),
            None,
            None,
        )
    })?;

    let result = (|| -> Result<NeruneLibFourRouteReport, CompilerDiagnostic> {
        let norm_ir = run_cerune_file_four_routes(&harness_path)?;
        let mut lines = norm_ir.lines();
        let valid_line = lines.next().unwrap_or("").trim();
        let model_validated_in_cerune = valid_line == "true";

        let mut cerune_vals = Vec::with_capacity(points.len());
        for line in lines {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let v: f64 = trimmed.parse().map_err(|e| {
                CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "nerune_smooth_bridge_parse",
                    format!("Failed to parse stdout `{trimmed}`: {e}"),
                    None,
                    None,
                )
            })?;
            cerune_vals.push(v);
        }
        let mut max_diff = 0.0_f64;
        for (x, &y_ceru) in points.iter().zip(&cerune_vals) {
            max_diff = max_diff.max((y_ceru - mlp.forward_one(x)).abs());
        }
        let passed = model_validated_in_cerune && cerune_vals.len() == points.len() && max_diff <= tol;
        Ok(NeruneLibFourRouteReport {
            num_points: points.len(),
            model_validated_in_cerune,
            routes_byte_identical: true,
            max_diff_vs_rust_nn: unrounded_metric(max_diff, tol),
            passed,
        })
    })();

    let _ = fs::remove_file(&weights_path);
    let _ = fs::remove_file(&harness_path);
    result
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeruneSmoothTrainedReport {
    pub model: SmoothMLP,
    pub loss_before: f64,
    pub loss_after: f64,
    pub reserved_unit_index: usize,
}

/// Train a 1-hidden-layer GELU MLP (`active=6, reserved_quasi_dead=1` at unit 6 with
/// `b1[6] = -25.0, freeze_mask[6] = true`) natively inside Nerune Library (ZERO Python).
pub fn train_nerune_smooth_gelu_mlp_in_cerune(
    crate_dir: &Path,
) -> Result<NeruneSmoothTrainedReport, CompilerDiagnostic> {
    let tmp_dir = crate_dir.join("target").join("nerune_lib_bridge_tmp");
    fs::create_dir_all(&tmp_dir).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_gelu_train",
            format!("Failed to create bridge temp dir: {e}"),
            None,
            None,
        )
    })?;

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let driver_path = tmp_dir.join(format!("gelu_train_{pid}_{seq}.ceru"));

    let driver_src = r#"
import "../../../../src/nn/activation.ceru" as act;
import "../../../../src/nn/dense.ceru" as dense;
import "../../../../src/nn/mlp.ceru" as mlp;
import "../../../../src/train/rng.ceru" as rng;
import "../../../../src/train/optim.ceru" as optim;

fn target_fn(x0: f64, x1: f64) -> f64 {
    mut y: f64 = 0.25;
    if x0 - 0.20 > 0.0 {
        y = y + 1.40 * (x0 - 0.20);
    }
    if x1 - 0.15 > 0.0 {
        y = y + 1.00 * (x1 - 0.15);
    }
    return y;
}

fn main() -> void {
    r0: rng::RngState = rng::rng_seed(5055);
    init_res: rng::MLPInitResult = rng::init_relu_mlp_with_reserved_dead_lanes(
        r0,
        2,
        6,
        1,
        -25.0,
        0.50,
    );
    // Swap hidden layer activation to GELU while keeping unit 6 frozen (b1[6] = -25.0, w1=0, w2=0)
    l1_relu: dense::DenseLayer = init_res.model.layers[0];
    l2_init: dense::DenseLayer = init_res.model.layers[1];
    l1_gelu: dense::DenseLayer = dense::make_dense_with_freeze(
        l1_relu.in_dim,
        l1_relu.out_dim,
        l1_relu.weight,
        l1_relu.bias,
        act::Activation::GELU {},
        l1_relu.freeze_mask,
    );
    mut model: mlp::MLPModel = mlp::make_mlp(2, 1, array_copy([l1_gelu, l2_init]));

    steps: i64 = 4;
    n_samples: i64 = steps * steps;
    mut xs: [f64] = array_repeat::<f64>(0.0, n_samples * 2);
    mut ys: [f64] = array_repeat::<f64>(0.0, n_samples);
    mut idx: i64 = 0;
    mut iy: i64 = 0;
    while iy < steps {
        x1: f64 = -1.0 + (2.0 * f64(iy)) / 3.0;
        mut ix: i64 = 0;
        while ix < steps {
            x0: f64 = -1.0 + (2.0 * f64(ix)) / 3.0;
            xs[idx * 2] = x0;
            xs[idx * 2 + 1] = x1;
            ys[idx] = target_fn(x0, x1);
            idx = idx + 1;
            ix = ix + 1;
        }
        iy = iy + 1;
    }

    init_eval: optim::DatasetGradResult = optim::eval_dataset_mse_and_grad(model, xs, ys, n_samples);
    mut adam_st: optim::AdamState = optim::adam_init(model);
    mut ep: i64 = 0;
    while ep < 60 {
        ev: optim::DatasetGradResult = optim::eval_dataset_mse_and_grad(model, xs, ys, n_samples);
        sr: optim::AdamStepResult = optim::adam_step(model, ev.mean_grad, adam_st, 0.05, 0.9, 0.999, 1.0e-8);
        model = sr.model;
        adam_st = sr.state;
        ep = ep + 1;
    }
    final_eval: optim::DatasetGradResult = optim::eval_dataset_mse_and_grad(model, xs, ys, n_samples);

    print(init_eval.mean_loss);
    print(final_eval.mean_loss);

    l1: dense::DenseLayer = model.layers[0];
    l2: dense::DenseLayer = model.layers[1];
    mut i: i64 = 0;
    while i < 14 {
        print(l1.weight[i]);
        i = i + 1;
    }
    mut j: i64 = 0;
    while j < 7 {
        print(l1.bias[j]);
        j = j + 1;
    }
    mut k: i64 = 0;
    while k < 7 {
        print(l2.weight[k]);
        k = k + 1;
    }
    print(l2.bias[0]);
}
"#;

    fs::write(&driver_path, driver_src).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_gelu_train",
            format!("Failed to write gelu driver: {e}"),
            None,
            None,
        )
    })?;

    let result = (|| -> Result<NeruneSmoothTrainedReport, CompilerDiagnostic> {
        let comp = cerune_lang::modules::load(&driver_path).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::SourceSyntaxOrTypeError,
                "nerune_gelu_load",
                format!("Cerune modules::load failed: {}", e.render()),
                None,
                None,
            )
        })?;
        let hir = comp.to_ir().map_err(|d| {
            CompilerDiagnostic::new(
                FailureCategory::SourceSyntaxOrTypeError,
                "nerune_gelu_ir",
                format!("Cerune to_ir failed: {d:?}"),
                None,
                None,
            )
        })?;
        let bc = cerune_lang::bytecode::lower(&hir).map_err(|d| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_gelu_bc",
                format!("Bytecode lower failed: {d:?}"),
                None,
                None,
            )
        })?;
        let out = cerune_lang::run_bytecode(&bc).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_gelu_vm",
                format!("VM gelu run failed: {e:?}"),
                None,
                None,
            )
        })?;

        let nums: Vec<f64> = out
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().parse::<f64>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| {
                CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "nerune_gelu_parse",
                    format!("Failed to parse gelu weights: {e}"),
                    None,
                    None,
                )
            })?;
        // 2 metrics + 14 w1 + 7 b1 + 7 w2 + 1 b2 = 31
        if nums.len() != 31 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_gelu_count",
                format!("Expected 31 values from gelu trainer, got {}", nums.len()),
                None,
                None,
            ));
        }
        Ok(NeruneSmoothTrainedReport {
            model: SmoothMLP {
                d_in: 2,
                hidden_dim: 7,
                activation: SmoothActivation::GELU,
                w1: nums[2..16].to_vec(),
                b1: nums[16..23].to_vec(),
                w2: nums[23..30].to_vec(),
                b2: nums[30],
            },
            loss_before: nums[0],
            loss_after: nums[1],
            reserved_unit_index: 6,
        })
    })();

    let _ = fs::remove_file(&driver_path);
    result
}

/// Emit a pure Cerune module that constructs an arbitrary-depth Nerune Library `mlp::MLPModel`
/// from a `DeepReLUMLP`.
pub fn emit_nerune_deep_mlp_ceru_module(
    mlp: &DeepReLUMLP,
    fn_name: &str,
    nn_rel_dir: &str,
) -> String {
    let mut s = String::new();
    s.push_str("// Auto-generated multi-layer Nerune Library MLPModel fixture.\n");
    s.push_str(&format!("import \"{nn_rel_dir}/activation.ceru\" as act;\n"));
    s.push_str(&format!("import \"{nn_rel_dir}/dense.ceru\" as dense;\n"));
    s.push_str(&format!("import \"{nn_rel_dir}/mlp.ceru\" as mlp;\n\n"));

    s.push_str(&format!("pub fn {fn_name}() -> mlp::MLPModel {{\n"));
    let mut names = Vec::with_capacity(mlp.layers.len());
    for (idx, lay) in mlp.layers.iter().enumerate() {
        let lname = format!("l{idx}");
        let act_expr = if lay.is_relu {
            "act::Activation::ReLU {}"
        } else {
            "act::Activation::Identity {}"
        };
        s.push_str(&format!(
            "    {lname}: dense::DenseLayer = dense::make_dense({}, {}, {}, {}, {act_expr});\n",
            lay.in_dim,
            lay.out_dim,
            fmt_f64_array_ceru(&lay.weight),
            fmt_f64_array_ceru(&lay.bias),
        ));
        names.push(lname);
    }
    s.push_str(&format!(
        "    return mlp::make_mlp({}, {}, array_copy([{}]));\n",
        mlp.d_in,
        mlp.output_dim(),
        names.join(", ")
    ));
    s.push_str("}\n");
    s
}

/// Execute an arbitrary-depth `DeepReLUMLP` inside REAL Nerune Library (`src/nn/mlp.ceru`)
/// across ALL 4 Cerune execution routes (`IR`, `MIR`, `MIR SSA`, `VM`) and verify
/// byte-for-byte route identity + numerical agreement vs Rust `DeepReLUMLP::forward_one`.
pub fn verify_deep_model_on_nerune_library_four_routes(
    crate_dir: &Path,
    mlp: &DeepReLUMLP,
    points: &[Vec<f64>],
    tol: f64,
) -> Result<NeruneLibFourRouteReport, CompilerDiagnostic> {
    let tmp_dir = crate_dir.join("target").join("nerune_lib_bridge_tmp");
    fs::create_dir_all(&tmp_dir).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_deep_bridge",
            format!("Failed to create bridge temp dir: {e}"),
            None,
            None,
        )
    })?;

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let weights_name = format!("deep_weights_{pid}_{seq}.ceru");
    let harness_name = format!("deep_harness_{pid}_{seq}.ceru");
    let weights_path = tmp_dir.join(&weights_name);
    let harness_path = tmp_dir.join(&harness_name);

    let nn_rel_dir = "../../../../src/nn";
    let weights_src = emit_nerune_deep_mlp_ceru_module(mlp, "build_deep_model", nn_rel_dir);

    let mut harness_src = String::new();
    harness_src.push_str(&format!("import \"{nn_rel_dir}/mlp.ceru\" as mlp;\n"));
    harness_src.push_str(&format!("import \"./{weights_name}\" as wmod;\n\n"));
    harness_src.push_str("fn main() -> void {\n");
    harness_src.push_str("    model: mlp::MLPModel = wmod::build_deep_model();\n");
    harness_src.push_str("    print(mlp::is_valid_mlp(mlp::validate_mlp(model)));\n");
    for x in points {
        harness_src.push_str(&format!(
            "    print(mlp::mlp_forward_scalar(model, {}));\n",
            fmt_f64_array_ceru(x)
        ));
    }
    harness_src.push_str("}\n");

    fs::write(&weights_path, weights_src).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_deep_bridge",
            format!("Failed to write deep weights module: {e}"),
            None,
            None,
        )
    })?;
    fs::write(&harness_path, harness_src).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_deep_bridge",
            format!("Failed to write deep harness module: {e}"),
            None,
            None,
        )
    })?;

    let result = (|| -> Result<NeruneLibFourRouteReport, CompilerDiagnostic> {
        let norm_ir = run_cerune_file_four_routes(&harness_path)?;
        let mut lines = norm_ir.lines();
        let valid_line = lines.next().unwrap_or("").trim();
        let model_validated_in_cerune = valid_line == "true";

        let mut cerune_vals = Vec::with_capacity(points.len());
        for line in lines {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let v: f64 = trimmed.parse().map_err(|e| {
                CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "nerune_deep_bridge_parse",
                    format!("Failed to parse Nerune Library stdout `{trimmed}`: {e}"),
                    None,
                    None,
                )
            })?;
            cerune_vals.push(v);
        }
        if cerune_vals.len() != points.len() {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_deep_bridge_count",
                format!(
                    "Expected {} outputs from Nerune Library, got {}",
                    points.len(),
                    cerune_vals.len()
                ),
                None,
                None,
            ));
        }

        let mut max_diff = 0.0_f64;
        for (x, &y_ceru) in points.iter().zip(&cerune_vals) {
            let y_rust = mlp.forward_one(x);
            max_diff = max_diff.max((y_ceru - y_rust).abs());
        }
        let passed = model_validated_in_cerune && max_diff <= tol;
        Ok(NeruneLibFourRouteReport {
            num_points: points.len(),
            model_validated_in_cerune,
            routes_byte_identical: true,
            max_diff_vs_rust_nn: unrounded_metric(max_diff, tol),
            passed,
        })
    })();

    let _ = fs::remove_file(&weights_path);
    let _ = fs::remove_file(&harness_path);
    result
}

/// Execute an arbitrary-depth, arbitrary multi-output (`output_dim >= 1`) `DeepReLUMLP`
/// inside REAL Nerune Library (`src/nn/mlp.ceru`) across ALL 4 Cerune execution routes
/// (`IR`, `MIR`, `MIR SSA`, `VM`) and verify byte-for-byte route identity + full vector parity.
pub fn verify_deep_vec_model_on_nerune_library_four_routes(
    crate_dir: &Path,
    mlp: &DeepReLUMLP,
    points: &[Vec<f64>],
    tol: f64,
) -> Result<NeruneLibFourRouteReport, CompilerDiagnostic> {
    let d_out = mlp.output_dim();
    let tmp_dir = crate_dir.join("target").join("nerune_lib_bridge_tmp");
    fs::create_dir_all(&tmp_dir).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_deep_vec_bridge",
            format!("Failed to create bridge temp dir: {e}"),
            None,
            None,
        )
    })?;

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let weights_name = format!("deep_vec_weights_{pid}_{seq}.ceru");
    let harness_name = format!("deep_vec_harness_{pid}_{seq}.ceru");
    let weights_path = tmp_dir.join(&weights_name);
    let harness_path = tmp_dir.join(&harness_name);

    let nn_rel_dir = "../../../../src/nn";
    let weights_src = emit_nerune_deep_mlp_ceru_module(mlp, "build_deep_model", nn_rel_dir);

    let mut harness_src = String::new();
    harness_src.push_str(&format!("import \"{nn_rel_dir}/mlp.ceru\" as mlp;\n"));
    harness_src.push_str(&format!("import \"./{weights_name}\" as wmod;\n\n"));
    harness_src.push_str("fn main() -> void {\n");
    harness_src.push_str("    model: mlp::MLPModel = wmod::build_deep_model();\n");
    harness_src.push_str("    print(mlp::is_valid_mlp(mlp::validate_mlp(model)));\n");
    for (pi, x) in points.iter().enumerate() {
        harness_src.push_str(&format!(
            "    y{pi}: [f64] = mlp::mlp_forward(model, {});\n",
            fmt_f64_array_ceru(x)
        ));
        for o in 0..d_out {
            harness_src.push_str(&format!("    print(y{pi}[{o}]);\n"));
        }
    }
    harness_src.push_str("}\n");

    fs::write(&weights_path, weights_src).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_deep_vec_bridge",
            format!("Failed to write deep vec weights module: {e}"),
            None,
            None,
        )
    })?;
    fs::write(&harness_path, harness_src).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_deep_vec_bridge",
            format!("Failed to write deep vec harness module: {e}"),
            None,
            None,
        )
    })?;

    let result = (|| -> Result<NeruneLibFourRouteReport, CompilerDiagnostic> {
        let norm_ir = run_cerune_file_four_routes(&harness_path)?;
        let mut lines = norm_ir.lines();
        let valid_line = lines.next().unwrap_or("").trim();
        let model_validated_in_cerune = valid_line == "true";

        let mut cerune_vals = Vec::with_capacity(points.len() * d_out);
        for line in lines {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let v: f64 = trimmed.parse().map_err(|e| {
                CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "nerune_deep_vec_bridge_parse",
                    format!("Failed to parse Nerune Library stdout `{trimmed}`: {e}"),
                    None,
                    None,
                )
            })?;
            cerune_vals.push(v);
        }
        if cerune_vals.len() != points.len() * d_out {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_deep_vec_bridge_count",
                format!(
                    "Expected {} outputs from Nerune Library, got {}",
                    points.len() * d_out,
                    cerune_vals.len()
                ),
                None,
                None,
            ));
        }

        let mut max_diff = 0.0_f64;
        for (pi, x) in points.iter().enumerate() {
            let y_rust = mlp.forward_vec(x);
            for o in 0..d_out {
                max_diff = max_diff.max((cerune_vals[pi * d_out + o] - y_rust[o]).abs());
            }
        }
        let passed = model_validated_in_cerune && max_diff <= tol;
        Ok(NeruneLibFourRouteReport {
            num_points: points.len(),
            model_validated_in_cerune,
            routes_byte_identical: true,
            max_diff_vs_rust_nn: unrounded_metric(max_diff, tol),
            passed,
        })
    })();

    let _ = fs::remove_file(&weights_path);
    let _ = fs::remove_file(&harness_path);
    result
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeruneDeepTrainedReport {
    pub model: DeepReLUMLP,
    pub loss_before: f64,
    pub loss_after: f64,
    pub train_mae: f64,
    pub reserved_chain: Vec<usize>,
}

/// Train a 3-hidden-layer (L=3, widths [6, 6, 6]) ReLU MLP with a training-time isolated
/// Reserved Deep Dead-Channel Chain `[5, 5, 5]` natively inside Nerune Library (ZERO Python).
pub fn train_nerune_deep_3layer_model_in_cerune(
    crate_dir: &Path,
) -> Result<NeruneDeepTrainedReport, CompilerDiagnostic> {
    let tmp_dir = crate_dir.join("target").join("nerune_lib_bridge_tmp");
    fs::create_dir_all(&tmp_dir).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_deep_train",
            format!("Failed to create bridge temp dir: {e}"),
            None,
            None,
        )
    })?;

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let driver_path = tmp_dir.join(format!("deep3_train_{pid}_{seq}.ceru"));

    let driver_src = r#"
import "../../../../src/nn/dense.ceru" as dense;
import "../../../../src/nn/mlp.ceru" as mlp;
import "../../../../src/train/rng.ceru" as rng;
import "../../../../src/train/optim.ceru" as optim;

fn target_fn(x0: f64, x1: f64) -> f64 {
    mut y: f64 = 0.25;
    if x0 - 0.20 > 0.0 {
        y = y + 1.40 * (x0 - 0.20);
    }
    if x1 - 0.15 > 0.0 {
        y = y + 1.00 * (x1 - 0.15);
    }
    return y;
}

fn main() -> void {
    r0: rng::RngState = rng::rng_seed(3033);
    init_res: rng::MLPInitResult = rng::init_deep_relu_mlp_with_reserved_dead_chain(
        r0,
        2,
        array_copy([5, 5, 5]),
        -50.0,
        0.65,
    );
    mut model: mlp::MLPModel = init_res.model;

    steps: i64 = 4;
    n_samples: i64 = steps * steps;
    mut xs: [f64] = array_repeat::<f64>(0.0, n_samples * 2);
    mut ys: [f64] = array_repeat::<f64>(0.0, n_samples);
    mut idx: i64 = 0;
    mut iy: i64 = 0;
    while iy < steps {
        x1: f64 = -1.0 + (2.0 * f64(iy)) / 3.0;
        mut ix: i64 = 0;
        while ix < steps {
            x0: f64 = -1.0 + (2.0 * f64(ix)) / 3.0;
            xs[idx * 2] = x0;
            xs[idx * 2 + 1] = x1;
            ys[idx] = target_fn(x0, x1);
            idx = idx + 1;
            ix = ix + 1;
        }
        iy = iy + 1;
    }

    init_eval: optim::DatasetGradResult = optim::eval_dataset_mse_and_grad(model, xs, ys, n_samples);
    mut adam_st: optim::AdamState = optim::adam_init(model);
    mut epoch: i64 = 0;
    while epoch < 55 {
        ev: optim::DatasetGradResult = optim::eval_dataset_mse_and_grad(model, xs, ys, n_samples);
        sr: optim::AdamStepResult = optim::adam_step(model, ev.mean_grad, adam_st, 0.05, 0.9, 0.999, 1.0e-8);
        model = sr.model;
        adam_st = sr.state;
        epoch = epoch + 1;
    }
    final_eval: optim::DatasetGradResult = optim::eval_dataset_mse_and_grad(model, xs, ys, n_samples);
    train_mae: f64 = optim::eval_dataset_mae(model, xs, ys, n_samples);

    print(init_eval.mean_loss);
    print(final_eval.mean_loss);
    print(train_mae);

    mut l: i64 = 0;
    while l < 4 {
        lay: dense::DenseLayer = model.layers[l];
        mut wi: i64 = 0;
        while wi < array_len(lay.weight) {
            print(lay.weight[wi]);
            wi = wi + 1;
        }
        mut bi: i64 = 0;
        while bi < array_len(lay.bias) {
            print(lay.bias[bi]);
            bi = bi + 1;
        }
        l = l + 1;
    }
}
"#;

    fs::write(&driver_path, driver_src).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "nerune_deep_train",
            format!("Failed to write deep3 driver: {e}"),
            None,
            None,
        )
    })?;

    let result = (|| -> Result<NeruneDeepTrainedReport, CompilerDiagnostic> {
        let comp = cerune_lang::modules::load(&driver_path).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::SourceSyntaxOrTypeError,
                "nerune_deep_train_load",
                format!("Cerune modules::load failed: {}", e.render()),
                None,
                None,
            )
        })?;
        let hir = comp.to_ir().map_err(|d| {
            CompilerDiagnostic::new(
                FailureCategory::SourceSyntaxOrTypeError,
                "nerune_deep_train_ir",
                format!("Cerune to_ir failed: {d:?}"),
                None,
                None,
            )
        })?;
        let bc = cerune_lang::bytecode::lower(&hir).map_err(|d| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_deep_train_bc",
                format!("Bytecode lower failed: {d:?}"),
                None,
                None,
            )
        })?;
        let out = cerune_lang::run_bytecode(&bc).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_deep_train_vm",
                format!("VM deep3 run failed: {e:?}"),
                None,
                None,
            )
        })?;

        let nums: Vec<f64> = out
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().parse::<f64>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| {
                CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "nerune_deep_train_parse",
                    format!("Failed to parse deep3 weights: {e}"),
                    None,
                    None,
                )
            })?;
        // 3 metrics + L0(12+6) + L1(36+6) + L2(36+6) + L3(6+1) = 3 + 18 + 42 + 42 + 7 = 112
        if nums.len() != 112 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "nerune_deep_train_count",
                format!("Expected 112 values from deep3 trainer, got {}", nums.len()),
                None,
                None,
            ));
        }

        let loss_before = nums[0];
        let loss_after = nums[1];
        let train_mae = nums[2];
        let mut pos = 3usize;
        let specs = [(2, 6, true), (6, 6, true), (6, 6, true), (6, 1, false)];
        let mut layers = Vec::with_capacity(4);
        for (in_d, out_d, is_relu) in specs {
            let nw = in_d * out_d;
            let weight = nums[pos..pos + nw].to_vec();
            pos += nw;
            let bias = nums[pos..pos + out_d].to_vec();
            pos += out_d;
            layers.push(DeepDenseLayer {
                in_dim: in_d,
                out_dim: out_d,
                weight,
                bias,
                is_relu,
            });
        }

        Ok(NeruneDeepTrainedReport {
            model: DeepReLUMLP { d_in: 2, layers },
            loss_before,
            loss_after,
            train_mae,
            reserved_chain: vec![5, 5, 5],
        })
    })();

    let _ = fs::remove_file(&driver_path);
    result
}
