//! Analytic Lowering (Codegen): Model Semantic IR -> 1-hidden-layer ReLU MLP.
//!
//! Strictly analytic (zero optimization, zero silent fallback):
//!   - Each boundary plane p_k -> 1 hidden unit (w1 = n_k, b1 = c_k, w2 = v_k).
//!   - Non-zero global_a -> 2 hidden units via exact identity
//!       a . x = ||a|| * ReLU(a_hat . x) - ||a|| * ReLU(-a_hat . x).
//!   - Optional reserved_dead_lanes -> r units with w1 = 0, b1 = -50.0, w2 = 0.0
//!       (certified MathematicallyDead on both ID and OOD).
//!   - Exceeding max_hidden_units fails explicitly with BackendCapacityLimit.

use serde::{Deserialize, Serialize};

use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::model::ReLUMLP;
use crate::semantic_ir::{ModelSemanticIR, l2_norm};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleLayerReLUBackendConfig {
    pub max_hidden_units: usize,
    pub reserved_dead_lanes: usize,
    pub dead_lane_bias: f64,
}

impl Default for SingleLayerReLUBackendConfig {
    fn default() -> Self {
        Self {
            max_hidden_units: 64,
            reserved_dead_lanes: 0,
            dead_lane_bias: -50.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoweringReport {
    pub strategy: String,
    pub required_hidden_units: usize,
    pub affine_pair_units: usize,
    pub hinge_units: usize,
    pub reserved_dead_units: usize,
    pub reserved_dead_indices: Vec<usize>,
}

pub fn lower_ir_to_relu_mlp(
    ir: &ModelSemanticIR,
    cfg: &SingleLayerReLUBackendConfig,
) -> Result<(ReLUMLP, LoweringReport), CompilerDiagnostic> {
    let d = ir.input_dim;
    let a_norm = l2_norm(&ir.global_a);
    let has_affine = a_norm > 0.0;
    let affine_units = if has_affine { 2 } else { 0 };
    let hinge_units = ir.planes.len();
    let required = affine_units + hinge_units + cfg.reserved_dead_lanes;

    if required > cfg.max_hidden_units {
        return Err(CompilerDiagnostic::new(
            FailureCategory::BackendCapacityLimit,
            "ir_to_nn",
            format!(
                "Analytic lowering requires {required} hidden units (affine={affine_units}, hinges={hinge_units}, reserved_dead={}), exceeding backend limit max_hidden_units={}",
                cfg.reserved_dead_lanes, cfg.max_hidden_units
            ),
            None,
            None,
        ));
    }

    let mut w1 = Vec::with_capacity(required * d);
    let mut b1 = Vec::with_capacity(required);
    let mut w2 = Vec::with_capacity(required);

    if has_affine {
        let a_hat: Vec<f64> = ir.global_a.iter().map(|v| v / a_norm).collect();
        // +||a|| * ReLU(a_hat . x)
        w1.extend_from_slice(&a_hat);
        b1.push(0.0);
        w2.push(a_norm);
        // -||a|| * ReLU(-a_hat . x)
        for v in &a_hat {
            w1.push(-*v);
        }
        b1.push(0.0);
        w2.push(-a_norm);
    }

    for p in &ir.planes {
        w1.extend_from_slice(&p.normal);
        b1.push(p.offset);
        w2.push(p.output_slope);
    }

    let mut reserved_indices = Vec::with_capacity(cfg.reserved_dead_lanes);
    for _ in 0..cfg.reserved_dead_lanes {
        reserved_indices.push(b1.len());
        w1.extend(std::iter::repeat_n(0.0, d));
        b1.push(cfg.dead_lane_bias);
        w2.push(0.0);
    }

    let mlp = ReLUMLP {
        d_in: d,
        hidden_dim: required,
        w1,
        b1,
        w2,
        b2: ir.global_b,
    };
    let report = LoweringReport {
        strategy: "analytic_exact_single_layer_relu".to_string(),
        required_hidden_units: required,
        affine_pair_units: affine_units,
        hinge_units,
        reserved_dead_units: cfg.reserved_dead_lanes,
        reserved_dead_indices: reserved_indices,
    };
    Ok((mlp, report))
}
