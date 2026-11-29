//! Shared Model Semantic IR v2 contract:
//!   - Domain metadata (outside_status = "unknown")
//!   - 7-state strict unit classification (including ConstantActive fix)
//!   - Canonicalized boundary planes & parallel plane bundles with provenance
//!   - Independent IR interpreter (does NOT call neural network weights or Cerune HIR)
//!   - IEEE 754 unrounded ErrorTier classification

use serde::{Deserialize, Serialize};

use crate::diagnostics::SpanInfo;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorTier {
    ExactZero,
    MachinePrecision,
    WithinTolerance,
    ExceedsTolerance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnroundedMetric {
    pub value: f64,
    pub tier: ErrorTier,
    pub tolerance: f64,
}

pub fn classify_error_tier(err: f64, tol: f64) -> ErrorTier {
    let e = err.abs();
    if e == 0.0 {
        ErrorTier::ExactZero
    } else if e <= 1.0e-12 {
        ErrorTier::MachinePrecision
    } else if e <= tol {
        ErrorTier::WithinTolerance
    } else {
        ErrorTier::ExceedsTolerance
    }
}

pub fn unrounded_metric(err: f64, tol: f64) -> UnroundedMetric {
    UnroundedMetric {
        value: err,
        tier: classify_error_tier(err, tol),
        tolerance: tol,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitState {
    MathematicallyDead,
    ConstantActive,
    MathematicallyAlwaysOn,
    ExactZeroOutput,
    NegligibleContrib,
    EmpiricallyUnobservedRareCorner,
    ObservedBoundary,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainSpec {
    pub kind: String,
    pub dim: usize,
    pub radius: f64,
    pub outside_status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundaryPlane {
    pub plane_id: String,
    /// Unit normal vector n (||n||_2 = 1).
    pub normal: Vec<f64>,
    /// Signed offset c (boundary is n.x + c = 0).
    pub offset: f64,
    /// Effective slope v for ReLU(n.x + c).
    pub output_slope: f64,
    /// Weight-space provenance (populated when extracted from ReLUMLP).
    pub raw_unit_index: Option<usize>,
    pub raw_weight_norm: Option<f64>,
    /// Source/HIR provenance (populated when compiled from Cerune HIR).
    pub source_hir_node_id: Option<usize>,
    pub source_span: Option<SpanInfo>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaneBundle {
    pub bundle_id: String,
    pub normal: Vec<f64>,
    pub offset: f64,
    pub total_output_slope: f64,
    pub member_plane_ids: Vec<String>,
    pub member_raw_units: Vec<usize>,
    pub max_cos_spread: f64,
    pub max_offset_spread: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnitStateCounts {
    pub mathematically_dead: usize,
    pub constant_active: usize,
    pub mathematically_always_on: usize,
    pub exact_zero_output: usize,
    pub negligible_contrib: usize,
    pub empirically_unobserved_rare_corner: usize,
    pub observed_boundary: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSemanticIR {
    pub ir_version: String,
    pub function_name: String,
    pub input_dim: usize,
    pub param_names: Vec<String>,
    pub domain: DomainSpec,
    pub global_a: Vec<f64>,
    pub global_b: f64,
    pub planes: Vec<BoundaryPlane>,
    pub bundles: Vec<PlaneBundle>,
    pub math_dead_indices: Vec<usize>,
    pub unit_state_counts: Option<UnitStateCounts>,
    pub negligible_error_upper_bound: f64,
    pub origin_kind: String, // "cerune_hir" | "relu_mlp_weights"
    pub guarantee_level: String, // "analytic_exact" | "machine_precision" | "within_tolerance"
}

impl ModelSemanticIR {
    /// Independent Model Semantic IR interpreter.
    /// Evaluates f(x) = global_a . x + global_b + sum_p v_p * ReLU(n_p . x + c_p).
    pub fn evaluate_one(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.input_dim);
        let mut out = self.global_b;
        for j in 0..self.input_dim {
            out += self.global_a[j] * x[j];
        }
        for p in &self.planes {
            let mut z = p.offset;
            for j in 0..self.input_dim {
                z += p.normal[j] * x[j];
            }
            if z > 0.0 {
                out += p.output_slope * z;
            }
        }
        out
    }

    /// Evaluate using merged bundles (useful for checking bundle-level compression error).
    pub fn evaluate_bundles_one(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.input_dim);
        let mut out = self.global_b;
        for j in 0..self.input_dim {
            out += self.global_a[j] * x[j];
        }
        for b in &self.bundles {
            let mut z = b.offset;
            for j in 0..self.input_dim {
                z += b.normal[j] * x[j];
            }
            if z > 0.0 {
                out += b.total_output_slope * z;
            }
        }
        out
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Canonical bundle merging over normalized boundary planes.
pub fn build_bundles(
    planes: &[BoundaryPlane],
    cos_tol: f64,
    offset_tol: f64,
) -> Vec<PlaneBundle> {
    let mut used = vec![false; planes.len()];
    let mut bundles: Vec<PlaneBundle> = Vec::new();
    for i in 0..planes.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut group: Vec<&BoundaryPlane> = vec![&planes[i]];
        for j in (i + 1)..planes.len() {
            if used[j] {
                continue;
            }
            let cos = dot(&planes[i].normal, &planes[j].normal);
            if cos >= cos_tol && (planes[i].offset - planes[j].offset).abs() <= offset_tol {
                used[j] = true;
                group.push(&planes[j]);
            }
        }
        let weights: Vec<f64> = group
            .iter()
            .map(|p| p.output_slope.abs().max(1.0e-12))
            .collect();
        let w_sum: f64 = weights.iter().sum();
        let d = planes[i].normal.len();
        let mut n_avg = vec![0.0; d];
        let mut off_avg = 0.0;
        let mut v_tot = 0.0;
        for (p, w) in group.iter().zip(&weights) {
            for k in 0..d {
                n_avg[k] += w * p.normal[k];
            }
            off_avg += w * p.offset;
            v_tot += p.output_slope;
        }
        for k in 0..d {
            n_avg[k] /= w_sum;
        }
        let n_len = l2_norm(&n_avg);
        if n_len > 0.0 {
            for k in 0..d {
                n_avg[k] /= n_len;
            }
        }
        off_avg /= w_sum;

        let min_cos = group
            .iter()
            .map(|p| dot(&n_avg, &p.normal))
            .fold(1.0_f64, f64::min);
        let max_off = group
            .iter()
            .map(|p| (off_avg - p.offset).abs())
            .fold(0.0_f64, f64::max);

        bundles.push(PlaneBundle {
            bundle_id: format!("B{}", bundles.len()),
            normal: n_avg,
            offset: off_avg,
            total_output_slope: v_tot,
            member_plane_ids: group.iter().map(|p| p.plane_id.clone()).collect(),
            member_raw_units: group.iter().filter_map(|p| p.raw_unit_index).collect(),
            max_cos_spread: (1.0 - min_cos).max(0.0),
            max_offset_spread: max_off,
        });
    }
    bundles
}
