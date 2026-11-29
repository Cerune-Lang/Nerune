//! Partial Compilation: Source/IR structural diff -> minimal weight patch into an existing ReLUMLP.
//!
//! Strictly separates:
//!   - `PartialStrategy::DirectBundlePatch`: modifies ONLY matched bundle provenance units (W2/b1) + b2.
//!   - `PartialStrategy::CertifiedDeadAlloc`: modifies ONLY certified MathematicallyDead(D) units.
//!
//! No silent fallback: if constraints are not met, returns explicit `CompilerDiagnostic`.

use serde::{Deserialize, Serialize};

use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::model::ReLUMLP;
use crate::neir::recommended_f64_dead_margin;
use crate::semantic_ir::{ModelSemanticIR, PlaneBundle, dot, l2_norm};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartialStrategy {
    DirectBundlePatch,
    CertifiedDeadAlloc,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BundleDiffOp {
    ScaleSlope {
        orig_bundle_id: String,
        normal: Vec<f64>,
        offset: f64,
        delta_slope: f64,
    },
    ShiftOffset {
        orig_bundle_id: String,
        normal: Vec<f64>,
        old_offset: f64,
        delta_offset: f64,
        slope: f64,
    },
    AddNewHinge {
        normal: Vec<f64>,
        offset: f64,
        slope: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticIrDiff {
    pub delta_global_b: f64,
    pub delta_global_a: Vec<f64>,
    pub ops: Vec<BundleDiffOp>,
}

/// Compute structural diff between `orig_ir` (from existing model) and `edited_ir` (from edited Source).
pub fn diff_semantic_ir(orig_ir: &ModelSemanticIR, edited_ir: &ModelSemanticIR) -> SemanticIrDiff {
    let d = orig_ir.input_dim;
    let delta_global_b = edited_ir.global_b - orig_ir.global_b;
    let delta_global_a: Vec<f64> = (0..d)
        .map(|j| edited_ir.global_a[j] - orig_ir.global_a[j])
        .collect();

    // Fast exact-plane cancellation path:
    // When `edited_ir` was edited from ExactPlanes source (every original plane is either
    // preserved identically or modified/augmented), cancel exact identical planes FIRST so
    // a newly added hinge near an existing trained plane is NEVER accidentally bundle-merged
    // with an untouched trained unit!
    if !orig_ir.planes.is_empty() && edited_ir.planes.len() >= orig_ir.planes.len() {
        let mut used_ed = vec![false; edited_ir.planes.len()];
        let mut all_orig_preserved = true;
        for op in &orig_ir.planes {
            let mut found = None;
            for (ei, ep) in edited_ir.planes.iter().enumerate() {
                if used_ed[ei] {
                    continue;
                }
                let cos = dot(&op.normal, &ep.normal);
                if cos >= 1.0 - 1.0e-11
                    && (op.offset - ep.offset).abs() <= 1.0e-9
                    && (op.output_slope - ep.output_slope).abs() <= 1.0e-9
                {
                    found = Some(ei);
                    break;
                }
            }
            if let Some(ei) = found {
                used_ed[ei] = true;
            } else {
                all_orig_preserved = false;
                break;
            }
        }
        if all_orig_preserved {
            let mut ops = Vec::new();
            for (ei, ep) in edited_ir.planes.iter().enumerate() {
                if !used_ed[ei] && ep.output_slope.abs() > 1.0e-12 {
                    ops.push(BundleDiffOp::AddNewHinge {
                        normal: ep.normal.clone(),
                        offset: ep.offset,
                        slope: ep.output_slope,
                    });
                }
            }
            return SemanticIrDiff {
                delta_global_b,
                delta_global_a,
                ops,
            };
        }
    }

    let mut matched_orig = vec![false; orig_ir.bundles.len()];
    let mut ops: Vec<BundleDiffOp> = Vec::new();

    for eb in &edited_ir.bundles {
        // 1. Exact normal + offset match -> check slope change
        let mut best_same: Option<(usize, f64)> = None;
        for (i, ob) in orig_ir.bundles.iter().enumerate() {
            if matched_orig[i] {
                continue;
            }
            let cos = dot(&eb.normal, &ob.normal);
            if cos >= 0.985 && (eb.offset - ob.offset).abs() <= 1.0e-3 {
                if best_same.is_none_or(|(_, bc)| cos > bc) {
                    best_same = Some((i, cos));
                }
            }
        }
        if let Some((i, _)) = best_same {
            matched_orig[i] = true;
            let ob = &orig_ir.bundles[i];
            let ds = eb.total_output_slope - ob.total_output_slope;
            if ds.abs() > 1.0e-6 {
                ops.push(BundleDiffOp::ScaleSlope {
                    orig_bundle_id: ob.bundle_id.clone(),
                    normal: ob.normal.clone(),
                    offset: ob.offset,
                    delta_slope: ds,
                });
            }
            continue;
        }

        // 2. Same normal + same slope, shifted offset -> ShiftOffset
        let mut best_shift: Option<(usize, f64)> = None;
        for (i, ob) in orig_ir.bundles.iter().enumerate() {
            if matched_orig[i] {
                continue;
            }
            let cos = dot(&eb.normal, &ob.normal);
            if cos >= 0.985 && (eb.total_output_slope - ob.total_output_slope).abs() <= 1.0e-2 {
                let off_diff = (eb.offset - ob.offset).abs();
                if best_shift.is_none_or(|(_, bd)| off_diff < bd) {
                    best_shift = Some((i, off_diff));
                }
            }
        }
        if let Some((i, _)) = best_shift {
            matched_orig[i] = true;
            let ob = &orig_ir.bundles[i];
            ops.push(BundleDiffOp::ShiftOffset {
                orig_bundle_id: ob.bundle_id.clone(),
                normal: ob.normal.clone(),
                old_offset: ob.offset,
                delta_offset: eb.offset - ob.offset,
                slope: ob.total_output_slope,
            });
            continue;
        }

        // 3. Unmatched new hinge
        ops.push(BundleDiffOp::AddNewHinge {
            normal: eb.normal.clone(),
            offset: eb.offset,
            slope: eb.total_output_slope,
        });
    }

    // 4. Deleted hinges: any original bundle not matched by `edited_ir` must be canceled
    //    (Fixed during formal audit: previously deleted hinges were silently dropped!)
    for (i, ob) in orig_ir.bundles.iter().enumerate() {
        if !matched_orig[i] && ob.total_output_slope.abs() > 1.0e-6 {
            ops.push(BundleDiffOp::ScaleSlope {
                orig_bundle_id: ob.bundle_id.clone(),
                normal: ob.normal.clone(),
                offset: ob.offset,
                delta_slope: -ob.total_output_slope,
            });
        }
    }

    SemanticIrDiff {
        delta_global_b,
        delta_global_a,
        ops,
    }
}

fn find_bundle<'a>(ir: &'a ModelSemanticIR, bundle_id: &str) -> Option<&'a PlaneBundle> {
    ir.bundles.iter().find(|b| b.bundle_id == bundle_id)
}

/// Apply structural IR diff into existing `orig_model` using the chosen explicit strategy.
pub fn apply_partial_patch(
    orig_model: &ReLUMLP,
    orig_ir: &ModelSemanticIR,
    diff: &SemanticIrDiff,
    strategy: PartialStrategy,
) -> Result<ReLUMLP, CompilerDiagnostic> {
    if l2_norm(&diff.delta_global_a) > 1.0e-9 {
        return Err(CompilerDiagnostic::new(
            FailureCategory::LoweringFailure,
            "partial_patch",
            "Global affine slope change requires affine-pair allocation (not supported in single-bundle partial patch without explicit strategy)",
            None,
            None,
        ));
    }

    let mut edited = orig_model.clone();
    edited.b2 += diff.delta_global_b;

    match strategy {
        PartialStrategy::DirectBundlePatch => {
            for op in &diff.ops {
                match op {
                    BundleDiffOp::ScaleSlope {
                        orig_bundle_id,
                        delta_slope,
                        ..
                    } => {
                        let b = find_bundle(orig_ir, orig_bundle_id).ok_or_else(|| {
                            CompilerDiagnostic::new(
                                FailureCategory::LoweringFailure,
                                "partial_patch",
                                format!("Bundle `{orig_bundle_id}` missing from original IR"),
                                None,
                                None,
                            )
                        })?;
                        let members: Vec<_> = orig_ir
                            .planes
                            .iter()
                            .filter(|p| b.member_plane_ids.contains(&p.plane_id))
                            .collect();
                        if members.is_empty() {
                            return Err(CompilerDiagnostic::new(
                                FailureCategory::LoweringFailure,
                                "partial_patch",
                                format!("Bundle `{orig_bundle_id}` has no weight provenance"),
                                None,
                                None,
                            ));
                        }
                        // Full cancellation (deleted hinge): zero every member's w2 directly so
                        // mixed-sign bundles cannot leave opposing non-zero residual planes.
                        let is_full_cancel = (b.total_output_slope + *delta_slope).abs() <= 1.0e-12;
                        let w_sum: f64 = members
                            .iter()
                            .map(|m| m.output_slope.abs().max(1.0e-12))
                            .sum();
                        for m in members {
                            let raw_i = m.raw_unit_index.ok_or_else(|| {
                                CompilerDiagnostic::new(
                                    FailureCategory::LoweringFailure,
                                    "partial_patch",
                                    "Missing raw_unit_index provenance for direct bundle patch",
                                    None,
                                    None,
                                )
                            })?;
                            if is_full_cancel {
                                edited.w2[raw_i] = 0.0;
                            } else {
                                let norm = m.raw_weight_norm.unwrap_or(1.0);
                                let share = m.output_slope.abs().max(1.0e-12) / w_sum;
                                edited.w2[raw_i] += (*delta_slope * share) / norm;
                            }
                        }
                    }
                    BundleDiffOp::ShiftOffset {
                        orig_bundle_id,
                        delta_offset,
                        ..
                    } => {
                        let b = find_bundle(orig_ir, orig_bundle_id).ok_or_else(|| {
                            CompilerDiagnostic::new(
                                FailureCategory::LoweringFailure,
                                "partial_patch",
                                format!("Bundle `{orig_bundle_id}` missing from original IR"),
                                None,
                                None,
                            )
                        })?;
                        let members: Vec<_> = orig_ir
                            .planes
                            .iter()
                            .filter(|p| b.member_plane_ids.contains(&p.plane_id))
                            .collect();
                        if members.is_empty() {
                            return Err(CompilerDiagnostic::new(
                                FailureCategory::LoweringFailure,
                                "partial_patch",
                                format!("Bundle `{orig_bundle_id}` has no weight provenance"),
                                None,
                                None,
                            ));
                        }
                        for m in members {
                            let raw_i = m.raw_unit_index.ok_or_else(|| {
                                CompilerDiagnostic::new(
                                    FailureCategory::LoweringFailure,
                                    "partial_patch",
                                    "Missing raw_unit_index provenance for direct shift patch",
                                    None,
                                    None,
                                )
                            })?;
                            let norm = m.raw_weight_norm.unwrap_or(1.0);
                            edited.b1[raw_i] += norm * *delta_offset;
                        }
                    }
                    BundleDiffOp::AddNewHinge { .. } => {
                        return Err(CompilerDiagnostic::new(
                            FailureCategory::LoweringFailure,
                            "partial_patch",
                            "DirectBundlePatch cannot insert an unaligned new hinge (no aligned bundle in original model); use CertifiedDeadAlloc or full recompile explicitly",
                            None,
                            None,
                        ));
                    }
                }
            }
            Ok(edited)
        }
        PartialStrategy::CertifiedDeadAlloc => {
            let d = orig_model.d_in;
            let radius = orig_ir.domain.radius;
            // Re-verify Theorem T8 f64 dead safety margin on every candidate dead unit
            // directly against orig_model weights (guards against AUDIT-1 zero-margin certificates).
            let mut dead_pool: Vec<usize> = Vec::with_capacity(orig_ir.math_dead_indices.len());
            for &idx in &orig_ir.math_dead_indices {
                if idx >= orig_model.hidden_dim {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::UnverifiableOrGuaranteeFailure,
                        "partial_patch",
                        format!(
                            "Dead unit index {idx} out of range (hidden_dim={})",
                            orig_model.hidden_dim
                        ),
                        None,
                        None,
                    ));
                }
                let l1 = orig_model.row_l1_norm(idx);
                let b = orig_model.b1[idx];
                let upper = radius * l1 + b;
                let delta = recommended_f64_dead_margin(d, radius, l1, b);
                if upper > -delta {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::UnverifiableOrGuaranteeFailure,
                        "partial_patch",
                        format!(
                            "AUDIT-1 rejection: dead unit {idx} fails Theorem T8 f64 safety margin (upper={upper:.3e} > -delta={:.3e})",
                            -delta
                        ),
                        None,
                        None,
                    ));
                }
                dead_pool.push(idx);
            }
            for op in &diff.ops {
                match op {
                    BundleDiffOp::ScaleSlope {
                        normal,
                        offset,
                        delta_slope,
                        ..
                    }
                    | BundleDiffOp::AddNewHinge {
                        normal,
                        offset,
                        slope: delta_slope,
                    } => {
                        let Some(d0) = dead_pool.pop() else {
                            return Err(CompilerDiagnostic::new(
                                FailureCategory::BackendCapacityLimit,
                                "partial_patch",
                                "Insufficient certified mathematically_dead(D) units for scale/add allocation (need 1)",
                                None,
                                None,
                            ));
                        };
                        for j in 0..d {
                            edited.w1[d0 * d + j] = normal[j];
                        }
                        edited.b1[d0] = *offset;
                        edited.w2[d0] = *delta_slope;
                    }
                    BundleDiffOp::ShiftOffset {
                        normal,
                        old_offset,
                        delta_offset,
                        slope,
                        ..
                    } => {
                        if dead_pool.len() < 2 {
                            return Err(CompilerDiagnostic::new(
                                FailureCategory::BackendCapacityLimit,
                                "partial_patch",
                                format!(
                                    "Insufficient certified mathematically_dead(D) units for shift allocation (available={}, need 2)",
                                    dead_pool.len()
                                ),
                                None,
                                None,
                            ));
                        }
                        let d0 = dead_pool.pop().unwrap();
                        let d1 = dead_pool.pop().unwrap();
                        for j in 0..d {
                            edited.w1[d0 * d + j] = normal[j];
                            edited.w1[d1 * d + j] = normal[j];
                        }
                        edited.b1[d0] = *old_offset + *delta_offset;
                        edited.w2[d0] = *slope;
                        edited.b1[d1] = *old_offset;
                        edited.w2[d1] = -*slope;
                    }
                }
            }
            Ok(edited)
        }
    }
}
