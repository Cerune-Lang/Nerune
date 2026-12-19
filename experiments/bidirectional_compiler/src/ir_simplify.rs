//! Semantic-IR Equivalence-Preserving Circuit Simplification (`Rewrite-and-Certify`).
//!
//! Motivated by the live `qwen2.5-coder:14b` `T5` observation (where an unconstrained LLM
//! expanded a 1D circuit to `141` parameters at depth 2 with `hidden_symmetry_deficit = 97`
//! and `3.97x` SISM zonotope overestimation), this module implements sound algebraic
//! rewrites on `DeepReLUMLP` over a certified domain box `[lo, hi]`:
//!
//!   - **Pass 1 (`T8` Dead & Zero-Output Pruning)**: Removes neurons certified strictly dead
//!     with Theorem T8 outward-rounded IEEE-754 `f64` safety margins or zero outgoing columns.
//!   - **Pass 2 (Exact Tropical / Clipped-ReLU Depth-2 -> Depth-1 Collapse)**:
//!       * `T101`: `ReLU(a - ReLU(z)) = a - ReLU(z) + ReLU(z - a)` for `a >= 0` (all `d >= 1`)
//!       * `T102`: `ReLU(b + ReLU(z)) = ReLU(z + b)` for `b < 0` (all `d >= 1`)
//!       * `T103`: `ReLU(a - ReLU(z) - ReLU(-z)) = ReLU(z + a) - 2*ReLU(z) + ReLU(z - a)` (`a >= 0`)
//!     Honest Telgarsky boundary: if any depth-2 unit combines non-collinear/irreducible parents
//!     (e.g., a Telgarsky sawtooth), depth collapse is explicitly refused without width blowup.
//!   - **Pass 3 (Depth-1 Positive-Scale Canonicalization, Hemisphere Flip & Knot Cancellation)**:
//!     Normalizes each surviving hyperplane by `||w||_2`, aligns opposite orientations using
//!     `ReLU(z) = ReLU(-z) + z`, merges collinear bundles, cancels zero-slope-jump knots,
//!     and encodes any remaining affine residual with at most 1 non-negative carrier (`d_out == 1`)
//!     or `<= d_in` coordinate carriers (`d_out > 1`), collapsing pure constants to depth 0.
//!   - **Pass 4 (Fail-Closed SISM Certification)**:
//!     Runs `verify_differential_equivalence(..., DifferentialZonotope, max_boxes)` between the
//!     original and rewritten networks. If continuous equivalence is NOT certified within
//!     `eps_tol`, the rewrite is rejected fail-closed and the original network is returned.

use serde::{Deserialize, Serialize};

use crate::deep_model::{
    DeepDenseLayer, DeepReLUMLP, reconstruct_deep_cerune_source, t8_row_f64_safety_margin,
};
use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::diff_verify::{
    DiffVerifyMode, DiffVerifyStatus, verify_differential_equivalence,
};
use crate::identifiability::{IdentifiabilityReport, audit_local_identifiability};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimplifyRewriteStats {
    pub dead_units_pruned: usize,
    pub zero_column_units_pruned: usize,
    pub always_on_units_folded: usize,
    pub depth2_clipped_collapsed: usize,
    pub depth2_shifted_collapsed: usize,
    pub depth2_hat_collapsed: usize,
    pub depth_collapse_applied: bool,
    pub depth_collapse_refused_reason: Option<String>,
    pub collinear_bundles_merged: usize,
    pub cancelled_knots_removed: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalTier {
    /// Minimal evaluation / verification canonical form (elides zero offsets and unit scales).
    EvaluationCanonical,
    /// Editable optimization canonical form (keeps depth/symmetry collapse while preserving
    /// explicit affine offset `(0.0)` and unit-scale `(1.0)` literal slots on every active unit
    /// to prevent CE27 knot freezing).
    ParameterizedCanonical,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimplifyCertificationReport {
    pub certified: bool,
    pub fail_closed_reverted: bool,
    pub canonical_tier: CanonicalTier,
    pub explicit_knot_slots_preserved: usize,
    pub domain_lo: Vec<f64>,
    pub domain_hi: Vec<f64>,
    pub eps_tolerance: f64,
    pub diff_status: DiffVerifyStatus,
    pub max_diff_ub: f64,
    pub boxes_evaluated: usize,
    pub original_params: usize,
    pub simplified_params: usize,
    pub param_compression_ratio: f64,
    pub original_depth: usize,
    pub simplified_depth: usize,
    pub rewrites: SimplifyRewriteStats,
    pub identifiability_before: Option<IdentifiabilityReport>,
    pub identifiability_after: Option<IdentifiabilityReport>,
    pub reconstructed_cerune_source: Option<String>,
}

fn layer_ibp_bounds_t8(
    model: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
) -> Vec<(Vec<f64>, Vec<f64>)> {
    let mut cur_lo = lo.to_vec();
    let mut cur_hi = hi.to_vec();
    let mut pre_bounds = Vec::with_capacity(model.layers.len());
    for layer in &model.layers {
        let mut p_lo = vec![0.0_f64; layer.out_dim];
        let mut p_hi = vec![0.0_f64; layer.out_dim];
        let mut a_lo = vec![0.0_f64; layer.out_dim];
        let mut a_hi = vec![0.0_f64; layer.out_dim];
        for r in 0..layer.out_dim {
            let base = r * layer.in_dim;
            let row = &layer.weight[base..base + layer.in_dim];
            let mut l_acc = layer.bias[r];
            let mut u_acc = layer.bias[r];
            for c in 0..layer.in_dim {
                let w = row[c];
                if w >= 0.0 {
                    l_acc += w * cur_lo[c];
                    u_acc += w * cur_hi[c];
                } else {
                    l_acc += w * cur_hi[c];
                    u_acc += w * cur_lo[c];
                }
            }
            let m = t8_row_f64_safety_margin(row, layer.bias[r], &cur_lo, &cur_hi);
            p_lo[r] = l_acc - m;
            p_hi[r] = u_acc + m;
            if layer.is_relu {
                a_lo[r] = p_lo[r].max(0.0);
                a_hi[r] = p_hi[r].max(0.0);
            } else {
                a_lo[r] = p_lo[r];
                a_hi[r] = p_hi[r];
            }
        }
        pre_bounds.push((p_lo, p_hi));
        cur_lo = a_lo;
        cur_hi = a_hi;
    }
    pre_bounds
}

fn affine_min_t8(w: &[f64], lo: &[f64], hi: &[f64]) -> f64 {
    let mut l_acc = 0.0_f64;
    for c in 0..w.len() {
        if w[c] >= 0.0 {
            l_acc += w[c] * lo[c];
        } else {
            l_acc += w[c] * hi[c];
        }
    }
    let m = t8_row_f64_safety_margin(w, 0.0, lo, hi);
    l_acc - m
}

/// Pass 1: Prune T8-dead hidden neurons and zero-outgoing-column hidden neurons across any depth.
fn prune_dead_and_zero_cols(
    model: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
    stats: &mut SimplifyRewriteStats,
) -> DeepReLUMLP {
    let mut cur = model.clone();
    loop {
        let n_hidden = cur.hidden_depth();
        if n_hidden == 0 {
            break;
        }
        let bounds = layer_ibp_bounds_t8(&cur, lo, hi);
        let mut changed = false;

        for l in 0..n_hidden {
            let out_dim = cur.layers[l].out_dim;
            let next_out_dim = cur.layers[l + 1].out_dim;
            let next_in_dim = cur.layers[l + 1].in_dim;
            let mut keep = Vec::with_capacity(out_dim);
            for j in 0..out_dim {
                let is_dead = bounds[l].1[j] <= 1.0e-12;
                let max_out_w = (0..next_out_dim)
                    .map(|r| cur.layers[l + 1].weight[r * next_in_dim + j].abs())
                    .fold(0.0_f64, f64::max);
                let is_zero_col = max_out_w <= 1.0e-15;
                if is_dead {
                    stats.dead_units_pruned += 1;
                    changed = true;
                } else if is_zero_col {
                    stats.zero_column_units_pruned += 1;
                    changed = true;
                } else {
                    keep.push(j);
                }
            }
            if keep.len() < out_dim {
                if keep.is_empty() {
                    // Entire layer l outputs identically zero -> collapse to constant readout!
                    let zero_in = vec![0.0_f64; cur.d_in];
                    let const_out = cur.forward_vec(&zero_in);
                    let d_out = cur.output_dim();
                    return DeepReLUMLP {
                        d_in: cur.d_in,
                        layers: vec![DeepDenseLayer {
                            in_dim: cur.d_in,
                            out_dim: d_out,
                            weight: vec![0.0_f64; d_out * cur.d_in],
                            bias: const_out,
                            is_relu: false,
                        }],
                    };
                }
                let in_dim = cur.layers[l].in_dim;
                let mut new_w = Vec::with_capacity(keep.len() * in_dim);
                let mut new_b = Vec::with_capacity(keep.len());
                for &j in &keep {
                    new_w.extend_from_slice(&cur.layers[l].weight[j * in_dim..(j + 1) * in_dim]);
                    new_b.push(cur.layers[l].bias[j]);
                }
                cur.layers[l] = DeepDenseLayer {
                    in_dim,
                    out_dim: keep.len(),
                    weight: new_w,
                    bias: new_b,
                    is_relu: true,
                };
                let mut new_next_w = Vec::with_capacity(next_out_dim * keep.len());
                for r in 0..next_out_dim {
                    for &j in &keep {
                        new_next_w.push(cur.layers[l + 1].weight[r * next_in_dim + j]);
                    }
                }
                cur.layers[l + 1] = DeepDenseLayer {
                    in_dim: keep.len(),
                    out_dim: next_out_dim,
                    weight: new_next_w,
                    bias: cur.layers[l + 1].bias.clone(),
                    is_relu: cur.layers[l + 1].is_relu,
                };
                break; // recompute bounds from scratch after mutation
            }
        }
        if !changed {
            break;
        }
    }
    cur
}

/// Pass 2: Exact depth-2 -> depth-1 collapse for clipped ReLU (`T101`), shifted ReLU (`T102`),
/// symmetric hat-pulse ridge (`T103`), and T8-always-on L1 units. Refuses irreducible depth-2
/// graphs (e.g., Telgarsky sawtooth) cleanly without width blowup.
fn try_collapse_depth2_to_depth1(
    model: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
    stats: &mut SimplifyRewriteStats,
) -> Option<DeepReLUMLP> {
    if model.hidden_depth() != 2 {
        return None;
    }
    let bounds = layer_ibp_bounds_t8(model, lo, hi);
    let l0 = &model.layers[0];
    let l1 = &model.layers[1];
    let l2 = &model.layers[2];
    let d_in = model.d_in;
    let d_out = l2.out_dim;

    // Collect emitted depth-1 units: (w_in [d_in], b_in, w_out [d_out])
    let mut flat_w_in: Vec<Vec<f64>> = Vec::new();
    let mut flat_b_in: Vec<f64> = Vec::new();
    let mut flat_w_out: Vec<Vec<f64>> = Vec::new();
    let mut flat_bias = l2.bias.clone();

    let mut local_clipped = 0usize;
    let mut local_shifted = 0usize;
    let mut local_hat = 0usize;
    let mut local_always_on = 0usize;

    let mut push_unit = |w: Vec<f64>, b: f64, wo: Vec<f64>| {
        flat_w_in.push(w);
        flat_b_in.push(b);
        flat_w_out.push(wo);
    };

    for k in 0..l1.out_dim {
        let out_col: Vec<f64> = (0..d_out)
            .map(|o| l2.weight[o * l1.out_dim + k])
            .collect();
        if out_col.iter().all(|v| v.abs() <= 1.0e-15) {
            continue;
        }
        // Dead L1 unit
        if bounds[1].1[k] <= 0.0 {
            continue;
        }
        let b1k = l1.bias[k];
        // Active (non-dead, nonzero weight) L0 parents feeding unit k
        let mut active_parents: Vec<(usize, f64)> = Vec::new();
        for j in 0..l0.out_dim {
            let wkj = l1.weight[k * l0.out_dim + j];
            if wkj.abs() <= 1.0e-15 || bounds[0].1[j] <= 0.0 {
                continue;
            }
            active_parents.push((j, wkj));
        }

        // Case (b): T8 Always-On L1 unit -> linear combination of L0 ReLU units
        if bounds[1].0[k] >= 0.0 {
            local_always_on += 1;
            for o in 0..d_out {
                flat_bias[o] += out_col[o] * b1k;
            }
            for &(j, wkj) in &active_parents {
                let w0j = l0.weight[j * d_in..(j + 1) * d_in].to_vec();
                let wo: Vec<f64> = out_col.iter().map(|v| v * wkj).collect();
                push_unit(w0j, l0.bias[j], wo);
            }
            continue;
        }

        // Constant L1 unit (no active parents)
        if active_parents.is_empty() {
            let val = b1k.max(0.0);
            for o in 0..d_out {
                flat_bias[o] += out_col[o] * val;
            }
            continue;
        }

        // Case (c) & (d): Single L0 parent
        if active_parents.len() == 1 {
            let (j, wkj) = active_parents[0];
            let w0j = &l0.weight[j * d_in..(j + 1) * d_in];
            let b0j = l0.bias[j];
            if wkj < 0.0 && b1k >= 0.0 {
                // T101: ReLU(a - c * ReLU(z)) = a - ReLU(c*z) + ReLU(c*z - a)
                local_clipped += 1;
                let c = -wkj;
                let a = b1k;
                for o in 0..d_out {
                    flat_bias[o] += out_col[o] * a;
                }
                let cz_w: Vec<f64> = w0j.iter().map(|v| c * v).collect();
                let cz_b = c * b0j;
                push_unit(cz_w.clone(), cz_b, out_col.iter().map(|v| -v).collect());
                push_unit(cz_w, cz_b - a, out_col);
                continue;
            }
            if wkj > 0.0 && b1k >= 0.0 {
                // T86 ReLU idempotence: for b >= 0, c > 0, ReLU(b + c * ReLU(z)) = b + c * ReLU(z)
                local_always_on += 1;
                for o in 0..d_out {
                    flat_bias[o] += out_col[o] * b1k;
                }
                let wo: Vec<f64> = out_col.iter().map(|v| v * wkj).collect();
                push_unit(w0j.to_vec(), b0j, wo);
                continue;
            }
            if wkj > 0.0 && b1k < 0.0 {
                // T102: ReLU(b + c * ReLU(z)) = ReLU(c*z + b) for b < 0, c > 0
                local_shifted += 1;
                let cz_w: Vec<f64> = w0j.iter().map(|v| wkj * v).collect();
                let cz_b = wkj * b0j + b1k;
                push_unit(cz_w, cz_b, out_col);
                continue;
            }
            if wkj < 0.0 && b1k < 0.0 {
                // Always <= 0 (dead)
                continue;
            }
        }

        // Case (e): Symmetric ridge/hat pulse ReLU(a - ReLU(Z) - ReLU(-Z)) (T103)
        if active_parents.len() == 2 && b1k >= 0.0 {
            let (p, wp) = active_parents[0];
            let (q, wq) = active_parents[1];
            if wp < 0.0 && wq < 0.0 {
                let cp = -wp;
                let cq = -wq;
                let zp_w: Vec<f64> = (0..d_in).map(|c| cp * l0.weight[p * d_in + c]).collect();
                let zp_b = cp * l0.bias[p];
                let zq_w: Vec<f64> = (0..d_in).map(|c| cq * l0.weight[q * d_in + c]).collect();
                let zq_b = cq * l0.bias[q];
                let anti_err = zp_w
                    .iter()
                    .zip(&zq_w)
                    .map(|(u, v)| (u + v).abs())
                    .fold((zp_b + zq_b).abs(), f64::max);
                let scale = zp_w
                    .iter()
                    .map(|v| v.abs())
                    .fold(zp_b.abs(), f64::max)
                    .max(1.0);
                if anti_err <= 1.0e-10 * scale {
                    local_hat += 1;
                    let a = b1k;
                    // ReLU(a - |Z|) = ReLU(Z + a) - 2*ReLU(Z) + ReLU(Z - a)
                    push_unit(zp_w.clone(), zp_b + a, out_col.clone());
                    push_unit(zp_w.clone(), zp_b, out_col.iter().map(|v| -2.0 * v).collect());
                    push_unit(zp_w, zp_b - a, out_col);
                    continue;
                }
            }
        }

        // Irreducible multi-parent depth-2 unit (e.g., Telgarsky sawtooth or 2D nested composition)
        stats.depth_collapse_refused_reason = Some(format!(
            "Irreducible depth-2 unit h1_{k} has {} active L0 parent(s) not matching T101/T102/T103",
            active_parents.len()
        ));
        return None;
    }

    stats.depth2_clipped_collapsed += local_clipped;
    stats.depth2_shifted_collapsed += local_shifted;
    stats.depth2_hat_collapsed += local_hat;
    stats.always_on_units_folded += local_always_on;
    stats.depth_collapse_applied = true;

    if flat_w_in.is_empty() {
        return Some(DeepReLUMLP {
            d_in,
            layers: vec![DeepDenseLayer {
                in_dim: d_in,
                out_dim: d_out,
                weight: vec![0.0_f64; d_out * d_in],
                bias: flat_bias,
                is_relu: false,
            }],
        });
    }

    let h = flat_w_in.len();
    let mut w0 = Vec::with_capacity(h * d_in);
    for row in &flat_w_in {
        w0.extend_from_slice(row);
    }
    let mut w1 = vec![0.0_f64; d_out * h];
    for j in 0..h {
        for o in 0..d_out {
            w1[o * h + j] = flat_w_out[j][o];
        }
    }
    Some(DeepReLUMLP {
        d_in,
        layers: vec![
            DeepDenseLayer {
                in_dim: d_in,
                out_dim: h,
                weight: w0,
                bias: flat_b_in,
                is_relu: true,
            },
            DeepDenseLayer {
                in_dim: h,
                out_dim: d_out,
                weight: w1,
                bias: flat_bias,
                is_relu: false,
            },
        ],
    })
}

/// Pass 3: Exact depth-1 positive-scale canonicalization, hemisphere alignment
/// (`ReLU(z) = ReLU(-z) + z`), collinear hyperplane merging, knot-cancellation pruning,
/// and minimal non-negative affine-residual encoding.
fn canonicalize_depth1(
    model: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
    stats: &mut SimplifyRewriteStats,
) -> DeepReLUMLP {
    if model.hidden_depth() != 1 {
        return model.clone();
    }
    let d_in = model.d_in;
    let l0 = &model.layers[0];
    let l1 = &model.layers[1];
    let d_out = l1.out_dim;
    let bounds = layer_ibp_bounds_t8(model, lo, hi);

    let mut global_lin = vec![vec![0.0_f64; d_in]; d_out];
    let mut global_bias = l1.bias.clone();

    struct Bucket {
        w_hat: Vec<f64>,
        b_hat: f64,
        w_out: Vec<f64>,
        merged_count: usize,
    }
    let mut buckets: Vec<Bucket> = Vec::new();

    for j in 0..l0.out_dim {
        let wo: Vec<f64> = (0..d_out).map(|o| l1.weight[o * l0.out_dim + j]).collect();
        if wo.iter().all(|v| v.abs() <= 1.0e-15) {
            stats.zero_column_units_pruned += 1;
            continue;
        }
        let w_row = &l0.weight[j * d_in..(j + 1) * d_in];
        let b_val = l0.bias[j];
        let (p_lo, p_hi) = (bounds[0].0[j], bounds[0].1[j]);
        if p_hi <= 1.0e-12 {
            stats.dead_units_pruned += 1;
            continue;
        }
        if p_lo >= -1.0e-12 {
            stats.always_on_units_folded += 1;
            for o in 0..d_out {
                global_bias[o] += wo[o] * b_val;
                for c in 0..d_in {
                    global_lin[o][c] += wo[o] * w_row[c];
                }
            }
            continue;
        }

        let norm = w_row.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm <= 1.0e-15 {
            let val = b_val.max(0.0);
            for o in 0..d_out {
                global_bias[o] += wo[o] * val;
            }
            stats.always_on_units_folded += 1;
            continue;
        }

        let mut w_hat: Vec<f64> = w_row.iter().map(|v| v / norm).collect();
        let mut b_hat = b_val / norm;
        let wo_scaled: Vec<f64> = wo.iter().map(|v| v * norm).collect();

        // Canonical hemisphere orientation: first significant coordinate > 0.
        // If negative, apply exact identity: ReLU(z) = ReLU(-z) + z.
        if let Some(&first_nz) = w_hat.iter().find(|v| v.abs() > 1.0e-12) {
            if first_nz < 0.0 {
                for o in 0..d_out {
                    global_bias[o] += wo_scaled[o] * b_hat;
                    for c in 0..d_in {
                        global_lin[o][c] += wo_scaled[o] * w_hat[c];
                    }
                }
                for v in &mut w_hat {
                    *v = -*v;
                }
                b_hat = -b_hat;
            }
        }

        // Merge into existing collinear hyperplane bucket if identical within tight tolerance
        let tol = 1.0e-10;
        if let Some(bk) = buckets.iter_mut().find(|bk| {
            (bk.b_hat - b_hat).abs() <= tol
                && bk
                    .w_hat
                    .iter()
                    .zip(&w_hat)
                    .all(|(a, b)| (a - b).abs() <= tol)
        }) {
            for o in 0..d_out {
                bk.w_out[o] += wo_scaled[o];
            }
            bk.merged_count += 1;
            stats.collinear_bundles_merged += 1;
        } else {
            buckets.push(Bucket {
                w_hat,
                b_hat,
                w_out: wo_scaled,
                merged_count: 1,
            });
        }
    }

    // Filter out cancelled knots (where merged outgoing weights summed to ~0)
    let mut final_w_in: Vec<Vec<f64>> = Vec::new();
    let mut final_b_in: Vec<f64> = Vec::new();
    let mut final_w_out: Vec<Vec<f64>> = Vec::new();

    for bk in buckets {
        let max_wo = bk.w_out.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_wo <= 1.0e-10 {
            if bk.merged_count > 1 {
                stats.cancelled_knots_removed += 1;
            } else {
                stats.zero_column_units_pruned += 1;
            }
            continue;
        }
        final_w_in.push(bk.w_hat);
        final_b_in.push(bk.b_hat);
        final_w_out.push(bk.w_out);
    }

    // Encode any remaining nonzero affine residual using minimal non-negative carriers on [lo, hi]
    let has_lin = global_lin
        .iter()
        .any(|row| row.iter().any(|v| v.abs() > 1.0e-12));
    if has_lin {
        if d_out == 1 {
            let a = &global_lin[0];
            let g_lo = affine_min_t8(a, lo, hi);
            let norm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 1.0e-12 {
                // Add a +1.0 strictly positive margin so the affine residual carrier stays
                // strictly active (pre-activation >= +1.0) everywhere on [lo, hi], preventing
                // corner kink artifacts under outward-rounded SISM or downstream solver edits.
                final_w_in.push(a.iter().map(|v| v / norm).collect());
                final_b_in.push((-g_lo / norm) + 1.0);
                final_w_out.push(vec![norm]);
                global_bias[0] += g_lo - norm;
            }
        } else {
            for c in 0..d_in {
                let col_nz = (0..d_out).any(|o| global_lin[o][c].abs() > 1.0e-12);
                if col_nz {
                    let mut e = vec![0.0_f64; d_in];
                    e[c] = 1.0;
                    final_w_in.push(e);
                    final_b_in.push(-lo[c] + 1.0);
                    let mut wo = vec![0.0_f64; d_out];
                    for o in 0..d_out {
                        wo[o] = global_lin[o][c];
                        global_bias[o] += global_lin[o][c] * (lo[c] - 1.0);
                    }
                    final_w_out.push(wo);
                }
            }
        }
    }

    // Sort hidden units canonically for deterministic output (by b_hat then w_hat)
    let mut order: Vec<usize> = (0..final_w_in.len()).collect();
    order.sort_by(|&a, &b| {
        final_b_in[a]
            .partial_cmp(&final_b_in[b])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                final_w_in[a]
                    .partial_cmp(&final_w_in[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    if order.is_empty() {
        return DeepReLUMLP {
            d_in,
            layers: vec![DeepDenseLayer {
                in_dim: d_in,
                out_dim: d_out,
                weight: vec![0.0_f64; d_out * d_in],
                bias: global_bias,
                is_relu: false,
            }],
        };
    }

    let h = order.len();
    let mut w0 = Vec::with_capacity(h * d_in);
    let mut b0 = Vec::with_capacity(h);
    let mut w1 = vec![0.0_f64; d_out * h];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        w0.extend_from_slice(&final_w_in[old_idx]);
        b0.push(final_b_in[old_idx]);
        for o in 0..d_out {
            w1[o * h + new_idx] = final_w_out[old_idx][o];
        }
    }
    DeepReLUMLP {
        d_in,
        layers: vec![
            DeepDenseLayer {
                in_dim: d_in,
                out_dim: h,
                weight: w0,
                bias: b0,
                is_relu: true,
            },
            DeepDenseLayer {
                in_dim: h,
                out_dim: d_out,
                weight: w1,
                bias: global_bias,
                is_relu: false,
            },
        ],
    }
}

fn fmt_explicit_f64(v: f64) -> String {
    let clean = if v.abs() <= 1.0e-15 { 0.0 } else { v };
    let mut s = format!("{clean:.17}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.push('0');
        }
    } else {
        s.push_str(".0");
    }
    if s == "-0.0" {
        s = "0.0".to_string();
    }
    format!("({s})")
}

/// Emits Tier-2 `ParameterizedCanonical` Cerune source where EVERY active hidden ReLU unit
/// keeps an explicit float offset slot `(b)` (including `(0.0)`) and explicit non-zero weight
/// coefficient literals `(w) * var` (including `(1.0)` / `(-1.0)`), and the readout preserves
/// explicit bias and gain literals. Prevents CE27 knot freezing during downstream optimization
/// while remaining algebraically identical to the certified `DeepReLUMLP` (Theorem T107).
pub fn reconstruct_deep_cerune_source_parameterized(
    model: &DeepReLUMLP,
    fn_name: &str,
    radius: f64,
) -> (String, usize) {
    let d_in = model.d_in;
    let depth = model.hidden_depth();
    let d_out = model.output_dim();
    let mut lines = Vec::new();
    lines.push(format!(
        "// Reconstructed from DeepReLUMLP [ParameterizedCanonical] (depth={depth}, d_in={d_in}, d_out={d_out})"
    ));
    lines.push(format!(
        "// Certified domain: [-{radius}, {radius}]^{d_in} (outside=unknown); explicit knot offset slots preserved (T107)"
    ));
    lines.push(String::new());
    lines.push("fn relu(z: f64) -> f64 {".to_string());
    lines.push("    if z > 0.0 {".to_string());
    lines.push("        return z;".to_string());
    lines.push("    }".to_string());
    lines.push("    return 0.0;".to_string());
    lines.push("}".to_string());
    lines.push(String::new());

    let params: Vec<String> = (0..d_in).map(|i| format!("x{i}: f64")).collect();
    lines.push(format!("fn {fn_name}({}) -> f64 {{", params.join(", ")));

    let mut prev_vars: Vec<String> = (0..d_in).map(|i| format!("x{i}")).collect();
    let mut preserved_slots: usize = 0;

    for (l_idx, layer) in model.layers.iter().enumerate() {
        let is_last = l_idx + 1 == model.layers.len();
        if !is_last {
            lines.push(format!(
                "    // Hidden layer {l_idx} (out_dim={}, parameterized knot slots)",
                layer.out_dim
            ));
            let mut next_vars = Vec::with_capacity(layer.out_dim);
            for j in 0..layer.out_dim {
                let var = format!("h{l_idx}_{j}");
                let base = j * layer.in_dim;
                let mut terms = Vec::new();
                // ALWAYS emit explicit affine offset literal slot (even when 0.0) -> T107 / CE27 fix!
                terms.push(fmt_explicit_f64(layer.bias[j]));
                preserved_slots += 1;
                for c in 0..layer.in_dim {
                    let w = layer.weight[base + c];
                    if w.abs() > 1.0e-15 {
                        terms.push(format!("{} * {}", fmt_explicit_f64(w), prev_vars[c]));
                    }
                }
                lines.push(format!("    {var}: f64 = relu({});", terms.join(" + ")));
                next_vars.push(var);
            }
            prev_vars = next_vars;
        } else {
            let mut terms = Vec::new();
            terms.push(fmt_explicit_f64(layer.bias[0]));
            for c in 0..layer.in_dim {
                let w = layer.weight[c];
                if w.abs() > 1.0e-15 {
                    terms.push(format!("{} * {}", fmt_explicit_f64(w), prev_vars[c]));
                }
            }
            lines.push(format!("    return {};", terms.join(" + ")));
        }
    }
    lines.push("}".to_string());
    lines.push(String::new());
    (lines.join("\n"), preserved_slots)
}

/// Simplifies a `DeepReLUMLP` over `[lo, hi]` using sound Semantic-IR rewrites and certifies
/// continuous functional equivalence via SISM `DifferentialZonotope` + Branch-and-Bound
/// (defaults to Tier-1 `CanonicalTier::EvaluationCanonical`).
#[allow(clippy::too_many_arguments)]
pub fn simplify_deep_mlp_certified(
    orig: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
    eps_tol: f64,
    max_boxes: usize,
    fn_name: Option<&str>,
    run_identifiability: bool,
) -> Result<(DeepReLUMLP, SimplifyCertificationReport), CompilerDiagnostic> {
    simplify_deep_mlp_certified_with_tier(
        orig,
        lo,
        hi,
        eps_tol,
        max_boxes,
        fn_name,
        run_identifiability,
        CanonicalTier::EvaluationCanonical,
    )
}

/// Two-tier Semantic-IR simplifier supporting both `EvaluationCanonical` (minimal verification/
/// compression form) and `ParameterizedCanonical` (explicit knot offset & unit-scale slots
/// preserved to prevent CE27 knot freezing during optimization).
#[allow(clippy::too_many_arguments)]
pub fn simplify_deep_mlp_certified_with_tier(
    orig: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
    eps_tol: f64,
    max_boxes: usize,
    fn_name: Option<&str>,
    run_identifiability: bool,
    tier: CanonicalTier,
) -> Result<(DeepReLUMLP, SimplifyCertificationReport), CompilerDiagnostic> {
    if lo.len() != orig.d_in || hi.len() != orig.d_in {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "ir_simplify",
            format!(
                "Domain box dim ({}, {}) != model d_in {}",
                lo.len(),
                hi.len(),
                orig.d_in
            ),
            None,
            None,
        ));
    }

    let mut stats = SimplifyRewriteStats {
        dead_units_pruned: 0,
        zero_column_units_pruned: 0,
        always_on_units_folded: 0,
        depth2_clipped_collapsed: 0,
        depth2_shifted_collapsed: 0,
        depth2_hat_collapsed: 0,
        depth_collapse_applied: false,
        depth_collapse_refused_reason: None,
        collinear_bundles_merged: 0,
        cancelled_knots_removed: 0,
    };

    // Pass 1: Dead & zero-column pruning
    let p1 = prune_dead_and_zero_cols(orig, lo, hi, &mut stats);

    // Pass 2: Exact depth-2 -> depth-1 collapse where structurally valid
    let p2 = if p1.hidden_depth() == 2 {
        try_collapse_depth2_to_depth1(&p1, lo, hi, &mut stats).unwrap_or(p1)
    } else {
        p1
    };

    // Pass 3: Depth-1 positive-scale canonicalization, hemisphere flip & knot cancellation
    let cand = if p2.hidden_depth() == 1 {
        canonicalize_depth1(&p2, lo, hi, &mut stats)
    } else {
        prune_dead_and_zero_cols(&p2, lo, hi, &mut stats)
    };

    // Pass 4: Mandatory fail-closed SISM continuous equivalence verification
    let dv = verify_differential_equivalence(
        orig,
        &cand,
        lo,
        hi,
        eps_tol,
        DiffVerifyMode::DifferentialZonotope,
        max_boxes,
    )?;

    let certified = dv.status == DiffVerifyStatus::VerifiedEquivalent;
    let final_model = if certified { cand } else { orig.clone() };
    let orig_params = orig.total_params();
    let simp_params = final_model.total_params();
    let ratio = if simp_params > 0 {
        orig_params as f64 / simp_params as f64
    } else {
        f64::INFINITY
    };

    let radius = lo
        .iter()
        .zip(hi)
        .map(|(l, u)| l.abs().max(u.abs()))
        .fold(1.0_f64, f64::max);

    let (id_before, id_after) = if run_identifiability {
        let b = (orig.hidden_depth() >= 1).then(|| audit_local_identifiability(orig, radius, 64, 1.0e-9));
        let a = (final_model.hidden_depth() >= 1)
            .then(|| audit_local_identifiability(&final_model, radius, 64, 1.0e-9));
        (b, a)
    } else {
        (None, None)
    };

    let (recon_src, preserved_slots) = match fn_name {
        Some(name) => match tier {
            CanonicalTier::EvaluationCanonical => (
                Some(reconstruct_deep_cerune_source(&final_model, name, radius, false).cerune_source),
                0,
            ),
            CanonicalTier::ParameterizedCanonical => {
                let (s, slots) = reconstruct_deep_cerune_source_parameterized(&final_model, name, radius);
                (Some(s), slots)
            }
        },
        None => (None, 0),
    };

    let report = SimplifyCertificationReport {
        certified,
        fail_closed_reverted: !certified,
        canonical_tier: tier,
        explicit_knot_slots_preserved: preserved_slots,
        domain_lo: lo.to_vec(),
        domain_hi: hi.to_vec(),
        eps_tolerance: eps_tol,
        diff_status: dv.status,
        max_diff_ub: dv.max_diff_upper_bound,
        boxes_evaluated: dv.boxes_evaluated,
        original_params: orig_params,
        simplified_params: simp_params,
        param_compression_ratio: ratio,
        original_depth: orig.hidden_depth(),
        simplified_depth: final_model.hidden_depth(),
        rewrites: stats,
        identifiability_before: id_before,
        identifiability_after: id_after,
        reconstructed_cerune_source: recon_src,
    };
    Ok((final_model, report))
}
