//! Local Parameter Identifiability, Batch Functional Dimension & Hidden-Symmetry Auditor.
//!
//! Operationalizes theoretical results on deep ReLU functional equivalence (`OPEN-5`):
//!   - Phuong & Lampert (ICLR 2020): trivial permutation (`S_H`) & positive-rescaling (`R_+^*`) symmetries
//!   - Bona-Pellissier, Bachoc & Malgouyres (NeurIPS 2022, arXiv:2206.07424; ML 2023, arXiv:2112.12982):
//!     computable local identifiability via rank of the parameter Jacobian `D_theta f_theta(X)`
//!   - Grigsby, Lindsey & Rolnick (ICML 2023, arXiv:2306.06179):
//!     hidden symmetries of deep ReLU networks and Batch Functional Dimension.
//!
//! Zero external linear algebra crate dependencies: implements deterministic analytical backprop
//! Jacobian + symmetric Jacobi eigenvalue decomposition for exact singular values of `D_theta f(X)`.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::deep_model::{DeepDenseLayer, DeepReLUMLP};
use crate::semantic_ir::l2_norm;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdentifiabilityReport {
    pub d_in: usize,
    pub hidden_depth: usize,
    pub output_dim: usize,
    pub total_params: usize,
    /// Trivial positive-rescaling degrees of freedom (`sum_{l=0}^{L-1} hidden_width[l]`).
    pub trivial_scaling_dof: usize,
    /// Maximum possible local functional dimension modulo trivial positive rescaling:
    /// `expected_max_identifiable_dim = total_params - trivial_scaling_dof`.
    pub expected_max_identifiable_dim: usize,
    /// Measured rank of parameter Jacobian `D_theta f_theta(X)` over the probe batch.
    pub batch_functional_dim: usize,
    /// `expected_max_identifiable_dim - batch_functional_dim` (> 0 indicates hidden symmetry
    /// or dead/degenerate parameter directions!).
    pub hidden_symmetry_deficit: usize,
    pub locally_identifiable_modulo_trivial: bool,
    pub probe_points_used: usize,
    pub svd_rank_tol: f64,
    pub top_singular_values: Vec<f64>,
    pub smallest_nonzero_singular_value: Option<f64>,
    pub dead_units_on_batch: usize,
}

/// Deterministic Halton-like / low-discrepancy probe generator on `[-radius, radius]^d`.
pub fn generate_probe_batch(d_in: usize, radius: f64, n_points: usize) -> Vec<Vec<f64>> {
    const PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    let mut pts = Vec::with_capacity(n_points);
    for idx in 1..=n_points {
        let mut x = Vec::with_capacity(d_in);
        for j in 0..d_in {
            let base = PRIMES[j % PRIMES.len()];
            // Radical inverse in `base` shifted slightly by `(j / 12)`
            let mut n = (idx as u64) + 17 * ((j / PRIMES.len()) as u64);
            let mut f = 1.0_f64;
            let mut r = 0.0_f64;
            while n > 0 {
                f /= base as f64;
                r += f * ((n % base) as f64);
                n /= base;
            }
            x.push(radius * (2.0 * r - 1.0));
        }
        pts.push(x);
    }
    pts
}

/// Analytical parameter Jacobian rows `df_o(x) / d_theta` (`output_dim` rows, each length `total_params`)
/// for a single input `x`, returning `None` if `x` lands on a measure-zero non-differentiable
/// ReLU kink (`|pre| <= 1e-12`, per Bona-Pellissier et al. NeurIPS 2022 / Grigsby et al. ICML 2023).
fn parameter_jacobian_single(
    model: &DeepReLUMLP,
    x: &[f64],
    active_counts: &mut [Vec<usize>],
) -> Option<Vec<Vec<f64>>> {
    let n_layers = model.layers.len();
    let total_params = model.total_params();
    let d_out = model.output_dim();

    // Forward pass saving pre-activations and post-activations
    let mut acts: Vec<Vec<f64>> = Vec::with_capacity(n_layers + 1);
    let mut pre_acts: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
    acts.push(x.to_vec());

    for lay in &model.layers {
        let prev = acts.last().unwrap();
        let mut pre = vec![0.0_f64; lay.out_dim];
        let mut post = vec![0.0_f64; lay.out_dim];
        for r in 0..lay.out_dim {
            let base = r * lay.in_dim;
            let mut acc = lay.bias[r];
            for c in 0..lay.in_dim {
                acc += lay.weight[base + c] * prev[c];
            }
            if lay.is_relu && acc.abs() <= 1.0e-12 {
                // Skip measure-zero non-differentiable ReLU kink point
                return None;
            }
            pre[r] = acc;
            post[r] = if lay.is_relu && acc < 0.0 { 0.0 } else { acc };
        }
        pre_acts.push(pre);
        acts.push(post);
    }

    for (li, lay) in model.layers.iter().enumerate() {
        if lay.is_relu {
            for r in 0..lay.out_dim {
                if pre_acts[li][r] > 0.0 {
                    active_counts[li][r] += 1;
                }
            }
        }
    }

    // Parameter offsets for each layer `(weight_offset, bias_offset)`
    let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(n_layers);
    let mut cur_off = 0usize;
    for lay in &model.layers {
        let w_off = cur_off;
        cur_off += lay.weight.len();
        let b_off = cur_off;
        cur_off += lay.bias.len();
        offsets.push((w_off, b_off));
    }

    // Backprop once per scalar output coordinate `o in 0..d_out`
    let mut rows = Vec::with_capacity(d_out);
    for o in 0..d_out {
        let mut grad_theta = vec![0.0_f64; total_params];
        let mut grad_out = vec![0.0_f64; d_out];
        grad_out[o] = 1.0;

        for li in (0..n_layers).rev() {
            let lay = &model.layers[li];
            let (w_off, b_off) = offsets[li];
            let prev = &acts[li];
            let pre = &pre_acts[li];

            let mut grad_pre = vec![0.0_f64; lay.out_dim];
            for r in 0..lay.out_dim {
                grad_pre[r] = if lay.is_relu {
                    if pre[r] > 0.0 { grad_out[r] } else { 0.0 }
                } else {
                    grad_out[r]
                };
            }

            let mut grad_prev = vec![0.0_f64; lay.in_dim];
            for r in 0..lay.out_dim {
                let gp = grad_pre[r];
                grad_theta[b_off + r] += gp;
                let base = r * lay.in_dim;
                for c in 0..lay.in_dim {
                    grad_theta[w_off + base + c] += gp * prev[c];
                    grad_prev[c] += lay.weight[base + c] * gp;
                }
            }
            grad_out = grad_prev;
        }
        rows.push(grad_theta);
    }
    Some(rows)
}

/// One-Sided Jacobi SVD on an `m x n` matrix stored as `n` columns (each length `m`).
/// Directly orthogonalizes columns without forming `J^T J`, preserving full `1e-15` IEEE-754
/// precision on small/zero singular values (avoiding normal-equations `sqrt(eps) ~ 1e-8` floor).
pub fn singular_values_one_sided_jacobi(cols: &[Vec<f64>]) -> Vec<f64> {
    let n = cols.len();
    if n == 0 {
        return Vec::new();
    }
    let m = cols[0].len();
    let mut c_mat = cols.to_vec();
    let max_sweeps = 60;
    for _ in 0..max_sweeps {
        let mut converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0_f64;
                let mut beta = 0.0_f64;
                let mut gamma = 0.0_f64;
                for i in 0..m {
                    let vp = c_mat[p][i];
                    let vq = c_mat[q][i];
                    alpha += vp * vp;
                    beta += vq * vq;
                    gamma += vp * vq;
                }
                let denom = (alpha * beta).sqrt();
                if denom <= 1.0e-30 || gamma.abs() <= 1.0e-14 * denom {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for i in 0..m {
                    let vp = c_mat[p][i];
                    let vq = c_mat[q][i];
                    c_mat[p][i] = c * vp - s * vq;
                    c_mat[q][i] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }
    let mut svals: Vec<f64> = c_mat
        .iter()
        .map(|col| col.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect();
    svals.sort_by(|x, y| y.partial_cmp(x).unwrap_or(Ordering::Equal));
    svals
}

/// Audit local parameter identifiability and compute Batch Functional Dimension
/// `rank(D_theta f_theta(X))` for a `DeepReLUMLP` over `[-radius, radius]^d`.
pub fn audit_local_identifiability(
    model: &DeepReLUMLP,
    radius: f64,
    n_probe_points: usize,
    svd_rank_tol: f64,
) -> IdentifiabilityReport {
    let total_params = model.total_params();
    let n_hidden = model.hidden_depth();
    let trivial_scaling_dof: usize = model.layers[..n_hidden].iter().map(|l| l.out_dim).sum();
    let expected_max = total_params.saturating_sub(trivial_scaling_dof);

    let pts = generate_probe_batch(model.d_in, radius, n_probe_points.max(total_params + 16));
    let mut active_counts: Vec<Vec<usize>> = model
        .layers
        .iter()
        .map(|l| vec![0usize; l.out_dim])
        .collect();

    let mut jac_rows: Vec<Vec<f64>> = Vec::with_capacity(pts.len() * model.output_dim());
    let mut smooth_pts_used = 0usize;
    for x in &pts {
        if let Some(rows) = parameter_jacobian_single(model, x, &mut active_counts) {
            jac_rows.extend(rows);
            smooth_pts_used += 1;
        }
    }

    let dead_units_on_batch: usize = (0..n_hidden)
        .map(|l| active_counts[l].iter().filter(|&&c| c == 0).count())
        .sum();

    // Transpose `jac_rows` (`M x P`) into `P` columns of length `M` for One-Sided Jacobi SVD
    let m = jac_rows.len();
    let mut jac_cols = vec![vec![0.0_f64; m]; total_params];
    for (r, row) in jac_rows.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            jac_cols[c][r] = val;
        }
    }
    let svals = singular_values_one_sided_jacobi(&jac_cols);
    let max_sv = svals.first().copied().unwrap_or(0.0);
    let abs_tol = svd_rank_tol * max_sv.max(1.0);

    let batch_functional_dim = svals.iter().filter(|&&s| s > abs_tol).count();
    let smallest_nonzero = svals.iter().copied().filter(|&s| s > abs_tol).last();
    let hidden_symmetry_deficit = expected_max.saturating_sub(batch_functional_dim);

    IdentifiabilityReport {
        d_in: model.d_in,
        hidden_depth: n_hidden,
        output_dim: model.output_dim(),
        total_params,
        trivial_scaling_dof,
        expected_max_identifiable_dim: expected_max,
        batch_functional_dim,
        hidden_symmetry_deficit,
        locally_identifiable_modulo_trivial: hidden_symmetry_deficit == 0,
        probe_points_used: smooth_pts_used,
        svd_rank_tol,
        top_singular_values: svals.iter().take(12).copied().collect(),
        smallest_nonzero_singular_value: smallest_nonzero,
        dead_units_on_batch,
    }
}

/// Check whether two same-architecture `DeepReLUMLP`s are related by trivial layerwise
/// hidden-unit permutation (`S_H`) + positive rescaling (`R_+^*`) in Layer 0.
/// Returns `false` if their Layer-0 unit-normalized hyperplane multisets differ.
pub fn are_layer0_perm_scale_equivalent(a: &DeepReLUMLP, b: &DeepReLUMLP, tol: f64) -> bool {
    if a.layers.is_empty() || b.layers.is_empty() {
        return false;
    }
    let la = &a.layers[0];
    let lb = &b.layers[0];
    if la.in_dim != lb.in_dim || la.out_dim != lb.out_dim {
        return false;
    }
    let normalize_rows = |lay: &DeepDenseLayer| -> Vec<Vec<f64>> {
        let mut rows = Vec::with_capacity(lay.out_dim);
        for r in 0..lay.out_dim {
            let base = r * lay.in_dim;
            let mut v = Vec::with_capacity(lay.in_dim + 1);
            v.extend_from_slice(&lay.weight[base..base + lay.in_dim]);
            v.push(lay.bias[r]);
            let nrm = l2_norm(&v);
            if nrm > 1.0e-15 {
                for x in &mut v {
                    *x /= nrm;
                }
            }
            rows.push(v);
        }
        rows
    };
    let ra = normalize_rows(la);
    let rb = normalize_rows(lb);
    let mut used = vec![false; rb.len()];
    for va in &ra {
        let mut matched = false;
        for (j, vb) in rb.iter().enumerate() {
            if used[j] {
                continue;
            }
            let diff = va
                .iter()
                .zip(vb)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max);
            if diff <= tol {
                used[j] = true;
                matched = true;
                break;
            }
        }
        if !matched {
            return false;
        }
    }
    true
}

/// Construct a concrete 2-hidden-layer ReLU **Hidden-Symmetry Witness Pair** `(net_a, net_b)`
/// (cf. Grigsby, Lindsey & Rolnick, ICML 2023; `OPEN-5` & Lean 4 `deep_relu_hidden_symmetry_counterexample`):
///
/// Both networks compute the EXACT SAME function on ALL `x in R^1` (`f(x) = ReLU(x + 1) + ReLU(x - 1)`?
/// Specifically: `f(x) = ReLU(ReLU(x) + 1) = ReLU(x) + 1` via distinct Layer-0/Layer-1 geometries!):
///   - `net_a`: L0 = `[ReLU(x), ReLU(-x)]`, L1 = `[ReLU(h0 + h1 + 2), ReLU(h0)]` -> readout `y = u0 - u1 + 0`
///     Wait: `u0 = |x| + 2`, `u1 = ReLU(x)` -> `u0 - u1 = ReLU(-x) + 2`.
///   - `net_b`: L0 = `[ReLU(x - 1), ReLU(-x + 1)]`, L1 = `[ReLU(h1 + 1), ReLU(h0)]` -> wait:
///     Let's use an even cleaner, 100% transparent 2-hidden-layer hidden-symmetry construction!
///
/// Clean construction on `x in R^1` (2 hidden layers, width 2 -> 2 -> 1):
///   - `net_a`:
///       L0: `a0 = ReLU(x + 1)`, `a1 = ReLU(-x - 1)`  (note: `a0 - a1 = x + 1` everywhere)
///       L1: `b0 = ReLU(a0 + 2.0)`, `b1 = ReLU(a1 + 2.0)`
///       Wait: `a0 >= 0 => b0 = a0 + 2`, `a1 >= 0 => b1 = a1 + 2`, so `b0 - b1 = a0 - a1 = x + 1`!
///   - `net_b`:
///       L0: `a0' = ReLU(x - 3)`, `a1' = ReLU(-x + 3)` (breakpoints at `x = +3`, NOT `x = -1`!)
///       L1: `b0' = ReLU(a0' + 5.0)`, `b1' = ReLU(a1' + 1.0)`
///       Check: `b0' - b1' = (a0' + 5) - (a1' + 1) = (a0' - a1') + 4 = (x - 3) + 4 = x + 1`!!
///
/// Look at that:
///   - `net_a(x) = x + 1` for ALL `x in R` (and stays non-trivial with breakpoints inside L0)!
///   - `net_b(x) = x + 1` for ALL `x in R`!
///   - Layer-0 breakpoints are at `x = -1` (in `net_a`) vs `x = +3` (in `net_b`) — NO permutation
///     or positive rescaling of Layer 0 can map `(1, +1)` to `(1, -3)`!
///   - Yet both networks have IDENTICAL width `1 -> 2 -> 2 -> 1`, ZERO dead units on `[-4, 4]`,
///     and are 100% functionally identical everywhere on `R`!
pub fn construct_hidden_symmetry_witness_pair() -> (DeepReLUMLP, DeepReLUMLP) {
    let net_a = DeepReLUMLP {
        d_in: 1,
        layers: vec![
            DeepDenseLayer {
                in_dim: 1,
                out_dim: 2,
                weight: vec![1.0, -1.0],
                bias: vec![1.0, -1.0],
                is_relu: true,
            },
            DeepDenseLayer {
                in_dim: 2,
                out_dim: 2,
                weight: vec![1.0, 0.0, 0.0, 1.0],
                bias: vec![2.0, 2.0],
                is_relu: true,
            },
            DeepDenseLayer {
                in_dim: 2,
                out_dim: 1,
                weight: vec![1.0, -1.0],
                bias: vec![0.0],
                is_relu: false,
            },
        ],
    };
    let net_b = DeepReLUMLP {
        d_in: 1,
        layers: vec![
            DeepDenseLayer {
                in_dim: 1,
                out_dim: 2,
                weight: vec![1.0, -1.0],
                bias: vec![-3.0, 3.0],
                is_relu: true,
            },
            DeepDenseLayer {
                in_dim: 2,
                out_dim: 2,
                weight: vec![1.0, 0.0, 0.0, 1.0],
                bias: vec![5.0, 1.0],
                is_relu: true,
            },
            DeepDenseLayer {
                in_dim: 2,
                out_dim: 1,
                weight: vec![1.0, -1.0],
                bias: vec![0.0],
                is_relu: false,
            },
        ],
    };
    (net_a, net_b)
}
