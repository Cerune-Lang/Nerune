//! Continuous-Domain Differential Translation Validation for `DeepReLUMLP`.
//!
//! Moves beyond finite-grid sampling to mathematically sound verification over the ENTIRE
//! continuous hypercube `D = [lo, hi]^d` (e.g. `[-R, R]^d`), directly informed by:
//!   - ReluDiff (Paulsen, Wang & Wang, ICSE 2020, arXiv:2001.03662): coupled differential IBP
//!   - VeryDiff (Teuber, Kern, Janzen & Beckert, TACAS 2025, arXiv:2410.20207):
//!     differential zonotopes & confidence/margin-based Top-1 equivalence
//!   - TorchLean (George et al., 2026, arXiv:2602.22631) & Nerune Theorem T8:
//!     outward-rounded `f64` safety margins bridging real algebra and IEEE-754 arithmetic.
//!
//! Three sound abstract domains are implemented and directly compared:
//!   1. `NaiveIndependentIbp`   -- baseline showing wrapping explosion even on identical models
//!   2. `CoupledDiffIbp`        -- same-architecture ReluDiff coupled difference intervals
//!   3. `DifferentialZonotope`  -- shared input noise symbols + DeepZ ReLU relaxation + optional
//!                                 Branch-and-Bound domain splitting (works across DIFFERENT
//!                                 depths/widths, e.g. compiled vs pruned/reconstructed models!)

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use serde::{Deserialize, Serialize};

use crate::deep_model::{DeepReLUMLP, t8_row_f64_safety_margin};
use crate::diagnostics::{CompilerDiagnostic, FailureCategory};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffVerifyMode {
    NaiveIndependentIbp,
    CoupledDiffIbp,
    DifferentialZonotope,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffVerifyStatus {
    VerifiedEquivalent,
    RefutedWithCounterexample,
    InconclusiveWithinBudget,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CounterexampleWitness {
    pub x: Vec<f64>,
    pub output_a: Vec<f64>,
    pub output_b: Vec<f64>,
    pub max_abs_diff: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffVerifyReport {
    pub mode: DiffVerifyMode,
    pub status: DiffVerifyStatus,
    pub domain_lo: Vec<f64>,
    pub domain_hi: Vec<f64>,
    pub eps_tolerance: f64,
    pub max_diff_upper_bound: f64,
    pub per_output_diff_upper_bounds: Vec<f64>,
    pub boxes_evaluated: usize,
    pub max_boxes_budget: usize,
    pub counterexample: Option<CounterexampleWitness>,
    pub top1_equivalence_certified: bool,
    pub certified_top1_class: Option<usize>,
    pub min_certified_margin_a: Option<f64>,
}

// ---------------------------------------------------------------------------
// 1. Box Helpers & Sound Outward-Rounded Interval Bounds
// ---------------------------------------------------------------------------

fn validate_pair(a: &DeepReLUMLP, b: &DeepReLUMLP, lo: &[f64], hi: &[f64]) -> Result<(), CompilerDiagnostic> {
    if a.d_in != b.d_in || a.output_dim() != b.output_dim() {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "diff_verify",
            format!(
                "Incompatible model I/O shapes: A=({}->{}) vs B=({}->{})",
                a.d_in,
                a.output_dim(),
                b.d_in,
                b.output_dim()
            ),
            None,
            None,
        ));
    }
    if lo.len() != a.d_in || hi.len() != a.d_in {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "diff_verify",
            format!("Domain box dim ({}, {}) != d_in {}", lo.len(), hi.len(), a.d_in),
            None,
            None,
        ));
    }
    for j in 0..a.d_in {
        if !lo[j].is_finite() || !hi[j].is_finite() || lo[j] > hi[j] {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "diff_verify",
                format!("Invalid box bounds at dim {j}: [{}, {}]", lo[j], hi[j]),
                None,
                None,
            ));
        }
    }
    Ok(())
}

fn same_architecture(a: &DeepReLUMLP, b: &DeepReLUMLP) -> bool {
    if a.d_in != b.d_in || a.layers.len() != b.layers.len() {
        return false;
    }
    a.layers.iter().zip(&b.layers).all(|(la, lb)| {
        la.in_dim == lb.in_dim && la.out_dim == lb.out_dim && la.is_relu == lb.is_relu
    })
}

/// Outward-rounded single-network IBP over `[lo, hi]`, returning output `[out_lo, out_hi]`.
pub fn ibp_output_bounds_t8(model: &DeepReLUMLP, lo: &[f64], hi: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut cur_lo = lo.to_vec();
    let mut cur_hi = hi.to_vec();
    for lay in &model.layers {
        let mut next_lo = vec![0.0_f64; lay.out_dim];
        let mut next_hi = vec![0.0_f64; lay.out_dim];
        for r in 0..lay.out_dim {
            let base = r * lay.in_dim;
            let row = &lay.weight[base..base + lay.in_dim];
            let mut l_acc = lay.bias[r];
            let mut u_acc = lay.bias[r];
            for c in 0..lay.in_dim {
                let w = row[c];
                if w >= 0.0 {
                    l_acc += w * cur_lo[c];
                    u_acc += w * cur_hi[c];
                } else {
                    l_acc += w * cur_hi[c];
                    u_acc += w * cur_lo[c];
                }
            }
            let delta = t8_row_f64_safety_margin(row, lay.bias[r], &cur_lo, &cur_hi);
            let l_safe = l_acc - delta;
            let u_safe = u_acc + delta;
            if lay.is_relu {
                next_lo[r] = l_safe.max(0.0);
                next_hi[r] = u_safe.max(0.0);
            } else {
                next_lo[r] = l_safe;
                next_hi[r] = u_safe;
            }
        }
        cur_lo = next_lo;
        cur_hi = next_hi;
    }
    (cur_lo, cur_hi)
}

/// Mode 1: Naive independent IBP difference bound `|A(x) - B(x)| <= max(|u_A - l_B|, |u_B - l_A|)`.
/// Intentionally demonstrates the wrapping explosion when A and B are analyzed separately.
pub fn naive_independent_ibp_diff_box(
    a: &DeepReLUMLP,
    b: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
) -> Vec<f64> {
    let (la, ua) = ibp_output_bounds_t8(a, lo, hi);
    let (lb, ub) = ibp_output_bounds_t8(b, lo, hi);
    (0..la.len())
        .map(|o| (ua[o] - lb[o]).abs().max((ub[o] - la[o]).abs()))
        .collect()
}

// ---------------------------------------------------------------------------
// 2. Coupled Differential IBP (ReluDiff-style, same architecture)
// ---------------------------------------------------------------------------

/// Sound ReLU differential interval propagation:
/// Given `z_a in [la, ua]`, `z_b in [lb, ub]`, `z_a - z_b in [dl, du]`,
/// computes tight sound `[out_dl, out_du]` containing `ReLU(z_a) - ReLU(z_b)`.
/// Mechanized in Lean 4 as `NeruneVerify.diff_ibp_relu_sound`.
#[inline]
pub fn diff_relu_interval(la: f64, ua: f64, lb: f64, ub: f64, dl: f64, du: f64) -> (f64, f64) {
    if ua <= 0.0 && ub <= 0.0 {
        return (0.0, 0.0);
    }
    if la >= 0.0 && lb >= 0.0 {
        return (dl, du);
    }
    let lip_lo = dl.min(0.0);
    let lip_hi = du.max(0.0);
    let ind_lo = la.max(0.0) - ub.max(0.0);
    let ind_hi = ua.max(0.0) - lb.max(0.0);
    let lo = lip_lo.max(ind_lo);
    let hi = lip_hi.min(ind_hi);
    if lo <= hi { (lo, hi) } else { (lip_lo, lip_hi) }
}

/// Mode 2: Coupled Differential IBP (ReluDiff-style) for same-architecture `DeepReLUMLP`s.
pub fn coupled_diff_ibp_box(
    a: &DeepReLUMLP,
    b: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
) -> Result<Vec<f64>, CompilerDiagnostic> {
    if !same_architecture(a, b) {
        return Err(CompilerDiagnostic::new(
            FailureCategory::LoweringFailure,
            "coupled_diff_ibp",
            "CoupledDiffIbp requires identical layer architecture; use DifferentialZonotope for differing depths/widths",
            None,
            None,
        ));
    }
    let mut la = lo.to_vec();
    let mut ua = hi.to_vec();
    let mut lb = lo.to_vec();
    let mut ub = hi.to_vec();
    let mut dl = vec![0.0_f64; a.d_in];
    let mut du = vec![0.0_f64; a.d_in];

    for (lay_a, lay_b) in a.layers.iter().zip(&b.layers) {
        let out_dim = lay_a.out_dim;
        let in_dim = lay_a.in_dim;
        let mut n_la = vec![0.0_f64; out_dim];
        let mut n_ua = vec![0.0_f64; out_dim];
        let mut n_lb = vec![0.0_f64; out_dim];
        let mut n_ub = vec![0.0_f64; out_dim];
        let mut n_dl = vec![0.0_f64; out_dim];
        let mut n_du = vec![0.0_f64; out_dim];

        for r in 0..out_dim {
            let base = r * in_dim;
            let row_a = &lay_a.weight[base..base + in_dim];
            let row_b = &lay_b.weight[base..base + in_dim];

            let mut la_acc = lay_a.bias[r];
            let mut ua_acc = lay_a.bias[r];
            let mut lb_acc = lay_b.bias[r];
            let mut ub_acc = lay_b.bias[r];

            // Form 1: (W_a - W_b) x_a + W_b (x_a - x_b) + (b_a - b_b)
            let mut dl1 = lay_a.bias[r] - lay_b.bias[r];
            let mut du1 = dl1;
            // Form 2: (W_a - W_b) x_b + W_a (x_a - x_b) + (b_a - b_b)
            let mut dl2 = dl1;
            let mut du2 = dl1;

            for c in 0..in_dim {
                let wa = row_a[c];
                let wb = row_b[c];
                let dw = wa - wb;
                if wa >= 0.0 {
                    la_acc += wa * la[c];
                    ua_acc += wa * ua[c];
                } else {
                    la_acc += wa * ua[c];
                    ua_acc += wa * la[c];
                }
                if wb >= 0.0 {
                    lb_acc += wb * lb[c];
                    ub_acc += wb * ub[c];
                } else {
                    lb_acc += wb * ub[c];
                    ub_acc += wb * lb[c];
                }

                // Form 1
                if dw >= 0.0 {
                    dl1 += dw * la[c];
                    du1 += dw * ua[c];
                } else {
                    dl1 += dw * ua[c];
                    du1 += dw * la[c];
                }
                if wb >= 0.0 {
                    dl1 += wb * dl[c];
                    du1 += wb * du[c];
                } else {
                    dl1 += wb * du[c];
                    du1 += wb * dl[c];
                }

                // Form 2
                if dw >= 0.0 {
                    dl2 += dw * lb[c];
                    du2 += dw * ub[c];
                } else {
                    dl2 += dw * ub[c];
                    du2 += dw * lb[c];
                }
                if wa >= 0.0 {
                    dl2 += wa * dl[c];
                    du2 += wa * du[c];
                } else {
                    dl2 += wa * du[c];
                    du2 += wa * dl[c];
                }
            }

            let margin_a = t8_row_f64_safety_margin(row_a, lay_a.bias[r], &la, &ua);
            let margin_b = t8_row_f64_safety_margin(row_b, lay_b.bias[r], &lb, &ub);
            let margin_d = margin_a + margin_b;

            let la_s = la_acc - margin_a;
            let ua_s = ua_acc + margin_a;
            let lb_s = lb_acc - margin_b;
            let ub_s = ub_acc + margin_b;

            let d_lo_raw = dl1.max(dl2).max(la_s - ub_s) - margin_d;
            let d_hi_raw = du1.min(du2).min(ua_s - lb_s) + margin_d;
            // If exact identical row & bias & zero incoming diff, preserve exact 0 without noise inflation
            let exact_zero_row = row_a == row_b
                && lay_a.bias[r] == lay_b.bias[r]
                && (0..in_dim).all(|c| row_a[c] == 0.0 || (dl[c] == 0.0 && du[c] == 0.0));
            let (d_lo_pre, d_hi_pre) = if exact_zero_row {
                (0.0, 0.0)
            } else {
                (d_lo_raw, d_hi_raw)
            };

            if lay_a.is_relu {
                n_la[r] = la_s.max(0.0);
                n_ua[r] = ua_s.max(0.0);
                n_lb[r] = lb_s.max(0.0);
                n_ub[r] = ub_s.max(0.0);
                let (rdl, rdu) = diff_relu_interval(la_s, ua_s, lb_s, ub_s, d_lo_pre, d_hi_pre);
                n_dl[r] = rdl;
                n_du[r] = rdu;
            } else {
                n_la[r] = la_s;
                n_ua[r] = ua_s;
                n_lb[r] = lb_s;
                n_ub[r] = ub_s;
                n_dl[r] = d_lo_pre;
                n_du[r] = d_hi_pre;
            }
        }
        la = n_la;
        ua = n_ua;
        lb = n_lb;
        ub = n_ub;
        dl = n_dl;
        du = n_du;
    }

    Ok((0..dl.len()).map(|o| dl[o].abs().max(du[o].abs())).collect())
}

// ---------------------------------------------------------------------------
// 3. Differential Zonotope (Shared-Input & Coupled-Noise Affine Abstract Domain)
// ---------------------------------------------------------------------------

/// Affine zonotope element: `x = center + sum_i gens[i] * eps_i + err * eta_local`,
/// with `eps_i in [-1, 1]` shared across A & B and `err >= 0` absorbing non-shared / T8 error.
#[derive(Debug, Clone)]
pub struct ZonotopeElem {
    pub center: f64,
    /// Shared generator coefficients indexed by global symbol ID.
    /// Length grows dynamically as crossing ReLUs introduce fresh symbols.
    pub gens: Vec<f64>,
    /// Non-negative absorbed interval error radius (T8 `f64` rounding margin).
    pub err: f64,
}

impl ZonotopeElem {
    #[inline]
    pub fn radius(&self) -> f64 {
        let gsum: f64 = self.gens.iter().map(|g| g.abs()).sum();
        gsum + self.err
    }

    #[inline]
    pub fn bounds(&self) -> (f64, f64) {
        let r = self.radius();
        (self.center - r, self.center + r)
    }

    /// Exact sound subtraction `self - other` cancelling all shared noise symbols!
    pub fn sub(&self, other: &Self) -> Self {
        let n = self.gens.len().max(other.gens.len());
        let mut gens = vec![0.0_f64; n];
        for i in 0..n {
            let a = *self.gens.get(i).unwrap_or(&0.0);
            let b = *other.gens.get(i).unwrap_or(&0.0);
            gens[i] = a - b;
        }
        Self {
            center: self.center - other.center,
            gens,
            err: self.err + other.err,
        }
    }

    #[inline]
    pub fn max_abs(&self) -> f64 {
        let (lo, hi) = self.bounds();
        lo.abs().max(hi.abs())
    }
}

fn input_box_to_zonotope(lo: &[f64], hi: &[f64]) -> Vec<ZonotopeElem> {
    let d = lo.len();
    (0..d)
        .map(|j| {
            let c = 0.5 * (lo[j] + hi[j]);
            let r = 0.5 * (hi[j] - lo[j]);
            let mut gens = vec![0.0_f64; d];
            gens[j] = r;
            ZonotopeElem {
                center: c,
                gens,
                err: 0.0,
            }
        })
        .collect()
}

fn zonotope_affine_row(
    row: &[f64],
    bias: f64,
    inputs: &[ZonotopeElem],
    n_syms: usize,
) -> ZonotopeElem {
    let mut center = bias;
    let mut gens = vec![0.0_f64; n_syms];
    let mut err = 0.0_f64;
    let mut lo_in = Vec::with_capacity(inputs.len());
    let mut hi_in = Vec::with_capacity(inputs.len());
    for (&w, inp) in row.iter().zip(inputs) {
        let (l, u) = inp.bounds();
        lo_in.push(l);
        hi_in.push(u);
        if w == 0.0 {
            continue;
        }
        center += w * inp.center;
        for (i, &g) in inp.gens.iter().enumerate() {
            if g != 0.0 {
                gens[i] += w * g;
            }
        }
        err += w.abs() * inp.err;
    }
    // Theorem T8 conservative f64 outward rounding margin
    let t8 = t8_row_f64_safety_margin(row, bias, &lo_in, &hi_in);
    err += t8;
    ZonotopeElem { center, gens, err }
}

/// Optimal DeepZ minimum-area zonotope ReLU transformer with **Scale-Invariant Symbol Matching (SISM)**:
/// If another crossing neuron (in A or B, even with different layer width or `R_+^*` positive rescaling)
/// has pre-activation `z_ref` such that `z ~= s * z_ref` (`s > 0`) with exact zonotope residual
/// `rho = |c - s*c_ref| + ||g - s*g_ref||_1 + err + s*err_ref <= 1e-6`, we reuse the EXACT SAME
/// noise symbol `sym_ref` and soundly absorb `rho` into `err` by ReLU 1-Lipschitzness + positive
/// homogeneity: `|ReLU(s*z_ref + r) - s*ReLU(z_ref)| <= |r| <= rho`.
#[derive(Debug, Clone)]
struct SismEntry {
    ref_z: ZonotopeElem,
    ref_norm: f64,
    lambda: f64,
    mu: f64,
    sym_id: usize,
}

fn zonotope_norm(z: &ZonotopeElem) -> f64 {
    let mut s = z.center * z.center;
    for &g in &z.gens {
        s += g * g;
    }
    s.sqrt()
}

fn zonotope_relu_elem_sism(
    z: ZonotopeElem,
    next_sym: &mut usize,
    table: &mut Vec<SismEntry>,
) -> ZonotopeElem {
    let (lo, hi) = z.bounds();
    if hi <= 0.0 {
        return ZonotopeElem {
            center: 0.0,
            gens: Vec::new(),
            err: 0.0,
        };
    }
    if lo >= 0.0 {
        return z;
    }

    let z_norm = zonotope_norm(&z);
    if z_norm > 1.0e-15 {
        for entry in table.iter() {
            let s = z_norm / entry.ref_norm;
            if s <= 0.0 || !s.is_finite() {
                continue;
            }
            // Compute EXACT upper bound `rho` on `|z(eps) - s * ref_z(eps)|` over all eps in [-1,1]
            let n = z.gens.len().max(entry.ref_z.gens.len());
            let mut rho = (z.center - s * entry.ref_z.center).abs() + z.err + s * entry.ref_z.err;
            for i in 0..n {
                let gz = *z.gens.get(i).unwrap_or(&0.0);
                let gr = *entry.ref_z.gens.get(i).unwrap_or(&0.0);
                rho += (gz - s * gr).abs();
            }
            if rho <= 1.0e-6 * z_norm.max(1.0) {
                let mut gens = Vec::with_capacity(entry.sym_id + 1);
                for &gr in &entry.ref_z.gens {
                    gens.push(s * entry.lambda * gr);
                }
                if gens.len() <= entry.sym_id {
                    gens.resize(entry.sym_id + 1, 0.0);
                }
                gens[entry.sym_id] = s * entry.mu;
                return ZonotopeElem {
                    center: s * (entry.lambda * entry.ref_z.center + entry.mu),
                    gens,
                    err: s * entry.lambda * entry.ref_z.err + rho,
                };
            }
            // Hemisphere-Invariant SISM (Theorem T104: ReLU(-s * u) = s * (ReLU(u) - u)):
            // If `z ~= -s * ref_z` (`s > 0`), reuse the EXACT SAME noise symbol `sym_id` so
            // opposite-orientation pairs like `ReLU(x - t) + ReLU(t - x)` vs `2*ReLU(x - t) - (x - t)`
            // cancel to 0.0 in 1 box even for non-dyadic knots!
            let mut rho_neg =
                (z.center + s * entry.ref_z.center).abs() + z.err + s * entry.ref_z.err;
            for i in 0..n {
                let gz = *z.gens.get(i).unwrap_or(&0.0);
                let gr = *entry.ref_z.gens.get(i).unwrap_or(&0.0);
                rho_neg += (gz + s * gr).abs();
            }
            if rho_neg <= 1.0e-6 * z_norm.max(1.0) {
                let lam_minus_1 = entry.lambda - 1.0;
                let mut gens = Vec::with_capacity(entry.sym_id + 1);
                for &gr in &entry.ref_z.gens {
                    gens.push(s * lam_minus_1 * gr);
                }
                if gens.len() <= entry.sym_id {
                    gens.resize(entry.sym_id + 1, 0.0);
                }
                gens[entry.sym_id] = s * entry.mu;
                return ZonotopeElem {
                    center: s * (lam_minus_1 * entry.ref_z.center + entry.mu),
                    gens,
                    err: s * (1.0 - entry.lambda).abs() * entry.ref_z.err + rho_neg,
                };
            }
        }
    }

    let denom = hi - lo;
    let lambda = hi / denom;
    let mu = (-lo * hi) / (2.0 * denom);
    let sym = *next_sym;
    *next_sym += 1;

    if z_norm > 1.0e-15 {
        table.push(SismEntry {
            ref_z: z.clone(),
            ref_norm: z_norm,
            lambda,
            mu,
            sym_id: sym,
        });
    }

    let mut gens = z.gens;
    for g in &mut gens {
        *g *= lambda;
    }
    if gens.len() <= sym {
        gens.resize(sym + 1, 0.0);
    }
    gens[sym] = mu;
    ZonotopeElem {
        center: lambda * z.center + mu,
        gens,
        err: lambda * z.err,
    }
}

/// Propagate a `DeepReLUMLP` through the shared-input Zonotope domain with SISM table.
fn propagate_zonotope_with_sism(
    model: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
    next_sym: &mut usize,
    table: &mut Vec<SismEntry>,
) -> Vec<ZonotopeElem> {
    let mut cur = input_box_to_zonotope(lo, hi);
    for lay in &model.layers {
        let n_syms = *next_sym;
        let mut next = Vec::with_capacity(lay.out_dim);
        for r in 0..lay.out_dim {
            let base = r * lay.in_dim;
            let row = &lay.weight[base..base + lay.in_dim];
            let pre = zonotope_affine_row(row, lay.bias[r], &cur, n_syms);
            let post = if lay.is_relu {
                zonotope_relu_elem_sism(pre, next_sym, table)
            } else {
                pre
            };
            next.push(post);
        }
        cur = next;
    }
    cur
}

/// Propagate a `DeepReLUMLP` through the shared-input Zonotope domain.
pub fn propagate_zonotope(
    model: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
    next_sym: &mut usize,
) -> Vec<ZonotopeElem> {
    let mut table = Vec::new();
    propagate_zonotope_with_sism(model, lo, hi, next_sym, &mut table)
}

/// Same-architecture coupled Zonotope propagation with SISM:
/// Identical or positively-rescaled crossing ReLU neurons share the exact same noise symbol.
fn propagate_coupled_same_arch_zonotope(
    a: &DeepReLUMLP,
    b: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
) -> (Vec<ZonotopeElem>, Vec<ZonotopeElem>) {
    let mut next_sym = a.d_in;
    let mut table = Vec::new();
    let mut cur_a = input_box_to_zonotope(lo, hi);
    let mut cur_b = cur_a.clone();
    for (lay_a, lay_b) in a.layers.iter().zip(&b.layers) {
        let n_syms = next_sym;
        let mut next_a = Vec::with_capacity(lay_a.out_dim);
        let mut next_b = Vec::with_capacity(lay_b.out_dim);
        for r in 0..lay_a.out_dim {
            let base = r * lay_a.in_dim;
            let row_a = &lay_a.weight[base..base + lay_a.in_dim];
            let row_b = &lay_b.weight[base..base + lay_b.in_dim];
            let pre_a = zonotope_affine_row(row_a, lay_a.bias[r], &cur_a, n_syms);
            let pre_b = zonotope_affine_row(row_b, lay_b.bias[r], &cur_b, n_syms);

            let identical_pre = pre_a.center == pre_b.center
                && pre_a.gens == pre_b.gens
                && pre_a.err == pre_b.err;
            if lay_a.is_relu {
                if identical_pre {
                    let post = zonotope_relu_elem_sism(pre_a, &mut next_sym, &mut table);
                    next_a.push(post.clone());
                    next_b.push(post);
                } else {
                    next_a.push(zonotope_relu_elem_sism(pre_a, &mut next_sym, &mut table));
                    next_b.push(zonotope_relu_elem_sism(pre_b, &mut next_sym, &mut table));
                }
            } else {
                next_a.push(pre_a);
                next_b.push(pre_b);
            }
        }
        cur_a = next_a;
        cur_b = next_b;
    }
    (cur_a, cur_b)
}

#[derive(Debug, Clone)]
struct ZonotopeBoxEval {
    per_output_diff_ub: Vec<f64>,
    max_diff_ub: f64,
    out_a: Vec<ZonotopeElem>,
}

fn eval_differential_zonotope_box(
    a: &DeepReLUMLP,
    b: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
) -> ZonotopeBoxEval {
    let (out_a, out_b) = if same_architecture(a, b) {
        propagate_coupled_same_arch_zonotope(a, b, lo, hi)
    } else {
        let mut next_sym = a.d_in;
        let mut sism_table = Vec::new();
        let za = propagate_zonotope_with_sism(a, lo, hi, &mut next_sym, &mut sism_table);
        let zb = propagate_zonotope_with_sism(b, lo, hi, &mut next_sym, &mut sism_table);
        (za, zb)
    };
    let mut per_out = Vec::with_capacity(out_a.len());
    let mut max_ub = 0.0_f64;
    for (za, zb) in out_a.iter().zip(&out_b) {
        // Exact zero cancellation if two outputs are structurally identical
        let diff_ub = if za.center == zb.center && za.gens == zb.gens && za.err == zb.err {
            0.0
        } else {
            za.sub(zb).max_abs()
        };
        per_out.push(diff_ub);
        if diff_ub > max_ub {
            max_ub = diff_ub;
        }
    }
    ZonotopeBoxEval {
        per_output_diff_ub: per_out,
        max_diff_ub: max_ub,
        out_a,
    }
}

/// Check Margin-Certified Top-1 Equivalence on a single box using correlated Zonotope logit differences:
/// Returns `(top1_certified, class_idx, min_margin_a)`.
fn check_top1_margin_on_zonotope(
    out_a: &[ZonotopeElem],
    max_diff_ub: f64,
) -> (bool, Option<usize>, Option<f64>) {
    if out_a.len() < 2 {
        return (false, None, None);
    }
    // Pick candidate winning class from center logits
    let mut best_c = 0usize;
    let mut best_val = out_a[0].center;
    for (c, z) in out_a.iter().enumerate().skip(1) {
        if z.center > best_val {
            best_val = z.center;
            best_c = c;
        }
    }
    let mut min_margin = f64::INFINITY;
    for (c, zc) in out_a.iter().enumerate() {
        if c == best_c {
            continue;
        }
        let (margin_lo, _) = out_a[best_c].sub(zc).bounds();
        if margin_lo < min_margin {
            min_margin = margin_lo;
        }
    }
    // Theorem (VeryDiff Margin-Certified Top-1):
    // If inf_x (A(x)[c*] - A(x)[c]) > 2 * eps for all c != c*, then argmax B(x) == c* on the ENTIRE box!
    let certified = min_margin > 2.0 * max_diff_ub && min_margin > 0.0;
    (certified, if certified { Some(best_c) } else { None }, Some(min_margin))
}

// ---------------------------------------------------------------------------
// 4. Branch-and-Bound Continuous-Domain Verifier + Counterexample Search
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct BnbNode {
    lo: Vec<f64>,
    hi: Vec<f64>,
    per_output_ub: Vec<f64>,
    max_ub: f64,
    top1_ok: bool,
    top1_class: Option<usize>,
    min_margin_a: Option<f64>,
}

impl PartialEq for BnbNode {
    fn eq(&self, other: &Self) -> bool {
        self.max_ub.to_bits() == other.max_ub.to_bits()
    }
}
impl Eq for BnbNode {}
impl PartialOrd for BnbNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for BnbNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.max_ub
            .partial_cmp(&other.max_ub)
            .unwrap_or(Ordering::Equal)
    }
}

fn probe_box_counterexample(
    a: &DeepReLUMLP,
    b: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
    eps: f64,
) -> Option<CounterexampleWitness> {
    let d = lo.len();
    let mid: Vec<f64> = (0..d).map(|j| 0.5 * (lo[j] + hi[j])).collect();
    let mut candidates = vec![mid, lo.to_vec(), hi.to_vec()];
    // Also probe axis-extreme corners (capped at 2*d extra points for high-dim speed)
    for j in 0..d {
        let mut c1 = lo.to_vec();
        c1[j] = hi[j];
        let mut c2 = hi.to_vec();
        c2[j] = lo[j];
        candidates.push(c1);
        candidates.push(c2);
    }
    for x in candidates {
        let ya = a.forward_vec(&x);
        let yb = b.forward_vec(&x);
        let mut md = 0.0_f64;
        for (va, vb) in ya.iter().zip(&yb) {
            md = md.max((va - vb).abs());
        }
        if md > eps {
            return Some(CounterexampleWitness {
                x,
                output_a: ya,
                output_b: yb,
                max_abs_diff: md,
            });
        }
    }
    None
}

/// Verify continuous-domain `eps`-equivalence `sup_{x in [lo, hi]} ||A(x) - B(x)||_inf <= eps_tol`
/// using the selected sound abstract domain, with Branch-and-Bound domain splitting and concrete
/// counterexample search!
pub fn verify_differential_equivalence(
    a: &DeepReLUMLP,
    b: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
    eps_tol: f64,
    mode: DiffVerifyMode,
    max_boxes: usize,
) -> Result<DiffVerifyReport, CompilerDiagnostic> {
    validate_pair(a, b, lo, hi)?;
    let budget = max_boxes.max(1);

    let eval_box = |bx_lo: &[f64], bx_hi: &[f64]| -> Result<BnbNode, CompilerDiagnostic> {
        match mode {
            DiffVerifyMode::NaiveIndependentIbp => {
                let per = naive_independent_ibp_diff_box(a, b, bx_lo, bx_hi);
                let mx = per.iter().copied().fold(0.0_f64, f64::max);
                Ok(BnbNode {
                    lo: bx_lo.to_vec(),
                    hi: bx_hi.to_vec(),
                    per_output_ub: per,
                    max_ub: mx,
                    top1_ok: false,
                    top1_class: None,
                    min_margin_a: None,
                })
            }
            DiffVerifyMode::CoupledDiffIbp => {
                let per = coupled_diff_ibp_box(a, b, bx_lo, bx_hi)?;
                let mx = per.iter().copied().fold(0.0_f64, f64::max);
                Ok(BnbNode {
                    lo: bx_lo.to_vec(),
                    hi: bx_hi.to_vec(),
                    per_output_ub: per,
                    max_ub: mx,
                    top1_ok: false,
                    top1_class: None,
                    min_margin_a: None,
                })
            }
            DiffVerifyMode::DifferentialZonotope => {
                let ev = eval_differential_zonotope_box(a, b, bx_lo, bx_hi);
                let (top1_ok, top1_class, min_margin_a) =
                    check_top1_margin_on_zonotope(&ev.out_a, ev.max_diff_ub);
                Ok(BnbNode {
                    lo: bx_lo.to_vec(),
                    hi: bx_hi.to_vec(),
                    per_output_ub: ev.per_output_diff_ub,
                    max_ub: ev.max_diff_ub,
                    top1_ok,
                    top1_class,
                    min_margin_a,
                })
            }
        }
    };

    let root = eval_box(lo, hi)?;
    let mut boxes_evaluated = 1usize;

    // Concrete counterexample probe on root box first
    if root.max_ub > eps_tol {
        if let Some(ce) = probe_box_counterexample(a, b, lo, hi, eps_tol) {
            return Ok(DiffVerifyReport {
                mode,
                status: DiffVerifyStatus::RefutedWithCounterexample,
                domain_lo: lo.to_vec(),
                domain_hi: hi.to_vec(),
                eps_tolerance: eps_tol,
                max_diff_upper_bound: root.max_ub,
                per_output_diff_upper_bounds: root.per_output_ub,
                boxes_evaluated,
                max_boxes_budget: budget,
                counterexample: Some(ce),
                top1_equivalence_certified: false,
                certified_top1_class: None,
                min_certified_margin_a: root.min_margin_a,
            });
        }
    }

    let mut heap = BinaryHeap::new();
    heap.push(root);

    while let Some(worst) = heap.peek() {
        if worst.max_ub <= eps_tol {
            break;
        }
        if boxes_evaluated + 2 > budget {
            break;
        }
        let node = heap.pop().unwrap();
        // Split along the widest coordinate
        let mut split_dim = 0usize;
        let mut max_span = -1.0_f64;
        for j in 0..node.lo.len() {
            let span = node.hi[j] - node.lo[j];
            if span > max_span {
                max_span = span;
                split_dim = j;
            }
        }
        if max_span <= 1.0e-14 {
            heap.push(node);
            break;
        }
        let mid = 0.5 * (node.lo[split_dim] + node.hi[split_dim]);
        let lo1 = node.lo.clone();
        let mut hi1 = node.hi.clone();
        hi1[split_dim] = mid;
        let mut lo2 = node.lo;
        let hi2 = node.hi;
        lo2[split_dim] = mid;

        let child1 = eval_box(&lo1, &hi1)?;
        let child2 = eval_box(&lo2, &hi2)?;
        boxes_evaluated += 2;

        for child in [&child1, &child2] {
            if child.max_ub > eps_tol {
                if let Some(ce) = probe_box_counterexample(a, b, &child.lo, &child.hi, eps_tol) {
                    return Ok(DiffVerifyReport {
                        mode,
                        status: DiffVerifyStatus::RefutedWithCounterexample,
                        domain_lo: lo.to_vec(),
                        domain_hi: hi.to_vec(),
                        eps_tolerance: eps_tol,
                        max_diff_upper_bound: child.max_ub,
                        per_output_diff_upper_bounds: child.per_output_ub.clone(),
                        boxes_evaluated,
                        max_boxes_budget: budget,
                        counterexample: Some(ce),
                        top1_equivalence_certified: false,
                        certified_top1_class: None,
                        min_certified_margin_a: child.min_margin_a,
                    });
                }
            }
        }
        heap.push(child1);
        heap.push(child2);
    }

    let nodes: Vec<BnbNode> = heap.into_vec();
    let d_out = a.output_dim();
    let mut per_out_max = vec![0.0_f64; d_out];
    let mut global_max = 0.0_f64;
    let mut all_top1_ok = !nodes.is_empty() && d_out >= 2;
    let mut common_class: Option<usize> = None;
    let mut global_min_margin: Option<f64> = None;

    for n in &nodes {
        global_max = global_max.max(n.max_ub);
        for (o, &v) in n.per_output_ub.iter().enumerate() {
            per_out_max[o] = per_out_max[o].max(v);
        }
        if !n.top1_ok {
            all_top1_ok = false;
        } else if let Some(c) = n.top1_class {
            match common_class {
                None => common_class = Some(c),
                Some(prev) if prev != c => {
                    // Valid: different sub-boxes can have different certified classes;
                    // Top-1 equivalence still holds across EVERY sub-box!
                    common_class = None;
                }
                _ => {}
            }
        }
        if let Some(m) = n.min_margin_a {
            global_min_margin = Some(match global_min_margin {
                None => m,
                Some(prev) => prev.min(m),
            });
        }
    }

    let status = if global_max <= eps_tol {
        DiffVerifyStatus::VerifiedEquivalent
    } else {
        DiffVerifyStatus::InconclusiveWithinBudget
    };

    Ok(DiffVerifyReport {
        mode,
        status,
        domain_lo: lo.to_vec(),
        domain_hi: hi.to_vec(),
        eps_tolerance: eps_tol,
        max_diff_upper_bound: global_max,
        per_output_diff_upper_bounds: per_out_max,
        boxes_evaluated,
        max_boxes_budget: budget,
        counterexample: None,
        top1_equivalence_certified: all_top1_ok,
        certified_top1_class: if all_top1_ok { common_class } else { None },
        min_certified_margin_a: global_min_margin,
    })
}

/// Convenience wrapper for symmetric hypercube `D = [-radius, radius]^d`.
pub fn verify_differential_equivalence_hypercube(
    a: &DeepReLUMLP,
    b: &DeepReLUMLP,
    radius: f64,
    eps_tol: f64,
    mode: DiffVerifyMode,
    max_boxes: usize,
) -> Result<DiffVerifyReport, CompilerDiagnostic> {
    let lo = vec![-radius; a.d_in];
    let hi = vec![radius; a.d_in];
    verify_differential_equivalence(a, b, &lo, &hi, eps_tol, mode, max_boxes)
}
