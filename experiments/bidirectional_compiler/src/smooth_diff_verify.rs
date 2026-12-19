//! Continuous-Domain Differential Verification for Smooth Activations (`Softplus`, `SiLU`,
//! `tanh-GELU`) and Read-Only `SwiGLU` Residual Overlays.
//!
//! Extends Nerune's ReLU-only differential verifier (`diff_verify.rs`) to the non-monotone
//! smooth activations used by GPT-2 (`tanh-GELU`), Pythia (`GELU`), SmolLM2 (`SwiGLU`), and
//! Qwen2.5-0.5B/1.5B/3B/7B (`SwiGLU`):
//!   1. `NaiveIndependentIbp`        -- baseline demonstrating wrapping explosion on smooth/SwiGLU models
//!   2. `CoupledSmoothDiffIbp`       -- MVT-based coupled differential IBP using exact derivative intervals
//!                                      `[s_lo, s_hi] = phi'([min(l_a, l_b), max(u_a, u_b)])` (accounting
//!                                      for inflection points `+-z_inf` where `phi' > 1` or `phi' < 0`!)
//!   3. `CenteredSmoothDiffZonotope` -- shared input symbols + MVT centered-slope second-order
//!                                      differential coupling:
//!                                        `phi(z_b) = phi_hat(z_a) + lam_mid*(z_b - z_a) +- 0.5*(s_u-s_l)*|z_b-z_a|`
//!                                      plus Branch-and-Bound domain splitting & VeryDiff Top-1 margin cert.
//!   4. `verify_readonly_swiglu_overlay_box` -- exploits exact Read-Only base cancellation
//!                                      (`y_overlay(x) - y_base(x) = Delta_added(x)`) + bilinear interval
//!                                      enclosure of `SiLU(g) * u` + norm-spike invariance auditing.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use serde::{Deserialize, Serialize};

use crate::deep_model::t8_row_f64_safety_margin;
use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::diff_verify::{CounterexampleWitness, DiffVerifyStatus};
use crate::smooth_model::{DeepSmoothMLP, ReadOnlySwiGLUOverlay, SmoothActivation, SwiGLUFfn};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmoothDiffVerifyMode {
    NaiveIndependentIbp,
    CoupledSmoothDiffIbp,
    CenteredSmoothDiffZonotope,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmoothDiffVerifyReport {
    pub mode: SmoothDiffVerifyMode,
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwiGLUOverlayVerifyReport {
    pub status: DiffVerifyStatus,
    pub domain_lo: Vec<f64>,
    pub domain_hi: Vec<f64>,
    pub eps_tolerance: f64,
    pub is_bias_free_homogeneous: bool,
    pub naive_independent_ibp_ub: f64,
    pub cancelled_diff_ub: f64,
    pub tightness_gain_vs_naive: f64,
    pub per_output_diff_ubs: Vec<f64>,
    pub boxes_evaluated: usize,
    pub max_boxes_budget: usize,
    pub counterexample: Option<CounterexampleWitness>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormSpikeInvarianceReport {
    pub kappa_min: f64,
    pub kappa_max: f64,
    pub is_bias_free_homogeneous: bool,
    pub base_box_delta_ub: f64,
    pub spiked_box_delta_ub: f64,
    pub max_gate_upper_base: f64,
    pub max_gate_upper_spiked: f64,
    pub gate_stayed_nonpositive_under_spike: bool,
}

// ---------------------------------------------------------------------------
// 1. Interval Arithmetic & Validation Helpers
// ---------------------------------------------------------------------------

fn validate_box(d_in: usize, lo: &[f64], hi: &[f64]) -> Result<(), CompilerDiagnostic> {
    if lo.len() != d_in || hi.len() != d_in {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "smooth_diff_verify",
            format!("Domain box dim ({}, {}) != d_in {}", lo.len(), hi.len(), d_in),
            None,
            None,
        ));
    }
    for j in 0..d_in {
        if !lo[j].is_finite() || !hi[j].is_finite() || lo[j] > hi[j] {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "smooth_diff_verify",
                format!("Invalid box bounds at dim {j}: [{}, {}]", lo[j], hi[j]),
                None,
                None,
            ));
        }
    }
    Ok(())
}

fn validate_smooth_pair(
    a: &DeepSmoothMLP,
    b: &DeepSmoothMLP,
    lo: &[f64],
    hi: &[f64],
) -> Result<(), CompilerDiagnostic> {
    if a.d_in != b.d_in || a.output_dim() != b.output_dim() {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "smooth_diff_verify",
            format!(
                "Incompatible smooth model I/O shapes: A=({}->{}) vs B=({}->{})",
                a.d_in,
                a.output_dim(),
                b.d_in,
                b.output_dim()
            ),
            None,
            None,
        ));
    }
    validate_box(a.d_in, lo, hi)
}

fn same_smooth_architecture(a: &DeepSmoothMLP, b: &DeepSmoothMLP) -> bool {
    if a.d_in != b.d_in || a.layers.len() != b.layers.len() {
        return false;
    }
    a.layers.iter().zip(&b.layers).all(|(la, lb)| {
        la.in_dim == lb.in_dim && la.out_dim == lb.out_dim && la.activation == lb.activation
    })
}

/// Sound interval multiplication `[a_lo, a_hi] * [b_lo, b_hi]` with binary64 outward slack.
#[inline]
pub fn interval_mul_sound(a_lo: f64, a_hi: f64, b_lo: f64, b_hi: f64) -> (f64, f64) {
    let p1 = a_lo * b_lo;
    let p2 = a_lo * b_hi;
    let p3 = a_hi * b_lo;
    let p4 = a_hi * b_hi;
    let lo = p1.min(p2).min(p3).min(p4);
    let hi = p1.max(p2).max(p3).max(p4);
    let slack = 4.0 * f64::EPSILON * lo.abs().max(hi.abs());
    (lo - slack, hi + slack)
}

fn affine_row_ibp_t8(row: &[f64], bias: f64, cur_lo: &[f64], cur_hi: &[f64]) -> (f64, f64) {
    let mut l_acc = bias;
    let mut u_acc = bias;
    for c in 0..row.len() {
        let w = row[c];
        if w >= 0.0 {
            l_acc += w * cur_lo[c];
            u_acc += w * cur_hi[c];
        } else {
            l_acc += w * cur_hi[c];
            u_acc += w * cur_lo[c];
        }
    }
    let delta = t8_row_f64_safety_margin(row, bias, cur_lo, cur_hi);
    (l_acc - delta, u_acc + delta)
}

/// Outward-rounded single-network IBP over `[lo, hi]` for `DeepSmoothMLP`.
pub fn smooth_ibp_output_bounds_t8(
    model: &DeepSmoothMLP,
    lo: &[f64],
    hi: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut cur_lo = lo.to_vec();
    let mut cur_hi = hi.to_vec();
    for lay in &model.layers {
        let mut next_lo = vec![0.0_f64; lay.out_dim];
        let mut next_hi = vec![0.0_f64; lay.out_dim];
        for r in 0..lay.out_dim {
            let base = r * lay.in_dim;
            let row = &lay.weight[base..base + lay.in_dim];
            let (l_safe, u_safe) = affine_row_ibp_t8(row, lay.bias[r], &cur_lo, &cur_hi);
            match lay.activation {
                Some(act) => {
                    let (yl, yh) = act.eval_interval(l_safe, u_safe);
                    next_lo[r] = yl;
                    next_hi[r] = yh;
                }
                None => {
                    next_lo[r] = l_safe;
                    next_hi[r] = u_safe;
                }
            }
        }
        cur_lo = next_lo;
        cur_hi = next_hi;
    }
    (cur_lo, cur_hi)
}

// ---------------------------------------------------------------------------
// 2. Mode 1 & Mode 2: Naive IBP vs MVT Coupled Smooth Differential IBP
// ---------------------------------------------------------------------------

pub fn naive_smooth_ibp_diff_box(
    a: &DeepSmoothMLP,
    b: &DeepSmoothMLP,
    lo: &[f64],
    hi: &[f64],
) -> (Vec<f64>, (Vec<f64>, Vec<f64>)) {
    let (lo_a, hi_a) = smooth_ibp_output_bounds_t8(a, lo, hi);
    let (lo_b, hi_b) = smooth_ibp_output_bounds_t8(b, lo, hi);
    let mut ubs = Vec::with_capacity(lo_a.len());
    for i in 0..lo_a.len() {
        let d_lo = lo_a[i] - hi_b[i];
        let d_hi = hi_a[i] - lo_b[i];
        ubs.push(d_lo.abs().max(d_hi.abs()));
    }
    (ubs, (lo_a, hi_a))
}

/// Sound coupled smooth difference across `phi(z_a) - phi(z_b)` via Mean Value Theorem:
///   `phi(z_a) - phi(z_b) = phi'(xi) * (z_a - z_b)` for some `xi in [min(l_a, l_b), max(u_a, u_b)]`.
/// Intersects the MVT product `[s_lo, s_hi] * [d_lo, d_hi]` with the independent hull
/// `[y_a_lo - y_b_hi, y_a_hi - y_b_lo]`.
pub fn coupled_smooth_act_diff_interval(
    act: SmoothActivation,
    la: f64,
    ua: f64,
    lb: f64,
    ub: f64,
    dl: f64,
    du: f64,
) -> ((f64, f64), (f64, f64), (f64, f64)) {
    let (ya_l, ya_u) = act.eval_interval(la, ua);
    let (yb_l, yb_u) = act.eval_interval(lb, ub);
    let hull_l = ya_l - yb_u;
    let hull_u = ya_u - yb_l;

    // Exact shortcut: zero difference interval => identically zero output difference.
    if dl == 0.0 && du == 0.0 {
        return ((ya_l, ya_u), (yb_l, yb_u), (0.0, 0.0));
    }

    let z_min = la.min(lb);
    let z_max = ua.max(ub);
    let (s_lo, s_hi) = act.deriv_interval(z_min, z_max);
    let (mvt_l, mvt_u) = interval_mul_sound(s_lo, s_hi, dl, du);

    let out_dl = mvt_l.max(hull_l);
    let out_du = mvt_u.min(hull_u);
    let (final_dl, final_du) = if out_dl <= out_du {
        (out_dl, out_du)
    } else {
        (mvt_l, mvt_u)
    };
    ((ya_l, ya_u), (yb_l, yb_u), (final_dl, final_du))
}

/// Mode 2: Coupled Smooth Differential IBP (same-architecture MVT difference propagation).
/// Exact identity: `W_a a_a + b_a - (W_b a_b + b_b) = W_a (a_a - a_b) + (W_a - W_b) a_b + (b_a - b_b)`.
pub fn coupled_smooth_diff_ibp_box(
    a: &DeepSmoothMLP,
    b: &DeepSmoothMLP,
    lo: &[f64],
    hi: &[f64],
) -> Result<(Vec<f64>, (Vec<f64>, Vec<f64>)), CompilerDiagnostic> {
    if !same_smooth_architecture(a, b) {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "smooth_diff_verify",
            "CoupledSmoothDiffIbp requires identical layer architecture; use CenteredSmoothDiffZonotope for cross-architecture comparison",
            None,
            None,
        ));
    }
    let mut a_lo = lo.to_vec();
    let mut a_hi = hi.to_vec();
    let mut b_lo = lo.to_vec();
    let mut b_hi = hi.to_vec();
    let mut d_lo = vec![0.0_f64; lo.len()];
    let mut d_hi = vec![0.0_f64; lo.len()];

    for (la, lb) in a.layers.iter().zip(&b.layers) {
        let mut na_lo = vec![0.0_f64; la.out_dim];
        let mut na_hi = vec![0.0_f64; la.out_dim];
        let mut nb_lo = vec![0.0_f64; lb.out_dim];
        let mut nb_hi = vec![0.0_f64; lb.out_dim];
        let mut nd_lo = vec![0.0_f64; la.out_dim];
        let mut nd_hi = vec![0.0_f64; la.out_dim];

        for r in 0..la.out_dim {
            let base = r * la.in_dim;
            let row_a = &la.weight[base..base + la.in_dim];
            let row_b = &lb.weight[base..base + lb.in_dim];
            let (za_l, za_u) = affine_row_ibp_t8(row_a, la.bias[r], &a_lo, &a_hi);
            let (zb_l, zb_u) = affine_row_ibp_t8(row_b, lb.bias[r], &b_lo, &b_hi);

            let db = la.bias[r] - lb.bias[r];
            let mut dw = Vec::with_capacity(la.in_dim);
            let mut dl_acc = db;
            let mut du_acc = db;
            let mut exact_zero_row = db == 0.0;
            for c in 0..la.in_dim {
                let wa = row_a[c];
                let dwc = wa - row_b[c];
                dw.push(dwc);
                if dwc != 0.0 || d_lo[c] != 0.0 || d_hi[c] != 0.0 {
                    exact_zero_row = false;
                }
                if wa >= 0.0 {
                    dl_acc += wa * d_lo[c];
                    du_acc += wa * d_hi[c];
                } else {
                    dl_acc += wa * d_hi[c];
                    du_acc += wa * d_lo[c];
                }
                if dwc >= 0.0 {
                    dl_acc += dwc * b_lo[c];
                    du_acc += dwc * b_hi[c];
                } else {
                    dl_acc += dwc * b_hi[c];
                    du_acc += dwc * b_lo[c];
                }
            }
            let (zd_l, zd_u) = if exact_zero_row {
                (0.0, 0.0)
            } else {
                let d_margin = t8_row_f64_safety_margin(row_a, db, &d_lo, &d_hi)
                    + t8_row_f64_safety_margin(&dw, 0.0, &b_lo, &b_hi);
                (dl_acc - d_margin, du_acc + d_margin)
            };

            match la.activation {
                Some(act) => {
                    let ((ya_l, ya_u), (yb_l, yb_u), (yd_l, yd_u)) =
                        coupled_smooth_act_diff_interval(act, za_l, za_u, zb_l, zb_u, zd_l, zd_u);
                    na_lo[r] = ya_l;
                    na_hi[r] = ya_u;
                    nb_lo[r] = yb_l;
                    nb_hi[r] = yb_u;
                    nd_lo[r] = yd_l;
                    nd_hi[r] = yd_u;
                }
                None => {
                    na_lo[r] = za_l;
                    na_hi[r] = za_u;
                    nb_lo[r] = zb_l;
                    nb_hi[r] = zb_u;
                    nd_lo[r] = zd_l;
                    nd_hi[r] = zd_u;
                }
            }
        }
        a_lo = na_lo;
        a_hi = na_hi;
        b_lo = nb_lo;
        b_hi = nb_hi;
        d_lo = nd_lo;
        d_hi = nd_hi;
    }

    let ubs: Vec<f64> = (0..d_lo.len())
        .map(|i| d_lo[i].abs().max(d_hi[i].abs()))
        .collect();
    Ok((ubs, (a_lo, a_hi)))
}

// ---------------------------------------------------------------------------
// 3. Mode 3: Centered-Slope Smooth Differential Zonotope (Second-Order Tight!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
struct SmoothZonoElem {
    center: f64,
    gens: Vec<f64>,
    err: f64,
}

impl SmoothZonoElem {
    fn from_interval(lo: f64, hi: f64, sym_idx: usize, total_syms: usize) -> Self {
        let mut gens = vec![0.0; total_syms];
        let center = 0.5 * (lo + hi);
        gens[sym_idx] = 0.5 * (hi - lo);
        Self {
            center,
            gens,
            err: 0.0,
        }
    }

    fn radius(&self) -> f64 {
        let gsum: f64 = self.gens.iter().map(|g| g.abs()).sum();
        gsum + self.err
    }

    fn bounds(&self) -> (f64, f64) {
        let rad = self.radius();
        let pad = (self.gens.len() + 2) as f64 * f64::EPSILON * (self.center.abs() + rad);
        (self.center - rad - pad, self.center + rad + pad)
    }

    fn diff(&self, other: &Self) -> Self {
        let n = self.gens.len().max(other.gens.len());
        let mut gens = vec![0.0; n];
        for i in 0..n {
            let ga = self.gens.get(i).copied().unwrap_or(0.0);
            let gb = other.gens.get(i).copied().unwrap_or(0.0);
            gens[i] = ga - gb;
        }
        Self {
            center: self.center - other.center,
            gens,
            err: self.err + other.err,
        }
    }

    fn scale_and_shift(&self, slope: f64, offset: f64, extra_err: f64) -> Self {
        let gens = self.gens.iter().map(|g| slope * g).collect();
        Self {
            center: slope * self.center + offset,
            gens,
            err: slope.abs() * self.err + extra_err,
        }
    }

    fn add_scaled(&self, delta: &Self, slope: f64, extra_err: f64) -> Self {
        let n = self.gens.len().max(delta.gens.len());
        let mut gens = vec![0.0; n];
        for i in 0..n {
            let ga = self.gens.get(i).copied().unwrap_or(0.0);
            let gd = delta.gens.get(i).copied().unwrap_or(0.0);
            gens[i] = ga + slope * gd;
        }
        Self {
            center: self.center + slope * delta.center,
            gens,
            err: self.err + slope.abs() * delta.err + extra_err,
        }
    }

    fn affine_row(row: &[f64], bias: f64, inputs: &[Self], n_syms: usize) -> Self {
        let mut center = bias;
        let mut gens = vec![0.0; n_syms];
        let mut err = 0.0;
        let mut abs_sum_c = bias.abs();
        for (c, &w) in row.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let inp = &inputs[c];
            center += w * inp.center;
            abs_sum_c += (w * inp.center).abs();
            err += w.abs() * inp.err;
            for (k, &g) in inp.gens.iter().enumerate() {
                if g != 0.0 {
                    gens[k] += w * g;
                }
            }
        }
        let gsum: f64 = gens.iter().map(|g| g.abs()).sum();
        let f64_pad = (row.len() + 2) as f64 * f64::EPSILON * (abs_sum_c + gsum + err);
        Self {
            center,
            gens,
            err: err + f64_pad,
        }
    }
}

fn eval_smooth_zono_single(
    model: &DeepSmoothMLP,
    lo: &[f64],
    hi: &[f64],
    n_syms: &mut usize,
) -> Vec<SmoothZonoElem> {
    let mut cur: Vec<SmoothZonoElem> = (0..lo.len())
        .map(|j| SmoothZonoElem::from_interval(lo[j], hi[j], j, *n_syms))
        .collect();
    for lay in &model.layers {
        let mut next = Vec::with_capacity(lay.out_dim);
        for r in 0..lay.out_dim {
            let base = r * lay.in_dim;
            let row = &lay.weight[base..base + lay.in_dim];
            let z = SmoothZonoElem::affine_row(row, lay.bias[r], &cur, *n_syms);
            let out_elem = match lay.activation {
                Some(act) => {
                    let (zl, zu) = z.bounds();
                    let (lam, off, rad) = act.chord_relaxation(zl, zu);
                    let mut y = z.scale_and_shift(lam, off, 0.0);
                    let sym_id = *n_syms;
                    *n_syms += 1;
                    y.gens.resize(*n_syms, 0.0);
                    y.gens[sym_id] = rad;
                    y
                }
                None => z,
            };
            next.push(out_elem);
        }
        cur = next;
    }
    cur
}

/// Evaluates `A` and `B` jointly on `[lo, hi]` using Centered-Slope MVT Differential Zonotope:
///   - When `A` and `B` share architecture, each neuron pair `(z_A, z_B)` couples via:
///       `y_A = chord(z_A) + rad_A * eta_k`
///       `y_B = y_A + lam_mid * (z_B - z_A) +- 0.5 * (s_u - s_l) * |z_B - z_A|_max`
///     so the shared chord-error symbol `eta_k` cancels **100% identically** and the residual is
///     strictly second-order (`O((s_u - s_l) * |dz|)`)!
///   - When architectures differ, falls back to shared input symbols with exact chord zonotopes.
fn eval_centered_smooth_diff_zonotope_box(
    a: &DeepSmoothMLP,
    b: &DeepSmoothMLP,
    lo: &[f64],
    hi: &[f64],
) -> (Vec<f64>, Vec<SmoothZonoElem>) {
    let mut n_syms = lo.len();
    if !same_smooth_architecture(a, b) {
        let out_a = eval_smooth_zono_single(a, lo, hi, &mut n_syms);
        let out_b = eval_smooth_zono_single(b, lo, hi, &mut n_syms);
        let ubs = out_a
            .iter()
            .zip(&out_b)
            .map(|(ea, eb)| {
                let d = ea.diff(eb);
                let (dl, du) = d.bounds();
                dl.abs().max(du.abs())
            })
            .collect();
        return (ubs, out_a);
    }

    let mut cur_a: Vec<SmoothZonoElem> = (0..lo.len())
        .map(|j| SmoothZonoElem::from_interval(lo[j], hi[j], j, n_syms))
        .collect();
    let mut cur_b = cur_a.clone();

    for (la, lb) in a.layers.iter().zip(&b.layers) {
        let mut next_a = Vec::with_capacity(la.out_dim);
        let mut next_b = Vec::with_capacity(lb.out_dim);
        for r in 0..la.out_dim {
            let base = r * la.in_dim;
            let row_a = &la.weight[base..base + la.in_dim];
            let row_b = &lb.weight[base..base + lb.in_dim];
            let inputs_identical = la.bias[r] == lb.bias[r]
                && row_a == row_b
                && (0..la.in_dim).all(|c| row_a[c] == 0.0 || cur_a[c] == cur_b[c]);
            let za = SmoothZonoElem::affine_row(row_a, la.bias[r], &cur_a, n_syms);
            let zb = if inputs_identical {
                za.clone()
            } else {
                SmoothZonoElem::affine_row(row_b, lb.bias[r], &cur_b, n_syms)
            };

            let (ya, yb) = match la.activation {
                Some(act) => {
                    let (za_l, za_u) = za.bounds();
                    // Reference zonotope for A with fresh approximation symbol eta_k
                    let (lam_a, off_a, rad_a) = act.chord_relaxation(za_l, za_u);
                    let mut ya_z = za.scale_and_shift(lam_a, off_a, 0.0);
                    let sym_id = n_syms;
                    n_syms += 1;
                    ya_z.gens.resize(n_syms, 0.0);
                    ya_z.gens[sym_id] = rad_a;

                    // Exact MVT centered-slope coupling (Lean 4 Theorem T93):
                    //   phi(z_b) = phi(z_a) + lam_mid * (z_b - z_a) +- 0.5*(s_u - s_l) * |z_b - z_a|
                    let yb_z = if inputs_identical {
                        ya_z.clone()
                    } else {
                        let (zb_l, zb_u) = zb.bounds();
                        let dz = zb.diff(&za);
                        let (dz_l, dz_u) = dz.bounds();
                        let dz_max = dz_l.abs().max(dz_u.abs());
                        let (s_lo, s_hi) = act.deriv_interval(za_l.min(zb_l), za_u.max(zb_u));
                        let lam_mid = 0.5 * (s_lo + s_hi);
                        let half_w = 0.5 * (s_hi - s_lo);
                        let second_order_err = half_w * dz_max;
                        ya_z.add_scaled(&dz, lam_mid, second_order_err)
                    };
                    (ya_z, yb_z)
                }
                None => (za, zb),
            };
            next_a.push(ya);
            next_b.push(yb);
        }
        cur_a = next_a;
        cur_b = next_b;
    }

    let ubs: Vec<f64> = cur_a
        .iter()
        .zip(&cur_b)
        .map(|(ea, eb)| {
            let exact_same = ea.center == eb.center
                && ea.err == eb.err
                && ea.gens == eb.gens;
            if exact_same {
                0.0
            } else {
                let d = ea.diff(eb);
                let (dl, du) = d.bounds();
                dl.abs().max(du.abs())
            }
        })
        .collect();
    (ubs, cur_a)
}

// ---------------------------------------------------------------------------
// 4. Branch-and-Bound Continuous-Domain Smooth Differential Verifier + Top-1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SmoothBnbBox {
    lo: Vec<f64>,
    hi: Vec<f64>,
    ub: f64,
    per_out_ub: Vec<f64>,
}

impl PartialEq for SmoothBnbBox {
    fn eq(&self, other: &Self) -> bool {
        self.ub == other.ub
    }
}
impl Eq for SmoothBnbBox {}
impl PartialOrd for SmoothBnbBox {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.ub.partial_cmp(&other.ub)
    }
}
impl Ord for SmoothBnbBox {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

fn probe_smooth_counterexample(
    a: &DeepSmoothMLP,
    b: &DeepSmoothMLP,
    lo: &[f64],
    hi: &[f64],
    eps: f64,
) -> Option<CounterexampleWitness> {
    let d = lo.len();
    let mid: Vec<f64> = (0..d).map(|j| 0.5 * (lo[j] + hi[j])).collect();
    let mut cands = vec![mid, lo.to_vec(), hi.to_vec()];
    for j in 0..d {
        let mut c1 = lo.to_vec();
        c1[j] = hi[j];
        cands.push(c1);
        let mut c2 = hi.to_vec();
        c2[j] = lo[j];
        cands.push(c2);
    }
    for x in cands {
        let ya = a.forward_vec(&x);
        let yb = b.forward_vec(&x);
        let max_d = ya
            .iter()
            .zip(&yb)
            .map(|(va, vb)| (va - vb).abs())
            .fold(0.0_f64, f64::max);
        if max_d > eps {
            return Some(CounterexampleWitness {
                x,
                output_a: ya,
                output_b: yb,
                max_abs_diff: max_d,
            });
        }
    }
    None
}

fn check_smooth_top1_margin_zonotope(
    out_a: &[SmoothZonoElem],
    eps_ub: f64,
) -> (bool, Option<usize>, Option<f64>) {
    let m = out_a.len();
    if m < 2 {
        return (false, None, None);
    }
    let mut best_cls = 0usize;
    let mut best_c = f64::NEG_INFINITY;
    for (c, elem) in out_a.iter().enumerate() {
        if elem.center > best_c {
            best_c = elem.center;
            best_cls = c;
        }
    }
    let mut min_margin = f64::INFINITY;
    for c in 0..m {
        if c == best_cls {
            continue;
        }
        let gap = out_a[best_cls].diff(&out_a[c]);
        let (gap_lo, _) = gap.bounds();
        min_margin = min_margin.min(gap_lo);
    }
    let certified = min_margin > 2.0 * eps_ub;
    (certified, if certified { Some(best_cls) } else { None }, Some(min_margin))
}

fn check_smooth_top1_margin_ibp(
    lo_a: &[f64],
    hi_a: &[f64],
    eps_ub: f64,
) -> (bool, Option<usize>, Option<f64>) {
    let m = lo_a.len();
    if m < 2 {
        return (false, None, None);
    }
    let mut best_cls = 0usize;
    let mut best_mid = f64::NEG_INFINITY;
    for c in 0..m {
        let mid = 0.5 * (lo_a[c] + hi_a[c]);
        if mid > best_mid {
            best_mid = mid;
            best_cls = c;
        }
    }
    let mut min_margin = f64::INFINITY;
    for c in 0..m {
        if c == best_cls {
            continue;
        }
        min_margin = min_margin.min(lo_a[best_cls] - hi_a[c]);
    }
    let certified = min_margin > 2.0 * eps_ub;
    (certified, if certified { Some(best_cls) } else { None }, Some(min_margin))
}

/// Verifies `forall x in [lo, hi], ||A(x) - B(x)||_inf <= eps_tolerance` for arbitrary-depth,
/// multi-output smooth MLPs (`Softplus`, `SiLU`, `tanh-GELU`).
pub fn verify_smooth_differential_equivalence_box(
    a: &DeepSmoothMLP,
    b: &DeepSmoothMLP,
    lo: &[f64],
    hi: &[f64],
    eps_tolerance: f64,
    mode: SmoothDiffVerifyMode,
    max_boxes_budget: usize,
) -> Result<SmoothDiffVerifyReport, CompilerDiagnostic> {
    validate_smooth_pair(a, b, lo, hi)?;
    let budget = max_boxes_budget.max(1);
    let out_dim = a.output_dim();

    let eval_one_box = |blo: &[f64], bhi: &[f64]| -> Result<(Vec<f64>, bool, Option<usize>, Option<f64>), CompilerDiagnostic> {
        match mode {
            SmoothDiffVerifyMode::NaiveIndependentIbp => {
                let (ubs, (la, ha)) = naive_smooth_ibp_diff_box(a, b, blo, bhi);
                let mx = ubs.iter().copied().fold(0.0_f64, f64::max);
                let (t1, cls, marg) = check_smooth_top1_margin_ibp(&la, &ha, mx);
                Ok((ubs, t1, cls, marg))
            }
            SmoothDiffVerifyMode::CoupledSmoothDiffIbp => {
                let (ubs, (la, ha)) = coupled_smooth_diff_ibp_box(a, b, blo, bhi)?;
                let mx = ubs.iter().copied().fold(0.0_f64, f64::max);
                let (t1, cls, marg) = check_smooth_top1_margin_ibp(&la, &ha, mx);
                Ok((ubs, t1, cls, marg))
            }
            SmoothDiffVerifyMode::CenteredSmoothDiffZonotope => {
                let (ubs, out_a) = eval_centered_smooth_diff_zonotope_box(a, b, blo, bhi);
                let mx = ubs.iter().copied().fold(0.0_f64, f64::max);
                let (t1, cls, marg) = check_smooth_top1_margin_zonotope(&out_a, mx);
                Ok((ubs, t1, cls, marg))
            }
        }
    };

    if let Some(ce) = probe_smooth_counterexample(a, b, lo, hi, eps_tolerance) {
        let (ubs, _, _, marg) = eval_one_box(lo, hi)?;
        let mx = ubs.iter().copied().fold(0.0_f64, f64::max);
        return Ok(SmoothDiffVerifyReport {
            mode,
            status: DiffVerifyStatus::RefutedWithCounterexample,
            domain_lo: lo.to_vec(),
            domain_hi: hi.to_vec(),
            eps_tolerance,
            max_diff_upper_bound: mx,
            per_output_diff_upper_bounds: ubs,
            boxes_evaluated: 1,
            max_boxes_budget: budget,
            counterexample: Some(ce),
            top1_equivalence_certified: false,
            certified_top1_class: None,
            min_certified_margin_a: marg,
        });
    }

    let (init_ubs, init_t1, init_cls, init_marg) = eval_one_box(lo, hi)?;
    let init_mx = init_ubs.iter().copied().fold(0.0_f64, f64::max);
    if init_mx <= eps_tolerance || budget == 1 {
        let status = if init_mx <= eps_tolerance {
            DiffVerifyStatus::VerifiedEquivalent
        } else {
            DiffVerifyStatus::InconclusiveWithinBudget
        };
        return Ok(SmoothDiffVerifyReport {
            mode,
            status,
            domain_lo: lo.to_vec(),
            domain_hi: hi.to_vec(),
            eps_tolerance,
            max_diff_upper_bound: init_mx,
            per_output_diff_upper_bounds: init_ubs,
            boxes_evaluated: 1,
            max_boxes_budget: budget,
            counterexample: None,
            top1_equivalence_certified: init_t1,
            certified_top1_class: init_cls,
            min_certified_margin_a: init_marg,
        });
    }

    let mut heap = BinaryHeap::new();
    heap.push(SmoothBnbBox {
        lo: lo.to_vec(),
        hi: hi.to_vec(),
        ub: init_mx,
        per_out_ub: init_ubs,
    });
    let mut boxes_evaluated = 1usize;
    let mut verified_per_out = vec![0.0_f64; out_dim];

    while let Some(top) = heap.peek() {
        if top.ub <= eps_tolerance || boxes_evaluated + 2 > budget {
            break;
        }
        let cur = heap.pop().unwrap();
        let mut split_dim = 0usize;
        let mut best_w = -1.0_f64;
        for j in 0..a.d_in {
            let w = cur.hi[j] - cur.lo[j];
            if w > best_w {
                best_w = w;
                split_dim = j;
            }
        }
        if best_w <= 1e-14 {
            heap.push(cur);
            break;
        }
        let mid = 0.5 * (cur.lo[split_dim] + cur.hi[split_dim]);
        let lo1 = cur.lo.clone();
        let mut hi1 = cur.hi.clone();
        hi1[split_dim] = mid;
        let mut lo2 = cur.lo.clone();
        let hi2 = cur.hi.clone();
        lo2[split_dim] = mid;

        for (clo, chi) in [(lo1, hi1), (lo2, hi2)] {
            boxes_evaluated += 1;
            if let Some(ce) = probe_smooth_counterexample(a, b, &clo, &chi, eps_tolerance) {
                return Ok(SmoothDiffVerifyReport {
                    mode,
                    status: DiffVerifyStatus::RefutedWithCounterexample,
                    domain_lo: lo.to_vec(),
                    domain_hi: hi.to_vec(),
                    eps_tolerance,
                    max_diff_upper_bound: cur.ub.max(ce.max_abs_diff),
                    per_output_diff_upper_bounds: cur.per_out_ub,
                    boxes_evaluated,
                    max_boxes_budget: budget,
                    counterexample: Some(ce),
                    top1_equivalence_certified: false,
                    certified_top1_class: None,
                    min_certified_margin_a: init_marg,
                });
            }
            let (cubs, _, _, _) = eval_one_box(&clo, &chi)?;
            let cmx = cubs.iter().copied().fold(0.0_f64, f64::max);
            if cmx <= eps_tolerance {
                for i in 0..out_dim {
                    verified_per_out[i] = verified_per_out[i].max(cubs[i]);
                }
            } else {
                heap.push(SmoothBnbBox {
                    lo: clo,
                    hi: chi,
                    ub: cmx,
                    per_out_ub: cubs,
                });
            }
        }
    }

    let mut global_per_out = verified_per_out;
    let mut all_verified = true;
    for rem in heap.into_iter() {
        if rem.ub > eps_tolerance {
            all_verified = false;
        }
        for i in 0..out_dim {
            global_per_out[i] = global_per_out[i].max(rem.per_out_ub[i]);
        }
    }
    let global_max = global_per_out.iter().copied().fold(0.0_f64, f64::max);
    let (_, _, _, final_marg) = eval_one_box(lo, hi)?;
    let (top1_cert, top1_cls) = if let Some(m) = final_marg {
        if m > 2.0 * global_max {
            (true, init_cls)
        } else {
            (false, None)
        }
    } else {
        (false, None)
    };
    Ok(SmoothDiffVerifyReport {
        mode,
        status: if all_verified {
            DiffVerifyStatus::VerifiedEquivalent
        } else {
            DiffVerifyStatus::InconclusiveWithinBudget
        },
        domain_lo: lo.to_vec(),
        domain_hi: hi.to_vec(),
        eps_tolerance,
        max_diff_upper_bound: global_max,
        per_output_diff_upper_bounds: global_per_out,
        boxes_evaluated,
        max_boxes_budget: budget,
        counterexample: None,
        top1_equivalence_certified: top1_cert,
        certified_top1_class: top1_cls,
        min_certified_margin_a: final_marg,
    })
}

// ---------------------------------------------------------------------------
// 5. Read-Only SwiGLU Residual Overlay Differential Verification (Qwen/Llama)
// ---------------------------------------------------------------------------

/// Single-network IBP over `[lo, hi]` for a SwiGLU FFN block (used to demonstrate naive IBP wrapping).
pub fn swiglu_ffn_ibp_bounds_t8(
    ffn: &SwiGLUFfn,
    lo: &[f64],
    hi: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut h_lo = vec![0.0_f64; ffn.d_ff];
    let mut h_hi = vec![0.0_f64; ffn.d_ff];
    for j in 0..ffn.d_ff {
        let base = j * ffn.d_model;
        let (gl, gu) = affine_row_ibp_t8(&ffn.w_gate[base..base + ffn.d_model], ffn.b_gate[j], lo, hi);
        let (ul, uu) = affine_row_ibp_t8(&ffn.w_up[base..base + ffn.d_model], ffn.b_up[j], lo, hi);
        let (al, au) = SmoothActivation::SiLU.eval_interval(gl, gu);
        let (pl, pu) = interval_mul_sound(al, au, ul, uu);
        h_lo[j] = pl;
        h_hi[j] = pu;
    }
    let mut out_lo = vec![0.0_f64; ffn.d_model];
    let mut out_hi = vec![0.0_f64; ffn.d_model];
    for r in 0..ffn.d_model {
        let base = r * ffn.d_ff;
        let (dl, du) = affine_row_ibp_t8(&ffn.w_down[base..base + ffn.d_ff], 0.0, &h_lo, &h_hi);
        out_lo[r] = lo[r] + dl;
        out_hi[r] = hi[r] + du;
    }
    (out_lo, out_hi)
}

/// Exact Read-Only SwiGLU overlay delta enclosure `[d_lo, d_hi]` for
///   `y_overlay(x) - y_base(x) = sum_j w_down_j * (SiLU(g_j(x)) * u_j(x))`
/// over `[lo, hi]`, cancelling the entire frozen `base` FFN with 0.0 wrapping error (Lean 4 T94).
pub fn swiglu_overlay_added_delta_bounds_t8(
    overlay: &ReadOnlySwiGLUOverlay,
    lo: &[f64],
    hi: &[f64],
) -> (Vec<f64>, Vec<f64>, f64) {
    let d = overlay.base.d_model;
    let mut d_lo = vec![0.0_f64; d];
    let mut d_hi = vec![0.0_f64; d];
    let mut max_gate_hi = f64::NEG_INFINITY;

    for slot in &overlay.added_slots {
        let (gl, gu) = affine_row_ibp_t8(&slot.w_gate, slot.b_gate, lo, hi);
        max_gate_hi = max_gate_hi.max(gu);
        let (ul, uu) = affine_row_ibp_t8(&slot.w_up, slot.b_up, lo, hi);
        let (al, au) = SmoothActivation::SiLU.eval_interval(gl, gu);
        let (pl, pu) = interval_mul_sound(al, au, ul, uu);
        for r in 0..d {
            let wd = slot.w_down[r];
            let (tl, tu) = interval_mul_sound(wd, wd, pl, pu);
            d_lo[r] += tl;
            d_hi[r] += tu;
        }
    }
    if overlay.added_slots.is_empty() {
        max_gate_hi = f64::NEG_INFINITY;
    }
    (d_lo, d_hi, max_gate_hi)
}

fn probe_swiglu_counterexample(
    overlay: &ReadOnlySwiGLUOverlay,
    lo: &[f64],
    hi: &[f64],
    eps: f64,
) -> Option<CounterexampleWitness> {
    let d = lo.len();
    let mid: Vec<f64> = (0..d).map(|j| 0.5 * (lo[j] + hi[j])).collect();
    let mut cands = vec![mid, lo.to_vec(), hi.to_vec()];
    for j in 0..d {
        let mut c1 = lo.to_vec();
        c1[j] = hi[j];
        cands.push(c1);
        let mut c2 = hi.to_vec();
        c2[j] = lo[j];
        cands.push(c2);
    }
    for x in cands {
        let delta = overlay.added_delta_vec(&x);
        let max_d = delta.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_d > eps {
            let yb = overlay.base.forward_vec(&x);
            let yo = overlay.forward_vec(&x);
            return Some(CounterexampleWitness {
                x,
                output_a: yo,
                output_b: yb,
                max_abs_diff: max_d,
            });
        }
    }
    None
}

/// Continuously verifies a Read-Only `SwiGLU` Residual Overlay over `[lo, hi]`, comparing
/// Naive Independent IBP (base FFN wrapping explosion) against Exact Read-Only Base Cancellation
/// + Branch-and-Bound over the added SwiGLU slots.
pub fn verify_readonly_swiglu_overlay_box(
    overlay: &ReadOnlySwiGLUOverlay,
    lo: &[f64],
    hi: &[f64],
    eps_tolerance: f64,
    max_boxes_budget: usize,
) -> Result<SwiGLUOverlayVerifyReport, CompilerDiagnostic> {
    let d = overlay.base.d_model;
    validate_box(d, lo, hi)?;
    let budget = max_boxes_budget.max(1);

    // 1. Naive independent IBP baseline: encloses base + overlay separately
    let (base_lo, base_hi) = swiglu_ffn_ibp_bounds_t8(&overlay.base, lo, hi);
    let (add_lo0, add_hi0, _) = swiglu_overlay_added_delta_bounds_t8(overlay, lo, hi);
    let mut naive_ub = 0.0_f64;
    for r in 0..d {
        let ov_lo = base_lo[r] + add_lo0[r];
        let ov_hi = base_hi[r] + add_hi0[r];
        let diff_lo = ov_lo - base_hi[r];
        let diff_hi = ov_hi - base_lo[r];
        naive_ub = naive_ub.max(diff_lo.abs().max(diff_hi.abs()));
    }

    // 2. Cancelled Read-Only Differential Verification + BnB
    let eval_cancelled = |blo: &[f64], bhi: &[f64]| -> Vec<f64> {
        let (dl, du, _) = swiglu_overlay_added_delta_bounds_t8(overlay, blo, bhi);
        (0..d).map(|r| dl[r].abs().max(du[r].abs())).collect()
    };

    if let Some(ce) = probe_swiglu_counterexample(overlay, lo, hi, eps_tolerance) {
        let ubs = eval_cancelled(lo, hi);
        let mx = ubs.iter().copied().fold(0.0_f64, f64::max);
        return Ok(SwiGLUOverlayVerifyReport {
            status: DiffVerifyStatus::RefutedWithCounterexample,
            domain_lo: lo.to_vec(),
            domain_hi: hi.to_vec(),
            eps_tolerance,
            is_bias_free_homogeneous: overlay.is_bias_free_homogeneous(),
            naive_independent_ibp_ub: naive_ub,
            cancelled_diff_ub: mx,
            tightness_gain_vs_naive: if mx > 0.0 { naive_ub / mx } else { f64::INFINITY },
            per_output_diff_ubs: ubs,
            boxes_evaluated: 1,
            max_boxes_budget: budget,
            counterexample: Some(ce),
        });
    }

    let init_ubs = eval_cancelled(lo, hi);
    let init_mx = init_ubs.iter().copied().fold(0.0_f64, f64::max);
    if init_mx <= eps_tolerance || budget == 1 {
        let status = if init_mx <= eps_tolerance {
            DiffVerifyStatus::VerifiedEquivalent
        } else {
            DiffVerifyStatus::InconclusiveWithinBudget
        };
        return Ok(SwiGLUOverlayVerifyReport {
            status,
            domain_lo: lo.to_vec(),
            domain_hi: hi.to_vec(),
            eps_tolerance,
            is_bias_free_homogeneous: overlay.is_bias_free_homogeneous(),
            naive_independent_ibp_ub: naive_ub,
            cancelled_diff_ub: init_mx,
            tightness_gain_vs_naive: if init_mx > 0.0 { naive_ub / init_mx } else { f64::INFINITY },
            per_output_diff_ubs: init_ubs,
            boxes_evaluated: 1,
            max_boxes_budget: budget,
            counterexample: None,
        });
    }

    let mut heap = BinaryHeap::new();
    heap.push(SmoothBnbBox {
        lo: lo.to_vec(),
        hi: hi.to_vec(),
        ub: init_mx,
        per_out_ub: init_ubs,
    });
    let mut boxes_evaluated = 1usize;
    let mut verified_per_out = vec![0.0_f64; d];

    while let Some(top) = heap.peek() {
        if top.ub <= eps_tolerance || boxes_evaluated + 2 > budget {
            break;
        }
        let cur = heap.pop().unwrap();
        let mut split_dim = 0usize;
        let mut best_w = -1.0_f64;
        for j in 0..d {
            let w = cur.hi[j] - cur.lo[j];
            if w > best_w {
                best_w = w;
                split_dim = j;
            }
        }
        if best_w <= 1e-14 {
            heap.push(cur);
            break;
        }
        let mid = 0.5 * (cur.lo[split_dim] + cur.hi[split_dim]);
        let lo1 = cur.lo.clone();
        let mut hi1 = cur.hi.clone();
        hi1[split_dim] = mid;
        let mut lo2 = cur.lo.clone();
        let hi2 = cur.hi.clone();
        lo2[split_dim] = mid;

        for (clo, chi) in [(lo1, hi1), (lo2, hi2)] {
            boxes_evaluated += 1;
            if let Some(ce) = probe_swiglu_counterexample(overlay, &clo, &chi, eps_tolerance) {
                return Ok(SwiGLUOverlayVerifyReport {
                    status: DiffVerifyStatus::RefutedWithCounterexample,
                    domain_lo: lo.to_vec(),
                    domain_hi: hi.to_vec(),
                    eps_tolerance,
                    is_bias_free_homogeneous: overlay.is_bias_free_homogeneous(),
                    naive_independent_ibp_ub: naive_ub,
                    cancelled_diff_ub: cur.ub.max(ce.max_abs_diff),
                    tightness_gain_vs_naive: if cur.ub > 0.0 {
                        naive_ub / cur.ub
                    } else {
                        f64::INFINITY
                    },
                    per_output_diff_ubs: cur.per_out_ub,
                    boxes_evaluated,
                    max_boxes_budget: budget,
                    counterexample: Some(ce),
                });
            }
            let cubs = eval_cancelled(&clo, &chi);
            let cmx = cubs.iter().copied().fold(0.0_f64, f64::max);
            if cmx <= eps_tolerance {
                for i in 0..d {
                    verified_per_out[i] = verified_per_out[i].max(cubs[i]);
                }
            } else {
                heap.push(SmoothBnbBox {
                    lo: clo,
                    hi: chi,
                    ub: cmx,
                    per_out_ub: cubs,
                });
            }
        }
    }

    let mut global_per_out = verified_per_out;
    let mut all_verified = true;
    for rem in heap.into_iter() {
        if rem.ub > eps_tolerance {
            all_verified = false;
        }
        for i in 0..d {
            global_per_out[i] = global_per_out[i].max(rem.per_out_ub[i]);
        }
    }
    let global_max = global_per_out.iter().copied().fold(0.0_f64, f64::max);
    Ok(SwiGLUOverlayVerifyReport {
        status: if all_verified {
            DiffVerifyStatus::VerifiedEquivalent
        } else {
            DiffVerifyStatus::InconclusiveWithinBudget
        },
        domain_lo: lo.to_vec(),
        domain_hi: hi.to_vec(),
        eps_tolerance,
        is_bias_free_homogeneous: overlay.is_bias_free_homogeneous(),
        naive_independent_ibp_ub: naive_ub,
        cancelled_diff_ub: global_max,
        tightness_gain_vs_naive: if global_max > 0.0 {
            naive_ub / global_max
        } else {
            f64::INFINITY
        },
        per_output_diff_ubs: global_per_out,
        boxes_evaluated,
        max_boxes_budget: budget,
        counterexample: None,
    })
}

/// Audits whether a Read-Only SwiGLU overlay's gate remains non-positive under an arbitrary
/// positive norm spike `kappa in [kappa_min, kappa_max]` (e.g., `kappa = 3.0` BOS/sink norm spike
/// discovered in SmolLM2-135M during Nerune's 5-model audit).
pub fn audit_swiglu_norm_spike_invariance(
    overlay: &ReadOnlySwiGLUOverlay,
    lo: &[f64],
    hi: &[f64],
    kappa_min: f64,
    kappa_max: f64,
) -> Result<NormSpikeInvarianceReport, CompilerDiagnostic> {
    validate_box(overlay.base.d_model, lo, hi)?;
    let (dl_base, du_base, g_base) = swiglu_overlay_added_delta_bounds_t8(overlay, lo, hi);
    let base_ub = dl_base
        .iter()
        .zip(&du_base)
        .map(|(l, u)| l.abs().max(u.abs()))
        .fold(0.0_f64, f64::max);

    // Enclose {kappa * x : kappa in [kappa_min, kappa_max], x in [lo, hi]}
    let mut sp_lo = vec![0.0_f64; lo.len()];
    let mut sp_hi = vec![0.0_f64; hi.len()];
    for j in 0..lo.len() {
        let (sl, su) = interval_mul_sound(kappa_min, kappa_max, lo[j], hi[j]);
        sp_lo[j] = sl;
        sp_hi[j] = su;
    }
    let (dl_sp, du_sp, g_sp) = swiglu_overlay_added_delta_bounds_t8(overlay, &sp_lo, &sp_hi);
    let sp_ub = dl_sp
        .iter()
        .zip(&du_sp)
        .map(|(l, u)| l.abs().max(u.abs()))
        .fold(0.0_f64, f64::max);

    Ok(NormSpikeInvarianceReport {
        kappa_min,
        kappa_max,
        is_bias_free_homogeneous: overlay.is_bias_free_homogeneous(),
        base_box_delta_ub: base_ub,
        spiked_box_delta_ub: sp_ub,
        max_gate_upper_base: g_base,
        max_gate_upper_spiked: g_sp,
        gate_stayed_nonpositive_under_spike: g_sp <= 0.0,
    })
}
