//! Stage 4 Smooth-Activation (`Softplus`, `SiLU`, `GELU`) Error-Bounded Partial Compilation:
//!   - Matches Nerune Library's `src/nn/activation.ceru` definitions 1-to-1 (including tanh-GELU)
//!   - Sound quasi-dead certification on D_ID = [-R, R]^d using exact interior extrema z*
//!   - Exact positive-side linear-gap supremum checking interior extremum +|z*| (Phase 5b audit fix)
//!   - Sharpness-dial gamma_alloc partial compilation from real Cerune HIR -> SmoothMLP
//!   - Provable analytic ID upper bounds for both I-region leakage and E-region deviation

use serde::{Deserialize, Serialize};

use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::semantic_ir::{UnroundedMetric, dot, unrounded_metric};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SmoothActivation {
    Softplus { beta: f64 },
    SiLU,
    GELU,
}

impl SmoothActivation {
    pub fn eval(self, z: f64) -> f64 {
        match self {
            Self::Softplus { beta } => {
                let bz = beta * z;
                let lp = if bz > 35.0 {
                    bz
                } else if bz < -35.0 {
                    bz.exp()
                } else if bz >= 0.0 {
                    bz + (-bz).exp().ln_1p()
                } else {
                    bz.exp().ln_1p()
                };
                lp / beta
            }
            Self::SiLU => z * sigmoid(z),
            Self::GELU => {
                let c = 0.79788456080286535587989211986876_f64;
                let a = 0.044715_f64;
                let u = c * (z + a * z * z * z);
                0.5 * z * (1.0 + u.tanh())
            }
        }
    }

    /// Negative-lobe global minimum location `z* < 0` for non-monotonic activations,
    /// or `None` for strictly monotone Softplus.
    pub fn neg_lobe_z_star(self) -> Option<f64> {
        match self {
            Self::Softplus { .. } => None,
            Self::SiLU => Some(-1.2784645427610738),
            // Exact stationary point of tanh-GELU: d/dz [0.5*z*(1 + tanh(c*(z + 0.044715*z^3)))] = 0
            // (Fixed from erf-GELU -0.7517915241485562 during TorchLean formal audit)
            Self::GELU => Some(-0.75246142121225545),
        }
    }

    /// Exact supremum of `|phi(z)|` on closed interval `[lo, hi]` (accounting for `z*` if inside).
    pub fn sup_abs_on_interval(self, lo: f64, hi: f64) -> f64 {
        let mut best = self.eval(lo).abs().max(self.eval(hi).abs());
        if let Some(zs) = self.neg_lobe_z_star() {
            if lo <= zs && zs <= hi {
                best = best.max(self.eval(zs).abs());
            }
        }
        best
    }

    /// Exact supremum of `|phi(z)|` on the negative ray `(-inf, upper]` with `upper <= 0`.
    pub fn sup_abs_on_neg_ray(self, upper: f64) -> f64 {
        let mut best = self.eval(upper).abs();
        if let Some(zs) = self.neg_lobe_z_star() {
            if zs <= upper {
                best = best.max(self.eval(zs).abs());
            }
        }
        best
    }

    /// Exact supremum of `|phi(z) - z|` on `[lo, hi]` with `0 <= lo <= hi`.
    /// For SiLU and tanh-GELU, `|phi(z) - z| = |phi(-z)|` has an interior extremum at `+|z*|`.
    pub fn sup_linear_gap_on_pos_interval(self, lo: f64, hi: f64) -> f64 {
        let mut best = (self.eval(lo) - lo).abs().max((self.eval(hi) - hi).abs());
        if let Some(zs) = self.neg_lobe_z_star() {
            let pos_zs = -zs;
            if lo <= pos_zs && pos_zs <= hi {
                best = best.max((self.eval(pos_zs) - pos_zs).abs());
            }
        }
        best
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmoothMLP {
    pub d_in: usize,
    pub hidden_dim: usize,
    pub activation: SmoothActivation,
    /// Row-major `[hidden_dim * d_in]`
    pub w1: Vec<f64>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: f64,
}

impl SmoothMLP {
    pub fn forward_one(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.d_in);
        let mut out = self.b2;
        for r in 0..self.hidden_dim {
            let base = r * self.d_in;
            let mut z = self.b1[r];
            for c in 0..self.d_in {
                z += self.w1[base + c] * x[c];
            }
            out += self.w2[r] * self.activation.eval(z);
        }
        out
    }

    pub fn l1_preact_interval(&self, unit: usize, radius: f64) -> (f64, f64) {
        let base = unit * self.d_in;
        let l1: f64 = (0..self.d_in).map(|c| self.w1[base + c].abs()).sum();
        let rad = l1 * radius;
        (self.b1[unit] - rad, self.b1[unit] + rad)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmoothPatchCert {
    pub unit_index: usize,
    pub activation: SmoothActivation,
    pub cert_radius: f64,
    pub margin_eps: f64,
    pub gamma_alloc: f64,
    pub gamma_crit: f64,
    pub old_unit_sup_contrib_id: f64,
    pub new_unit_i_tail_bound_id: f64,
    pub analytic_total_i_bound_id: f64,
    pub analytic_total_e_bound_id: f64,
}

/// Analytically patch a smooth MLP unit with sharpness dial `gamma_alloc` to realize
/// `+ slope * ReLU(normal . x + offset)` while certifying exact analytic ID error upper bounds
/// on both the invariant region `I` and edit region `E`.
pub fn apply_smooth_quasi_dead_patch(
    model: &SmoothMLP,
    unit_index: usize,
    normal: &[f64],
    offset: f64,
    slope: f64,
    gamma_alloc: f64,
    margin_eps: f64,
    cert_radius: f64,
) -> Result<(SmoothMLP, SmoothPatchCert), CompilerDiagnostic> {
    if unit_index >= model.hidden_dim || gamma_alloc <= 0.0 || margin_eps <= 0.0 {
        return Err(CompilerDiagnostic::new(
            FailureCategory::LoweringFailure,
            "smooth_quasi_dead_patch",
            "Invalid unit_index, gamma_alloc, or margin_eps",
            None,
            None,
        ));
    }

    let (z_lo, z_hi) = model.l1_preact_interval(unit_index, cert_radius);
    let old_sup = model.w2[unit_index].abs() * model.activation.sup_abs_on_interval(z_lo, z_hi);

    let gamma_crit = model
        .activation
        .neg_lobe_z_star()
        .map(|zs| zs.abs() / margin_eps)
        .unwrap_or(0.0);

    // On I = {x in D_ID : n.x + c <= -margin_eps}, preact z <= -gamma * margin_eps
    let new_i_tail =
        (slope.abs() / gamma_alloc) * model.activation.sup_abs_on_neg_ray(-gamma_alloc * margin_eps);
    let total_i_bound = old_sup + new_i_tail;

    // On E = {x in D_ID : n.x + c >= +margin_eps}, preact z in [gamma*margin_eps, gamma*z_max_id]
    let l1_n: f64 = normal.iter().map(|v| v.abs()).sum();
    let z_max_id = (l1_n * cert_radius + offset).max(margin_eps);
    let new_e_gap = (slope.abs() / gamma_alloc)
        * model
            .activation
            .sup_linear_gap_on_pos_interval(gamma_alloc * margin_eps, gamma_alloc * z_max_id);
    let total_e_bound = old_sup + new_e_gap;

    let mut patched = model.clone();
    let base = unit_index * model.d_in;
    for c in 0..model.d_in {
        patched.w1[base + c] = gamma_alloc * normal[c];
    }
    patched.b1[unit_index] = gamma_alloc * offset;
    patched.w2[unit_index] = slope / gamma_alloc;

    let cert = SmoothPatchCert {
        unit_index,
        activation: model.activation,
        cert_radius,
        margin_eps,
        gamma_alloc,
        gamma_crit,
        old_unit_sup_contrib_id: old_sup,
        new_unit_i_tail_bound_id: new_i_tail,
        analytic_total_i_bound_id: total_i_bound,
        analytic_total_e_bound_id: total_e_bound,
    };
    Ok((patched, cert))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmoothHingeEibReport {
    pub domain_label: String,
    pub n_e: usize,
    pub n_i: usize,
    pub n_b: usize,
    pub mae_e: UnroundedMetric,
    pub max_e: UnroundedMetric,
    pub mae_i: UnroundedMetric,
    pub max_i: UnroundedMetric,
    pub passed: bool,
}

pub fn evaluate_smooth_hinge_eib(
    domain_label: impl Into<String>,
    orig: &SmoothMLP,
    patched: &SmoothMLP,
    normal: &[f64],
    offset: f64,
    slope: f64,
    points: &[Vec<f64>],
    margin_eps: f64,
    tol: f64,
) -> SmoothHingeEibReport {
    let mut n_e = 0usize;
    let mut n_i = 0usize;
    let mut n_b = 0usize;
    let mut sum_e = 0.0_f64;
    let mut max_e = 0.0_f64;
    let mut sum_i = 0.0_f64;
    let mut max_i = 0.0_f64;

    for x in points {
        let z = dot(normal, x) + offset;
        if z.abs() < margin_eps {
            n_b += 1;
            continue;
        }
        let y0 = orig.forward_one(x);
        let y1 = patched.forward_one(x);
        if z > 0.0 {
            n_e += 1;
            let err = (y1 - (y0 + slope * z)).abs();
            sum_e += err;
            max_e = max_e.max(err);
        } else {
            n_i += 1;
            let err = (y1 - y0).abs();
            sum_i += err;
            max_i = max_i.max(err);
        }
    }

    let mae_e = if n_e > 0 { sum_e / (n_e as f64) } else { f64::INFINITY };
    let mae_i = if n_i > 0 { sum_i / (n_i as f64) } else { f64::INFINITY };
    let passed = n_e > 0 && n_i > 0 && mae_e <= tol && mae_i <= tol;
    SmoothHingeEibReport {
        domain_label: domain_label.into(),
        n_e,
        n_i,
        n_b,
        mae_e: unrounded_metric(mae_e, tol),
        max_e: unrounded_metric(max_e, tol),
        mae_i: unrounded_metric(mae_i, tol),
        max_i: unrounded_metric(max_i, tol),
        passed,
    }
}
