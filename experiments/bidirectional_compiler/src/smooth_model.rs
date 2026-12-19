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

    /// Exact first derivative `phi'(z)`.
    pub fn deriv(self, z: f64) -> f64 {
        match self {
            Self::Softplus { beta } => sigmoid(beta * z),
            Self::SiLU => {
                let s = sigmoid(z);
                s * (1.0 + z * (1.0 - s))
            }
            Self::GELU => {
                let c = 0.79788456080286535587989211986876_f64;
                let a = 0.044715_f64;
                let u = c * (z + a * z * z * z);
                let t = u.tanh();
                let sech2 = 1.0 - t * t;
                let du = c * (1.0 + 3.0 * a * z * z);
                0.5 * (1.0 + t) + 0.5 * z * sech2 * du
            }
        }
    }

    /// Exact inflection points `z` where `phi''(z) = 0` (extrema of `phi'(z)`).
    /// - Softplus is strictly convex everywhere (no inflection points).
    /// - SiLU has exactly two inflection points: `+-2.399357280515467`.
    /// - tanh-GELU has exactly two inflection points: `+-1.4185040087908285`.
    pub fn inflection_points(self) -> &'static [f64] {
        static EMPTY: [f64; 0] = [];
        static SILU_INF: [f64; 2] = [-2.399357280515467, 2.399357280515467];
        static GELU_INF: [f64; 2] = [-1.4185040087908285, 1.4185040087908285];
        match self {
            Self::Softplus { .. } => &EMPTY,
            Self::SiLU => &SILU_INF,
            Self::GELU => &GELU_INF,
        }
    }

    /// Sound closed-interval enclosure `[y_lo, y_hi]` of `phi([lo, hi])`, accounting for
    /// non-monotonic negative lobes (`z*`) plus conservative binary64 outward slack.
    pub fn eval_interval(self, lo: f64, hi: f64) -> (f64, f64) {
        let a = lo.min(hi);
        let b = lo.max(hi);
        let fa = self.eval(a);
        let fb = self.eval(b);
        let mut y_lo = fa.min(fb);
        let mut y_hi = fa.max(fb);
        if let Some(zs) = self.neg_lobe_z_star() {
            if a <= zs && zs <= b {
                let fz = self.eval(zs);
                y_lo = y_lo.min(fz);
                y_hi = y_hi.max(fz);
            }
        }
        let slack = 1e-13 * (1.0 + y_lo.abs().max(y_hi.abs()));
        (y_lo - slack, y_hi + slack)
    }

    /// Sound closed-interval enclosure `[s_lo, s_hi]` of `phi'([lo, hi])`, accounting for
    /// inflection points `+-z_inf` where `|phi'(z)|` exceeds 1 or dips below 0.
    pub fn deriv_interval(self, lo: f64, hi: f64) -> (f64, f64) {
        let a = lo.min(hi);
        let b = lo.max(hi);
        let da = self.deriv(a);
        let db = self.deriv(b);
        let mut s_lo = da.min(db);
        let mut s_hi = da.max(db);
        for &zi in self.inflection_points() {
            if a <= zi && zi <= b {
                let di = self.deriv(zi);
                s_lo = s_lo.min(di);
                s_hi = s_hi.max(di);
            }
        }
        let slack = 1e-13 * (1.0 + s_lo.abs().max(s_hi.abs()));
        (s_lo - slack, s_hi + slack)
    }

    /// Sound first-order chord relaxation `(lambda, offset, radius)` such that:
    ///   `forall z in [lo, hi], |phi(z) - (lambda * z + offset)| <= radius`.
    /// Exploits the exact monotonicity of `phi'(z)` on each sub-interval separated by
    /// `inflection_points()` to locate every critical point of `r(z) = phi(z) - lambda * z`
    /// via bisection, then adds conservative binary64 outward slack.
    pub fn chord_relaxation(self, lo: f64, hi: f64) -> (f64, f64, f64) {
        let a = lo.min(hi);
        let b = lo.max(hi);
        if (b - a).abs() <= 1e-15 {
            let lam = self.deriv(a);
            let off = self.eval(a) - lam * a;
            let slack = 1e-13 * (1.0 + off.abs() + (lam * a).abs());
            return (lam, off, slack);
        }
        let fa = self.eval(a);
        let fb = self.eval(b);
        let lam = (fb - fa) / (b - a);

        // Partition [a, b] at any inflection points so phi'(z) - lam is strictly monotone on each piece.
        let mut knots = Vec::with_capacity(4);
        knots.push(a);
        for &zi in self.inflection_points() {
            if a < zi && zi < b {
                knots.push(zi);
            }
        }
        knots.push(b);

        let mut r_min = (fa - lam * a).min(fb - lam * b);
        let mut r_max = (fa - lam * a).max(fb - lam * b);

        for w in knots.windows(2) {
            let p = w[0];
            let q = w[1];
            let rp = self.eval(p) - lam * p;
            let rq = self.eval(q) - lam * q;
            r_min = r_min.min(rp).min(rq);
            r_max = r_max.max(rp).max(rq);

            let gp = self.deriv(p) - lam;
            let gq = self.deriv(q) - lam;
            if (gp <= 0.0 && gq >= 0.0) || (gp >= 0.0 && gq <= 0.0) {
                let mut bl = p;
                let mut bh = q;
                let gl_neg = gp < 0.0;
                for _ in 0..64 {
                    let mid = 0.5 * (bl + bh);
                    let gm = self.deriv(mid) - lam;
                    if (gm < 0.0) == gl_neg {
                        bl = mid;
                    } else {
                        bh = mid;
                    }
                }
                let zc = 0.5 * (bl + bh);
                let rc = self.eval(zc) - lam * zc;
                r_min = r_min.min(rc);
                r_max = r_max.max(rc);
            }
        }

        let offset = 0.5 * (r_min + r_max);
        let (s_lo, s_hi) = self.deriv_interval(a, b);
        let l_max = s_lo.abs().max(s_hi.abs()).max(lam.abs());
        let slack = 1e-12 * (1.0 + offset.abs() + (b - a) * l_max);
        let radius = 0.5 * (r_max - r_min) + slack;
        (lam, offset, radius)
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

// ---------------------------------------------------------------------------
// Multi-Layer Multi-Output Smooth MLP & Read-Only SwiGLU Residual Overlay
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmoothLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `[out_dim * in_dim]`.
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
    /// `None` for linear readout layer; `Some(act)` for smooth hidden layer.
    pub activation: Option<SmoothActivation>,
}

/// Arbitrary-depth (`L >= 1`), multi-output (`m >= 1`) Smooth MLP (`Softplus` / `SiLU` / `GELU`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepSmoothMLP {
    pub d_in: usize,
    pub layers: Vec<SmoothLayer>,
}

impl DeepSmoothMLP {
    pub fn output_dim(&self) -> usize {
        self.layers.last().map(|l| l.out_dim).unwrap_or(0)
    }

    pub fn from_smooth_mlp(m: &SmoothMLP) -> Self {
        Self {
            d_in: m.d_in,
            layers: vec![
                SmoothLayer {
                    in_dim: m.d_in,
                    out_dim: m.hidden_dim,
                    weight: m.w1.clone(),
                    bias: m.b1.clone(),
                    activation: Some(m.activation),
                },
                SmoothLayer {
                    in_dim: m.hidden_dim,
                    out_dim: 1,
                    weight: m.w2.clone(),
                    bias: vec![m.b2],
                    activation: None,
                },
            ],
        }
    }

    /// Deterministic bias-first left-fold forward pass (matching Quantelia / Nerune schedule).
    pub fn forward_vec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.d_in);
        let mut cur = x.to_vec();
        for lay in &self.layers {
            assert_eq!(cur.len(), lay.in_dim);
            let mut next = vec![0.0_f64; lay.out_dim];
            for r in 0..lay.out_dim {
                let base = r * lay.in_dim;
                let mut acc = lay.bias[r];
                for c in 0..lay.in_dim {
                    acc += lay.weight[base + c] * cur[c];
                }
                next[r] = match lay.activation {
                    Some(act) => act.eval(acc),
                    None => acc,
                };
            }
            cur = next;
        }
        cur
    }
}

/// Base Transformer SwiGLU FFN block (Qwen2.5 / SmolLM2 / Llama architecture):
///   `y_base(x) = x + W_down @ (SiLU(W_gate @ x + b_gate) * (W_up @ x + b_up))`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwiGLUFfn {
    pub d_model: usize,
    pub d_ff: usize,
    /// Row-major `[d_ff * d_model]`.
    pub w_gate: Vec<f64>,
    pub b_gate: Vec<f64>,
    /// Row-major `[d_ff * d_model]`.
    pub w_up: Vec<f64>,
    pub b_up: Vec<f64>,
    /// Row-major `[d_model * d_ff]`.
    pub w_down: Vec<f64>,
}

impl SwiGLUFfn {
    pub fn forward_vec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.d_model);
        let mut h = vec![0.0_f64; self.d_ff];
        for j in 0..self.d_ff {
            let base = j * self.d_model;
            let mut g = self.b_gate[j];
            let mut u = self.b_up[j];
            for c in 0..self.d_model {
                g += self.w_gate[base + c] * x[c];
                u += self.w_up[base + c] * x[c];
            }
            h[j] = SmoothActivation::SiLU.eval(g) * u;
        }
        let mut out = x.to_vec();
        for r in 0..self.d_model {
            let base = r * self.d_ff;
            let mut acc = out[r];
            for j in 0..self.d_ff {
                acc += self.w_down[base + j] * h[j];
            }
            out[r] = acc;
        }
        out
    }
}

/// Single Read-Only added SwiGLU slot appended in parallel to a frozen base FFN:
///   `delta_j(x) = w_down * (SiLU(w_gate . x + b_gate) * (w_up . x + b_up))`.
/// When `b_gate == 0.0`, the gate is a bias-free homogeneous gate (scale-invariant sign under norm spikes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwiGLUSlot {
    pub w_gate: Vec<f64>,
    pub b_gate: f64,
    pub w_up: Vec<f64>,
    pub b_up: f64,
    pub w_down: Vec<f64>,
}

/// Read-Only SwiGLU Residual Overlay leaving `base` weights 100% immutable:
///   `y_overlay(x) = y_base(x) + sum_j w_down_j * (SiLU(g_j(x)) * u_j(x))`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadOnlySwiGLUOverlay {
    pub base: SwiGLUFfn,
    pub added_slots: Vec<SwiGLUSlot>,
}

impl ReadOnlySwiGLUOverlay {
    pub fn is_bias_free_homogeneous(&self) -> bool {
        self.added_slots.iter().all(|s| s.b_gate == 0.0)
    }

    pub fn added_delta_vec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.base.d_model);
        let mut delta = vec![0.0_f64; self.base.d_model];
        for slot in &self.added_slots {
            let mut g = slot.b_gate;
            let mut u = slot.b_up;
            for c in 0..self.base.d_model {
                g += slot.w_gate[c] * x[c];
                u += slot.w_up[c] * x[c];
            }
            let act = SmoothActivation::SiLU.eval(g) * u;
            for r in 0..self.base.d_model {
                delta[r] += slot.w_down[r] * act;
            }
        }
        delta
    }

    pub fn forward_vec(&self, x: &[f64]) -> Vec<f64> {
        let mut y = self.base.forward_vec(x);
        let d = self.added_delta_vec(x);
        for r in 0..y.len() {
            y[r] += d[r];
        }
        y
    }
}
