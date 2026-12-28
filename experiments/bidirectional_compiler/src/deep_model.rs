//! Stage 3 Multi-Layer (`DeepReLUMLP`) Support:
//!   1. Arbitrary-depth `DeepReLUMLP` matching Nerune Library's `MLPModel` layout 1-to-1
//!   2. Sound multi-layer Interval Bound Propagation (IBP) certifying isolated
//!      Reserved Deep Dead-Channel Chains across arbitrary depth L on D = [-R, R]^d
//!   3. Analytic deep dead-channel chain partial compilation (exact ReLU idempotence,
//!      0 new parameters, strictly zero I-region leakage on ID & OOD)
//!   4. Analytic 2-hidden-layer nested-ReLU HIR -> `DeepReLUMLP` lowering

use std::collections::HashMap;

use cerune_lang::ir::{
    BinaryOp, BindingId, Expr, ExprKind, FunctionDefinition, FunctionId, Program, ReturnType,
    StatementKind, Type, UnaryOp,
};
use serde::{Deserialize, Serialize};

use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::semantic_ir::{UnroundedMetric, dot, l2_norm, unrounded_metric};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepDenseLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `[out_dim * in_dim]`
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
    pub is_relu: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepReLUMLP {
    pub d_in: usize,
    /// `[hidden_0 (ReLU), ..., hidden_{L-1} (ReLU), readout (Identity)]`
    pub layers: Vec<DeepDenseLayer>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepWeightDiff {
    pub same_shape: bool,
    pub changed_param_count: usize,
    pub total_param_count: usize,
    pub max_abs_diff: f64,
}

impl DeepReLUMLP {
    pub fn hidden_depth(&self) -> usize {
        self.layers.len().saturating_sub(1)
    }

    pub fn output_dim(&self) -> usize {
        self.layers.last().map(|l| l.out_dim).unwrap_or(0)
    }

    pub fn total_params(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.weight.len() + l.bias.len())
            .sum()
    }

    /// Evaluate the full output vector (supports arbitrary `output_dim >= 1`)
    /// using deterministic `bias_first_left_fold` matching Quantelia & NEIR v2.
    pub fn forward_vec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.d_in);
        let mut cur = x.to_vec();
        for layer in &self.layers {
            let mut next = vec![0.0_f64; layer.out_dim];
            for r in 0..layer.out_dim {
                let base = r * layer.in_dim;
                let mut acc = layer.bias[r];
                for c in 0..layer.in_dim {
                    acc += layer.weight[base + c] * cur[c];
                }
                next[r] = if layer.is_relu && acc < 0.0 { 0.0 } else { acc };
            }
            cur = next;
        }
        cur
    }

    pub fn forward_one(&self, x: &[f64]) -> f64 {
        self.forward_vec(x)[0]
    }

    pub fn diff_against(&self, other: &Self) -> DeepWeightDiff {
        if self.d_in != other.d_in || self.layers.len() != other.layers.len() {
            return DeepWeightDiff {
                same_shape: false,
                changed_param_count: 0,
                total_param_count: self.total_params(),
                max_abs_diff: f64::NAN,
            };
        }
        let mut changed = 0usize;
        let mut max_d = 0.0_f64;
        for (a, b) in self.layers.iter().zip(&other.layers) {
            if a.in_dim != b.in_dim || a.out_dim != b.out_dim || a.is_relu != b.is_relu {
                return DeepWeightDiff {
                    same_shape: false,
                    changed_param_count: 0,
                    total_param_count: self.total_params(),
                    max_abs_diff: f64::NAN,
                };
            }
            for (&va, &vb) in a.weight.iter().zip(&b.weight) {
                let d = (vb - va).abs();
                if d > 0.0 {
                    changed += 1;
                }
                max_d = max_d.max(d);
            }
            for (&va, &vb) in a.bias.iter().zip(&b.bias) {
                let d = (vb - va).abs();
                if d > 0.0 {
                    changed += 1;
                }
                max_d = max_d.max(d);
            }
        }
        DeepWeightDiff {
            same_shape: true,
            changed_param_count: changed,
            total_param_count: self.total_params(),
            max_abs_diff: max_d,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepDeadChainCert {
    pub radius: f64,
    pub chain: Vec<usize>,
    pub preact_upper_bounds: Vec<f64>,
    pub column_isolated: bool,
    pub certified: bool,
}

/// Sound multi-layer Interval Bound Propagation (IBP) over `D = [-radius, radius]^d`
/// certifying whether `chain = [d_0, ..., d_{L-1}]` is mathematically dead AND strictly
/// column-isolated from every other unit in downstream layers and readout.
pub fn certify_deep_dead_chain(
    model: &DeepReLUMLP,
    chain: &[usize],
    radius: f64,
) -> DeepDeadChainCert {
    let n_hidden = model.hidden_depth();
    if chain.len() != n_hidden || n_hidden == 0 {
        return DeepDeadChainCert {
            radius,
            chain: chain.to_vec(),
            preact_upper_bounds: Vec::new(),
            column_isolated: false,
            certified: false,
        };
    }

    let mut lo = vec![-radius; model.d_in];
    let mut hi = vec![radius; model.d_in];
    let mut ubs = Vec::with_capacity(n_hidden);
    let mut all_dead = true;
    let mut isolated = true;

    for l in 0..n_hidden {
        let lay = &model.layers[l];
        let d_l = chain[l];
        if d_l >= lay.out_dim || !lay.is_relu {
            return DeepDeadChainCert {
                radius,
                chain: chain.to_vec(),
                preact_upper_bounds: ubs,
                column_isolated: false,
                certified: false,
            };
        }
        let mut next_lo = vec![0.0_f64; lay.out_dim];
        let mut next_hi = vec![0.0_f64; lay.out_dim];
        for r in 0..lay.out_dim {
            let base = r * lay.in_dim;
            let mut l_acc = lay.bias[r];
            let mut u_acc = lay.bias[r];
            for c in 0..lay.in_dim {
                let w = lay.weight[base + c];
                if w >= 0.0 {
                    l_acc += w * lo[c];
                    u_acc += w * hi[c];
                } else {
                    l_acc += w * hi[c];
                    u_acc += w * lo[c];
                }
            }
            next_lo[r] = l_acc.max(0.0);
            next_hi[r] = u_acc.max(0.0);
            if r == d_l {
                ubs.push(u_acc);
                if u_acc > 0.0 {
                    all_dead = false;
                }
            }
        }
        if l > 0 {
            let prev_d = chain[l - 1];
            for r in 0..lay.out_dim {
                if r != d_l && lay.weight[r * lay.in_dim + prev_d] != 0.0 {
                    isolated = false;
                }
            }
        }
        lo = next_lo;
        hi = next_hi;
    }

    let readout = &model.layers[n_hidden];
    let last_d = chain[n_hidden - 1];
    for r in 0..readout.out_dim {
        if readout.weight[r * readout.in_dim + last_d] != 0.0 {
            isolated = false;
        }
    }

    DeepDeadChainCert {
        radius,
        chain: chain.to_vec(),
        preact_upper_bounds: ubs,
        column_isolated: isolated,
        certified: all_dead && isolated,
    }
}

/// Conservative Theorem T8 IEEE-754 `f64` safety margin for a single dense row
/// `b + sum_{c=0}^{in_dim-1} w_c * x_c` over `x_c in [lo_c, hi_c]`:
///   `delta = (in_dim + 2) * 2^{-52} * (sum_c |w_c| * max(|lo_c|, |hi_c|) + |b|)`.
pub fn t8_row_f64_safety_margin(weight_row: &[f64], bias: f64, lo: &[f64], hi: &[f64]) -> f64 {
    const EPS_F64: f64 = f64::EPSILON; // 2^{-52} ~= 2.220446049250313e-16
    let mut abs_dot_bound = 0.0_f64;
    for ((&w, &l), &u) in weight_row.iter().zip(lo).zip(hi) {
        abs_dot_bound += w.abs() * l.abs().max(u.abs());
    }
    ((weight_row.len() + 2) as f64) * EPS_F64 * (abs_dot_bound + bias.abs())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepDeadChainT8Cert {
    pub radius: f64,
    pub chain: Vec<usize>,
    pub preact_upper_bounds: Vec<f64>,
    pub safety_margins_delta: Vec<f64>,
    pub column_isolated: bool,
    pub certified_t8_f64: bool,
}

/// Theorem T8 outward-rounded multi-layer IBP certification over `D = [-radius, radius]^d`.
/// Unlike naive zero-margin `u_acc <= 0.0` (which fails on Audit Finding #1 / CE3),
/// this enforces `u_acc <= -delta_l` at every layer and propagates outward-rounded boxes.
pub fn certify_deep_dead_chain_t8_margin(
    model: &DeepReLUMLP,
    chain: &[usize],
    radius: f64,
) -> DeepDeadChainT8Cert {
    let n_hidden = model.hidden_depth();
    if chain.len() != n_hidden || n_hidden == 0 || !radius.is_finite() || radius < 0.0 {
        return DeepDeadChainT8Cert {
            radius,
            chain: chain.to_vec(),
            preact_upper_bounds: Vec::new(),
            safety_margins_delta: Vec::new(),
            column_isolated: false,
            certified_t8_f64: false,
        };
    }

    let mut lo = vec![-radius; model.d_in];
    let mut hi = vec![radius; model.d_in];
    let mut ubs = Vec::with_capacity(n_hidden);
    let mut deltas = Vec::with_capacity(n_hidden);
    let mut all_dead = true;
    let mut isolated = true;

    for l in 0..n_hidden {
        let lay = &model.layers[l];
        let d_l = chain[l];
        if d_l >= lay.out_dim || !lay.is_relu {
            return DeepDeadChainT8Cert {
                radius,
                chain: chain.to_vec(),
                preact_upper_bounds: ubs,
                safety_margins_delta: deltas,
                column_isolated: false,
                certified_t8_f64: false,
            };
        }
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
                    l_acc += w * lo[c];
                    u_acc += w * hi[c];
                } else {
                    l_acc += w * hi[c];
                    u_acc += w * lo[c];
                }
            }
            let delta = t8_row_f64_safety_margin(row, lay.bias[r], &lo, &hi);
            next_lo[r] = (l_acc - delta).max(0.0);
            next_hi[r] = (u_acc + delta).max(0.0);
            if r == d_l {
                ubs.push(u_acc);
                deltas.push(delta);
                if !(u_acc <= -delta) {
                    all_dead = false;
                }
            }
        }
        if l > 0 {
            let prev_d = chain[l - 1];
            for r in 0..lay.out_dim {
                if r != d_l && lay.weight[r * lay.in_dim + prev_d] != 0.0 {
                    isolated = false;
                }
            }
        }
        lo = next_lo;
        hi = next_hi;
    }

    let readout = &model.layers[n_hidden];
    let last_d = chain[n_hidden - 1];
    for r in 0..readout.out_dim {
        if readout.weight[r * readout.in_dim + last_d] != 0.0 {
            isolated = false;
        }
    }

    DeepDeadChainT8Cert {
        radius,
        chain: chain.to_vec(),
        preact_upper_bounds: ubs,
        safety_margins_delta: deltas,
        column_isolated: isolated,
        certified_t8_f64: all_dead && isolated,
    }
}

/// Analytically allocate a new localized ReLU hinge `slope * ReLU(normal . x + offset)`
/// across an IBP-certified isolated deep dead-channel chain `[d_0, ..., d_{L-1}]`
/// with 0 new parameters and exact zero I-region leakage across arbitrary depth L.
pub fn apply_deep_dead_chain_patch(
    model: &DeepReLUMLP,
    chain: &[usize],
    normal: &[f64],
    offset: f64,
    slope: f64,
    cert_radius: f64,
) -> Result<DeepReLUMLP, CompilerDiagnostic> {
    let cert = certify_deep_dead_chain(model, chain, cert_radius);
    if !cert.certified {
        return Err(CompilerDiagnostic::new(
            FailureCategory::LoweringFailure,
            "deep_dead_chain_patch",
            format!(
                "Deep dead chain {:?} is not certified dead & column-isolated on [-{}, {}]^d (ubs={:?}, isolated={})",
                chain, cert_radius, cert_radius, cert.preact_upper_bounds, cert.column_isolated
            ),
            None,
            None,
        ));
    }

    let n_hidden = model.hidden_depth();
    let mut patched = model.clone();

    // Layer 0: set unit d_0 to compute ReLU(normal . x + offset)
    {
        let l0 = &mut patched.layers[0];
        let d0 = chain[0];
        let base = d0 * l0.in_dim;
        for c in 0..l0.in_dim {
            l0.weight[base + c] = normal[c];
        }
        l0.bias[d0] = offset;
    }

    // Intermediate hidden layers 1..L-1: exact identity pass-through ReLU(a_{l-1}[d_{l-1}])
    for l in 1..n_hidden {
        let lay = &mut patched.layers[l];
        let dl = chain[l];
        let prev_d = chain[l - 1];
        let base = dl * lay.in_dim;
        for c in 0..lay.in_dim {
            lay.weight[base + c] = 0.0;
        }
        lay.weight[base + prev_d] = 1.0;
        lay.bias[dl] = 0.0;
    }

    // Readout layer L: set weight on d_{L-1} to `slope`
    {
        let readout = &mut patched.layers[n_hidden];
        readout.weight[chain[n_hidden - 1]] = slope;
    }

    Ok(patched)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepHingeEibReport {
    pub domain_label: String,
    pub n_e: usize,
    pub n_i: usize,
    pub n_b: usize,
    pub mae_e: UnroundedMetric,
    pub mae_i: UnroundedMetric,
    pub passed: bool,
}

/// Pre-frozen (E, I, B) evaluation for adding `slope * ReLU(normal . x + offset)` to a `DeepReLUMLP`.
pub fn evaluate_deep_hinge_eib(
    domain_label: impl Into<String>,
    orig: &DeepReLUMLP,
    patched: &DeepReLUMLP,
    normal: &[f64],
    offset: f64,
    slope: f64,
    points: &[Vec<f64>],
    margin_eps: f64,
    tol: f64,
) -> DeepHingeEibReport {
    let mut n_e = 0usize;
    let mut n_i = 0usize;
    let mut n_b = 0usize;
    let mut sum_e = 0.0_f64;
    let mut sum_i = 0.0_f64;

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
            let expected = y0 + slope * z;
            sum_e += (y1 - expected).abs();
        } else {
            n_i += 1;
            sum_i += (y1 - y0).abs();
        }
    }

    let mae_e = if n_e > 0 { sum_e / (n_e as f64) } else { f64::INFINITY };
    let mae_i = if n_i > 0 { sum_i / (n_i as f64) } else { f64::INFINITY };
    let passed = n_e > 0 && n_i > 0 && mae_e <= tol && mae_i <= tol;
    DeepHingeEibReport {
        domain_label: domain_label.into(),
        n_e,
        n_i,
        n_b,
        mae_e: unrounded_metric(mae_e, tol),
        mae_i: unrounded_metric(mae_i, tol),
        passed,
    }
}

// ---------------------------------------------------------------------------
// Analytic 2-Hidden-Layer Nested-ReLU Cerune HIR -> DeepReLUMLP Lowering
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct L1Unit {
    coeffs: Vec<f64>,
    bias: f64,
}

#[derive(Debug, Clone)]
struct L2Unit {
    input_coeffs: Vec<f64>,
    l1_coeffs: Vec<f64>,
    bias: f64,
}

/// Symbolic value up to 2 nested ReLU layers:
///   v(x) = input_coeffs . x + sum_j l1_coeffs[j] * h1_j(x) + sum_k l2_coeffs[k] * h2_k(x) + bias
#[derive(Debug, Clone)]
struct DeepCpwlExpr {
    input_coeffs: Vec<f64>,
    l1_coeffs: Vec<f64>,
    l2_coeffs: Vec<f64>,
    bias: f64,
}

impl DeepCpwlExpr {
    fn constant(d: usize, v: f64) -> Self {
        Self {
            input_coeffs: vec![0.0; d],
            l1_coeffs: Vec::new(),
            l2_coeffs: Vec::new(),
            bias: v,
        }
    }

    fn input_var(d: usize, idx: usize) -> Self {
        let mut c = vec![0.0; d];
        c[idx] = 1.0;
        Self {
            input_coeffs: c,
            l1_coeffs: Vec::new(),
            l2_coeffs: Vec::new(),
            bias: 0.0,
        }
    }

    fn is_constant(&self) -> bool {
        self.input_coeffs.iter().all(|v| v.abs() <= 1.0e-15)
            && self.l1_coeffs.iter().all(|v| v.abs() <= 1.0e-15)
            && self.l2_coeffs.iter().all(|v| v.abs() <= 1.0e-15)
    }

    fn has_l1(&self) -> bool {
        self.l1_coeffs.iter().any(|v| v.abs() > 1.0e-15)
    }

    fn has_l2(&self) -> bool {
        self.l2_coeffs.iter().any(|v| v.abs() > 1.0e-15)
    }

    fn add(&self, other: &Self) -> Self {
        let l1_len = self.l1_coeffs.len().max(other.l1_coeffs.len());
        let mut l1 = vec![0.0; l1_len];
        for (i, &v) in self.l1_coeffs.iter().enumerate() {
            l1[i] += v;
        }
        for (i, &v) in other.l1_coeffs.iter().enumerate() {
            l1[i] += v;
        }
        let l2_len = self.l2_coeffs.len().max(other.l2_coeffs.len());
        let mut l2 = vec![0.0; l2_len];
        for (i, &v) in self.l2_coeffs.iter().enumerate() {
            l2[i] += v;
        }
        for (i, &v) in other.l2_coeffs.iter().enumerate() {
            l2[i] += v;
        }
        Self {
            input_coeffs: self
                .input_coeffs
                .iter()
                .zip(&other.input_coeffs)
                .map(|(a, b)| a + b)
                .collect(),
            l1_coeffs: l1,
            l2_coeffs: l2,
            bias: self.bias + other.bias,
        }
    }

    fn scale(&self, s: f64) -> Self {
        Self {
            input_coeffs: self.input_coeffs.iter().map(|v| v * s).collect(),
            l1_coeffs: self.l1_coeffs.iter().map(|v| v * s).collect(),
            l2_coeffs: self.l2_coeffs.iter().map(|v| v * s).collect(),
            bias: self.bias * s,
        }
    }

    fn sub(&self, other: &Self) -> Self {
        self.add(&other.scale(-1.0))
    }
}

fn is_verified_relu_helper_deep(func: &FunctionDefinition) -> bool {
    if func.parameters.len() != 1
        || func.parameters[0].ty != Type::F64
        || func.return_type != ReturnType::Value(Type::F64)
        || func.body.len() != 2
    {
        return false;
    }
    let p_id = func.parameters[0].id;
    let ok_if = match &func.body[0].kind {
        StatementKind::If {
            condition,
            then_body,
            else_body,
            ..
        } if else_body.is_empty() && then_body.len() == 1 => {
            let cond_ok = matches!(
                &condition.kind,
                ExprKind::Binary { op: BinaryOp::Greater | BinaryOp::GreaterEqual, left, right }
                    if matches!(&left.kind, ExprKind::Variable { id, .. } if *id == p_id)
                        && matches!(&right.kind, ExprKind::Float { text } if text.parse::<f64>().ok() == Some(0.0))
            );
            let ret_ok = matches!(
                &then_body[0].kind,
                StatementKind::Return { value: Some(v) }
                    if matches!(&v.kind, ExprKind::Variable { id, .. } if *id == p_id)
            );
            cond_ok && ret_ok
        }
        _ => false,
    };
    let ok_zero = matches!(
        &func.body[1].kind,
        StatementKind::Return { value: Some(v) }
            if matches!(&v.kind, ExprKind::Float { text } if text.parse::<f64>().ok() == Some(0.0))
    );
    ok_if && ok_zero
}

fn eval_deep_expr(
    expr: &Expr,
    d: usize,
    env: &HashMap<BindingId, DeepCpwlExpr>,
    relu_ids: &[FunctionId],
    l1_units: &mut Vec<L1Unit>,
    l2_units: &mut Vec<L2Unit>,
) -> Result<DeepCpwlExpr, CompilerDiagnostic> {
    match &expr.kind {
        ExprKind::Float { text } => {
            let v: f64 = text.parse().map_err(|_| {
                CompilerDiagnostic::new(
                    FailureCategory::SourceSyntaxOrTypeError,
                    "deep_hir_to_nn",
                    format!("Invalid float literal `{text}`"),
                    Some(expr.id.0),
                    Some(expr.span),
                )
            })?;
            Ok(DeepCpwlExpr::constant(d, v))
        }
        ExprKind::Variable { id, name } => env.get(id).cloned().ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "deep_hir_to_nn",
                format!("Unbound variable `{name}`"),
                Some(expr.id.0),
                Some(expr.span),
            )
        }),
        ExprKind::Unary {
            op: UnaryOp::Negate,
            value,
        } => Ok(eval_deep_expr(value, d, env, relu_ids, l1_units, l2_units)?.scale(-1.0)),
        ExprKind::Binary { op, left, right } => {
            let l = eval_deep_expr(left, d, env, relu_ids, l1_units, l2_units)?;
            let r = eval_deep_expr(right, d, env, relu_ids, l1_units, l2_units)?;
            match op {
                BinaryOp::Add => Ok(l.add(&r)),
                BinaryOp::Subtract => Ok(l.sub(&r)),
                BinaryOp::Multiply => {
                    if l.is_constant() {
                        Ok(r.scale(l.bias))
                    } else if r.is_constant() {
                        Ok(l.scale(r.bias))
                    } else {
                        Err(CompilerDiagnostic::new(
                            FailureCategory::IrRepresentationLimit,
                            "deep_hir_to_nn",
                            "Nonlinear product of two input-dependent expressions cannot be lowered exactly to ReLU MLP",
                            Some(expr.id.0),
                            Some(expr.span),
                        ))
                    }
                }
                BinaryOp::Divide => {
                    if r.is_constant() && r.bias != 0.0 {
                        Ok(l.scale(1.0 / r.bias))
                    } else {
                        Err(CompilerDiagnostic::new(
                            FailureCategory::IrRepresentationLimit,
                            "deep_hir_to_nn",
                            "Division by non-constant or zero expression is unsupported",
                            Some(expr.id.0),
                            Some(expr.span),
                        ))
                    }
                }
                _ => Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "deep_hir_to_nn",
                    format!("Unsupported binary op `{op:?}` in 2-layer CPWL subset"),
                    Some(expr.id.0),
                    Some(expr.span),
                )),
            }
        }
        ExprKind::Call {
            function_id,
            function_name,
            arguments,
        } if relu_ids.contains(function_id) && arguments.len() == 1 => {
            let arg = eval_deep_expr(&arguments[0], d, env, relu_ids, l1_units, l2_units)?;
            if arg.is_constant() {
                return Ok(DeepCpwlExpr::constant(d, arg.bias.max(0.0)));
            }
            if arg.has_l2() {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::IrRepresentationLimit,
                    "deep_hir_to_nn",
                    "3-level nested `relu(relu(relu(...)))` exceeds the 2-hidden-layer lowering subset",
                    Some(expr.id.0),
                    Some(expr.span),
                ));
            }
            if !arg.has_l1() {
                // Layer-1 hinge: relu(input_coeffs . x + bias)
                let idx = l1_units.len();
                l1_units.push(L1Unit {
                    coeffs: arg.input_coeffs,
                    bias: arg.bias,
                });
                let mut l1_c = vec![0.0; idx + 1];
                l1_c[idx] = 1.0;
                Ok(DeepCpwlExpr {
                    input_coeffs: vec![0.0; d],
                    l1_coeffs: l1_c,
                    l2_coeffs: Vec::new(),
                    bias: 0.0,
                })
            } else {
                // Layer-2 hinge: relu(input_coeffs . x + l1_coeffs . h1 + bias)
                let idx = l2_units.len();
                let mut l1_c = arg.l1_coeffs;
                l1_c.resize(l1_units.len(), 0.0);
                l2_units.push(L2Unit {
                    input_coeffs: arg.input_coeffs,
                    l1_coeffs: l1_c,
                    bias: arg.bias,
                });
                let mut l2_c = vec![0.0; idx + 1];
                l2_c[idx] = 1.0;
                Ok(DeepCpwlExpr {
                    input_coeffs: vec![0.0; d],
                    l1_coeffs: Vec::new(),
                    l2_coeffs: l2_c,
                    bias: 0.0,
                })
            }
        }
        ExprKind::Call { function_name, .. } => Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "deep_hir_to_nn",
            format!("Unverified function call `{function_name}` in 2-layer CPWL subset"),
            Some(expr.id.0),
            Some(expr.span),
        )),
        other => Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "deep_hir_to_nn",
            format!("Unsupported expression `{other:?}` in 2-layer CPWL subset"),
            Some(expr.id.0),
            Some(expr.span),
        )),
    }
}

/// Analytically compile a pure 2-hidden-layer nested-ReLU Cerune HIR function directly into
/// an exact 2-hidden-layer `DeepReLUMLP` (`layers = [L0 (ReLU), L1 (ReLU), L2 (Identity)]`).
///
/// Uses exact ReLU identity pairs `(+x_i, -x_i)` in Layer 0 so Layer 1 and Readout can carry
/// arbitrary skip-connections `x` and Layer-1 hinges `h1` without loss of exactness.
pub fn compile_nested_relu_hir_to_deep_mlp(
    program: &Program,
    function_name: &str,
) -> Result<DeepReLUMLP, CompilerDiagnostic> {
    let relu_ids: Vec<FunctionId> = program
        .function_definitions
        .iter()
        .filter(|f| is_verified_relu_helper_deep(f))
        .map(|f| f.id)
        .collect();

    let func = program
        .function_definitions
        .iter()
        .find(|f| f.name == function_name && f.lowering.is_none())
        .ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "deep_hir_to_nn",
                format!("Function `{function_name}` not found in HIR"),
                None,
                None,
            )
        })?;

    if func.return_type != ReturnType::Value(Type::F64) || func.parameters.is_empty() {
        return Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "deep_hir_to_nn",
            "Target function must take >=1 f64 inputs and return f64",
            None,
            Some(func.span),
        ));
    }

    let d = func.parameters.len();
    let mut env = HashMap::new();
    for (idx, p) in func.parameters.iter().enumerate() {
        env.insert(p.id, DeepCpwlExpr::input_var(d, idx));
    }

    let mut l1_units: Vec<L1Unit> = Vec::new();
    let mut l2_units: Vec<L2Unit> = Vec::new();
    let mut returned: Option<DeepCpwlExpr> = None;

    for stmt in &func.body {
        match &stmt.kind {
            StatementKind::Binding { id, value, .. } => {
                let v = eval_deep_expr(value, d, &env, &relu_ids, &mut l1_units, &mut l2_units)?;
                env.insert(*id, v);
            }
            StatementKind::Assignment { target, value } => {
                let v = eval_deep_expr(value, d, &env, &relu_ids, &mut l1_units, &mut l2_units)?;
                env.insert(target.id, v);
            }
            StatementKind::Return { value: Some(val) } => {
                returned = Some(eval_deep_expr(
                    val,
                    d,
                    &env,
                    &relu_ids,
                    &mut l1_units,
                    &mut l2_units,
                )?);
            }
            other => {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "deep_hir_to_nn",
                    format!("Unsupported statement `{other:?}` in 2-layer nested-ReLU subset"),
                    Some(stmt.id.0),
                    Some(stmt.span),
                ));
            }
        }
    }

    let out_expr = returned.ok_or_else(|| {
        CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "deep_hir_to_nn",
            "Target function did not return an expression",
            None,
            Some(func.span),
        )
    })?;

    // Layer 0 layout:
    //   [0 .. 2*d): exact input skip pairs ReLU(+x_j), ReLU(-x_j)  (so x_j = u_{2j} - u_{2j+1})
    //   [2*d .. 2*d + m1): Layer-1 hinges h1_0 .. h1_{m1-1}
    let m1 = l1_units.len();
    let h0 = 2 * d + m1;
    let mut w0 = vec![0.0_f64; h0 * d];
    let mut b0 = vec![0.0_f64; h0];
    for j in 0..d {
        w0[(2 * j) * d + j] = 1.0;
        w0[(2 * j + 1) * d + j] = -1.0;
    }
    for (k, u) in l1_units.iter().enumerate() {
        let row = 2 * d + k;
        for j in 0..d {
            w0[row * d + j] = u.coeffs[j];
        }
        b0[row] = u.bias;
    }

    // Layer 1 layout:
    //   - Optional affine skip pair (+a.x, -a.x) if output has direct input_coeffs
    //   - Optional pass-through units for any Layer-1 hinges used directly in output
    //   - All Layer-2 hinges h2_0 .. h2_{m2-1}
    let has_out_affine = l2_norm(&out_expr.input_coeffs) > 1.0e-15;
    let direct_l1_indices: Vec<(usize, f64)> = out_expr
        .l1_coeffs
        .iter()
        .enumerate()
        .filter(|(_, c)| c.abs() > 1.0e-15)
        .map(|(i, &c)| (i, c))
        .collect();
    let m2 = l2_units.len();
    let h1 = (if has_out_affine { 2 } else { 0 }) + direct_l1_indices.len() + m2;
    if h1 == 0 {
        return Err(CompilerDiagnostic::new(
            FailureCategory::IrRepresentationLimit,
            "deep_hir_to_nn",
            "Constant-only function has no hidden units; use 1-layer compiler",
            None,
            Some(func.span),
        ));
    }

    let mut w1 = vec![0.0_f64; h1 * h0];
    let mut b1 = vec![0.0_f64; h1];
    let mut w2 = vec![0.0_f64; h1];
    let mut r1 = 0usize;

    if has_out_affine {
        // +a.x = sum_j a_j (u_{2j} - u_{2j+1})
        for j in 0..d {
            let a_j = out_expr.input_coeffs[j];
            w1[r1 * h0 + 2 * j] = a_j;
            w1[r1 * h0 + 2 * j + 1] = -a_j;
            w1[(r1 + 1) * h0 + 2 * j] = -a_j;
            w1[(r1 + 1) * h0 + 2 * j + 1] = a_j;
        }
        w2[r1] = 1.0;
        w2[r1 + 1] = -1.0;
        r1 += 2;
    }

    for &(l1_idx, slope) in &direct_l1_indices {
        // ReLU(h1_idx) == h1_idx since h1_idx >= 0
        w1[r1 * h0 + (2 * d + l1_idx)] = 1.0;
        w2[r1] = slope;
        r1 += 1;
    }

    for (k, u2) in l2_units.iter().enumerate() {
        for j in 0..d {
            w1[r1 * h0 + 2 * j] = u2.input_coeffs[j];
            w1[r1 * h0 + 2 * j + 1] = -u2.input_coeffs[j];
        }
        for (i1, &c1) in u2.l1_coeffs.iter().enumerate() {
            w1[r1 * h0 + (2 * d + i1)] = c1;
        }
        b1[r1] = u2.bias;
        w2[r1] = *out_expr.l2_coeffs.get(k).unwrap_or(&0.0);
        r1 += 1;
    }

    Ok(DeepReLUMLP {
        d_in: d,
        layers: vec![
            DeepDenseLayer {
                in_dim: d,
                out_dim: h0,
                weight: w0,
                bias: b0,
                is_relu: true,
            },
            DeepDenseLayer {
                in_dim: h0,
                out_dim: h1,
                weight: w1,
                bias: b1,
                is_relu: true,
            },
            DeepDenseLayer {
                in_dim: h1,
                out_dim: 1,
                weight: w2,
                bias: vec![out_expr.bias],
                is_relu: false,
            },
        ],
    })
}

// ---------------------------------------------------------------------------
// Arbitrary-Depth (L >= 1) & Multi-Output (m >= 1) Nested-ReLU HIR -> DeepReLUMLP
// + Deep Reverse Source Reconstruction (with T8 Margin Pruning & R_+^* Scaling)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ArbitraryUnitDef {
    input_coeffs: Vec<f64>,
    /// `prev_layer_coeffs[src_layer][unit_idx]` for `src_layer < own_layer`
    prev_layer_coeffs: Vec<Vec<f64>>,
    bias: f64,
}

#[derive(Debug, Clone)]
struct ArbitraryDepthExpr {
    input_coeffs: Vec<f64>,
    layer_coeffs: Vec<Vec<f64>>,
    bias: f64,
}

impl ArbitraryDepthExpr {
    fn constant(d: usize, v: f64) -> Self {
        Self {
            input_coeffs: vec![0.0; d],
            layer_coeffs: Vec::new(),
            bias: v,
        }
    }

    fn input_var(d: usize, idx: usize) -> Self {
        let mut c = vec![0.0; d];
        c[idx] = 1.0;
        Self {
            input_coeffs: c,
            layer_coeffs: Vec::new(),
            bias: 0.0,
        }
    }

    fn max_active_layer(&self) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (l, row) in self.layer_coeffs.iter().enumerate() {
            if row.iter().any(|v| v.abs() > 1.0e-15) {
                best = Some(l);
            }
        }
        best
    }

    fn is_constant(&self) -> bool {
        self.input_coeffs.iter().all(|v| v.abs() <= 1.0e-15) && self.max_active_layer().is_none()
    }

    fn add(&self, other: &Self) -> Self {
        let n_layers = self.layer_coeffs.len().max(other.layer_coeffs.len());
        let mut layer_coeffs = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let a = self.layer_coeffs.get(l).map(|v| v.as_slice()).unwrap_or(&[]);
            let b = other.layer_coeffs.get(l).map(|v| v.as_slice()).unwrap_or(&[]);
            let len = a.len().max(b.len());
            let mut merged = vec![0.0_f64; len];
            for (i, &v) in a.iter().enumerate() {
                merged[i] += v;
            }
            for (i, &v) in b.iter().enumerate() {
                merged[i] += v;
            }
            layer_coeffs.push(merged);
        }
        Self {
            input_coeffs: self
                .input_coeffs
                .iter()
                .zip(&other.input_coeffs)
                .map(|(a, b)| a + b)
                .collect(),
            layer_coeffs,
            bias: self.bias + other.bias,
        }
    }

    fn scale(&self, s: f64) -> Self {
        Self {
            input_coeffs: self.input_coeffs.iter().map(|v| v * s).collect(),
            layer_coeffs: self
                .layer_coeffs
                .iter()
                .map(|row| row.iter().map(|v| v * s).collect())
                .collect(),
            bias: self.bias * s,
        }
    }

    fn sub(&self, other: &Self) -> Self {
        self.add(&other.scale(-1.0))
    }

    /// Check whether `self == k * basis` for some scalar `k` (for inline continuous `if z > 0`).
    fn proportional_factor(&self, basis: &Self) -> Option<f64> {
        // Find the largest-magnitude entry in `basis` as pivot
        let mut pivot_val = basis.bias;
        let mut self_at_pivot = self.bias;
        for (s, b) in self.input_coeffs.iter().zip(&basis.input_coeffs) {
            if b.abs() > pivot_val.abs() {
                pivot_val = *b;
                self_at_pivot = *s;
            }
        }
        let max_l = self.layer_coeffs.len().max(basis.layer_coeffs.len());
        for l in 0..max_l {
            let sr = self.layer_coeffs.get(l).map(|v| v.as_slice()).unwrap_or(&[]);
            let br = basis.layer_coeffs.get(l).map(|v| v.as_slice()).unwrap_or(&[]);
            let len = sr.len().max(br.len());
            for i in 0..len {
                let sv = *sr.get(i).unwrap_or(&0.0);
                let bv = *br.get(i).unwrap_or(&0.0);
                if bv.abs() > pivot_val.abs() {
                    pivot_val = bv;
                    self_at_pivot = sv;
                }
            }
        }
        if pivot_val.abs() <= 1.0e-15 {
            return None;
        }
        let k = self_at_pivot / pivot_val;
        if (self.bias - k * basis.bias).abs() > 1.0e-12 {
            return None;
        }
        for (s, b) in self.input_coeffs.iter().zip(&basis.input_coeffs) {
            if (s - k * b).abs() > 1.0e-12 {
                return None;
            }
        }
        for l in 0..max_l {
            let sr = self.layer_coeffs.get(l).map(|v| v.as_slice()).unwrap_or(&[]);
            let br = basis.layer_coeffs.get(l).map(|v| v.as_slice()).unwrap_or(&[]);
            let len = sr.len().max(br.len());
            for i in 0..len {
                let sv = *sr.get(i).unwrap_or(&0.0);
                let bv = *br.get(i).unwrap_or(&0.0);
                if (sv - k * bv).abs() > 1.0e-12 {
                    return None;
                }
            }
        }
        Some(k)
    }
}

fn push_relu_unit(
    arg: ArbitraryDepthExpr,
    d: usize,
    max_depth: usize,
    units_by_layer: &mut Vec<Vec<ArbitraryUnitDef>>,
    hir_node_id: Option<usize>,
    span: Option<cerune_lang::source::Span>,
) -> Result<ArbitraryDepthExpr, CompilerDiagnostic> {
    if arg.is_constant() {
        return Ok(ArbitraryDepthExpr::constant(d, arg.bias.max(0.0)));
    }
    let level = match arg.max_active_layer() {
        None => 0,
        Some(prev) => prev + 1,
    };
    if level >= max_depth {
        return Err(CompilerDiagnostic::new(
            FailureCategory::IrRepresentationLimit,
            "arbitrary_depth_hir_to_nn",
            format!(
                "Nested ReLU depth {} exceeds configured max_depth {max_depth}",
                level + 1
            ),
            hir_node_id,
            span,
        ));
    }
    while units_by_layer.len() <= level {
        units_by_layer.push(Vec::new());
    }
    let mut prev_coeffs = Vec::with_capacity(level);
    for l in 0..level {
        let mut row = arg.layer_coeffs.get(l).cloned().unwrap_or_default();
        row.resize(units_by_layer[l].len(), 0.0);
        prev_coeffs.push(row);
    }
    let idx = units_by_layer[level].len();
    units_by_layer[level].push(ArbitraryUnitDef {
        input_coeffs: arg.input_coeffs,
        prev_layer_coeffs: prev_coeffs,
        bias: arg.bias,
    });
    let mut layer_coeffs = vec![Vec::new(); level + 1];
    let mut one_hot = vec![0.0_f64; idx + 1];
    one_hot[idx] = 1.0;
    layer_coeffs[level] = one_hot;
    Ok(ArbitraryDepthExpr {
        input_coeffs: vec![0.0; d],
        layer_coeffs,
        bias: 0.0,
    })
}

fn eval_arbitrary_depth_expr(
    expr: &Expr,
    d: usize,
    max_depth: usize,
    env: &HashMap<BindingId, ArbitraryDepthExpr>,
    relu_ids: &[FunctionId],
    units_by_layer: &mut Vec<Vec<ArbitraryUnitDef>>,
) -> Result<ArbitraryDepthExpr, CompilerDiagnostic> {
    match &expr.kind {
        ExprKind::Float { text } => {
            let v: f64 = text.parse().map_err(|_| {
                CompilerDiagnostic::new(
                    FailureCategory::SourceSyntaxOrTypeError,
                    "arbitrary_depth_hir_to_nn",
                    format!("Invalid float literal `{text}`"),
                    Some(expr.id.0),
                    Some(expr.span),
                )
            })?;
            Ok(ArbitraryDepthExpr::constant(d, v))
        }
        ExprKind::Variable { id, name } => env.get(id).cloned().ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "arbitrary_depth_hir_to_nn",
                format!("Unbound variable `{name}`"),
                Some(expr.id.0),
                Some(expr.span),
            )
        }),
        ExprKind::Unary {
            op: UnaryOp::Negate,
            value,
        } => Ok(
            eval_arbitrary_depth_expr(value, d, max_depth, env, relu_ids, units_by_layer)?
                .scale(-1.0),
        ),
        ExprKind::Binary { op, left, right } => {
            let l = eval_arbitrary_depth_expr(left, d, max_depth, env, relu_ids, units_by_layer)?;
            let r = eval_arbitrary_depth_expr(right, d, max_depth, env, relu_ids, units_by_layer)?;
            match op {
                BinaryOp::Add => Ok(l.add(&r)),
                BinaryOp::Subtract => Ok(l.sub(&r)),
                BinaryOp::Multiply => {
                    if l.is_constant() {
                        Ok(r.scale(l.bias))
                    } else if r.is_constant() {
                        Ok(l.scale(r.bias))
                    } else {
                        Err(CompilerDiagnostic::new(
                            FailureCategory::IrRepresentationLimit,
                            "arbitrary_depth_hir_to_nn",
                            "Nonlinear product of two input-dependent expressions cannot be lowered exactly to ReLU MLP",
                            Some(expr.id.0),
                            Some(expr.span),
                        ))
                    }
                }
                BinaryOp::Divide => {
                    if r.is_constant() && r.bias != 0.0 {
                        Ok(l.scale(1.0 / r.bias))
                    } else {
                        Err(CompilerDiagnostic::new(
                            FailureCategory::IrRepresentationLimit,
                            "arbitrary_depth_hir_to_nn",
                            "Division by non-constant or zero expression is unsupported",
                            Some(expr.id.0),
                            Some(expr.span),
                        ))
                    }
                }
                _ => Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "arbitrary_depth_hir_to_nn",
                    format!("Unsupported binary op `{op:?}` in arbitrary-depth CPWL subset"),
                    Some(expr.id.0),
                    Some(expr.span),
                )),
            }
        }
        ExprKind::Call {
            function_id,
            arguments,
            ..
        } if relu_ids.contains(function_id) && arguments.len() == 1 => {
            let arg = eval_arbitrary_depth_expr(
                &arguments[0],
                d,
                max_depth,
                env,
                relu_ids,
                units_by_layer,
            )?;
            push_relu_unit(arg, d, max_depth, units_by_layer, Some(expr.id.0), Some(expr.span))
        }
        ExprKind::Call { function_name, .. } => Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "arbitrary_depth_hir_to_nn",
            format!("Unverified function call `{function_name}` in arbitrary-depth CPWL subset"),
            Some(expr.id.0),
            Some(expr.span),
        )),
        other => Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "arbitrary_depth_hir_to_nn",
            format!("Unsupported expression `{other:?}` in arbitrary-depth CPWL subset"),
            Some(expr.id.0),
            Some(expr.span),
        )),
    }
}

fn eval_function_to_arbitrary_expr(
    func: &FunctionDefinition,
    d: usize,
    max_depth: usize,
    relu_ids: &[FunctionId],
    units_by_layer: &mut Vec<Vec<ArbitraryUnitDef>>,
) -> Result<ArbitraryDepthExpr, CompilerDiagnostic> {
    let mut env = HashMap::new();
    for (idx, p) in func.parameters.iter().enumerate() {
        if p.ty != Type::F64 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "arbitrary_depth_hir_to_nn",
                format!("Parameter `{}` must have type f64", p.name),
                None,
                Some(func.span),
            ));
        }
        env.insert(p.id, ArbitraryDepthExpr::input_var(d, idx));
    }

    let mut returned: Option<ArbitraryDepthExpr> = None;
    for stmt in &func.body {
        match &stmt.kind {
            StatementKind::Binding { id, value, .. } => {
                let v = eval_arbitrary_depth_expr(
                    value,
                    d,
                    max_depth,
                    &env,
                    relu_ids,
                    units_by_layer,
                )?;
                env.insert(*id, v);
            }
            StatementKind::Assignment { target, value } => {
                let v = eval_arbitrary_depth_expr(
                    value,
                    d,
                    max_depth,
                    &env,
                    relu_ids,
                    units_by_layer,
                )?;
                env.insert(target.id, v);
            }
            StatementKind::If {
                condition,
                then_body,
                else_body,
                ..
            } => {
                // Support inline continuous hinges `if z > 0.0 { acc = acc + k * z; }`
                // while rejecting discontinuous step functions with `MathematicalInexpressibility`.
                if !else_body.is_empty() || then_body.len() != 1 {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::MathematicalInexpressibility,
                        "arbitrary_depth_hir_to_nn",
                        "General if/else branch is potentially discontinuous and cannot be lowered exactly to ReLU MLP",
                        Some(stmt.id.0),
                        Some(stmt.span),
                    ));
                }
                let cond_z = match &condition.kind {
                    ExprKind::Binary {
                        op: BinaryOp::Greater | BinaryOp::GreaterEqual,
                        left,
                        right,
                    } => {
                        let l = eval_arbitrary_depth_expr(
                            left,
                            d,
                            max_depth,
                            &env,
                            relu_ids,
                            units_by_layer,
                        )?;
                        let r = eval_arbitrary_depth_expr(
                            right,
                            d,
                            max_depth,
                            &env,
                            relu_ids,
                            units_by_layer,
                        )?;
                        l.sub(&r)
                    }
                    ExprKind::Binary {
                        op: BinaryOp::Less | BinaryOp::LessEqual,
                        left,
                        right,
                    } => {
                        let l = eval_arbitrary_depth_expr(
                            left,
                            d,
                            max_depth,
                            &env,
                            relu_ids,
                            units_by_layer,
                        )?;
                        let r = eval_arbitrary_depth_expr(
                            right,
                            d,
                            max_depth,
                            &env,
                            relu_ids,
                            units_by_layer,
                        )?;
                        r.sub(&l)
                    }
                    _ => {
                        return Err(CompilerDiagnostic::new(
                            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                            "arbitrary_depth_hir_to_nn",
                            "Unsupported if condition in arbitrary-depth CPWL subset",
                            Some(stmt.id.0),
                            Some(stmt.span),
                        ));
                    }
                };
                match &then_body[0].kind {
                    StatementKind::Assignment { target, value } => {
                        let before = env.get(&target.id).cloned().ok_or_else(|| {
                            CompilerDiagnostic::new(
                                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                                "arbitrary_depth_hir_to_nn",
                                "Inline hinge assignment to unbound variable",
                                Some(stmt.id.0),
                                Some(stmt.span),
                            )
                        })?;
                        let after = eval_arbitrary_depth_expr(
                            value,
                            d,
                            max_depth,
                            &env,
                            relu_ids,
                            units_by_layer,
                        )?;
                        let delta = after.sub(&before);
                        let Some(k) = delta.proportional_factor(&cond_z) else {
                            return Err(CompilerDiagnostic::new(
                                FailureCategory::MathematicalInexpressibility,
                                "arbitrary_depth_hir_to_nn",
                                "Discontinuous inline `if` jump is not proportional to the boundary expression `z`",
                                Some(stmt.id.0),
                                Some(stmt.span),
                            ));
                        };
                        let hinge = push_relu_unit(
                            cond_z,
                            d,
                            max_depth,
                            units_by_layer,
                            Some(stmt.id.0),
                            Some(stmt.span),
                        )?;
                        env.insert(target.id, before.add(&hinge.scale(k)));
                    }
                    _ => {
                        return Err(CompilerDiagnostic::new(
                            FailureCategory::MathematicalInexpressibility,
                            "arbitrary_depth_hir_to_nn",
                            "Discontinuous return/statement inside `if` cannot be lowered to continuous ReLU MLP",
                            Some(stmt.id.0),
                            Some(stmt.span),
                        ));
                    }
                }
            }
            StatementKind::Return { value: Some(val) } => {
                returned = Some(eval_arbitrary_depth_expr(
                    val,
                    d,
                    max_depth,
                    &env,
                    relu_ids,
                    units_by_layer,
                )?);
            }
            other => {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "arbitrary_depth_hir_to_nn",
                    format!("Unsupported statement `{other:?}` in arbitrary-depth CPWL subset"),
                    Some(stmt.id.0),
                    Some(stmt.span),
                ));
            }
        }
    }

    returned.ok_or_else(|| {
        CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "arbitrary_depth_hir_to_nn",
            format!("Function `{}` did not return an expression", func.name),
            None,
            Some(func.span),
        )
    })
}

fn assemble_arbitrary_depth_mlp(
    d: usize,
    units_by_layer: &[Vec<ArbitraryUnitDef>],
    out_exprs: &[ArbitraryDepthExpr],
) -> DeepReLUMLP {
    let depth = units_by_layer.len().max(1);
    let m = out_exprs.len();

    // Determine for each hidden layer l which raw input indices j and earlier units (k, u)
    // must be present in layer l's output vector (either created at l or carried through l).
    let mut need_input_at_layer: Vec<Vec<bool>> = vec![vec![false; d]; depth];
    let mut need_unit_at_layer: Vec<Vec<Vec<bool>>> = (0..depth)
        .map(|l| {
            (0..=l)
                .map(|k| vec![false; units_by_layer.get(k).map(|v| v.len()).unwrap_or(0)])
                .collect()
        })
        .collect();

    // Demand from readout (requires signals at layer `depth - 1`)
    for oe in out_exprs {
        for j in 0..d {
            if oe.input_coeffs[j].abs() > 1.0e-15 {
                for l in 0..depth {
                    need_input_at_layer[l][j] = true;
                }
            }
        }
        for (k, row) in oe.layer_coeffs.iter().enumerate() {
            for (u, &c) in row.iter().enumerate() {
                if c.abs() > 1.0e-15 {
                    for l in k..depth {
                        need_unit_at_layer[l][k][u] = true;
                    }
                }
            }
        }
    }

    // Demand from units at layer `src_l` (requires signals at layer `src_l - 1`)
    for src_l in 0..units_by_layer.len() {
        for (u_idx, unit) in units_by_layer[src_l].iter().enumerate() {
            need_unit_at_layer[src_l][src_l][u_idx] = true;
            if src_l > 0 {
                for j in 0..d {
                    if unit.input_coeffs[j].abs() > 1.0e-15 {
                        for l in 0..src_l {
                            need_input_at_layer[l][j] = true;
                        }
                    }
                }
                for (k, row) in unit.prev_layer_coeffs.iter().enumerate() {
                    for (u, &c) in row.iter().enumerate() {
                        if c.abs() > 1.0e-15 {
                            for l in k..src_l {
                                need_unit_at_layer[l][k][u] = true;
                            }
                        }
                    }
                }
            }
        }
    }

    struct LayerSlotMap {
        input_pos: Vec<Option<usize>>,
        input_neg: Vec<Option<usize>>,
        unit_slots: Vec<Vec<Option<usize>>>,
        width: usize,
    }

    let mut maps: Vec<LayerSlotMap> = Vec::with_capacity(depth);
    let mut layers: Vec<DeepDenseLayer> = Vec::with_capacity(depth + 1);

    for l in 0..depth {
        let in_dim = if l == 0 { d } else { maps[l - 1].width };
        let mut input_pos = vec![None; d];
        let mut input_neg = vec![None; d];
        let mut unit_slots: Vec<Vec<Option<usize>>> = (0..=l)
            .map(|k| vec![None; units_by_layer.get(k).map(|v| v.len()).unwrap_or(0)])
            .collect();

        let mut rows_w: Vec<Vec<f64>> = Vec::new();
        let mut rows_b: Vec<f64> = Vec::new();

        // 1. Input skip pairs (+x_j, -x_j)
        for j in 0..d {
            if need_input_at_layer[l][j] {
                let pos_slot = rows_w.len();
                let mut wp = vec![0.0_f64; in_dim];
                let mut wn = vec![0.0_f64; in_dim];
                if l == 0 {
                    wp[j] = 1.0;
                    wn[j] = -1.0;
                } else {
                    let prev_p = maps[l - 1].input_pos[j].expect("prev input pos slot");
                    let prev_n = maps[l - 1].input_neg[j].expect("prev input neg slot");
                    wp[prev_p] = 1.0;
                    wn[prev_n] = 1.0;
                }
                rows_w.push(wp);
                rows_b.push(0.0);
                let neg_slot = rows_w.len();
                rows_w.push(wn);
                rows_b.push(0.0);
                input_pos[j] = Some(pos_slot);
                input_neg[j] = Some(neg_slot);
            }
        }

        // 2. Carried earlier-layer ReLU units (exact pass-through by ReLU idempotence!)
        for k in 0..l {
            for u in 0..need_unit_at_layer[l][k].len() {
                if need_unit_at_layer[l][k][u] {
                    let prev_slot = maps[l - 1].unit_slots[k][u].expect("prev carried unit slot");
                    let mut w = vec![0.0_f64; in_dim];
                    w[prev_slot] = 1.0;
                    let slot = rows_w.len();
                    rows_w.push(w);
                    rows_b.push(0.0);
                    unit_slots[k][u] = Some(slot);
                }
            }
        }

        // 3. Fresh level-l ReLU units
        if let Some(fresh_units) = units_by_layer.get(l) {
            for (u, def) in fresh_units.iter().enumerate() {
                let mut w = vec![0.0_f64; in_dim];
                if l == 0 {
                    for j in 0..d {
                        w[j] = def.input_coeffs[j];
                    }
                } else {
                    for j in 0..d {
                        let cj = def.input_coeffs[j];
                        if cj.abs() > 1.0e-15 {
                            let pp = maps[l - 1].input_pos[j].expect("prev pos");
                            let pn = maps[l - 1].input_neg[j].expect("prev neg");
                            w[pp] += cj;
                            w[pn] -= cj;
                        }
                    }
                    for (k, row) in def.prev_layer_coeffs.iter().enumerate() {
                        for (pu, &c) in row.iter().enumerate() {
                            if c.abs() > 1.0e-15 {
                                let ps = maps[l - 1].unit_slots[k][pu].expect("prev unit slot");
                                w[ps] += c;
                            }
                        }
                    }
                }
                let slot = rows_w.len();
                rows_w.push(w);
                rows_b.push(def.bias);
                unit_slots[l][u] = Some(slot);
            }
        }

        // Ensure non-empty layer width (e.g., purely constant function)
        if rows_w.is_empty() {
            rows_w.push(vec![0.0_f64; in_dim]);
            rows_b.push(0.0);
        }

        let out_dim = rows_w.len();
        let mut flat_w = Vec::with_capacity(out_dim * in_dim);
        for row in rows_w {
            flat_w.extend(row);
        }
        layers.push(DeepDenseLayer {
            in_dim,
            out_dim,
            weight: flat_w,
            bias: rows_b,
            is_relu: true,
        });
        maps.push(LayerSlotMap {
            input_pos,
            input_neg,
            unit_slots,
            width: out_dim,
        });
    }

    // Readout layer (Identity, out_dim = m)
    let last_map = maps.last().unwrap();
    let h_last = last_map.width;
    let mut w_out = vec![0.0_f64; m * h_last];
    let mut b_out = vec![0.0_f64; m];
    for (o, oe) in out_exprs.iter().enumerate() {
        let base = o * h_last;
        for j in 0..d {
            let cj = oe.input_coeffs[j];
            if cj.abs() > 1.0e-15 {
                let pp = last_map.input_pos[j].expect("last pos");
                let pn = last_map.input_neg[j].expect("last neg");
                w_out[base + pp] += cj;
                w_out[base + pn] -= cj;
            }
        }
        for (k, row) in oe.layer_coeffs.iter().enumerate() {
            for (u, &c) in row.iter().enumerate() {
                if c.abs() > 1.0e-15 {
                    let ps = last_map.unit_slots[k][u].expect("last unit");
                    w_out[base + ps] += c;
                }
            }
        }
        b_out[o] = oe.bias;
    }
    layers.push(DeepDenseLayer {
        in_dim: h_last,
        out_dim: m,
        weight: w_out,
        bias: b_out,
        is_relu: false,
    });

    DeepReLUMLP { d_in: d, layers }
}

/// Analytically compile an arbitrary-depth (L = 1, 2, 3, 4, ...) nested-ReLU Cerune HIR function
/// into an exact `DeepReLUMLP` using ReLU skip-pair encoding and ReLU idempotence pass-throughs.
pub fn compile_arbitrary_depth_hir_to_deep_mlp(
    program: &Program,
    function_name: &str,
    max_depth: usize,
) -> Result<DeepReLUMLP, CompilerDiagnostic> {
    compile_multi_output_hir_to_deep_mlp(program, &[function_name], max_depth)
}

/// Analytically compile 1 or more pure Cerune HIR functions sharing the same `f64` input signature
/// into a single multi-output, arbitrary-depth `DeepReLUMLP` (`output_dim = function_names.len()`).
pub fn compile_multi_output_hir_to_deep_mlp(
    program: &Program,
    function_names: &[&str],
    max_depth: usize,
) -> Result<DeepReLUMLP, CompilerDiagnostic> {
    if function_names.is_empty() || max_depth == 0 {
        return Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "arbitrary_depth_hir_to_nn",
            "Must specify at least one target function and max_depth >= 1",
            None,
            None,
        ));
    }
    let relu_ids: Vec<FunctionId> = program
        .function_definitions
        .iter()
        .filter(|f| is_verified_relu_helper_deep(f))
        .map(|f| f.id)
        .collect();

    let mut d_in: Option<usize> = None;
    let mut units_by_layer: Vec<Vec<ArbitraryUnitDef>> = Vec::new();
    let mut out_exprs: Vec<ArbitraryDepthExpr> = Vec::with_capacity(function_names.len());

    for &fn_name in function_names {
        let func = program
            .function_definitions
            .iter()
            .find(|f| f.name == fn_name && f.lowering.is_none())
            .ok_or_else(|| {
                CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "arbitrary_depth_hir_to_nn",
                    format!("Function `{fn_name}` not found in HIR"),
                    None,
                    None,
                )
            })?;
        if func.return_type != ReturnType::Value(Type::F64) || func.parameters.is_empty() {
            return Err(CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "arbitrary_depth_hir_to_nn",
                format!("Function `{fn_name}` must take >=1 f64 inputs and return f64"),
                None,
                Some(func.span),
            ));
        }
        match d_in {
            None => d_in = Some(func.parameters.len()),
            Some(prev_d) if prev_d != func.parameters.len() => {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "arbitrary_depth_hir_to_nn",
                    format!(
                        "Multi-output function `{fn_name}` has {} params, expected {prev_d}",
                        func.parameters.len()
                    ),
                    None,
                    Some(func.span),
                ));
            }
            _ => {}
        }
        let expr = eval_function_to_arbitrary_expr(
            func,
            d_in.unwrap(),
            max_depth,
            &relu_ids,
            &mut units_by_layer,
        )?;
        out_exprs.push(expr);
    }

    Ok(assemble_arbitrary_depth_mlp(
        d_in.unwrap(),
        &units_by_layer,
        &out_exprs,
    ))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepSourceReconReport {
    pub cerune_source: String,
    pub output_fn_names: Vec<String>,
    pub hidden_depth: usize,
    pub output_dim: usize,
    pub t8_dead_pruned_count: usize,
    pub t8_always_on_folded_count: usize,
    pub canonicalized_units_count: usize,
}

fn fmt_f64_deep_src(v: f64) -> String {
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

fn format_linear_terms(bias: f64, weights: &[f64], vars: &[String]) -> String {
    let mut parts: Vec<String> = Vec::new();
    if bias != 0.0 {
        parts.push(format!("({})", fmt_f64_deep_src(bias)));
    }
    for (&w, name) in weights.iter().zip(vars) {
        if w == 0.0 {
            continue;
        }
        if w == 1.0 {
            parts.push(name.clone());
        } else if w == -1.0 {
            parts.push(format!("(-{name})"));
        } else {
            parts.push(format!("({}) * {name}", fmt_f64_deep_src(w)));
        }
    }
    if parts.is_empty() {
        "0.0".to_string()
    } else {
        parts.join(" + ")
    }
}

/// Reconstruct clean, compilable, human-readable Cerune Source from an arbitrary-depth,
/// multi-output `DeepReLUMLP` (`L >= 1`, `m >= 1`).
///
/// When `prune_t8_dead_and_canonicalize` is true:
///   - Computes outward-rounded Theorem T8 IBP bounds on `[-domain_radius, domain_radius]^d`.
///   - Safely omits T8-certified dead units (`pre_hi + delta <= 0`).
///   - Emits T8-certified always-on units (`pre_lo - delta >= 0`) as pure affine bindings.
///   - Applies layerwise `R_+^*` positive-scaling canonicalization (`||w_r||_2 = 1`) to active units.
pub fn reconstruct_deep_cerune_source(
    mlp: &DeepReLUMLP,
    fn_name: &str,
    domain_radius: f64,
    prune_t8_dead_and_canonicalize: bool,
) -> DeepSourceReconReport {
    let mut work = mlp.clone();
    let n_hidden = work.hidden_depth();
    let d_in = work.d_in;
    let d_out = work.output_dim();

    let mut dead_pruned = 0usize;
    let mut always_on_folded = 0usize;
    let mut canonicalized = 0usize;

    // Step 1: Optional layerwise R_+^* positive-scaling canonicalization (exact on ALL of R^d)
    if prune_t8_dead_and_canonicalize {
        for l in 0..n_hidden {
            let out_dim = work.layers[l].out_dim;
            let in_dim = work.layers[l].in_dim;
            let mut scales = vec![1.0_f64; out_dim];
            for r in 0..out_dim {
                let base = r * in_dim;
                let nrm = l2_norm(&work.layers[l].weight[base..base + in_dim]);
                if nrm > 1.0e-15 && (nrm - 1.0).abs() > 1.0e-12 {
                    for c in 0..in_dim {
                        work.layers[l].weight[base + c] /= nrm;
                    }
                    work.layers[l].bias[r] /= nrm;
                    scales[r] = nrm;
                    canonicalized += 1;
                }
            }
            let next_in = work.layers[l + 1].in_dim;
            let next_out = work.layers[l + 1].out_dim;
            for r_next in 0..next_out {
                let base = r_next * next_in;
                for c in 0..out_dim {
                    if scales[c] != 1.0 {
                        work.layers[l + 1].weight[base + c] *= scales[c];
                    }
                }
            }
        }
    }

    // Step 2: Layerwise Theorem T8 outward-rounded IBP classification on [-R, R]^d
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum DeepUnitClass {
        Active,
        T8Dead,
        T8AlwaysOn,
    }
    let mut classes: Vec<Vec<DeepUnitClass>> = Vec::with_capacity(n_hidden);
    let mut lo = vec![-domain_radius; d_in];
    let mut hi = vec![domain_radius; d_in];
    for l in 0..n_hidden {
        let lay = &work.layers[l];
        let mut next_lo = vec![0.0_f64; lay.out_dim];
        let mut next_hi = vec![0.0_f64; lay.out_dim];
        let mut row_cls = vec![DeepUnitClass::Active; lay.out_dim];
        for r in 0..lay.out_dim {
            let base = r * lay.in_dim;
            let row = &lay.weight[base..base + lay.in_dim];
            let mut l_acc = lay.bias[r];
            let mut u_acc = lay.bias[r];
            for c in 0..lay.in_dim {
                let w = row[c];
                if w >= 0.0 {
                    l_acc += w * lo[c];
                    u_acc += w * hi[c];
                } else {
                    l_acc += w * hi[c];
                    u_acc += w * lo[c];
                }
            }
            let delta = t8_row_f64_safety_margin(row, lay.bias[r], &lo, &hi);
            next_lo[r] = (l_acc - delta).max(0.0);
            next_hi[r] = (u_acc + delta).max(0.0);
            if prune_t8_dead_and_canonicalize {
                if u_acc <= -delta {
                    row_cls[r] = DeepUnitClass::T8Dead;
                    dead_pruned += 1;
                } else if l_acc >= delta {
                    row_cls[r] = DeepUnitClass::T8AlwaysOn;
                    always_on_folded += 1;
                }
            }
        }
        classes.push(row_cls);
        lo = next_lo;
        hi = next_hi;
    }

    // Step 3: Emit clean compilable Cerune Source
    let param_names: Vec<String> = (0..d_in).map(|i| format!("x{i}")).collect();
    let params_sig: String = param_names
        .iter()
        .map(|p| format!("{p}: f64"))
        .collect::<Vec<_>>()
        .join(", ");

    let mut body_stmts = String::new();
    let mut prev_vars = param_names.clone();
    let mut prev_alive = vec![true; d_in];
    for l in 0..n_hidden {
        let lay = &work.layers[l];
        let mut cur_vars = Vec::with_capacity(lay.out_dim);
        let mut cur_alive = vec![false; lay.out_dim];
        body_stmts.push_str(&format!("    // Hidden layer {l} (out_dim={})\n", lay.out_dim));
        for r in 0..lay.out_dim {
            let vname = format!("h{l}_{r}");
            cur_vars.push(vname.clone());
            if classes[l][r] == DeepUnitClass::T8Dead {
                continue;
            }
            cur_alive[r] = true;
            let base = r * lay.in_dim;
            let mut active_w = Vec::new();
            let mut active_v = Vec::new();
            for c in 0..lay.in_dim {
                if prev_alive[c] && lay.weight[base + c] != 0.0 {
                    active_w.push(lay.weight[base + c]);
                    active_v.push(prev_vars[c].clone());
                }
            }
            let lin = format_linear_terms(lay.bias[r], &active_w, &active_v);
            match classes[l][r] {
                DeepUnitClass::Active => {
                    body_stmts.push_str(&format!("    {vname}: f64 = relu({lin});\n"));
                }
                DeepUnitClass::T8AlwaysOn => {
                    body_stmts.push_str(&format!("    {vname}: f64 = {lin}; // T8-always-on\n"));
                }
                DeepUnitClass::T8Dead => unreachable!(),
            }
        }
        prev_vars = cur_vars;
        prev_alive = cur_alive;
    }

    let readout = &work.layers[n_hidden];
    let mut out = String::new();
    out.push_str(&format!(
        "// Reconstructed from DeepReLUMLP (depth={n_hidden}, d_in={d_in}, d_out={d_out})\n"
    ));
    out.push_str(&format!(
        "// Certified domain: [-{domain_radius}, {domain_radius}]^{d_in} (outside=unknown)\n"
    ));
    out.push_str(&format!(
        "// T8-margin pruned dead={dead_pruned}, T8-always-on={always_on_folded}, R_+^* canonicalized={canonicalized}\n\n"
    ));
    out.push_str("fn relu(z: f64) -> f64 {\n    if z > 0.0 {\n        return z;\n    }\n    return 0.0;\n}\n\n");

    let mut output_fn_names = Vec::with_capacity(d_out);
    if d_out == 1 {
        output_fn_names.push(fn_name.to_string());
        let mut rw = Vec::new();
        let mut rv = Vec::new();
        for c in 0..readout.in_dim {
            if prev_alive[c] && readout.weight[c] != 0.0 {
                rw.push(readout.weight[c]);
                rv.push(prev_vars[c].clone());
            }
        }
        let ret_expr = format_linear_terms(readout.bias[0], &rw, &rv);
        out.push_str(&format!("fn {fn_name}({params_sig}) -> f64 {{\n"));
        out.push_str(&body_stmts);
        out.push_str(&format!("    return {ret_expr};\n}}\n"));
    } else {
        for o in 0..d_out {
            let ofn = format!("{fn_name}_y{o}");
            output_fn_names.push(ofn.clone());
            let base = o * readout.in_dim;
            let mut rw = Vec::new();
            let mut rv = Vec::new();
            for c in 0..readout.in_dim {
                if prev_alive[c] && readout.weight[base + c] != 0.0 {
                    rw.push(readout.weight[base + c]);
                    rv.push(prev_vars[c].clone());
                }
            }
            let ret_expr = format_linear_terms(readout.bias[o], &rw, &rv);
            out.push_str(&format!("fn {ofn}({params_sig}) -> f64 {{\n"));
            out.push_str(&body_stmts);
            out.push_str(&format!("    return {ret_expr};\n}}\n\n"));
        }
        out.push_str(&format!("// Vector wrapper omitted from pure f64 HIR subset; call {fn_name}_y0..{fn_name}_y{}\n", d_out - 1));
    }

    DeepSourceReconReport {
        cerune_source: out,
        output_fn_names,
        hidden_depth: n_hidden,
        output_dim: d_out,
        t8_dead_pruned_count: dead_pruned,
        t8_always_on_folded_count: always_on_folded,
        canonicalized_units_count: canonicalized,
    }
}
