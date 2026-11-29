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

    pub fn total_params(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.weight.len() + l.bias.len())
            .sum()
    }

    pub fn forward_one(&self, x: &[f64]) -> f64 {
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
        cur[0]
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
    if readout.weight[chain[n_hidden - 1]] != 0.0 {
        isolated = false;
    }

    DeepDeadChainCert {
        radius,
        chain: chain.to_vec(),
        preact_upper_bounds: ubs,
        column_isolated: isolated,
        certified: all_dead && isolated,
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
