//! Forward direction (Cerune HIR `ir::Program` -> `ModelSemanticIR`).
//!
//! Operates directly on `cerune_lang::ir::Program` (completed typed HIR) produced by
//! Cerune's real frontend (`cerune_lang::compile_to_ir`), NEVER by parsing `.ceir` text.
//!
//! Supported pure 1-layer CPWL subset:
//!   - Function `fn <name>(x0: f64, ..., x_{d-1}: f64) -> f64`
//!   - Pure local f64 bindings and assignments (`mut acc: f64 = ...; acc = acc + ...;`)
//!   - Affine expressions over inputs (+, -, unary -, scalar *, / nonzero const)
//!   - Calls to a verified pure `relu(z: f64) -> f64` helper in the same HIR
//!   - Inline continuous hinge `if z > 0.0 { acc = acc + c * z; }` (exact proportionality)
//!
//! Everything outside this subset is rejected explicitly with `FailureCategory`, `NodeId`, and `Span`.

use std::collections::HashMap;

use cerune_lang::ir::{
    BinaryOp, BindingId, Expr, ExprKind, FunctionDefinition, FunctionId, Program, ReturnType,
    StatementKind, Type, UnaryOp,
};
use cerune_lang::source::Span;

use crate::diagnostics::{CompilerDiagnostic, FailureCategory, SpanInfo};
use crate::semantic_ir::{
    BoundaryPlane, DomainSpec, ModelSemanticIR, build_bundles, l2_norm,
};

#[derive(Debug, Clone)]
struct AffineForm {
    coeffs: Vec<f64>,
    bias: f64,
}

impl AffineForm {
    fn constant(d: usize, c: f64) -> Self {
        Self {
            coeffs: vec![0.0; d],
            bias: c,
        }
    }

    fn var(d: usize, idx: usize) -> Self {
        let mut coeffs = vec![0.0; d];
        coeffs[idx] = 1.0;
        Self { coeffs, bias: 0.0 }
    }

    fn is_constant(&self) -> bool {
        self.coeffs.iter().all(|v| *v == 0.0)
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            coeffs: self
                .coeffs
                .iter()
                .zip(&other.coeffs)
                .map(|(a, b)| a + b)
                .collect(),
            bias: self.bias + other.bias,
        }
    }

    fn sub(&self, other: &Self) -> Self {
        Self {
            coeffs: self
                .coeffs
                .iter()
                .zip(&other.coeffs)
                .map(|(a, b)| a - b)
                .collect(),
            bias: self.bias - other.bias,
        }
    }

    fn scale(&self, s: f64) -> Self {
        Self {
            coeffs: self.coeffs.iter().map(|a| a * s).collect(),
            bias: self.bias * s,
        }
    }
}

#[derive(Debug, Clone)]
struct SymbolicHinge {
    inner: AffineForm,
    slope: f64,
    hir_node_id: usize,
    span: Span,
}

#[derive(Debug, Clone)]
struct CpwlExpr {
    affine: AffineForm,
    hinges: Vec<SymbolicHinge>,
}

impl CpwlExpr {
    fn from_affine(affine: AffineForm) -> Self {
        Self {
            affine,
            hinges: Vec::new(),
        }
    }

    fn is_pure_affine(&self) -> bool {
        self.hinges.is_empty()
    }

    fn is_constant(&self) -> bool {
        self.hinges.is_empty() && self.affine.is_constant()
    }

    fn add(&self, other: &Self) -> Self {
        let mut hinges = self.hinges.clone();
        hinges.extend(other.hinges.iter().cloned());
        Self {
            affine: self.affine.add(&other.affine),
            hinges,
        }
    }

    fn sub(&self, other: &Self) -> Self {
        let mut hinges = self.hinges.clone();
        for h in &other.hinges {
            let mut canceled = false;
            for existing in &mut hinges {
                let same_coeffs = existing
                    .inner
                    .coeffs
                    .iter()
                    .zip(&h.inner.coeffs)
                    .all(|(a, b)| (a - b).abs() <= 1.0e-12);
                if same_coeffs && (existing.inner.bias - h.inner.bias).abs() <= 1.0e-12 {
                    existing.slope -= h.slope;
                    canceled = true;
                    break;
                }
            }
            if !canceled {
                let mut nh = h.clone();
                nh.slope = -nh.slope;
                hinges.push(nh);
            }
        }
        hinges.retain(|h| h.slope.abs() > 1.0e-13);
        Self {
            affine: self.affine.sub(&other.affine),
            hinges,
        }
    }

    fn scale(&self, s: f64) -> Self {
        let hinges = self
            .hinges
            .iter()
            .map(|h| {
                let mut nh = h.clone();
                nh.slope *= s;
                nh
            })
            .collect();
        Self {
            affine: self.affine.scale(s),
            hinges,
        }
    }
}

/// Structurally verify whether a function in Cerune HIR is exactly `relu(z: f64) -> f64`:
///   `if z > 0.0 { return z; } return 0.0;` (or `>= 0.0`).
fn is_verified_relu_helper(func: &FunctionDefinition) -> bool {
    if func.parameters.len() != 1 {
        return false;
    }
    if func.parameters[0].ty != Type::F64 || func.return_type != ReturnType::Value(Type::F64) {
        return false;
    }
    let z_id = func.parameters[0].id;
    if func.body.len() != 2 {
        return false;
    }
    let StatementKind::If {
        condition,
        then_body,
        else_body,
        ..
    } = &func.body[0].kind
    else {
        return false;
    };
    if !else_body.is_empty() || then_body.len() != 1 {
        return false;
    }
    let cond_ok = matches!(
        &condition.kind,
        ExprKind::Binary {
            op: BinaryOp::Greater | BinaryOp::GreaterEqual,
            left,
            right,
        } if matches!(&left.kind, ExprKind::Variable { id, .. } if *id == z_id)
            && parse_zero_literal(right)
    );
    if !cond_ok {
        return false;
    }
    let then_ok = matches!(
        &then_body[0].kind,
        StatementKind::Return { value: Some(v) }
            if matches!(&v.kind, ExprKind::Variable { id, .. } if *id == z_id)
    );
    let fallthrough_ok = matches!(
        &func.body[1].kind,
        StatementKind::Return { value: Some(v) } if parse_zero_literal(v)
    );
    then_ok && fallthrough_ok
}

fn parse_zero_literal(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Float { text } => text.parse::<f64>().ok() == Some(0.0),
        ExprKind::Integer(0) => true,
        _ => false,
    }
}

fn eval_expr(
    expr: &Expr,
    d: usize,
    env: &HashMap<BindingId, CpwlExpr>,
    relu_ids: &[FunctionId],
) -> Result<CpwlExpr, CompilerDiagnostic> {
    match &expr.kind {
        ExprKind::Float { text } => {
            let v: f64 = text.parse().map_err(|_| {
                CompilerDiagnostic::new(
                    FailureCategory::SourceSyntaxOrTypeError,
                    "hir_to_ir",
                    format!("Failed to parse float literal `{text}`"),
                    Some(expr.id.0),
                    Some(expr.span),
                )
            })?;
            Ok(CpwlExpr::from_affine(AffineForm::constant(d, v)))
        }
        ExprKind::Integer(n) => Ok(CpwlExpr::from_affine(AffineForm::constant(d, *n as f64))),
        ExprKind::Constant { value, .. } => eval_expr(value, d, env, relu_ids),
        ExprKind::Variable { id, name } => env.get(id).cloned().ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "hir_to_ir",
                format!("Unbound or non-scalar variable `{name}` in HIR subset"),
                Some(expr.id.0),
                Some(expr.span),
            )
        }),
        ExprKind::Unary {
            op: UnaryOp::Negate,
            value,
        } => Ok(eval_expr(value, d, env, relu_ids)?.scale(-1.0)),
        ExprKind::Binary { op, left, right } => {
            let l = eval_expr(left, d, env, relu_ids)?;
            let r = eval_expr(right, d, env, relu_ids)?;
            match op {
                BinaryOp::Add => Ok(l.add(&r)),
                BinaryOp::Subtract => Ok(l.sub(&r)),
                BinaryOp::Multiply => {
                    if l.is_constant() {
                        Ok(r.scale(l.affine.bias))
                    } else if r.is_constant() {
                        Ok(l.scale(r.affine.bias))
                    } else {
                        Err(CompilerDiagnostic::new(
                            FailureCategory::IrRepresentationLimit,
                            "hir_to_ir",
                            "Nonlinear product of two input-dependent expressions (e.g., x0 * x1 or x0 * x0) cannot be represented in 1-layer CPWL Model Semantic IR",
                            Some(expr.id.0),
                            Some(expr.span),
                        ))
                    }
                }
                BinaryOp::Divide => {
                    if r.is_constant() && r.affine.bias != 0.0 {
                        Ok(l.scale(1.0 / r.affine.bias))
                    } else {
                        Err(CompilerDiagnostic::new(
                            FailureCategory::IrRepresentationLimit,
                            "hir_to_ir",
                            "Division by non-constant or zero is outside 1-layer CPWL Model Semantic IR",
                            Some(expr.id.0),
                            Some(expr.span),
                        ))
                    }
                }
                _ => Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "hir_to_ir",
                    format!("Unsupported binary operator `{op:?}` in pure f64 HIR subset"),
                    Some(expr.id.0),
                    Some(expr.span),
                )),
            }
        }
        ExprKind::Call {
            function_id,
            function_name,
            arguments,
        } => {
            if relu_ids.contains(function_id) && arguments.len() == 1 {
                let arg = eval_expr(&arguments[0], d, env, relu_ids)?;
                if !arg.is_pure_affine() {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::IrRepresentationLimit,
                        "hir_to_ir",
                        "Nested ReLU composition (relu(relu(...))) requires >=2 hidden layers, exceeding 1-layer Model Semantic IR",
                        Some(expr.id.0),
                        Some(expr.span),
                    ));
                }
                if arg.affine.is_constant() {
                    return Ok(CpwlExpr::from_affine(AffineForm::constant(
                        d,
                        arg.affine.bias.max(0.0),
                    )));
                }
                return Ok(CpwlExpr {
                    affine: AffineForm::constant(d, 0.0),
                    hinges: vec![SymbolicHinge {
                        inner: arg.affine,
                        slope: 1.0,
                        hir_node_id: expr.id.0,
                        span: expr.span,
                    }],
                });
            }
            Err(CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "hir_to_ir",
                format!(
                    "Unsupported function call `{function_name}` (only structurally verified pure relu(f64)->f64 helpers are supported)"
                ),
                Some(expr.id.0),
                Some(expr.span),
            ))
        }
        other => Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "hir_to_ir",
            format!("Unsupported HIR expression `{other:?}` in pure numerical subset"),
            Some(expr.id.0),
            Some(expr.span),
        )),
    }
}

/// Extract affine condition `z > 0` or `z >= 0` (normalizing `a > b` to `a - b > 0`).
fn extract_positive_halfspace_cond(
    cond: &Expr,
    d: usize,
    env: &HashMap<BindingId, CpwlExpr>,
    relu_ids: &[FunctionId],
) -> Result<AffineForm, CompilerDiagnostic> {
    let ExprKind::Binary { op, left, right } = &cond.kind else {
        return Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "hir_to_ir",
            "Branch condition must be a linear comparison (>, >=, <, <=)",
            Some(cond.id.0),
            Some(cond.span),
        ));
    };
    let l = eval_expr(left, d, env, relu_ids)?;
    let r = eval_expr(right, d, env, relu_ids)?;
    if !l.is_pure_affine() || !r.is_pure_affine() {
        return Err(CompilerDiagnostic::new(
            FailureCategory::IrRepresentationLimit,
            "hir_to_ir",
            "Nonlinear branch condition involving hinges is outside 1-layer CPWL subset",
            Some(cond.id.0),
            Some(cond.span),
        ));
    }
    match op {
        BinaryOp::Greater | BinaryOp::GreaterEqual => Ok(l.affine.sub(&r.affine)),
        BinaryOp::Less | BinaryOp::LessEqual => Ok(r.affine.sub(&l.affine)),
        _ => Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "hir_to_ir",
            format!("Unsupported branch comparison `{op:?}`"),
            Some(cond.id.0),
            Some(cond.span),
        )),
    }
}

/// Check if `delta` is strictly proportional to `cond_z` (`delta == k * cond_z`),
/// returning `Some(k)` for continuous hinge or `None` if discontinuous jump!
fn proportionality_ratio(delta: &AffineForm, cond_z: &AffineForm) -> Option<f64> {
    let n_c = l2_norm(&cond_z.coeffs);
    if n_c == 0.0 {
        return None;
    }
    // Find largest-magnitude component of cond_z to compute candidate k
    let mut k_cand = 0.0;
    let mut max_abs = 0.0;
    for (dc, cc) in delta.coeffs.iter().zip(&cond_z.coeffs) {
        if cc.abs() > max_abs {
            max_abs = cc.abs();
            k_cand = dc / cc;
        }
    }
    for (dc, cc) in delta.coeffs.iter().zip(&cond_z.coeffs) {
        if (dc - k_cand * cc).abs() > 1.0e-10 {
            return None;
        }
    }
    if (delta.bias - k_cand * cond_z.bias).abs() > 1.0e-10 {
        return None;
    }
    Some(k_cand)
}

/// Compile a named pure function in Cerune HIR (`ir::Program`) into `ModelSemanticIR`.
pub fn compile_hir_to_semantic_ir(
    program: &Program,
    function_name: &str,
    domain_radius: f64,
) -> Result<ModelSemanticIR, CompilerDiagnostic> {
    let relu_ids: Vec<FunctionId> = program
        .function_definitions
        .iter()
        .filter(|f| is_verified_relu_helper(f))
        .map(|f| f.id)
        .collect();

    let func = program
        .function_definitions
        .iter()
        .find(|f| f.name == function_name && f.lowering.is_none())
        .ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "hir_to_ir",
                format!("Target function `{function_name}` not found in Cerune HIR"),
                None,
                None,
            )
        })?;

    if func.return_type != ReturnType::Value(Type::F64) {
        return Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "hir_to_ir",
            format!(
                "Target function `{function_name}` must return `f64`, found `{:?}`",
                func.return_type
            ),
            None,
            Some(func.span),
        ));
    }
    if func.parameters.is_empty() {
        return Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "hir_to_ir",
            "Target function must take at least one `f64` input parameter",
            None,
            Some(func.span),
        ));
    }

    let d = func.parameters.len();
    let mut env: HashMap<BindingId, CpwlExpr> = HashMap::new();
    let mut param_names = Vec::with_capacity(d);
    for (idx, p) in func.parameters.iter().enumerate() {
        if p.ty != Type::F64 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "hir_to_ir",
                format!(
                    "Parameter `{}` has unsupported type `{:?}`; expected `f64`",
                    p.name, p.ty
                ),
                None,
                Some(p.span),
            ));
        }
        param_names.push(p.name.clone());
        env.insert(p.id, CpwlExpr::from_affine(AffineForm::var(d, idx)));
    }

    let mut returned: Option<CpwlExpr> = None;
    for stmt in &func.body {
        if returned.is_some() {
            break;
        }
        match &stmt.kind {
            StatementKind::Binding {
                id, ty, value, ..
            } => {
                if *ty != Type::F64 {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                        "hir_to_ir",
                        format!("Only `f64` local bindings are supported, found `{ty:?}`"),
                        Some(stmt.id.0),
                        Some(stmt.span),
                    ));
                }
                let val = eval_expr(value, d, &env, &relu_ids)?;
                env.insert(*id, val);
            }
            StatementKind::Assignment { target, value } => {
                if !target.projections.is_empty() || target.ty != Type::F64 {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                        "hir_to_ir",
                        "Only scalar `f64` variable assignments are supported",
                        Some(stmt.id.0),
                        Some(stmt.span),
                    ));
                }
                let val = eval_expr(value, d, &env, &relu_ids)?;
                env.insert(target.id, val);
            }
            StatementKind::If {
                condition,
                then_body,
                else_body,
                ..
            } => {
                let cond_z = extract_positive_halfspace_cond(condition, d, &env, &relu_ids)?;

                // Case A: Discontinuous return-if (e.g., `if x0 > 0.0 { return 1.0; } return 0.0;`)
                if then_body.len() == 1
                    && matches!(&then_body[0].kind, StatementKind::Return { value: Some(_) })
                {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::MathematicalInexpressibility,
                        "hir_to_ir",
                        "Early-return branch on input halfspace defines a potentially discontinuous piecewise jump; continuous 1-layer ReLU MLP cannot represent discontinuous step functions exactly",
                        Some(stmt.id.0),
                        Some(stmt.span),
                    ));
                }

                // Case B: Inline continuous hinge update `if z > 0.0 { acc = acc + k * z; }`
                if else_body.is_empty() && then_body.len() == 1 {
                    if let StatementKind::Assignment { target, value } = &then_body[0].kind {
                        if target.projections.is_empty() && target.ty == Type::F64 {
                            let old_val = env.get(&target.id).cloned().ok_or_else(|| {
                                CompilerDiagnostic::new(
                                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                                    "hir_to_ir",
                                    "Branch assignment references unknown variable",
                                    Some(then_body[0].id.0),
                                    Some(then_body[0].span),
                                )
                            })?;
                            let new_val = eval_expr(value, d, &env, &relu_ids)?;
                            let diff = new_val.sub(&old_val);
                            if !diff.is_pure_affine() {
                                return Err(CompilerDiagnostic::new(
                                    FailureCategory::IrRepresentationLimit,
                                    "hir_to_ir",
                                    "Branch body adds nested hinge inside conditional (requires >=2 layers)",
                                    Some(then_body[0].id.0),
                                    Some(then_body[0].span),
                                ));
                            }
                            if let Some(k) = proportionality_ratio(&diff.affine, &cond_z) {
                                let mut updated = old_val;
                                updated.hinges.push(SymbolicHinge {
                                    inner: cond_z,
                                    slope: k,
                                    hir_node_id: stmt.id.0,
                                    span: stmt.span,
                                });
                                env.insert(target.id, updated);
                                continue;
                            }
                            return Err(CompilerDiagnostic::new(
                                FailureCategory::MathematicalInexpressibility,
                                "hir_to_ir",
                                "Conditional branch adds a non-zero jump across the boundary (not proportional to condition z); discontinuous step functions cannot be represented exactly by a continuous ReLU MLP",
                                Some(stmt.id.0),
                                Some(stmt.span),
                            ));
                        }
                    }
                }
                return Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "hir_to_ir",
                    "General `if/else` control flow is outside the continuous 1-layer CPWL subset",
                    Some(stmt.id.0),
                    Some(stmt.span),
                ));
            }
            StatementKind::Return { value: Some(v) } => {
                returned = Some(eval_expr(v, d, &env, &relu_ids)?);
            }
            StatementKind::While { .. } | StatementKind::For { .. } => {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "hir_to_ir",
                    "Loop statements (`while`/`for`) are outside the pure 1-layer numerical subset",
                    Some(stmt.id.0),
                    Some(stmt.span),
                ));
            }
            StatementKind::Print { .. }
            | StatementKind::Write { .. }
            | StatementKind::FileWriteNew { .. }
            | StatementKind::FileWriteBytesNew { .. }
            | StatementKind::Flush => {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "hir_to_ir",
                    "Side-effecting I/O statement is forbidden inside a pure numerical function",
                    Some(stmt.id.0),
                    Some(stmt.span),
                ));
            }
            other => {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "hir_to_ir",
                    format!("Unsupported statement `{other:?}` in pure numerical HIR subset"),
                    Some(stmt.id.0),
                    Some(stmt.span),
                ));
            }
        }
    }

    let final_expr = returned.ok_or_else(|| {
        CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "hir_to_ir",
            format!("Target function `{function_name}` did not end with a `return` statement"),
            None,
            Some(func.span),
        )
    })?;

    // Normalize symbolic hinges into canonical BoundaryPlanes (||n||_2 = 1)
    let mut global_a = final_expr.affine.coeffs;
    let mut global_b = final_expr.affine.bias;
    let mut planes: Vec<BoundaryPlane> = Vec::new();

    for h in final_expr.hinges {
        if h.slope == 0.0 {
            continue;
        }
        let n2 = l2_norm(&h.inner.coeffs);
        if n2 == 0.0 {
            if h.inner.bias > 0.0 {
                global_b += h.slope * h.inner.bias;
            }
            continue;
        }
        let l1: f64 = h.inner.coeffs.iter().map(|v| v.abs()).sum();
        let max_pre = domain_radius * l1 + h.inner.bias;
        let min_pre = -domain_radius * l1 + h.inner.bias;
        if max_pre <= 0.0 {
            // Identically 0 on domain D
            continue;
        }
        if min_pre >= 0.0 {
            // Identically active on domain D -> fold into global affine
            for j in 0..d {
                global_a[j] += h.slope * h.inner.coeffs[j];
            }
            global_b += h.slope * h.inner.bias;
            continue;
        }
        let normal: Vec<f64> = h.inner.coeffs.iter().map(|v| v / n2).collect();
        planes.push(BoundaryPlane {
            plane_id: String::new(),
            normal,
            offset: h.inner.bias / n2,
            output_slope: h.slope * n2,
            raw_unit_index: None,
            raw_weight_norm: None,
            source_hir_node_id: Some(h.hir_node_id),
            source_span: Some(SpanInfo {
                source_id: h.span.source_id().index(),
                start: h.span.start(),
                end: h.span.end(),
            }),
        });
    }

    // Canonical sort
    planes.sort_by(|a, b| {
        for k in 0..d {
            let da = (a.normal[k] * 1.0e7).round() as i64;
            let db = (b.normal[k] * 1.0e7).round() as i64;
            if da != db {
                return da.cmp(&db);
            }
        }
        let oa = (a.offset * 1.0e7).round() as i64;
        let ob = (b.offset * 1.0e7).round() as i64;
        oa.cmp(&ob)
    });
    for (idx, p) in planes.iter_mut().enumerate() {
        p.plane_id = format!("P{idx}");
    }

    let bundles = build_bundles(&planes, 0.98, 0.10);
    Ok(ModelSemanticIR {
        ir_version: "model-semantic-ir-v2".to_string(),
        function_name: function_name.to_string(),
        input_dim: d,
        param_names,
        domain: DomainSpec {
            kind: "hypercube".to_string(),
            dim: d,
            radius: domain_radius,
            outside_status: "unknown".to_string(),
        },
        global_a,
        global_b,
        planes,
        bundles,
        math_dead_indices: Vec::new(),
        unit_state_counts: None,
        negligible_error_upper_bound: 0.0,
        origin_kind: "cerune_hir".to_string(),
        guarantee_level: "analytic_exact".to_string(),
    })
}
