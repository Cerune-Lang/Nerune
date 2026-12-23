//! Looped / Recurrent-Depth Transformer Support (`Prelude -> Shared Block x R -> Coda`)
//! + Continuous-Domain `r`-Step Differential Verification
//! + DeepLoop Residual-Scaling Stability Audit
//! + CEGIS-style Verified-iWSP Candidate Feedback Harness.
//!
//! Grounded in 2025-2026 primary literature (see `REFERENCES.md`):
//!   - Huginn (Geiping et al., NeurIPS 2025, arXiv:2502.05171): prelude-recur-coda + input injection
//!   - Ouro (Zhu et al., 2025, arXiv:2510.25741): adaptive early-exit depth via halting threshold
//!   - LoopFormer (Jeddi et al., ICLR 2026, arXiv:2602.11451): elastic loop-depth consistency
//!   - DeepLoop (Li et al., 2026, arXiv:2607.13491): loop-aware residual scaling vs tied-depth blowup
//!   - iWSP (Mehta et al., 2026, arXiv:2611.18114): interpretable weight-space programming loop
//!     upgraded here with continuous-domain counterexample feedback (Verified-iWSP / CEGIS).
//!
//! Note: General unbounded loops in `hir_to_ir.rs` remain explicitly rejected as `F2`
//! (`SourceExpressivenessOrUnsupportedConstruct`) so existing regression contracts are unchanged.

use std::collections::HashMap;

use cerune_lang::ir::{
    BinaryOp, BindingId, Expr, ExprKind, FunctionDefinition, FunctionId, Program, ReturnType,
    Statement, StatementKind, Type, UnaryOp,
};
use serde::{Deserialize, Serialize};

use crate::deep_model::{
    DeepDenseLayer, DeepReLUMLP, compile_multi_output_hir_to_deep_mlp, t8_row_f64_safety_margin,
};
use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::diff_verify::{
    CounterexampleWitness, DiffVerifyMode, DiffVerifyStatus, verify_differential_equivalence,
};
use crate::smooth_diff_verify::{coupled_smooth_act_diff_interval, interval_mul_sound};
use crate::smooth_model::SmoothActivation;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopedActivation {
    ReLU,
    Softplus { beta: f64 },
    SiLU,
    GELU,
}

impl LoopedActivation {
    pub fn eval(self, z: f64) -> f64 {
        match self {
            Self::ReLU => {
                if z < 0.0 {
                    0.0
                } else {
                    z
                }
            }
            Self::Softplus { beta } => SmoothActivation::Softplus { beta }.eval(z),
            Self::SiLU => SmoothActivation::SiLU.eval(z),
            Self::GELU => SmoothActivation::GELU.eval(z),
        }
    }

    pub fn eval_interval(self, lo: f64, hi: f64) -> (f64, f64) {
        match self {
            Self::ReLU => (lo.max(0.0), hi.max(0.0)),
            Self::Softplus { beta } => SmoothActivation::Softplus { beta }.eval_interval(lo, hi),
            Self::SiLU => SmoothActivation::SiLU.eval_interval(lo, hi),
            Self::GELU => SmoothActivation::GELU.eval_interval(lo, hi),
        }
    }

    pub fn max_abs_deriv_on(self, lo: f64, hi: f64) -> f64 {
        match self {
            Self::ReLU => {
                if hi <= 0.0 {
                    0.0
                } else {
                    1.0
                }
            }
            Self::Softplus { beta } => {
                let (sl, sh) = SmoothActivation::Softplus { beta }.deriv_interval(lo, hi);
                sl.abs().max(sh.abs())
            }
            Self::SiLU => {
                let (sl, sh) = SmoothActivation::SiLU.deriv_interval(lo, hi);
                sl.abs().max(sh.abs())
            }
            Self::GELU => {
                let (sl, sh) = SmoothActivation::GELU.deriv_interval(lo, hi);
                sl.abs().max(sh.abs())
            }
        }
    }

    fn as_smooth(self) -> Option<SmoothActivation> {
        match self {
            Self::ReLU => None,
            Self::Softplus { beta } => Some(SmoothActivation::Softplus { beta }),
            Self::SiLU => Some(SmoothActivation::SiLU),
            Self::GELU => Some(SmoothActivation::GELU),
        }
    }
}

/// Shared weight-tied recurrent step block:
///   `h_{t+1} = (if has_residual { h_t } else { 0 }) + alpha * (W_out @ phi(W_in @ inp + b_in) + b_out)`
/// where `inp = [h_t; x_inj]` if `inject_input` else `h_t`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopedBlock {
    pub d_state: usize,
    pub d_inject: usize,
    pub d_hidden: usize,
    pub activation: LoopedActivation,
    pub has_residual: bool,
    pub alpha: f64,
    /// Row-major `[d_hidden * (d_state + d_inject)]`
    pub w_in: Vec<f64>,
    pub b_in: Vec<f64>,
    /// Row-major `[d_state * d_hidden]`
    pub w_out: Vec<f64>,
    pub b_out: Vec<f64>,
}

/// Prelude -> Shared LoopedBlock (repeated `R` times) -> Coda.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopedModel {
    pub d_in: usize,
    pub d_state: usize,
    pub d_out: usize,
    pub default_loops: usize,
    /// Row-major `[d_state * d_in]`
    pub prelude_w: Vec<f64>,
    pub prelude_b: Vec<f64>,
    pub block: LoopedBlock,
    /// Row-major `[d_out * d_state]`
    pub coda_w: Vec<f64>,
    pub coda_b: Vec<f64>,
}

impl LoopedModel {
    pub fn total_params(&self) -> usize {
        self.prelude_w.len()
            + self.prelude_b.len()
            + self.block.w_in.len()
            + self.block.b_in.len()
            + self.block.w_out.len()
            + self.block.b_out.len()
            + self.coda_w.len()
            + self.coda_b.len()
    }

    pub fn prelude(&self, x: &[f64]) -> Vec<f64> {
        let mut h = vec![0.0_f64; self.d_state];
        for r in 0..self.d_state {
            let base = r * self.d_in;
            let mut acc = self.prelude_b[r];
            for c in 0..self.d_in {
                acc += self.prelude_w[base + c] * x[c];
            }
            h[r] = acc;
        }
        h
    }

    pub fn step(&self, h: &[f64], x_inj: &[f64]) -> Vec<f64> {
        let blk = &self.block;
        let in_w = blk.d_state + blk.d_inject;
        let mut z_act = vec![0.0_f64; blk.d_hidden];
        for j in 0..blk.d_hidden {
            let base = j * in_w;
            let mut acc = blk.b_in[j];
            for c in 0..blk.d_state {
                acc += blk.w_in[base + c] * h[c];
            }
            for c in 0..blk.d_inject {
                acc += blk.w_in[base + blk.d_state + c] * x_inj[c];
            }
            z_act[j] = blk.activation.eval(acc);
        }
        let mut h_next = vec![0.0_f64; blk.d_state];
        for r in 0..blk.d_state {
            let base = r * blk.d_hidden;
            let mut acc = blk.b_out[r];
            for j in 0..blk.d_hidden {
                acc += blk.w_out[base + j] * z_act[j];
            }
            h_next[r] = if blk.has_residual {
                h[r] + blk.alpha * acc
            } else {
                blk.alpha * acc
            };
        }
        h_next
    }

    pub fn coda(&self, h: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0_f64; self.d_out];
        for r in 0..self.d_out {
            let base = r * self.d_state;
            let mut acc = self.coda_b[r];
            for c in 0..self.d_state {
                acc += self.coda_w[base + c] * h[c];
            }
            y[r] = acc;
        }
        y
    }

    /// Deterministic forward pass running the shared block exactly `loops` times.
    pub fn forward_vec(&self, x: &[f64], loops: usize) -> Vec<f64> {
        assert_eq!(x.len(), self.d_in);
        let mut h = self.prelude(x);
        let x_inj = if self.block.d_inject == self.d_in {
            x
        } else {
            &[]
        };
        for _ in 0..loops {
            h = self.step(&h, x_inj);
        }
        self.coda(&h)
    }

    /// Dynamic early-exit forward pass (Ouro / LoopFormer style):
    /// stops at the earliest step `t >= 1` where `||h_t - h_{t-1}||_inf <= eta`.
    pub fn forward_with_exit_gate(
        &self,
        x: &[f64],
        max_loops: usize,
        eta: f64,
    ) -> (Vec<f64>, usize, f64) {
        assert_eq!(x.len(), self.d_in);
        let mut h = self.prelude(x);
        let x_inj = if self.block.d_inject == self.d_in {
            x
        } else {
            &[]
        };
        let mut last_delta = 0.0_f64;
        let mut executed = 0usize;
        for _ in 0..max_loops {
            let h_next = self.step(&h, x_inj);
            last_delta = h
                .iter()
                .zip(&h_next)
                .map(|(a, b)| (b - a).abs())
                .fold(0.0_f64, f64::max);
            h = h_next;
            executed += 1;
            if last_delta <= eta {
                break;
            }
        }
        (self.coda(&h), executed, last_delta)
    }

    /// Exactly unrolls a `ReLU` `LoopedModel` for `loops` iterations into a `DeepReLUMLP`
    /// using the T86 skip-pair identity (`u = ReLU(u) - ReLU(-u)`) and ReLU idempotence
    /// (`ReLU(ReLU(u)) = ReLU(u)`).
    ///
    /// Because the unrolled `DeepReLUMLP` is mathematically identical to `forward_vec(x, loops)`
    /// on all real inputs, downstream `DifferentialZonotope` (SISM + Branch-and-Bound) can
    /// certify continuous equivalence across arbitrary hidden widths, orderings, rescalings,
    /// and even differing loop counts!
    pub fn unroll_relu_to_deep_mlp(&self, loops: usize) -> Result<DeepReLUMLP, CompilerDiagnostic> {
        let blk = &self.block;
        if blk.activation != LoopedActivation::ReLU {
            return Err(CompilerDiagnostic::new(
                FailureCategory::IrRepresentationLimit,
                "looped_unroll_to_deep_mlp",
                "Exact unrolling to DeepReLUMLP currently supports LoopedActivation::ReLU only",
                None,
                None,
            ));
        }
        if blk.d_inject != 0 && blk.d_inject != self.d_in {
            return Err(CompilerDiagnostic::new(
                FailureCategory::IrRepresentationLimit,
                "looped_unroll_to_deep_mlp",
                format!(
                    "Unsupported d_inject={} (expected 0 or d_in={})",
                    blk.d_inject, self.d_in
                ),
                None,
                None,
            ));
        }
        if blk.d_state != self.d_state {
            return Err(CompilerDiagnostic::new(
                FailureCategory::IrRepresentationLimit,
                "looped_unroll_to_deep_mlp",
                "block.d_state must equal model.d_state",
                None,
                None,
            ));
        }

        let d_in = self.d_in;
        let d_s = self.d_state;
        let d_out = self.d_out;
        let d_h = blk.d_hidden;
        let d_inj = blk.d_inject;
        let in_w = d_s + d_inj;

        // Zero-loop degenerate case: pure affine readout of prelude
        if loops == 0 {
            let mut weight = vec![0.0_f64; d_out * d_in];
            let mut bias = self.coda_b.clone();
            for o in 0..d_out {
                for s in 0..d_s {
                    let cw = self.coda_w[o * d_s + s];
                    bias[o] += cw * self.prelude_b[s];
                    for c in 0..d_in {
                        weight[o * d_in + c] += cw * self.prelude_w[s * d_in + c];
                    }
                }
            }
            return Ok(DeepReLUMLP {
                d_in,
                layers: vec![DeepDenseLayer {
                    in_dim: d_in,
                    out_dim: d_out,
                    weight,
                    bias,
                    is_relu: false,
                }],
            });
        }

        let carry_h = blk.has_residual;
        let carry_x = d_inj == d_in;
        let h_off = d_h;
        let x_off = d_h + if carry_h { 2 * d_s } else { 0 };
        let layer_w = x_off + if carry_x { 2 * d_in } else { 0 };

        let mut layers = Vec::with_capacity(loops + 1);

        // Layer 0: [z_0; (h_pos_0, h_neg_0); (x_pos, x_neg)]
        let mut w0 = vec![0.0_f64; layer_w * d_in];
        let mut b0 = vec![0.0_f64; layer_w];
        for j in 0..d_h {
            let mut bj = blk.b_in[j];
            for s in 0..d_s {
                let wh = blk.w_in[j * in_w + s];
                bj += wh * self.prelude_b[s];
                for c in 0..d_in {
                    w0[j * d_in + c] += wh * self.prelude_w[s * d_in + c];
                }
            }
            if carry_x {
                for c in 0..d_in {
                    w0[j * d_in + c] += blk.w_in[j * in_w + d_s + c];
                }
            }
            b0[j] = bj;
        }
        if carry_h {
            for s in 0..d_s {
                let rp = h_off + s;
                let rn = h_off + d_s + s;
                b0[rp] = self.prelude_b[s];
                b0[rn] = -self.prelude_b[s];
                for c in 0..d_in {
                    let pv = self.prelude_w[s * d_in + c];
                    w0[rp * d_in + c] = pv;
                    w0[rn * d_in + c] = -pv;
                }
            }
        }
        if carry_x {
            for c in 0..d_in {
                w0[(x_off + c) * d_in + c] = 1.0;
                w0[(x_off + d_in + c) * d_in + c] = -1.0;
            }
        }
        layers.push(DeepDenseLayer {
            in_dim: d_in,
            out_dim: layer_w,
            weight: w0,
            bias: b0,
            is_relu: true,
        });

        // Layers 1..loops: substitute h_t = (h_pos - h_neg) + alpha * (W_out @ z_{t-1} + b_out)
        for _ in 1..loops {
            let mut wt = vec![0.0_f64; layer_w * layer_w];
            let mut bt = vec![0.0_f64; layer_w];
            for j in 0..d_h {
                let mut bj = blk.b_in[j];
                for s in 0..d_s {
                    let wh = blk.w_in[j * in_w + s];
                    bj += wh * blk.alpha * blk.b_out[s];
                    for k in 0..d_h {
                        wt[j * layer_w + k] += wh * blk.alpha * blk.w_out[s * d_h + k];
                    }
                    if carry_h {
                        wt[j * layer_w + h_off + s] += wh;
                        wt[j * layer_w + h_off + d_s + s] -= wh;
                    }
                }
                if carry_x {
                    for c in 0..d_in {
                        let wx = blk.w_in[j * in_w + d_s + c];
                        wt[j * layer_w + x_off + c] += wx;
                        wt[j * layer_w + x_off + d_in + c] -= wx;
                    }
                }
                bt[j] = bj;
            }
            if carry_h {
                for s in 0..d_s {
                    let rp = h_off + s;
                    let rn = h_off + d_s + s;
                    let bs = blk.alpha * blk.b_out[s];
                    bt[rp] = bs;
                    bt[rn] = -bs;
                    for k in 0..d_h {
                        let w_sk = blk.alpha * blk.w_out[s * d_h + k];
                        wt[rp * layer_w + k] = w_sk;
                        wt[rn * layer_w + k] = -w_sk;
                    }
                    wt[rp * layer_w + h_off + s] = 1.0;
                    wt[rp * layer_w + h_off + d_s + s] = -1.0;
                    wt[rn * layer_w + h_off + s] = -1.0;
                    wt[rn * layer_w + h_off + d_s + s] = 1.0;
                }
            }
            if carry_x {
                // ReLU idempotence on non-negative skip channels
                for c in 0..d_in {
                    let rp = x_off + c;
                    let rn = x_off + d_in + c;
                    wt[rp * layer_w + rp] = 1.0;
                    wt[rn * layer_w + rn] = 1.0;
                }
            }
            layers.push(DeepDenseLayer {
                in_dim: layer_w,
                out_dim: layer_w,
                weight: wt,
                bias: bt,
                is_relu: true,
            });
        }

        // Readout layer: y = coda_w @ h_R + coda_b
        let mut wr = vec![0.0_f64; d_out * layer_w];
        let mut br = self.coda_b.clone();
        for o in 0..d_out {
            for s in 0..d_s {
                let cw = self.coda_w[o * d_s + s];
                br[o] += cw * blk.alpha * blk.b_out[s];
                for k in 0..d_h {
                    wr[o * layer_w + k] += cw * blk.alpha * blk.w_out[s * d_h + k];
                }
                if carry_h {
                    wr[o * layer_w + h_off + s] += cw;
                    wr[o * layer_w + h_off + d_s + s] -= cw;
                }
            }
        }
        layers.push(DeepDenseLayer {
            in_dim: layer_w,
            out_dim: d_out,
            weight: wr,
            bias: br,
            is_relu: false,
        });

        Ok(DeepReLUMLP { d_in, layers })
    }
}

// ---------------------------------------------------------------------------
// 1. Bounded Cerune HIR `while` Loop -> LoopedModel Analytical Lowering
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct LoopSymUnit {
    /// Coefficients over `[h; x0..x_{d-1}]`
    coeffs: Vec<f64>,
    bias: f64,
}

#[derive(Debug, Clone)]
struct LoopSymExpr {
    /// Coefficients over `[h; x0..x_{d-1}]`
    lin: Vec<f64>,
    /// Output weights on each extracted `ReLU` unit in the shared loop step
    unit_w: Vec<f64>,
    bias: f64,
}

impl LoopSymExpr {
    fn constant(total_in: usize, c: f64) -> Self {
        Self {
            lin: vec![0.0; total_in],
            unit_w: Vec::new(),
            bias: c,
        }
    }

    fn var(total_in: usize, idx: usize) -> Self {
        let mut lin = vec![0.0; total_in];
        lin[idx] = 1.0;
        Self {
            lin,
            unit_w: Vec::new(),
            bias: 0.0,
        }
    }

    fn is_constant(&self) -> bool {
        self.lin.iter().all(|v| v.abs() <= 1.0e-15) && self.unit_w.iter().all(|v| v.abs() <= 1.0e-15)
    }

    fn has_units(&self) -> bool {
        self.unit_w.iter().any(|v| v.abs() > 1.0e-15)
    }

    fn add(&self, other: &Self) -> Self {
        let nu = self.unit_w.len().max(other.unit_w.len());
        let mut unit_w = vec![0.0_f64; nu];
        for (i, &v) in self.unit_w.iter().enumerate() {
            unit_w[i] += v;
        }
        for (i, &v) in other.unit_w.iter().enumerate() {
            unit_w[i] += v;
        }
        Self {
            lin: self
                .lin
                .iter()
                .zip(&other.lin)
                .map(|(a, b)| a + b)
                .collect(),
            unit_w,
            bias: self.bias + other.bias,
        }
    }

    fn scale(&self, s: f64) -> Self {
        Self {
            lin: self.lin.iter().map(|v| v * s).collect(),
            unit_w: self.unit_w.iter().map(|v| v * s).collect(),
            bias: self.bias * s,
        }
    }

    fn sub(&self, other: &Self) -> Self {
        self.add(&other.scale(-1.0))
    }
}

fn is_relu_helper(f: &FunctionDefinition) -> bool {
    if f.name != "relu" || f.parameters.len() != 1 || f.return_type != ReturnType::Value(Type::F64) {
        return false;
    }
    f.parameters[0].ty == Type::F64
}

fn eval_loop_expr(
    expr: &Expr,
    total_in: usize,
    env: &HashMap<BindingId, LoopSymExpr>,
    relu_ids: &[FunctionId],
    units: &mut Vec<LoopSymUnit>,
) -> Result<LoopSymExpr, CompilerDiagnostic> {
    match &expr.kind {
        ExprKind::Float { text } => {
            let v: f64 = text.parse().map_err(|_| {
                CompilerDiagnostic::new(
                    FailureCategory::SourceSyntaxOrTypeError,
                    "looped_hir_to_nn",
                    format!("Invalid float literal `{text}`"),
                    Some(expr.id.0),
                    Some(expr.span),
                )
            })?;
            Ok(LoopSymExpr::constant(total_in, v))
        }
        ExprKind::Variable { id, name } => env.get(id).cloned().ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "looped_hir_to_nn",
                format!("Unbound variable `{name}` in looped recurrence"),
                Some(expr.id.0),
                Some(expr.span),
            )
        }),
        ExprKind::Unary {
            op: UnaryOp::Negate,
            value,
        } => Ok(eval_loop_expr(value, total_in, env, relu_ids, units)?.scale(-1.0)),
        ExprKind::Binary { op, left, right } => {
            let l = eval_loop_expr(left, total_in, env, relu_ids, units)?;
            let r = eval_loop_expr(right, total_in, env, relu_ids, units)?;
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
                            "looped_hir_to_nn",
                            "Nonlinear product in looped step cannot be lowered exactly to 1-layer ReLU block",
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
                            "looped_hir_to_nn",
                            "Division by non-constant or zero expression in looped step",
                            Some(expr.id.0),
                            Some(expr.span),
                        ))
                    }
                }
                _ => Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "looped_hir_to_nn",
                    format!("Unsupported binary op `{op:?}` in looped recurrence"),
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
            let arg = eval_loop_expr(&arguments[0], total_in, env, relu_ids, units)?;
            if arg.has_units() {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::IrRepresentationLimit,
                    "looped_hir_to_nn",
                    "Nested relu(relu(...)) inside a single recurrent block step is unsupported; split state or unroll",
                    Some(expr.id.0),
                    Some(expr.span),
                ));
            }
            if arg.is_constant() {
                return Ok(LoopSymExpr::constant(total_in, arg.bias.max(0.0)));
            }
            let idx = units.len();
            units.push(LoopSymUnit {
                coeffs: arg.lin,
                bias: arg.bias,
            });
            let mut unit_w = vec![0.0_f64; idx + 1];
            unit_w[idx] = 1.0;
            Ok(LoopSymExpr {
                lin: vec![0.0; total_in],
                unit_w,
                bias: 0.0,
            })
        }
        ExprKind::Call { function_name, .. } => Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "looped_hir_to_nn",
            format!("Unverified call `{function_name}` inside looped recurrence"),
            Some(expr.id.0),
            Some(expr.span),
        )),
        other => Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "looped_hir_to_nn",
            format!("Unsupported expression `{other:?}` in looped recurrence"),
            Some(expr.id.0),
            Some(expr.span),
        )),
    }
}

fn parse_const_int_expr(expr: &Expr) -> Option<i64> {
    match &expr.kind {
        ExprKind::Integer(v) => i64::try_from(*v).ok(),
        ExprKind::Unary {
            op: UnaryOp::Negate,
            value,
        } => parse_const_int_expr(value).map(|v| -v),
        _ => None,
    }
}

fn check_counter_increment(stmt: &Statement, counter_id: BindingId) -> bool {
    match &stmt.kind {
        StatementKind::Assignment { target, value } if target.id == counter_id => {
            match &value.kind {
                ExprKind::Binary {
                    op: BinaryOp::Add,
                    left,
                    right,
                } => {
                    let is_var_left =
                        matches!(&left.kind, ExprKind::Variable { id, .. } if *id == counter_id);
                    let is_one_right = parse_const_int_expr(right) == Some(1);
                    let is_var_right =
                        matches!(&right.kind, ExprKind::Variable { id, .. } if *id == counter_id);
                    let is_one_left = parse_const_int_expr(left) == Some(1);
                    (is_var_left && is_one_right) || (is_var_right && is_one_left)
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Analytically compiles a bounded Cerune HIR `while t < R { h = step(h, x); t = t + 1; }`
/// recurrence function into a weight-tied `LoopedModel` (`Prelude -> LoopedBlock x R -> Coda`).
///
/// Unbounded loops, non-unit counter increments, or unsupported constructs are explicitly
/// rejected with `FailureCategory::SourceExpressivenessOrUnsupportedConstruct` (`F2`).
pub fn compile_bounded_loop_hir_to_looped_model(
    program: &Program,
    function_name: &str,
) -> Result<LoopedModel, CompilerDiagnostic> {
    let relu_ids: Vec<FunctionId> = program
        .function_definitions
        .iter()
        .filter(|f| is_relu_helper(f))
        .map(|f| f.id)
        .collect();

    let func = program
        .function_definitions
        .iter()
        .find(|f| f.name == function_name && f.lowering.is_none())
        .ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "looped_hir_to_nn",
                format!("Function `{function_name}` not found in Cerune HIR"),
                None,
                None,
            )
        })?;

    if func.return_type != ReturnType::Value(Type::F64) || func.parameters.is_empty() {
        return Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "looped_hir_to_nn",
            "Looped HIR function must take >= 1 f64 parameters and return f64",
            None,
            Some(func.span),
        ));
    }
    let d_in = func.parameters.len();
    let total_in = 1 + d_in; // [h; x0..x_{d-1}]

    let mut pre_env: HashMap<BindingId, LoopSymExpr> = HashMap::new();
    for (idx, p) in func.parameters.iter().enumerate() {
        if p.ty != Type::F64 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "looped_hir_to_nn",
                format!("Parameter `{}` must be f64", p.name),
                None,
                Some(p.span),
            ));
        }
        pre_env.insert(p.id, LoopSymExpr::var(total_in, 1 + idx));
    }

    let mut state_id: Option<BindingId> = None;
    let mut state_init: Option<LoopSymExpr> = None;
    let mut counter_id: Option<BindingId> = None;
    let mut while_stmt: Option<(&Expr, &[Statement], usize, cerune_lang::source::Span)> = None;
    let mut loop_idx_pos = 0usize;

    for (pos, stmt) in func.body.iter().enumerate() {
        match &stmt.kind {
            StatementKind::Binding { id, ty, value, .. } if *ty == Type::F64 => {
                let mut dummy_units = Vec::new();
                let init_expr = eval_loop_expr(value, total_in, &pre_env, &relu_ids, &mut dummy_units)?;
                if init_expr.has_units() {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::IrRepresentationLimit,
                        "looped_hir_to_nn",
                        "Prelude state initialization must be affine over inputs",
                        Some(stmt.id.0),
                        Some(stmt.span),
                    ));
                }
                state_id = Some(*id);
                state_init = Some(init_expr.clone());
                pre_env.insert(*id, init_expr);
            }
            StatementKind::Binding { id, ty, value, .. } if matches!(ty, Type::Integer(_)) => {
                if parse_const_int_expr(value) != Some(0) {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                        "looped_hir_to_nn",
                        "Loop counter must initialize to 0",
                        Some(stmt.id.0),
                        Some(stmt.span),
                    ));
                }
                counter_id = Some(*id);
            }
            StatementKind::While { condition, body } => {
                while_stmt = Some((condition, body.as_slice(), stmt.id.0, stmt.span));
                loop_idx_pos = pos;
                break;
            }
            _ => {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "looped_hir_to_nn",
                    "Unsupported statement before bounded while loop",
                    Some(stmt.id.0),
                    Some(stmt.span),
                ));
            }
        }
    }

    let (state_id, state_init) = match (state_id, state_init) {
        (Some(id), Some(init)) => (id, init),
        _ => {
            return Err(CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "looped_hir_to_nn",
                "Missing mutable f64 state binding before while loop",
                None,
                Some(func.span),
            ));
        }
    };
    let counter_id = counter_id.ok_or_else(|| {
        CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "looped_hir_to_nn",
            "Missing integer loop counter binding before while loop",
            None,
            Some(func.span),
        )
    })?;
    let (cond, body, while_node_id, while_span) = while_stmt.ok_or_else(|| {
        CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "looped_hir_to_nn",
            "No bounded while loop found in function",
            None,
            Some(func.span),
        )
    })?;

    // Parse bounded loop condition `t < R` or `t <= R_minus_1`
    let loop_bound: usize = match &cond.kind {
        ExprKind::Binary { op, left, right } => {
            let is_ctr = matches!(&left.kind, ExprKind::Variable { id, .. } if *id == counter_id);
            let r_val = parse_const_int_expr(right);
            match (is_ctr, op, r_val) {
                (true, BinaryOp::Less, Some(r)) if r >= 1 => r as usize,
                (true, BinaryOp::LessEqual, Some(r)) if r >= 0 => (r + 1) as usize,
                _ => {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                        "looped_hir_to_nn",
                        "While condition must be a statically bounded `counter < R` (R >= 1)",
                        Some(while_node_id),
                        Some(while_span),
                    ));
                }
            }
        }
        _ => {
            return Err(CompilerDiagnostic::new(
                FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                "looped_hir_to_nn",
                "Unbounded or non-comparison while condition is rejected (F2)",
                Some(while_node_id),
                Some(while_span),
            ));
        }
    };

    // Build symbolic environment inside loop body: state -> var(0), x_j -> var(1+j)
    let mut step_env: HashMap<BindingId, LoopSymExpr> = HashMap::new();
    for (idx, p) in func.parameters.iter().enumerate() {
        step_env.insert(p.id, LoopSymExpr::var(total_in, 1 + idx));
    }
    step_env.insert(state_id, LoopSymExpr::var(total_in, 0));

    let mut units: Vec<LoopSymUnit> = Vec::new();
    let mut saw_increment = false;
    for stmt in body {
        if check_counter_increment(stmt, counter_id) {
            if saw_increment {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "looped_hir_to_nn",
                    "Duplicate counter increment in while body",
                    Some(stmt.id.0),
                    Some(stmt.span),
                ));
            }
            saw_increment = true;
            continue;
        }
        match &stmt.kind {
            StatementKind::Binding { id, ty, value, .. } if *ty == Type::F64 => {
                let v = eval_loop_expr(value, total_in, &step_env, &relu_ids, &mut units)?;
                step_env.insert(*id, v);
            }
            StatementKind::Assignment { target, value } if target.id == state_id => {
                let v = eval_loop_expr(value, total_in, &step_env, &relu_ids, &mut units)?;
                step_env.insert(state_id, v);
            }
            StatementKind::Assignment { target, value } if target.id != counter_id => {
                let v = eval_loop_expr(value, total_in, &step_env, &relu_ids, &mut units)?;
                step_env.insert(target.id, v);
            }
            _ => {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "looped_hir_to_nn",
                    "Unsupported statement inside bounded while loop body",
                    Some(stmt.id.0),
                    Some(stmt.span),
                ));
            }
        }
    }
    if !saw_increment {
        return Err(CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "looped_hir_to_nn",
            "Bounded while loop must end with `counter = counter + 1` (F2)",
            Some(while_node_id),
            Some(while_span),
        ));
    }

    let step_expr = step_env.get(&state_id).unwrap().clone();
    // Separate residual identity `1.0 * h` if present to emit a clean residual block!
    let has_residual = (step_expr.lin[0] - 1.0).abs() <= 1.0e-12
        || step_expr.lin.iter().any(|v| v.abs() > 1.0e-15);
    let mut rem_lin = step_expr.lin.clone();
    if has_residual {
        rem_lin[0] -= 1.0;
    }

    // Build exact ReLU block weights for `rem_lin . [h; x] + sum unit_w_k * ReLU(u_k) + bias`
    let has_rem_lin = rem_lin.iter().any(|v| v.abs() > 1.0e-15);
    let extra_skip = if has_rem_lin { 2 } else { 0 };
    let d_hidden = units.len() + extra_skip;
    let d_inject = if units.iter().any(|u| u.coeffs[1..].iter().any(|v| v.abs() > 1.0e-15))
        || rem_lin[1..].iter().any(|v| v.abs() > 1.0e-15)
    {
        d_in
    } else {
        0
    };
    let in_w = 1 + d_inject;
    let mut w_in = vec![0.0_f64; d_hidden * in_w];
    let mut b_in = vec![0.0_f64; d_hidden];
    let mut w_out = vec![0.0_f64; d_hidden];

    let mut row = 0usize;
    if has_rem_lin {
        // Exact affine skip-pair: rem = ReLU(rem) - ReLU(-rem)
        for c in 0..in_w {
            w_in[row * in_w + c] = rem_lin[c];
            w_in[(row + 1) * in_w + c] = -rem_lin[c];
        }
        w_out[row] = 1.0;
        w_out[row + 1] = -1.0;
        row += 2;
    }
    for (k, u) in units.iter().enumerate() {
        for c in 0..in_w {
            w_in[row * in_w + c] = u.coeffs[c];
        }
        b_in[row] = u.bias;
        w_out[row] = *step_expr.unit_w.get(k).unwrap_or(&0.0);
        row += 1;
    }

    // Parse post-loop return coda `return a * h + b;`
    let mut coda_env: HashMap<BindingId, LoopSymExpr> = HashMap::new();
    coda_env.insert(state_id, LoopSymExpr::var(total_in, 0));
    let mut coda_expr: Option<LoopSymExpr> = None;
    for stmt in &func.body[loop_idx_pos + 1..] {
        match &stmt.kind {
            StatementKind::Return { value: Some(v) } => {
                let mut dummy = Vec::new();
                let ce = eval_loop_expr(v, total_in, &coda_env, &relu_ids, &mut dummy)?;
                if ce.has_units() || ce.lin[1..].iter().any(|x| x.abs() > 1.0e-15) {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::IrRepresentationLimit,
                        "looped_hir_to_nn",
                        "Post-loop coda must be an affine readout of state variable `h`",
                        Some(stmt.id.0),
                        Some(stmt.span),
                    ));
                }
                coda_expr = Some(ce);
                break;
            }
            _ => {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
                    "looped_hir_to_nn",
                    "Only `return <affine(h)>` is supported after while loop",
                    Some(stmt.id.0),
                    Some(stmt.span),
                ));
            }
        }
    }
    let coda_expr = coda_expr.ok_or_else(|| {
        CompilerDiagnostic::new(
            FailureCategory::SourceExpressivenessOrUnsupportedConstruct,
            "looped_hir_to_nn",
            "Missing return statement after bounded while loop",
            None,
            Some(func.span),
        )
    })?;

    Ok(LoopedModel {
        d_in,
        d_state: 1,
        d_out: 1,
        default_loops: loop_bound,
        prelude_w: state_init.lin[1..].to_vec(),
        prelude_b: vec![state_init.bias],
        block: LoopedBlock {
            d_state: 1,
            d_inject,
            d_hidden: d_hidden.max(1),
            activation: LoopedActivation::ReLU,
            has_residual,
            alpha: 1.0,
            w_in: if d_hidden == 0 { vec![0.0; in_w] } else { w_in },
            b_in: if d_hidden == 0 { vec![0.0] } else { b_in },
            w_out: if d_hidden == 0 { vec![0.0] } else { w_out },
            b_out: vec![step_expr.bias],
        },
        coda_w: vec![coda_expr.lin[0]],
        coda_b: vec![coda_expr.bias],
    })
}

/// Emits clean, re-compilable Cerune Source with a real bounded `while` loop
/// matching the weight-tied `LoopedModel` (supports `d_state == 1`, `d_out == 1`, `ReLU`).
pub fn reconstruct_looped_cerune_source(model: &LoopedModel, fn_name: &str) -> String {
    let mut s = String::new();
    s.push_str("// Reconstructed by Nerune Looped Transformer bidirectional compiler\n");
    s.push_str("fn relu(z: f64) -> f64 {\n    if z > 0.0 {\n        return z;\n    }\n    return 0.0;\n}\n\n");
    let params: Vec<String> = (0..model.d_in).map(|j| format!("x{j}: f64")).collect();
    s.push_str(&format!("fn {fn_name}({}) -> f64 {{\n", params.join(", ")));
    // Prelude
    let mut init_terms = vec![format!("{:.17}", model.prelude_b[0])];
    for c in 0..model.d_in {
        let w = model.prelude_w[c];
        if w != 0.0 {
            init_terms.push(format!("({:.17}) * x{c}", w));
        }
    }
    s.push_str(&format!("    mut h: f64 = {};\n", init_terms.join(" + ")));
    s.push_str("    mut t: i64 = 0;\n");
    s.push_str(&format!("    while t < {} {{\n", model.default_loops));
    let blk = &model.block;
    let in_w = blk.d_state + blk.d_inject;
    let mut acc_terms = vec![format!("{:.17}", blk.b_out[0])];
    for j in 0..blk.d_hidden {
        let wo = blk.w_out[j];
        if wo == 0.0 {
            continue;
        }
        let mut pre_terms = vec![format!("{:.17}", blk.b_in[j])];
        let wh = blk.w_in[j * in_w];
        if wh != 0.0 {
            pre_terms.push(format!("({:.17}) * h", wh));
        }
        for c in 0..blk.d_inject {
            let wx = blk.w_in[j * in_w + 1 + c];
            if wx != 0.0 {
                pre_terms.push(format!("({:.17}) * x{c}", wx));
            }
        }
        acc_terms.push(format!("({:.17}) * relu({})", wo, pre_terms.join(" + ")));
    }
    let body_rhs = if blk.has_residual {
        format!("h + ({:.17}) * ({})", blk.alpha, acc_terms.join(" + "))
    } else {
        format!("({:.17}) * ({})", blk.alpha, acc_terms.join(" + "))
    };
    s.push_str(&format!("        h = {body_rhs};\n"));
    s.push_str("        t = t + 1;\n");
    s.push_str("    }\n");
    s.push_str(&format!(
        "    return ({:.17}) * h + ({:.17});\n}}\n",
        model.coda_w[0], model.coda_b[0]
    ));
    s
}

// ---------------------------------------------------------------------------
// 2. Continuous-Domain r-Step Looped Differential Verification
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopedDiffReport {
    pub loops: usize,
    pub status: DiffVerifyStatus,
    pub eps_tolerance: f64,
    pub naive_independent_ibp_ub: f64,
    pub coupled_loop_diff_ibp_ub: f64,
    pub tightness_gain_vs_naive: f64,
    pub step_lipschitz_ub: f64,
    pub step_perturbation_ub: f64,
    pub geometric_lipschitz_bound: f64,
    pub is_banach_contraction: bool,
    pub uniform_all_depth_bound: Option<f64>,
    pub counterexample: Option<CounterexampleWitness>,
}

fn affine_row_ibp(row: &[f64], bias: f64, lo: &[f64], hi: &[f64]) -> (f64, f64) {
    let mut l_acc = bias;
    let mut u_acc = bias;
    for c in 0..row.len() {
        let w = row[c];
        if w >= 0.0 {
            l_acc += w * lo[c];
            u_acc += w * hi[c];
        } else {
            l_acc += w * hi[c];
            u_acc += w * lo[c];
        }
    }
    let m = t8_row_f64_safety_margin(row, bias, lo, hi);
    (l_acc - m, u_acc + m)
}

fn same_looped_shape(a: &LoopedModel, b: &LoopedModel) -> bool {
    a.d_in == b.d_in
        && a.d_state == b.d_state
        && a.d_out == b.d_out
        && a.block.d_inject == b.block.d_inject
        && a.block.d_hidden == b.block.d_hidden
        && a.block.activation == b.block.activation
        && a.block.has_residual == b.block.has_residual
}

/// Computes the exact coupled differential bound across `loops` recurrent steps of
/// two weight-tied `LoopedModel`s over `[lo, hi]`, plus one-step Lipschitz / Banach
/// contraction bound (Lean 4 Theorems T96–T98).
pub fn verify_looped_differential_box(
    a: &LoopedModel,
    b: &LoopedModel,
    lo: &[f64],
    hi: &[f64],
    loops: usize,
    eps_tolerance: f64,
) -> Result<LoopedDiffReport, CompilerDiagnostic> {
    if !same_looped_shape(a, b) || lo.len() != a.d_in || hi.len() != a.d_in {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "looped_diff_verify",
            "Incompatible LoopedModel shapes or domain box dimension",
            None,
            None,
        ));
    }

    // Concrete witness probe first (corners + midpoint)
    let mut cands = vec![
        lo.to_vec(),
        hi.to_vec(),
        (0..a.d_in).map(|j| 0.5 * (lo[j] + hi[j])).collect(),
    ];
    for j in 0..a.d_in {
        let mut c1 = lo.to_vec();
        c1[j] = hi[j];
        cands.push(c1);
        let mut c2 = hi.to_vec();
        c2[j] = lo[j];
        cands.push(c2);
    }
    let mut ce: Option<CounterexampleWitness> = None;
    for x in cands {
        let ya = a.forward_vec(&x, loops);
        let yb = b.forward_vec(&x, loops);
        let md = ya
            .iter()
            .zip(&yb)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f64, f64::max);
        if md > eps_tolerance {
            ce = Some(CounterexampleWitness {
                x,
                output_a: ya,
                output_b: yb,
                max_abs_diff: md,
            });
            break;
        }
    }

    // Prelude intervals
    let d_s = a.d_state;
    let d_inj = a.block.d_inject;
    let in_w = d_s + d_inj;
    let d_h = a.block.d_hidden;

    let mut ha_l = vec![0.0_f64; d_s];
    let mut ha_u = vec![0.0_f64; d_s];
    let mut hb_l = vec![0.0_f64; d_s];
    let mut hb_u = vec![0.0_f64; d_s];
    let mut dh_l = vec![0.0_f64; d_s];
    let mut dh_u = vec![0.0_f64; d_s];
    for r in 0..d_s {
        let base = r * a.d_in;
        let ra = &a.prelude_w[base..base + a.d_in];
        let rb = &b.prelude_w[base..base + b.d_in];
        let (al, au) = affine_row_ibp(ra, a.prelude_b[r], lo, hi);
        let (bl, bu) = affine_row_ibp(rb, b.prelude_b[r], lo, hi);
        ha_l[r] = al;
        ha_u[r] = au;
        hb_l[r] = bl;
        hb_u[r] = bu;
        let db = a.prelude_b[r] - b.prelude_b[r];
        let dw: Vec<f64> = (0..a.d_in).map(|c| ra[c] - rb[c]).collect();
        if db == 0.0 && dw.iter().all(|&v| v == 0.0) {
            dh_l[r] = 0.0;
            dh_u[r] = 0.0;
        } else {
            let (dl, du) = affine_row_ibp(&dw, db, lo, hi);
            dh_l[r] = dl;
            dh_u[r] = du;
        }
    }
    let dh0_max = dh_l
        .iter()
        .zip(&dh_u)
        .map(|(l, u)| l.abs().max(u.abs()))
        .fold(0.0_f64, f64::max);

    let mut max_step_lip = 0.0_f64;
    let mut max_step_delta = 0.0_f64;

    for _ in 0..loops {
        // Concatenate [h; x_inj]
        let mut ia_l = ha_l.clone();
        let mut ia_u = ha_u.clone();
        let mut ib_l = hb_l.clone();
        let mut ib_u = hb_u.clone();
        let mut di_l = dh_l.clone();
        let mut di_u = dh_u.clone();
        if d_inj > 0 {
            ia_l.extend_from_slice(lo);
            ia_u.extend_from_slice(hi);
            ib_l.extend_from_slice(lo);
            ib_u.extend_from_slice(hi);
            di_l.extend(vec![0.0; d_inj]);
            di_u.extend(vec![0.0; d_inj]);
        }

        let mut za_l = vec![0.0_f64; d_h];
        let mut za_u = vec![0.0_f64; d_h];
        let mut zb_l = vec![0.0_f64; d_h];
        let mut zb_u = vec![0.0_f64; d_h];
        let mut da_l = vec![0.0_f64; d_h];
        let mut da_u = vec![0.0_f64; d_h];
        let mut step_max_deriv = vec![0.0_f64; d_h];
        let mut hidden_pert = vec![0.0_f64; d_h];

        for j in 0..d_h {
            let base = j * in_w;
            let ra = &a.block.w_in[base..base + in_w];
            let rb = &b.block.w_in[base..base + in_w];
            let (pl_a, pu_a) = affine_row_ibp(ra, a.block.b_in[j], &ia_l, &ia_u);
            let (pl_b, pu_b) = affine_row_ibp(rb, b.block.b_in[j], &ib_l, &ib_u);
            let db = a.block.b_in[j] - b.block.b_in[j];
            let dw: Vec<f64> = (0..in_w).map(|c| ra[c] - rb[c]).collect();
            let exact_zero = db == 0.0
                && dw.iter().all(|&v| v == 0.0)
                && (0..in_w).all(|c| ra[c] == 0.0 || (di_l[c] == 0.0 && di_u[c] == 0.0));
            let (zd_l, zd_u) = if exact_zero {
                (0.0, 0.0)
            } else {
                let (t1l, t1u) = affine_row_ibp(ra, db, &di_l, &di_u);
                let (t2l, t2u) = affine_row_ibp(&dw, 0.0, &ib_l, &ib_u);
                (t1l + t2l, t1u + t2u)
            };

            let (dw_b_l, dw_b_u) = affine_row_ibp(&dw, db, &ib_l, &ib_u);
            let d_in_j = dw_b_l.abs().max(dw_b_u.abs());
            let s_max = a
                .block
                .activation
                .max_abs_deriv_on(pl_a.min(pl_b), pu_a.max(pu_b));
            step_max_deriv[j] = s_max;
            hidden_pert[j] = s_max * d_in_j;

            match a.block.activation.as_smooth() {
                None => {
                    let ya = (pl_a.max(0.0), pu_a.max(0.0));
                    let yb = (pl_b.max(0.0), pu_b.max(0.0));
                    za_l[j] = ya.0;
                    za_u[j] = ya.1;
                    zb_l[j] = yb.0;
                    zb_u[j] = yb.1;
                    if pu_a <= 0.0 && pu_b <= 0.0 {
                        da_l[j] = 0.0;
                        da_u[j] = 0.0;
                    } else if pl_a >= 0.0 && pl_b >= 0.0 {
                        da_l[j] = zd_l;
                        da_u[j] = zd_u;
                    } else {
                        let lip_l = zd_l.min(0.0);
                        let lip_u = zd_u.max(0.0);
                        let hl = ya.0 - yb.1;
                        let hu = ya.1 - yb.0;
                        let il = lip_l.max(hl);
                        let iu = lip_u.min(hu);
                        if il <= iu {
                            da_l[j] = il;
                            da_u[j] = iu;
                        } else {
                            da_l[j] = lip_l;
                            da_u[j] = lip_u;
                        }
                    }
                }
                Some(sact) => {
                    let (ya, yb, yd) = coupled_smooth_act_diff_interval(
                        sact, pl_a, pu_a, pl_b, pu_b, zd_l, zd_u,
                    );
                    za_l[j] = ya.0;
                    za_u[j] = ya.1;
                    zb_l[j] = yb.0;
                    zb_u[j] = yb.1;
                    da_l[j] = yd.0;
                    da_u[j] = yd.1;
                }
            }
        }

        // One-step infinity-norm Lipschitz constant L_step (Lean 4 T98)
        for r in 0..d_s {
            let mut row_lip = 0.0_f64;
            let mut row_pert = (a.block.alpha * a.block.b_out[r] - b.block.alpha * b.block.b_out[r]).abs();
            for c in 0..d_s {
                let mut col_sum = 0.0_f64;
                for j in 0..d_h {
                    let wo = a.block.alpha * a.block.w_out[r * d_h + j];
                    let wi = a.block.w_in[j * in_w + c];
                    col_sum += wo.abs() * step_max_deriv[j] * wi.abs();
                }
                let diag = if a.block.has_residual && r == c { 1.0 } else { 0.0 };
                row_lip += diag + col_sum;
            }
            for j in 0..d_h {
                let wo_a = a.block.alpha * a.block.w_out[r * d_h + j];
                let wo_b = b.block.alpha * b.block.w_out[r * d_h + j];
                let z_abs = zb_l[j].abs().max(zb_u[j].abs());
                row_pert += wo_a.abs() * hidden_pert[j] + (wo_a - wo_b).abs() * z_abs;
            }
            max_step_lip = max_step_lip.max(row_lip);
            max_step_delta = max_step_delta.max(row_pert);
        }

        // Propagate coupled state difference
        let mut nha_l = vec![0.0_f64; d_s];
        let mut nha_u = vec![0.0_f64; d_s];
        let mut nhb_l = vec![0.0_f64; d_s];
        let mut nhb_u = vec![0.0_f64; d_s];
        let mut ndh_l = vec![0.0_f64; d_s];
        let mut ndh_u = vec![0.0_f64; d_s];
        for r in 0..d_s {
            let base = r * d_h;
            let oa: Vec<f64> = a.block.w_out[base..base + d_h]
                .iter()
                .map(|w| a.block.alpha * w)
                .collect();
            let ob: Vec<f64> = b.block.w_out[base..base + d_h]
                .iter()
                .map(|w| b.block.alpha * w)
                .collect();
            let ba = a.block.alpha * a.block.b_out[r];
            let bb = b.block.alpha * b.block.b_out[r];
            let (fa_l, fa_u) = affine_row_ibp(&oa, ba, &za_l, &za_u);
            let (fb_l, fb_u) = affine_row_ibp(&ob, bb, &zb_l, &zb_u);
            let dw_o: Vec<f64> = (0..d_h).map(|j| oa[j] - ob[j]).collect();
            let db_o = ba - bb;
            let exact_zero = db_o == 0.0
                && dw_o.iter().all(|&v| v == 0.0)
                && (0..d_h).all(|j| oa[j] == 0.0 || (da_l[j] == 0.0 && da_u[j] == 0.0))
                && (!a.block.has_residual || (dh_l[r] == 0.0 && dh_u[r] == 0.0));
            let (df_l, df_u) = if exact_zero {
                (0.0, 0.0)
            } else {
                let (t1l, t1u) = affine_row_ibp(&oa, db_o, &da_l, &da_u);
                let (t2l, t2u) = affine_row_ibp(&dw_o, 0.0, &zb_l, &zb_u);
                let res_l = if a.block.has_residual { dh_l[r] } else { 0.0 };
                let res_u = if a.block.has_residual { dh_u[r] } else { 0.0 };
                (res_l + t1l + t2l, res_u + t1u + t2u)
            };
            if a.block.has_residual {
                nha_l[r] = ha_l[r] + fa_l;
                nha_u[r] = ha_u[r] + fa_u;
                nhb_l[r] = hb_l[r] + fb_l;
                nhb_u[r] = hb_u[r] + fb_u;
            } else {
                nha_l[r] = fa_l;
                nha_u[r] = fa_u;
                nhb_l[r] = fb_l;
                nhb_u[r] = fb_u;
            }
            ndh_l[r] = df_l;
            ndh_u[r] = df_u;
        }
        ha_l = nha_l;
        ha_u = nha_u;
        hb_l = nhb_l;
        hb_u = nhb_u;
        dh_l = ndh_l;
        dh_u = ndh_u;
    }

    // Coda readout bounds
    let mut naive_ub = 0.0_f64;
    let mut coupled_ub = 0.0_f64;
    let mut coda_lip = 0.0_f64;
    let mut coda_pert = 0.0_f64;
    for r in 0..a.d_out {
        let base = r * d_s;
        let ra = &a.coda_w[base..base + d_s];
        let rb = &b.coda_w[base..base + d_s];
        let (ya_l, ya_u) = affine_row_ibp(ra, a.coda_b[r], &ha_l, &ha_u);
        let (yb_l, yb_u) = affine_row_ibp(rb, b.coda_b[r], &hb_l, &hb_u);
        naive_ub = naive_ub.max((ya_u - yb_l).abs().max((yb_u - ya_l).abs()));

        let dw: Vec<f64> = (0..d_s).map(|c| ra[c] - rb[c]).collect();
        let db = a.coda_b[r] - b.coda_b[r];
        let exact_zero = db == 0.0
            && dw.iter().all(|&v| v == 0.0)
            && (0..d_s).all(|c| ra[c] == 0.0 || (dh_l[c] == 0.0 && dh_u[c] == 0.0));
        let (dy_l, dy_u) = if exact_zero {
            (0.0, 0.0)
        } else {
            let (t1l, t1u) = affine_row_ibp(ra, db, &dh_l, &dh_u);
            let (t2l, t2u) = affine_row_ibp(&dw, 0.0, &hb_l, &hb_u);
            (t1l + t2l, t1u + t2u)
        };
        coupled_ub = coupled_ub.max(dy_l.abs().max(dy_u.abs()));

        let l_r: f64 = ra.iter().map(|v| v.abs()).sum();
        coda_lip = coda_lip.max(l_r);
        let (p_l, p_u) = affine_row_ibp(&dw, db, &hb_l, &hb_u);
        coda_pert = coda_pert.max(p_l.abs().max(p_u.abs()));
    }

    // Closed-form geometric bound (Lean 4 T96 & T97)
    let mut geom = 0.0_f64;
    let mut pow_l = 1.0_f64;
    for _ in 0..loops {
        geom += pow_l;
        pow_l *= max_step_lip;
    }
    let state_geom_ub = pow_l * dh0_max + max_step_delta * geom;
    let geom_out_ub = coda_lip * state_geom_ub + coda_pert;
    let is_contraction = max_step_lip < 1.0;
    let uniform_bound = if is_contraction && dh0_max == 0.0 {
        Some(coda_lip * (max_step_delta / (1.0 - max_step_lip)) + coda_pert)
    } else {
        None
    };

    let status = if ce.is_some() {
        DiffVerifyStatus::RefutedWithCounterexample
    } else if coupled_ub <= eps_tolerance {
        DiffVerifyStatus::VerifiedEquivalent
    } else {
        DiffVerifyStatus::InconclusiveWithinBudget
    };

    Ok(LoopedDiffReport {
        loops,
        status,
        eps_tolerance,
        naive_independent_ibp_ub: naive_ub,
        coupled_loop_diff_ibp_ub: coupled_ub,
        tightness_gain_vs_naive: if coupled_ub > 0.0 {
            naive_ub / coupled_ub
        } else {
            f64::INFINITY
        },
        step_lipschitz_ub: max_step_lip,
        step_perturbation_ub: max_step_delta,
        geometric_lipschitz_bound: geom_out_ub,
        is_banach_contraction: is_contraction,
        uniform_all_depth_bound: uniform_bound,
        counterexample: ce,
    })
}

/// DeepLoop Residual-Scaling Stability Audit (comparing unscaled `alpha=1.0`,
/// DeepLoop `beta=(8*R)^(-1/2)`, and `1/R` on the exact same shared block over `[lo, hi]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepLoopStabilityPoint {
    pub loops: usize,
    pub unscaled_alpha1_ub: f64,
    pub deeploop_inv_sqrt_ub: f64,
    pub mean_step_inv_r_ub: f64,
}

pub fn audit_deeploop_residual_scaling(
    base_model: &LoopedModel,
    lo: &[f64],
    hi: &[f64],
    loop_counts: &[usize],
) -> Vec<DeepLoopStabilityPoint> {
    let eval_norm_ub = |m: &LoopedModel, r: usize| -> f64 {
        let mut h_l = vec![0.0_f64; m.d_state];
        let mut h_u = vec![0.0_f64; m.d_state];
        for i in 0..m.d_state {
            let (l, u) = affine_row_ibp(
                &m.prelude_w[i * m.d_in..(i + 1) * m.d_in],
                m.prelude_b[i],
                lo,
                hi,
            );
            h_l[i] = l;
            h_u[i] = u;
        }
        let in_w = m.block.d_state + m.block.d_inject;
        for _ in 0..r {
            let mut inp_l = h_l.clone();
            let mut inp_u = h_u.clone();
            if m.block.d_inject > 0 {
                inp_l.extend_from_slice(lo);
                inp_u.extend_from_slice(hi);
            }
            let mut a_l = vec![0.0_f64; m.block.d_hidden];
            let mut a_u = vec![0.0_f64; m.block.d_hidden];
            for j in 0..m.block.d_hidden {
                let (pl, pu) = affine_row_ibp(
                    &m.block.w_in[j * in_w..(j + 1) * in_w],
                    m.block.b_in[j],
                    &inp_l,
                    &inp_u,
                );
                let (yl, yu) = m.block.activation.eval_interval(pl, pu);
                a_l[j] = yl;
                a_u[j] = yu;
            }
            let mut nh_l = vec![0.0_f64; m.d_state];
            let mut nh_u = vec![0.0_f64; m.d_state];
            for i in 0..m.d_state {
                let oa: Vec<f64> = m.block.w_out[i * m.block.d_hidden..(i + 1) * m.block.d_hidden]
                    .iter()
                    .map(|w| m.block.alpha * w)
                    .collect();
                let (fl, fu) = affine_row_ibp(&oa, m.block.alpha * m.block.b_out[i], &a_l, &a_u);
                nh_l[i] = if m.block.has_residual { h_l[i] + fl } else { fl };
                nh_u[i] = if m.block.has_residual { h_u[i] + fu } else { fu };
            }
            h_l = nh_l;
            h_u = nh_u;
        }
        h_l.iter()
            .zip(&h_u)
            .map(|(l, u)| l.abs().max(u.abs()))
            .fold(0.0_f64, f64::max)
    };

    loop_counts
        .iter()
        .map(|&r| {
            let mut m1 = base_model.clone();
            m1.block.alpha = 1.0;
            let mut m_dl = base_model.clone();
            m_dl.block.alpha = (8.0 * (r.max(1) as f64)).powf(-0.5);
            let mut m_inv = base_model.clone();
            m_inv.block.alpha = 1.0 / (r.max(1) as f64);
            DeepLoopStabilityPoint {
                loops: r,
                unscaled_alpha1_ub: eval_norm_ub(&m1, r),
                deeploop_inv_sqrt_ub: eval_norm_ub(&m_dl, r),
                mean_step_inv_r_ub: eval_norm_ub(&m_inv, r),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 3. Verified-iWSP (CEGIS Counterexample-Guided) Feedback Harness
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedIwspFeedback {
    pub accepted: bool,
    pub failure_category: Option<FailureCategory>,
    pub compiled_params: Option<usize>,
    pub diff_status: Option<DiffVerifyStatus>,
    pub max_diff_ub: Option<f64>,
    pub counterexample: Option<CounterexampleWitness>,
    pub feedback_message: String,
}

/// Evaluates a candidate weight-space program written in Cerune Source against a reference
/// `LoopedModel` specification over continuous domain `[lo, hi]`, returning concrete
/// `CounterexampleWitness` diagnostics (upgrading iWSP `arXiv:2611.18114` from LLM-audit-only
/// to continuous-domain CEGIS verification).
pub fn verified_iwsp_check_looped_candidate(
    candidate_cerune_source: &str,
    fn_name: &str,
    spec: &LoopedModel,
    lo: &[f64],
    hi: &[f64],
    eps_tolerance: f64,
) -> VerifiedIwspFeedback {
    let hir = match cerune_lang::compile_to_ir(candidate_cerune_source) {
        Ok(p) => p,
        Err(e) => {
            return VerifiedIwspFeedback {
                accepted: false,
                failure_category: Some(FailureCategory::SourceSyntaxOrTypeError),
                compiled_params: None,
                diff_status: None,
                max_diff_ub: None,
                counterexample: None,
                feedback_message: format!("Candidate failed Cerune frontend compilation: {e:?}"),
            };
        }
    };
    let cand_model = match compile_bounded_loop_hir_to_looped_model(&hir, fn_name) {
        Ok(m) => m,
        Err(diag) => {
            return VerifiedIwspFeedback {
                accepted: false,
                failure_category: Some(diag.category),
                compiled_params: None,
                diff_status: None,
                max_diff_ub: None,
                counterexample: None,
                feedback_message: diag.to_string(),
            };
        }
    };
    let params = cand_model.total_params();
    if let Ok(rep) = verify_looped_differential_box(
        spec,
        &cand_model,
        lo,
        hi,
        spec.default_loops,
        eps_tolerance,
    ) {
        let accepted = rep.status == DiffVerifyStatus::VerifiedEquivalent;
        let msg = if accepted {
            format!(
                "ACCEPTED: verified continuous-domain equivalence (max_diff_ub={:.3e} <= {:.3e}, params={params})",
                rep.max_diff_upper_bound_compat(),
                eps_tolerance
            )
        } else if let Some(ref witness) = rep.counterexample {
            format!(
                "REFUTED: concrete witness x={:?} yields |spec-cand|={:.6} > {:.3e}; refine weight program",
                witness.x, witness.max_abs_diff, eps_tolerance
            )
        } else {
            format!(
                "INCONCLUSIVE: upper bound {:.3e} > {:.3e}; tighten weight program or subdivide box",
                rep.coupled_loop_diff_ibp_ub, eps_tolerance
            )
        };
        return VerifiedIwspFeedback {
            accepted,
            failure_category: if accepted {
                None
            } else {
                Some(FailureCategory::UnverifiableOrGuaranteeFailure)
            },
            compiled_params: Some(params),
            diff_status: Some(rep.status),
            max_diff_ub: Some(rep.coupled_loop_diff_ibp_ub),
            counterexample: rep.counterexample,
            feedback_message: msg,
        };
    }

    // Fallback when candidate has a different hidden width: sound corner + midpoint probe
    let mut cands = vec![
        lo.to_vec(),
        hi.to_vec(),
        (0..spec.d_in).map(|j| 0.5 * (lo[j] + hi[j])).collect(),
    ];
    for j in 0..spec.d_in {
        let mut c1 = lo.to_vec();
        c1[j] = hi[j];
        cands.push(c1);
    }
    let mut worst_w: Option<CounterexampleWitness> = None;
    let mut worst_d = 0.0_f64;
    for x in cands {
        let ys = spec.forward_vec(&x, spec.default_loops);
        let yc = cand_model.forward_vec(&x, cand_model.default_loops);
        let md = ys
            .iter()
            .zip(&yc)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f64, f64::max);
        if md > worst_d {
            worst_d = md;
            worst_w = Some(CounterexampleWitness {
                x,
                output_a: ys,
                output_b: yc,
                max_abs_diff: md,
            });
        }
    }
    let status = if worst_d > eps_tolerance {
        DiffVerifyStatus::RefutedWithCounterexample
    } else {
        DiffVerifyStatus::InconclusiveWithinBudget
    };
    VerifiedIwspFeedback {
        accepted: false,
        failure_category: Some(FailureCategory::UnverifiableOrGuaranteeFailure),
        compiled_params: Some(params),
        diff_status: Some(status),
        max_diff_ub: Some(worst_d),
        counterexample: if worst_d > eps_tolerance { worst_w } else { None },
        feedback_message: format!(
            "Cross-shape candidate could not be coupled-IBP verified (probe max_diff={worst_d:.6})"
        ),
    }
}

impl LoopedDiffReport {
    fn max_diff_upper_bound_compat(&self) -> f64 {
        self.coupled_loop_diff_ibp_ub
    }
}

/// Structured CLI report emitted by `nerune-neir verified-iwsp`.
///
/// Combines sound continuous-domain verification (`DifferentialZonotope` + SISM +
/// Branch-and-Bound, using exact `unroll_relu_to_deep_mlp` for weight-tied loops) with
/// an optional sparse finite-grid check to empirically measure `CE22` false-pass rates
/// during live LLM CEGIS loops.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedIwspCliReport {
    pub mode: String,
    pub accepted: bool,
    pub failure_category: Option<FailureCategory>,
    pub compiled_params: Option<usize>,
    pub hidden_depth: Option<usize>,
    pub default_loops: Option<usize>,
    pub diff_status: Option<DiffVerifyStatus>,
    pub max_diff_ub: Option<f64>,
    pub boxes_evaluated: Option<usize>,
    pub finite_grid_points_checked: usize,
    pub finite_grid_max_err: Option<f64>,
    pub finite_grid_passed: bool,
    pub finite_grid_false_pass: bool,
    pub step_lipschitz_ub: Option<f64>,
    pub is_banach_contraction: Option<bool>,
    pub counterexample: Option<CounterexampleWitness>,
    pub witness_bundle: Vec<CounterexampleWitness>,
    pub feedback_message: String,
}

fn collect_diverse_witness_bundle_deep(
    spec: &DeepReLUMLP,
    cand: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
    eps_tol: f64,
    primary: Option<&CounterexampleWitness>,
    max_witnesses: usize,
) -> Vec<CounterexampleWitness> {
    if spec.d_in != cand.d_in || spec.output_dim() != cand.output_dim() || max_witnesses == 0 {
        return Vec::new();
    }
    let mut bundle: Vec<CounterexampleWitness> = Vec::new();
    let is_dup = |x: &[f64], existing: &[CounterexampleWitness]| -> bool {
        existing.iter().any(|w| {
            w.x.iter()
                .zip(x)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
                <= 1.0e-9
        })
    };
    if let Some(p) = primary {
        if p.max_abs_diff > eps_tol {
            bundle.push(p.clone());
        }
    }
    let d = lo.len();
    let mut probes: Vec<Vec<f64>> = vec![
        lo.to_vec(),
        hi.to_vec(),
        (0..d).map(|j| 0.5 * (lo[j] + hi[j])).collect(),
        (0..d).map(|j| 0.75 * lo[j] + 0.25 * hi[j]).collect(),
        (0..d).map(|j| 0.25 * lo[j] + 0.75 * hi[j]).collect(),
    ];
    for j in 0..d {
        let mut c1 = lo.to_vec();
        c1[j] = hi[j];
        probes.push(c1);
        let mut c2 = hi.to_vec();
        c2[j] = lo[j];
        probes.push(c2);
    }
    for x in probes {
        if bundle.len() >= max_witnesses {
            break;
        }
        if is_dup(&x, &bundle) {
            continue;
        }
        let ya = spec.forward_vec(&x);
        let yb = cand.forward_vec(&x);
        let md = ya
            .iter()
            .zip(&yb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if md > eps_tol {
            bundle.push(CounterexampleWitness {
                x,
                output_a: ya,
                output_b: yb,
                max_abs_diff: md,
            });
        }
    }
    bundle
}

fn grid_points_in_box(lo: &[f64], hi: &[f64], grid_n: usize) -> Vec<Vec<f64>> {
    if lo.is_empty() || grid_n == 0 {
        return Vec::new();
    }
    let mut axes: Vec<Vec<f64>> = Vec::with_capacity(lo.len());
    let mut total = 1usize;
    for (&l, &u) in lo.iter().zip(hi) {
        total = total.saturating_mul(grid_n);
        if total > 10_000 {
            // Defensively avoid combinatorial blowup in high dimensions
            return vec![
                lo.to_vec(),
                (0..lo.len()).map(|j| 0.5 * (lo[j] + hi[j])).collect(),
                hi.to_vec(),
            ];
        }
        if grid_n == 1 {
            axes.push(vec![0.5 * (l + u)]);
        } else {
            let vals: Vec<f64> = (0..grid_n)
                .map(|i| l + (u - l) * (i as f64) / ((grid_n - 1) as f64))
                .collect();
            axes.push(vals);
        }
    }
    let mut pts = vec![Vec::with_capacity(lo.len())];
    for axis in &axes {
        let mut next = Vec::with_capacity(pts.len() * axis.len());
        for p in &pts {
            for &v in axis {
                let mut q = p.clone();
                q.push(v);
                next.push(q);
            }
        }
        pts = next;
    }
    pts
}

fn eval_finite_grid_deep(
    spec: &DeepReLUMLP,
    cand: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
    grid_n: usize,
    eps_tol: f64,
) -> (usize, Option<f64>, bool) {
    if spec.d_in != cand.d_in || spec.output_dim() != cand.output_dim() {
        return (0, None, false);
    }
    let pts = grid_points_in_box(lo, hi, grid_n);
    if pts.is_empty() {
        return (0, None, false);
    }
    let mut max_err = 0.0_f64;
    for x in &pts {
        let ys = spec.forward_vec(x);
        let yc = cand.forward_vec(x);
        let md = ys
            .iter()
            .zip(&yc)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        max_err = max_err.max(md);
    }
    (pts.len(), Some(max_err), max_err <= eps_tol)
}

/// Continuously verifies a candidate deep ReLU Cerune source program against a spec
/// `DeepReLUMLP` using `DifferentialZonotope` (SISM + Branch-and-Bound), while also
/// measuring a sparse finite-grid check to expose `CE22` false passes.
#[allow(clippy::too_many_arguments)]
pub fn verified_iwsp_verify_deep_candidate_sism(
    candidate_cerune_source: &str,
    cand_fn: &str,
    spec: &DeepReLUMLP,
    lo: &[f64],
    hi: &[f64],
    eps_tol: f64,
    max_boxes: usize,
    max_depth: usize,
    grid_n: usize,
) -> VerifiedIwspCliReport {
    let hir = match cerune_lang::compile_to_ir(candidate_cerune_source) {
        Ok(p) => p,
        Err(e) => {
            return VerifiedIwspCliReport {
                mode: "deep".to_string(),
                accepted: false,
                failure_category: Some(FailureCategory::SourceSyntaxOrTypeError),
                compiled_params: None,
                hidden_depth: None,
                default_loops: None,
                diff_status: None,
                max_diff_ub: None,
                boxes_evaluated: None,
                finite_grid_points_checked: 0,
                finite_grid_max_err: None,
                finite_grid_passed: false,
                finite_grid_false_pass: false,
                step_lipschitz_ub: None,
                is_banach_contraction: None,
                counterexample: None,
                witness_bundle: Vec::new(),
                feedback_message: format!("Candidate failed Cerune frontend compilation: {e:?}"),
            };
        }
    };
    let cand_fns: Vec<&str> = cand_fn
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let cand = match compile_multi_output_hir_to_deep_mlp(&hir, &cand_fns, max_depth) {
        Ok(m) => m,
        Err(diag) => {
            return VerifiedIwspCliReport {
                mode: "deep".to_string(),
                accepted: false,
                failure_category: Some(diag.category),
                compiled_params: None,
                hidden_depth: None,
                default_loops: None,
                diff_status: None,
                max_diff_ub: None,
                boxes_evaluated: None,
                finite_grid_points_checked: 0,
                finite_grid_max_err: None,
                finite_grid_passed: false,
                finite_grid_false_pass: false,
                step_lipschitz_ub: None,
                is_banach_contraction: None,
                counterexample: None,
                witness_bundle: Vec::new(),
                feedback_message: diag.to_string(),
            };
        }
    };

    let params = cand.total_params();
    let depth = cand.hidden_depth();
    let (grid_cnt, grid_err, grid_ok) = eval_finite_grid_deep(spec, &cand, lo, hi, grid_n, eps_tol);

    match verify_differential_equivalence(
        spec,
        &cand,
        lo,
        hi,
        eps_tol,
        DiffVerifyMode::DifferentialZonotope,
        max_boxes,
    ) {
        Ok(mut rep) => {
            if rep.status == DiffVerifyStatus::InconclusiveWithinBudget && spec.output_dim() == 1 {
                // Theorem T106 (`rewrite_and_certify_triangle_sound`): align both spec and cand
                // to canonical hemisphere/depth form via certified SISM simplification, then bound
                // `|spec - cand| <= e_spec + e_cand + e_aligned` fail-closed.
                let simp_tol = (eps_tol * 0.1).min(1.0e-6);
                let simp_boxes = max_boxes.max(512);
                if let (Ok((spec_c, r_spec)), Ok((cand_c, r_cand))) = (
                    crate::ir_simplify::simplify_deep_mlp_certified(
                        spec, lo, hi, simp_tol, simp_boxes, None, false,
                    ),
                    crate::ir_simplify::simplify_deep_mlp_certified(
                        &cand, lo, hi, simp_tol, simp_boxes, None, false,
                    ),
                ) {
                    if r_spec.certified && r_cand.certified {
                        let rem_tol = (eps_tol - r_spec.max_diff_ub - r_cand.max_diff_ub).max(0.0);
                        if rem_tol > 0.0 {
                            if let Ok(dv_c) = verify_differential_equivalence(
                                &spec_c,
                                &cand_c,
                                lo,
                                hi,
                                rem_tol,
                                DiffVerifyMode::DifferentialZonotope,
                                max_boxes,
                            ) {
                                let tri_ub = r_spec.max_diff_ub
                                    + r_cand.max_diff_ub
                                    + dv_c.max_diff_upper_bound;
                                if dv_c.status == DiffVerifyStatus::VerifiedEquivalent
                                    && tri_ub <= eps_tol
                                {
                                    rep.status = DiffVerifyStatus::VerifiedEquivalent;
                                    rep.max_diff_upper_bound = tri_ub;
                                    rep.boxes_evaluated += r_spec.boxes_evaluated
                                        + r_cand.boxes_evaluated
                                        + dv_c.boxes_evaluated;
                                } else if tri_ub < rep.max_diff_upper_bound {
                                    rep.max_diff_upper_bound = tri_ub;
                                }
                            }
                        }
                    }
                }
            }
            let accepted = rep.status == DiffVerifyStatus::VerifiedEquivalent;
            let feedback_message = if accepted {
                format!(
                    "ACCEPTED: SISM DifferentialZonotope certified equivalence over domain (max_diff_ub={:.3e} <= {:.3e}, boxes={}, params={params}, depth={depth})",
                    rep.max_diff_upper_bound, eps_tol, rep.boxes_evaluated
                )
            } else if let Some(ref w) = rep.counterexample {
                format!(
                    "REFUTED: concrete counterexample x={:?} yields spec={:?} cand={:?} |spec-cand|={:.6} > {:.3e} (box_ub={:.3e}, boxes={})",
                    w.x, w.output_a, w.output_b, w.max_abs_diff, eps_tol, rep.max_diff_upper_bound, rep.boxes_evaluated
                )
            } else {
                format!(
                    "INCONCLUSIVE: DifferentialZonotope bound {:.3e} > {:.3e} after {} boxes; simplify or refine weights",
                    rep.max_diff_upper_bound, eps_tol, rep.boxes_evaluated
                )
            };
            let witness_bundle = if accepted {
                Vec::new()
            } else {
                collect_diverse_witness_bundle_deep(
                    spec,
                    &cand,
                    lo,
                    hi,
                    eps_tol,
                    rep.counterexample.as_ref(),
                    8,
                )
            };
            VerifiedIwspCliReport {
                mode: "deep".to_string(),
                accepted,
                failure_category: if accepted {
                    None
                } else {
                    Some(FailureCategory::UnverifiableOrGuaranteeFailure)
                },
                compiled_params: Some(params),
                hidden_depth: Some(depth),
                default_loops: None,
                diff_status: Some(rep.status),
                max_diff_ub: Some(rep.max_diff_upper_bound),
                boxes_evaluated: Some(rep.boxes_evaluated),
                finite_grid_points_checked: grid_cnt,
                finite_grid_max_err: grid_err,
                finite_grid_passed: grid_ok,
                finite_grid_false_pass: grid_ok && !accepted,
                step_lipschitz_ub: None,
                is_banach_contraction: None,
                counterexample: rep.counterexample,
                witness_bundle,
                feedback_message,
            }
        }
        Err(diag) => VerifiedIwspCliReport {
            mode: "deep".to_string(),
            accepted: false,
            failure_category: Some(diag.category),
            compiled_params: Some(params),
            hidden_depth: Some(depth),
            default_loops: None,
            diff_status: None,
            max_diff_ub: None,
            boxes_evaluated: None,
            finite_grid_points_checked: grid_cnt,
            finite_grid_max_err: grid_err,
            finite_grid_passed: grid_ok,
            finite_grid_false_pass: grid_ok,
            step_lipschitz_ub: None,
            is_banach_contraction: None,
            counterexample: None,
            witness_bundle: Vec::new(),
            feedback_message: diag.to_string(),
        },
    }
}

/// Continuously verifies a candidate bounded-loop Cerune source program against a spec
/// `LoopedModel` by exact `unroll_relu_to_deep_mlp` + `DifferentialZonotope` (SISM + B&B),
/// preserving `F2` rejection on unbounded loops while handling cross-width / cross-ordering /
/// cross-depth candidates soundly!
#[allow(clippy::too_many_arguments)]
pub fn verified_iwsp_verify_looped_candidate_sism(
    candidate_cerune_source: &str,
    cand_fn: &str,
    spec: &LoopedModel,
    lo: &[f64],
    hi: &[f64],
    eps_tol: f64,
    max_boxes: usize,
    grid_n: usize,
) -> VerifiedIwspCliReport {
    let hir = match cerune_lang::compile_to_ir(candidate_cerune_source) {
        Ok(p) => p,
        Err(e) => {
            return VerifiedIwspCliReport {
                mode: "looped".to_string(),
                accepted: false,
                failure_category: Some(FailureCategory::SourceSyntaxOrTypeError),
                compiled_params: None,
                hidden_depth: None,
                default_loops: None,
                diff_status: None,
                max_diff_ub: None,
                boxes_evaluated: None,
                finite_grid_points_checked: 0,
                finite_grid_max_err: None,
                finite_grid_passed: false,
                finite_grid_false_pass: false,
                step_lipschitz_ub: None,
                is_banach_contraction: None,
                counterexample: None,
                witness_bundle: Vec::new(),
                feedback_message: format!("Candidate failed Cerune frontend compilation: {e:?}"),
            };
        }
    };
    let cand = match compile_bounded_loop_hir_to_looped_model(&hir, cand_fn) {
        Ok(m) => m,
        Err(diag) => {
            return VerifiedIwspCliReport {
                mode: "looped".to_string(),
                accepted: false,
                failure_category: Some(diag.category),
                compiled_params: None,
                hidden_depth: None,
                default_loops: None,
                diff_status: None,
                max_diff_ub: None,
                boxes_evaluated: None,
                finite_grid_points_checked: 0,
                finite_grid_max_err: None,
                finite_grid_passed: false,
                finite_grid_false_pass: false,
                step_lipschitz_ub: None,
                is_banach_contraction: None,
                counterexample: None,
                witness_bundle: Vec::new(),
                feedback_message: diag.to_string(),
            };
        }
    };

    let params = cand.total_params();
    let cand_loops = cand.default_loops;
    let self_lip = verify_looped_differential_box(&cand, &cand, lo, hi, cand_loops, eps_tol)
        .ok()
        .map(|r| (r.step_lipschitz_ub, r.is_banach_contraction));

    let spec_deep = match spec.unroll_relu_to_deep_mlp(spec.default_loops) {
        Ok(m) => m,
        Err(diag) => {
            return VerifiedIwspCliReport {
                mode: "looped".to_string(),
                accepted: false,
                failure_category: Some(diag.category),
                compiled_params: Some(params),
                hidden_depth: None,
                default_loops: Some(cand_loops),
                diff_status: None,
                max_diff_ub: None,
                boxes_evaluated: None,
                finite_grid_points_checked: 0,
                finite_grid_max_err: None,
                finite_grid_passed: false,
                finite_grid_false_pass: false,
                step_lipschitz_ub: self_lip.map(|v| v.0),
                is_banach_contraction: self_lip.map(|v| v.1),
                counterexample: None,
                witness_bundle: Vec::new(),
                feedback_message: format!("Spec unroll failed: {diag}"),
            };
        }
    };
    let cand_deep = match cand.unroll_relu_to_deep_mlp(cand_loops) {
        Ok(m) => m,
        Err(diag) => {
            return VerifiedIwspCliReport {
                mode: "looped".to_string(),
                accepted: false,
                failure_category: Some(diag.category),
                compiled_params: Some(params),
                hidden_depth: None,
                default_loops: Some(cand_loops),
                diff_status: None,
                max_diff_ub: None,
                boxes_evaluated: None,
                finite_grid_points_checked: 0,
                finite_grid_max_err: None,
                finite_grid_passed: false,
                finite_grid_false_pass: false,
                step_lipschitz_ub: self_lip.map(|v| v.0),
                is_banach_contraction: self_lip.map(|v| v.1),
                counterexample: None,
                witness_bundle: Vec::new(),
                feedback_message: format!("Candidate unroll failed: {diag}"),
            };
        }
    };

    let depth = cand_deep.hidden_depth();
    let (grid_cnt, grid_err, grid_ok) =
        eval_finite_grid_deep(&spec_deep, &cand_deep, lo, hi, grid_n, eps_tol);

    match verify_differential_equivalence(
        &spec_deep,
        &cand_deep,
        lo,
        hi,
        eps_tol,
        DiffVerifyMode::DifferentialZonotope,
        max_boxes,
    ) {
        Ok(mut rep) => {
            if rep.status == DiffVerifyStatus::InconclusiveWithinBudget && spec.d_out == 1 {
                let simp_tol = (eps_tol * 0.1).min(1.0e-6);
                let simp_boxes = max_boxes.max(512);
                if let (Ok((spec_c, r_spec)), Ok((cand_c, r_cand))) = (
                    crate::ir_simplify::simplify_deep_mlp_certified(
                        &spec_deep, lo, hi, simp_tol, simp_boxes, None, false,
                    ),
                    crate::ir_simplify::simplify_deep_mlp_certified(
                        &cand_deep, lo, hi, simp_tol, simp_boxes, None, false,
                    ),
                ) {
                    if r_spec.certified && r_cand.certified {
                        let rem_tol = (eps_tol - r_spec.max_diff_ub - r_cand.max_diff_ub).max(0.0);
                        if rem_tol > 0.0 {
                            if let Ok(dv_c) = verify_differential_equivalence(
                                &spec_c,
                                &cand_c,
                                lo,
                                hi,
                                rem_tol,
                                DiffVerifyMode::DifferentialZonotope,
                                max_boxes,
                            ) {
                                let tri_ub = r_spec.max_diff_ub
                                    + r_cand.max_diff_ub
                                    + dv_c.max_diff_upper_bound;
                                if dv_c.status == DiffVerifyStatus::VerifiedEquivalent
                                    && tri_ub <= eps_tol
                                {
                                    rep.status = DiffVerifyStatus::VerifiedEquivalent;
                                    rep.max_diff_upper_bound = tri_ub;
                                    rep.boxes_evaluated += r_spec.boxes_evaluated
                                        + r_cand.boxes_evaluated
                                        + dv_c.boxes_evaluated;
                                } else if tri_ub < rep.max_diff_upper_bound {
                                    rep.max_diff_upper_bound = tri_ub;
                                }
                            }
                        }
                    }
                }
            }
            let accepted = rep.status == DiffVerifyStatus::VerifiedEquivalent;
            let feedback_message = if accepted {
                format!(
                    "ACCEPTED: unrolled SISM DifferentialZonotope certified equivalence across R={cand_loops} loop steps (max_diff_ub={:.3e} <= {:.3e}, boxes={}, params={params})",
                    rep.max_diff_upper_bound, eps_tol, rep.boxes_evaluated
                )
            } else if let Some(ref w) = rep.counterexample {
                format!(
                    "REFUTED: concrete counterexample x={:?} yields spec={:?} cand={:?} |spec-cand|={:.6} > {:.3e} (box_ub={:.3e}, loops={cand_loops}, boxes={})",
                    w.x, w.output_a, w.output_b, w.max_abs_diff, eps_tol, rep.max_diff_upper_bound, rep.boxes_evaluated
                )
            } else {
                format!(
                    "INCONCLUSIVE: unrolled DifferentialZonotope bound {:.3e} > {:.3e} after {} boxes (loops={cand_loops})",
                    rep.max_diff_upper_bound, eps_tol, rep.boxes_evaluated
                )
            };
            let witness_bundle = if accepted {
                Vec::new()
            } else {
                collect_diverse_witness_bundle_deep(
                    &spec_deep,
                    &cand_deep,
                    lo,
                    hi,
                    eps_tol,
                    rep.counterexample.as_ref(),
                    8,
                )
            };
            VerifiedIwspCliReport {
                mode: "looped".to_string(),
                accepted,
                failure_category: if accepted {
                    None
                } else {
                    Some(FailureCategory::UnverifiableOrGuaranteeFailure)
                },
                compiled_params: Some(params),
                hidden_depth: Some(depth),
                default_loops: Some(cand_loops),
                diff_status: Some(rep.status),
                max_diff_ub: Some(rep.max_diff_upper_bound),
                boxes_evaluated: Some(rep.boxes_evaluated),
                finite_grid_points_checked: grid_cnt,
                finite_grid_max_err: grid_err,
                finite_grid_passed: grid_ok,
                finite_grid_false_pass: grid_ok && !accepted,
                step_lipschitz_ub: self_lip.map(|v| v.0),
                is_banach_contraction: self_lip.map(|v| v.1),
                counterexample: rep.counterexample,
                witness_bundle,
                feedback_message,
            }
        }
        Err(diag) => VerifiedIwspCliReport {
            mode: "looped".to_string(),
            accepted: false,
            failure_category: Some(diag.category),
            compiled_params: Some(params),
            hidden_depth: Some(depth),
            default_loops: Some(cand_loops),
            diff_status: None,
            max_diff_ub: None,
            boxes_evaluated: None,
            finite_grid_points_checked: grid_cnt,
            finite_grid_max_err: grid_err,
            finite_grid_passed: grid_ok,
            finite_grid_false_pass: grid_ok,
            step_lipschitz_ub: self_lip.map(|v| v.0),
            is_banach_contraction: self_lip.map(|v| v.1),
            counterexample: None,
            witness_bundle: Vec::new(),
            feedback_message: diag.to_string(),
        },
    }
}

// Keep unused-import-free sanity helper for interval_mul_sound usage in future extensions
#[allow(dead_code)]
fn _keep_interval_mul_accessible(a: f64, b: f64) -> (f64, f64) {
    interval_mul_sound(a, a, b, b)
}
