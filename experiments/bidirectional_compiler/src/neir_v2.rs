//! Nerune IR v2 (`nerune-neir-v2`, `.neir`):
//! Extends NEIR v1 (`cpwl_1layer`, scalar) to:
//!   1. `cpwl_multi_output`: multi-output (`output_dim >= 1`) 1-layer CPWL (e.g., classification MLPs)
//!   2. `cpwl_deep_dag`: arbitrary-depth (`L >= 2`) ReLU DAG with residual `Add` / `Concat` & IBP dead chains
//!   3. `smooth_hybrid`: smooth activations (`Softplus`, `SiLU`, `GELU`, `Sigmoid`, `Tanh`) with explicit error bounds
//!
//! Designed as the clean structural bridge toward `tensor_graph` (VAE / GAN / Diffusion / Transformer)
//! while preserving 100% backward compatibility with `nerune-neir-v1`.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::deep_model::{DeepDenseLayer, DeepReLUMLP, certify_deep_dead_chain};
use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::neir::{
    CERUNE_PINNED_REV, ModelArtifactV1, ModelLayerV1, ModelProvenanceV1, NERUNE_COMPILER_VERSION,
    NeirDocument, NeirGuarantees, NeirProvenance, NeirReservedLanes, ReservedMetadataV1,
    TransformStep, canonicalize_f64, canonicalize_vec_f64, recommended_f64_dead_margin,
    sha256_prefixed, to_canonical_json_string,
};
use crate::semantic_ir::{DomainSpec, l2_norm};
use crate::smooth_model::{SmoothActivation, SmoothMLP};

pub const NEIR_SCHEMA_V2: &str = "nerune-neir-v2";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeirV2FunctionSig {
    pub name: String,
    pub input_dim: usize,
    pub output_dim: usize,
    pub param_names: Vec<String>,
    pub output_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeirV2Semantics {
    pub precision: String,
    pub real_vs_float: String,
    pub accumulation_order: String,
    pub approx_error_bound: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultiOutputPlane {
    pub plane_id: String,
    pub normal: Vec<f64>,
    pub offset: f64,
    pub output_slopes: Vec<f64>,
    pub raw_unit_index: Option<usize>,
    pub raw_weight_norm: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DagActivation {
    Identity,
    #[serde(rename = "relu")]
    ReLU,
    Softplus { beta: f64 },
    #[serde(rename = "silu")]
    SiLU,
    #[serde(rename = "gelu")]
    GELU,
    Sigmoid,
    Tanh,
    Exp,
}

impl DagActivation {
    pub fn is_smooth(self) -> bool {
        !matches!(self, Self::Identity | Self::ReLU)
    }

    pub fn eval(self, z: f64) -> f64 {
        match self {
            Self::Identity => z,
            Self::ReLU => {
                if z > 0.0 {
                    z
                } else {
                    0.0
                }
            }
            Self::Softplus { beta } => SmoothActivation::Softplus { beta }.eval(z),
            Self::SiLU => SmoothActivation::SiLU.eval(z),
            Self::GELU => SmoothActivation::GELU.eval(z),
            Self::Sigmoid => {
                if z >= 0.0 {
                    1.0 / (1.0 + (-z).exp())
                } else {
                    let e = z.exp();
                    e / (1.0 + e)
                }
            }
            Self::Tanh => z.tanh(),
            Self::Exp => z.clamp(-20.0, 20.0).exp(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DagOp {
    Input,
    Affine {
        in_dim: usize,
        out_dim: usize,
        /// Row-major `[out_dim * in_dim]`
        weight: Vec<f64>,
        bias: Vec<f64>,
    },
    Activation {
        activation: DagActivation,
    },
    /// Elementwise residual sum of two equal-dimension inputs (ResNet / Diffusion / Transformer skip).
    Add,
    /// Vector concatenation of 1+ inputs (UNet skip / VAE / multi-head concat).
    Concat,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DagNode {
    pub id: String,
    pub op: DagOp,
    pub inputs: Vec<String>,
    pub out_dim: usize,
}

/// Multi-dimensional Tensor Graph operation (foundation for VAE / GAN / Diffusion / Transformer).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum TensorOp {
    Input,
    Constant {
        values: Vec<f64>,
    },
    /// 2D matrix multiply `[M, K] @ [K, N] -> [M, N]` in deterministic left-to-right k-fold order.
    MatMul,
    /// Elementwise residual sum of two identical-shape tensors.
    Add,
    /// Elementwise product of two identical-shape tensors (e.g., VAE reparameterization `std * eps`, SwiGLU).
    Mul,
    /// Scalar multiplication.
    Scale {
        factor: f64,
    },
    /// 2D transpose `[R, C] -> [C, R]`.
    Transpose2D,
    /// Concatenate 2D tensors along last axis (`axis = -1`).
    ConcatLastAxis,
    /// Elementwise activation (`Identity`, `ReLU`, `Softplus`, `SiLU`, `GELU`, `Sigmoid`, `Tanh`).
    Activation {
        activation: DagActivation,
    },
    /// Row-wise LayerNorm `(x - mean) / sqrt(var + eps)` along last axis.
    LayerNorm {
        eps: f64,
    },
    /// Row-wise RMSNorm `x / sqrt(mean(x^2) + eps)` along last axis.
    RMSNorm {
        eps: f64,
    },
    /// Row-wise numerically stable Softmax along last axis.
    Softmax,
    /// Scaled Dot-Product Attention: `softmax((Q @ K^T) / sqrt(d_k)) @ V`.
    /// Inputs: `[Q, K, V]` with shapes `[seq_q, d_k]`, `[seq_k, d_k]`, `[seq_k, d_v]` -> `[seq_q, d_v]`.
    ScaledDotProductAttention,
    /// Exact lower-triangular Causal Scaled Dot-Product Attention (j <= i only, 0.0 future weight).
    /// Inputs: `[Q, K, V]` with shapes `[seq, d_k]`, `[seq, d_k]`, `[seq, d_v]` -> `[seq, d_v]`.
    CausalScaledDotProductAttention,
    /// Explicit-seed deterministic Park-Miller LCG + Box-Muller Gaussian noise
    /// matching Cerune `src/train/rng.ceru` (VAE / GAN / Diffusion).
    GaussianNoise {
        seed: i64,
        mean: f64,
        std: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorGraphNode {
    pub id: String,
    pub op: TensorOp,
    pub inputs: Vec<String>,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NeirV2Body {
    CpwlMultiOutput {
        /// `[output_dim][input_dim]`
        global_a: Vec<Vec<f64>>,
        /// `[output_dim]`
        global_b: Vec<f64>,
        planes: Vec<MultiOutputPlane>,
        reserved_lanes: NeirReservedLanes,
        negligible_error_upper_bound: f64,
    },
    CpwlDeepDag {
        nodes: Vec<DagNode>,
        output_node: String,
        deep_dead_chains: Vec<Vec<usize>>,
        quasi_dead_units: Vec<usize>,
        sharpness_gamma: Option<f64>,
    },
    SmoothHybrid {
        nodes: Vec<DagNode>,
        output_node: String,
        deep_dead_chains: Vec<Vec<usize>>,
        quasi_dead_units: Vec<usize>,
        sharpness_gamma: Option<f64>,
    },
    TensorGraph {
        nodes: Vec<TensorGraphNode>,
        output_node: String,
        /// Optional static memory budget (bytes = sum(numel(node)) * 8). Exceeding fails Verifier.
        memory_budget_bytes: Option<usize>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeirV2Document {
    pub schema: String,
    pub ir_kind: String,
    pub function: NeirV2FunctionSig,
    pub domain: DomainSpec,
    pub semantics: NeirV2Semantics,
    pub body: NeirV2Body,
    pub guarantees: NeirGuarantees,
    pub provenance: NeirProvenance,
    pub diagnostics: Vec<CompilerDiagnostic>,
    pub content_digest_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeirV2VerifierReport {
    pub valid: bool,
    pub content_digest_verified: bool,
    pub ir_kind: String,
    pub input_dim: usize,
    pub output_dim: usize,
    pub claimed_guarantee_level: String,
    pub effective_guarantee_level: String,
    pub downgraded_reason: Option<String>,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
}

fn check_canonical_f64(v: f64, label: &str, errors: &mut Vec<String>) {
    if !v.is_finite() {
        errors.push(format!("Non-finite value at `{label}`"));
    } else if v == 0.0 && v.is_sign_negative() {
        errors.push(format!("Non-canonical -0.0 at `{label}`"));
    }
}

fn row_softmax_2d(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        let base = r * cols;
        let mut max_v = a[base];
        for c in 1..cols {
            if a[base + c] > max_v {
                max_v = a[base + c];
            }
        }
        let mut sum_e = 0.0_f64;
        for c in 0..cols {
            let e = (a[base + c] - max_v).exp();
            out[base + c] = e;
            sum_e += e;
        }
        for c in 0..cols {
            let y = out[base + c] / sum_e;
            out[base + c] = if y == 0.0 { 0.0 } else { y };
        }
    }
    out
}

/// Deterministic Park-Miller LCG + Box-Muller Gaussian generator matching Cerune `src/train/rng.ceru`.
pub fn park_miller_box_muller(seed: i64, count: usize, mean: f64, std: f64) -> Vec<f64> {
    const M: i64 = 2_147_483_647;
    const A: i64 = 48_271;
    let mut s = seed % (M - 1);
    if s < 0 {
        s = -s;
    }
    let mut state = s + 1;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state = (state * A) % M;
        let u1 = ((state as f64) / (M as f64)).max(1.0e-12);
        state = (state * A) % M;
        let u2 = (state as f64) / (M as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let z = r * (std::f64::consts::TAU * u2).cos();
        let y = mean + std * z;
        out.push(if y == 0.0 { 0.0 } else { y });
    }
    out
}

fn canonicalize_dag_nodes(nodes: &mut [DagNode]) -> Result<(), CompilerDiagnostic> {
    for (i, node) in nodes.iter_mut().enumerate() {
        match &mut node.op {
            DagOp::Affine { weight, bias, .. } => {
                *weight = canonicalize_vec_f64(weight, &format!("nodes[{i}].weight"))?;
                *bias = canonicalize_vec_f64(bias, &format!("nodes[{i}].bias"))?;
            }
            DagOp::Activation {
                activation: DagActivation::Softplus { beta },
            } => {
                *beta = canonicalize_f64(*beta, &format!("nodes[{i}].activation.beta"))?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Bilinear gauge-invariant Attention circuits (`W_QK = W_Q W_K^T`, `W_OV = W_V W_O`, Elhage et al. 2021).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerCircuits {
    pub d_model: usize,
    /// Row-major `[d_model * d_model]` equal to `W_Q @ W_K^T`
    pub w_qk: Vec<f64>,
    /// Row-major `[d_model * d_model]` equal to `W_V @ W_O`
    pub w_ov: Vec<f64>,
}

/// Exact static resource cost summary for a NEIR v2 document (Phase 10c Neural HLS).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeirV2ResourceCost {
    pub param_count: usize,
    pub activation_floats: usize,
    pub static_memory_bytes: usize,
    pub estimated_flops: usize,
    pub reserved_dead_lanes: usize,
}

impl NeirV2Document {
    /// Extract bilinear gauge-invariant QK and OV circuit matrices from a Transformer `tensor_graph`.
    pub fn extract_transformer_circuits(&self) -> Result<TransformerCircuits, CompilerDiagnostic> {
        let NeirV2Body::TensorGraph { nodes, .. } = &self.body else {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "extract_transformer_circuits",
                format!("Expected tensor_graph, got `{}`", self.ir_kind),
                None,
                None,
            ));
        };
        let get_const = |id: &str| -> Result<(usize, usize, &[f64]), CompilerDiagnostic> {
            for n in nodes {
                if n.id == id {
                    if let TensorOp::Constant { values } = &n.op {
                        if n.shape.len() == 2 {
                            return Ok((n.shape[0], n.shape[1], values.as_slice()));
                        }
                    }
                }
            }
            Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "extract_transformer_circuits",
                format!("Missing 2D Constant node `{id}` in Transformer tensor_graph"),
                None,
                None,
            ))
        };
        let (dq0, dk, w_q) = get_const("w_q")?;
        let (dk0, dk2, w_k) = get_const("w_k")?;
        let (dv0, dv, w_v) = get_const("w_v")?;
        let (dv2, do_, w_o) = get_const("w_o")?;
        if dq0 != dk0 || dk != dk2 || dv0 != dq0 || dv != dv2 || do_ != dq0 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "extract_transformer_circuits",
                "Incompatible Transformer projection matrix shapes".to_string(),
                None,
                None,
            ));
        }
        let d = dq0;
        let mut w_qk = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                let mut acc = 0.0;
                for p in 0..dk {
                    acc += w_q[i * dk + p] * w_k[j * dk + p];
                }
                w_qk[i * d + j] = if acc == 0.0 { 0.0 } else { acc };
            }
        }
        let mut w_ov = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                let mut acc = 0.0;
                for p in 0..dv {
                    acc += w_v[i * dv + p] * w_o[p * d + j];
                }
                w_ov[i * d + j] = if acc == 0.0 { 0.0 } else { acc };
            }
        }
        Ok(TransformerCircuits {
            d_model: d,
            w_qk,
            w_ov,
        })
    }
}

impl NeirV2Document {
    pub fn compute_digest(&self) -> Result<String, CompilerDiagnostic> {
        let mut copy = self.clone();
        copy.content_digest_sha256.clear();
        let canonical = to_canonical_json_string(&copy)?;
        Ok(sha256_prefixed(canonical.as_bytes()))
    }

    pub fn finalize(mut self) -> Result<Self, CompilerDiagnostic> {
        self.domain.radius = canonicalize_f64(self.domain.radius, "domain.radius")?;
        if let Some(b) = self.semantics.approx_error_bound {
            self.semantics.approx_error_bound =
                Some(canonicalize_f64(b, "semantics.approx_error_bound")?);
        }
        match &mut self.body {
            NeirV2Body::CpwlMultiOutput {
                global_a,
                global_b,
                planes,
                reserved_lanes,
                negligible_error_upper_bound,
            } => {
                for (o, row) in global_a.iter_mut().enumerate() {
                    *row = canonicalize_vec_f64(row, &format!("body.global_a[{o}]"))?;
                }
                *global_b = canonicalize_vec_f64(global_b, "body.global_b")?;
                for (i, p) in planes.iter_mut().enumerate() {
                    p.normal = canonicalize_vec_f64(&p.normal, &format!("body.planes[{i}].normal"))?;
                    p.offset = canonicalize_f64(p.offset, &format!("body.planes[{i}].offset"))?;
                    p.output_slopes = canonicalize_vec_f64(
                        &p.output_slopes,
                        &format!("body.planes[{i}].output_slopes"),
                    )?;
                    if let Some(rn) = p.raw_weight_norm {
                        p.raw_weight_norm = Some(canonicalize_f64(
                            rn,
                            &format!("body.planes[{i}].raw_weight_norm"),
                        )?);
                    }
                }
                reserved_lanes.safety_margin_delta = canonicalize_f64(
                    reserved_lanes.safety_margin_delta,
                    "body.reserved_lanes.safety_margin_delta",
                )?;
                *negligible_error_upper_bound = canonicalize_f64(
                    *negligible_error_upper_bound,
                    "body.negligible_error_upper_bound",
                )?;
            }
            NeirV2Body::CpwlDeepDag {
                nodes,
                sharpness_gamma,
                ..
            }
            | NeirV2Body::SmoothHybrid {
                nodes,
                sharpness_gamma,
                ..
            } => {
                canonicalize_dag_nodes(nodes)?;
                if let Some(g) = *sharpness_gamma {
                    *sharpness_gamma = Some(canonicalize_f64(g, "body.sharpness_gamma")?);
                }
            }
            NeirV2Body::TensorGraph { nodes, .. } => {
                for (i, node) in nodes.iter_mut().enumerate() {
                    match &mut node.op {
                        TensorOp::Constant { values } => {
                            *values =
                                canonicalize_vec_f64(values, &format!("nodes[{i}].values"))?;
                        }
                        TensorOp::Scale { factor } => {
                            *factor = canonicalize_f64(*factor, &format!("nodes[{i}].factor"))?;
                        }
                        TensorOp::Activation {
                            activation: DagActivation::Softplus { beta },
                        } => {
                            *beta = canonicalize_f64(*beta, &format!("nodes[{i}].beta"))?;
                        }
                        TensorOp::LayerNorm { eps } | TensorOp::RMSNorm { eps } => {
                            *eps = canonicalize_f64(*eps, &format!("nodes[{i}].eps"))?;
                        }
                        TensorOp::GaussianNoise { mean, std, .. } => {
                            *mean = canonicalize_f64(*mean, &format!("nodes[{i}].mean"))?;
                            *std = canonicalize_f64(*std, &format!("nodes[{i}].std"))?;
                        }
                        _ => {}
                    }
                }
            }
        }
        self.content_digest_sha256 = self.compute_digest()?;
        Ok(self)
    }

    pub fn to_neir_text(&self) -> Result<String, CompilerDiagnostic> {
        let rep = self.verify();
        if !rep.valid {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "neir_v2_printer",
                format!(
                    "Refusing to print invalid NEIR v2 document: {}",
                    rep.errors.join("; ")
                ),
                None,
                None,
            ));
        }
        to_canonical_json_string(self)
    }

    pub fn from_neir_text(text: &str) -> Result<(Self, NeirV2VerifierReport), CompilerDiagnostic> {
        let doc: NeirV2Document = serde_json::from_str(text).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "neir_v2_parser",
                format!("Invalid NEIR v2 JSON syntax or schema violation: {e}"),
                None,
                None,
            )
        })?;
        let rep = doc.verify();
        if !rep.valid {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "neir_v2_verifier",
                format!("NEIR v2 verification failed: {}", rep.errors.join("; ")),
                None,
                None,
            ));
        }
        Ok((doc, rep))
    }

    pub fn verify(&self) -> NeirV2VerifierReport {
        let mut errors: Vec<String> = Vec::new();
        let mut warnings: Vec<String> = Vec::new();

        if self.schema != NEIR_SCHEMA_V2 {
            errors.push(format!(
                "Unsupported NEIR v2 schema `{}` (expected `{NEIR_SCHEMA_V2}`)",
                self.schema
            ));
        }
        let body_kind = match &self.body {
            NeirV2Body::CpwlMultiOutput { .. } => "cpwl_multi_output",
            NeirV2Body::CpwlDeepDag { .. } => "cpwl_deep_dag",
            NeirV2Body::SmoothHybrid { .. } => "smooth_hybrid",
            NeirV2Body::TensorGraph { .. } => "tensor_graph",
        };
        if self.ir_kind != body_kind {
            errors.push(format!(
                "ir_kind `{}` does not match body.kind `{body_kind}`",
                self.ir_kind
            ));
        }

        if self.function.name.trim().is_empty() {
            errors.push("function.name must be non-empty".to_string());
        }
        if self.function.input_dim == 0 {
            errors.push("function.input_dim must be >= 1".to_string());
        }
        if self.function.output_dim == 0 {
            errors.push("function.output_dim must be >= 1".to_string());
        }
        if self.function.param_names.len() != self.function.input_dim {
            errors.push("param_names length != input_dim".to_string());
        } else {
            let mut seen = HashSet::new();
            for p in &self.function.param_names {
                if p.trim().is_empty() || !seen.insert(p.as_str()) {
                    errors.push(format!("Invalid or duplicate param_name `{p}`"));
                }
            }
        }
        if self.function.output_names.len() != self.function.output_dim {
            errors.push("output_names length != output_dim".to_string());
        } else {
            let mut seen = HashSet::new();
            for o in &self.function.output_names {
                if o.trim().is_empty() || !seen.insert(o.as_str()) {
                    errors.push(format!("Invalid or duplicate output_name `{o}`"));
                }
            }
        }

        if self.domain.kind != "l_inf_box" {
            errors.push(format!("Unsupported domain.kind `{}`", self.domain.kind));
        }
        if self.domain.dim != self.function.input_dim {
            errors.push("domain.dim != function.input_dim".to_string());
        }
        check_canonical_f64(self.domain.radius, "domain.radius", &mut errors);
        if self.domain.radius <= 0.0 {
            errors.push("domain.radius must be > 0".to_string());
        }
        if self.domain.outside_status != "unknown" {
            errors.push(format!(
                "domain.outside_status must be `unknown` (got `{}`)",
                self.domain.outside_status
            ));
        }

        if self.semantics.precision != "ieee754_binary64" {
            errors.push(format!(
                "Unsupported semantics.precision `{}`",
                self.semantics.precision
            ));
        }
        if self.semantics.real_vs_float != "real_algebraic_spec_with_f64_interpreter" {
            errors.push(format!(
                "Unsupported semantics.real_vs_float `{}`",
                self.semantics.real_vs_float
            ));
        }
        if self.semantics.accumulation_order != "bias_first_left_fold" {
            errors.push(format!(
                "Unsupported semantics.accumulation_order `{}`",
                self.semantics.accumulation_order
            ));
        }
        if let Some(b) = self.semantics.approx_error_bound {
            check_canonical_f64(b, "semantics.approx_error_bound", &mut errors);
            if b < 0.0 {
                errors.push("semantics.approx_error_bound must be >= 0".to_string());
            }
        }

        let mut has_smooth_op = false;
        let mut negligible_bound = 0.0_f64;

        match &self.body {
            NeirV2Body::CpwlMultiOutput {
                global_a,
                global_b,
                planes,
                reserved_lanes,
                negligible_error_upper_bound,
            } => {
                negligible_bound = *negligible_error_upper_bound;
                check_canonical_f64(
                    *negligible_error_upper_bound,
                    "body.negligible_error_upper_bound",
                    &mut errors,
                );
                if *negligible_error_upper_bound < 0.0 {
                    errors.push("body.negligible_error_upper_bound must be >= 0".to_string());
                }
                if global_a.len() != self.function.output_dim {
                    errors.push("body.global_a row count != output_dim".to_string());
                } else {
                    for (o, row) in global_a.iter().enumerate() {
                        if row.len() != self.function.input_dim {
                            errors.push(format!("body.global_a[{o}] len != input_dim"));
                        }
                        for (j, &v) in row.iter().enumerate() {
                            check_canonical_f64(v, &format!("body.global_a[{o}][{j}]"), &mut errors);
                        }
                    }
                }
                if global_b.len() != self.function.output_dim {
                    errors.push("body.global_b len != output_dim".to_string());
                } else {
                    for (o, &v) in global_b.iter().enumerate() {
                        check_canonical_f64(v, &format!("body.global_b[{o}]"), &mut errors);
                    }
                }
                let mut seen_pids = HashSet::new();
                for (i, p) in planes.iter().enumerate() {
                    if p.plane_id.trim().is_empty() || !seen_pids.insert(p.plane_id.as_str()) {
                        errors.push(format!("Invalid or duplicate plane_id `{}`", p.plane_id));
                    }
                    if p.normal.len() != self.function.input_dim {
                        errors.push(format!("planes[{i}].normal len != input_dim"));
                    } else {
                        for (j, &v) in p.normal.iter().enumerate() {
                            check_canonical_f64(
                                v,
                                &format!("planes[{i}].normal[{j}]"),
                                &mut errors,
                            );
                        }
                        let nrm = l2_norm(&p.normal);
                        if !nrm.is_finite() || (nrm - 1.0).abs() > 1.0e-7 {
                            errors.push(format!(
                                "planes[{i}] normal not unit length (||n||_2 = {nrm})"
                            ));
                        }
                    }
                    check_canonical_f64(p.offset, &format!("planes[{i}].offset"), &mut errors);
                    if p.output_slopes.len() != self.function.output_dim {
                        errors.push(format!("planes[{i}].output_slopes len != output_dim"));
                    } else {
                        for (o, &v) in p.output_slopes.iter().enumerate() {
                            check_canonical_f64(
                                v,
                                &format!("planes[{i}].output_slopes[{o}]"),
                                &mut errors,
                            );
                        }
                    }
                    if let Some(rn) = p.raw_weight_norm {
                        check_canonical_f64(rn, &format!("planes[{i}].raw_weight_norm"), &mut errors);
                        if rn <= 0.0 {
                            errors.push(format!("planes[{i}].raw_weight_norm must be > 0"));
                        }
                    }
                }
                check_canonical_f64(
                    reserved_lanes.safety_margin_delta,
                    "reserved_lanes.safety_margin_delta",
                    &mut errors,
                );
                if reserved_lanes.safety_margin_delta < 0.0 {
                    errors.push("reserved_lanes.safety_margin_delta must be >= 0".to_string());
                }
                if !matches!(
                    reserved_lanes.certification_method.as_str(),
                    "none" | "exact_l1_zero_margin" | "l1_with_f64_margin" | "ibp_f64_margin"
                ) {
                    errors.push(format!(
                        "Unsupported reserved_lanes.certification_method `{}`",
                        reserved_lanes.certification_method
                    ));
                }
            }
            NeirV2Body::CpwlDeepDag {
                nodes,
                output_node,
                sharpness_gamma,
                ..
            }
            | NeirV2Body::SmoothHybrid {
                nodes,
                output_node,
                sharpness_gamma,
                ..
            } => {
                let allow_smooth = matches!(self.body, NeirV2Body::SmoothHybrid { .. });
                if let Some(g) = sharpness_gamma {
                    check_canonical_f64(*g, "body.sharpness_gamma", &mut errors);
                    if *g <= 0.0 {
                        errors.push("body.sharpness_gamma must be > 0".to_string());
                    }
                }
                if nodes.is_empty() {
                    errors.push("DAG body.nodes must be non-empty".to_string());
                }
                // Strict topological order: every node's inputs MUST reference an earlier node ID (guarantees acyclicity!)
                let mut dims: HashMap<&str, usize> = HashMap::new();
                let mut input_node_count = 0usize;
                for (idx, node) in nodes.iter().enumerate() {
                    if node.id.trim().is_empty() {
                        errors.push(format!("nodes[{idx}] has empty id"));
                        continue;
                    }
                    if dims.contains_key(node.id.as_str()) {
                        errors.push(format!("Duplicate DAG node id `{}`", node.id));
                        continue;
                    }
                    if node.out_dim == 0 {
                        errors.push(format!("DAG node `{}` out_dim must be >= 1", node.id));
                    }
                    let mut in_dims: Vec<usize> = Vec::with_capacity(node.inputs.len());
                    for inp in &node.inputs {
                        if let Some(&d) = dims.get(inp.as_str()) {
                            in_dims.push(d);
                        } else {
                            errors.push(format!(
                                "DAG node `{}` references unknown or non-topological (cyclic/forward) input `{inp}`",
                                node.id
                            ));
                        }
                    }
                    match &node.op {
                        DagOp::Input => {
                            input_node_count += 1;
                            if !node.inputs.is_empty() {
                                errors.push(format!("Input node `{}` must have 0 inputs", node.id));
                            }
                            if node.out_dim != self.function.input_dim {
                                errors.push(format!(
                                    "Input node `{}` out_dim {} != function.input_dim {}",
                                    node.id, node.out_dim, self.function.input_dim
                                ));
                            }
                        }
                        DagOp::Affine {
                            in_dim,
                            out_dim,
                            weight,
                            bias,
                        } => {
                            if node.inputs.len() != 1 {
                                errors.push(format!("Affine node `{}` requires 1 input", node.id));
                            } else if let Some(&d0) = in_dims.first() {
                                if d0 != *in_dim {
                                    errors.push(format!(
                                        "Affine node `{}` in_dim {in_dim} != upstream out_dim {d0}",
                                        node.id
                                    ));
                                }
                            }
                            if *out_dim != node.out_dim {
                                errors.push(format!(
                                    "Affine node `{}` op.out_dim {out_dim} != node.out_dim {}",
                                    node.id, node.out_dim
                                ));
                            }
                            if weight.len() != out_dim.saturating_mul(*in_dim) {
                                errors.push(format!(
                                    "Affine node `{}` weight len {} != {out_dim}*{in_dim}",
                                    node.id,
                                    weight.len()
                                ));
                            }
                            if bias.len() != *out_dim {
                                errors.push(format!(
                                    "Affine node `{}` bias len {} != {out_dim}",
                                    node.id,
                                    bias.len()
                                ));
                            }
                            for (j, &v) in weight.iter().enumerate() {
                                check_canonical_f64(
                                    v,
                                    &format!("nodes[{idx}].weight[{j}]"),
                                    &mut errors,
                                );
                            }
                            for (j, &v) in bias.iter().enumerate() {
                                check_canonical_f64(
                                    v,
                                    &format!("nodes[{idx}].bias[{j}]"),
                                    &mut errors,
                                );
                            }
                        }
                        DagOp::Activation { activation } => {
                            if activation.is_smooth() {
                                has_smooth_op = true;
                                if !allow_smooth {
                                    errors.push(format!(
                                        "cpwl_deep_dag node `{}` cannot use smooth activation `{activation:?}`; use `smooth_hybrid`",
                                        node.id
                                    ));
                                }
                            }
                            if let DagActivation::Softplus { beta } = activation {
                                check_canonical_f64(
                                    *beta,
                                    &format!("nodes[{idx}].activation.beta"),
                                    &mut errors,
                                );
                                if *beta <= 0.0 {
                                    errors.push(format!(
                                        "Softplus beta must be > 0 in node `{}`",
                                        node.id
                                    ));
                                }
                            }
                            if node.inputs.len() != 1 {
                                errors.push(format!(
                                    "Activation node `{}` requires 1 input",
                                    node.id
                                ));
                            } else if let Some(&d0) = in_dims.first() {
                                if d0 != node.out_dim {
                                    errors.push(format!(
                                        "Activation node `{}` out_dim {} != input dim {d0}",
                                        node.id, node.out_dim
                                    ));
                                }
                            }
                        }
                        DagOp::Add => {
                            if node.inputs.len() != 2 {
                                errors.push(format!("Add node `{}` requires 2 inputs", node.id));
                            } else if in_dims.len() == 2 {
                                if in_dims[0] != in_dims[1] || in_dims[0] != node.out_dim {
                                    errors.push(format!(
                                        "Add node `{}` dimension mismatch: inputs {:?}, out_dim {}",
                                        node.id, in_dims, node.out_dim
                                    ));
                                }
                            }
                        }
                        DagOp::Concat => {
                            if node.inputs.is_empty() {
                                errors.push(format!(
                                    "Concat node `{}` requires at least 1 input",
                                    node.id
                                ));
                            } else if in_dims.len() == node.inputs.len() {
                                let sum_d: usize = in_dims.iter().sum();
                                if sum_d != node.out_dim {
                                    errors.push(format!(
                                        "Concat node `{}` out_dim {} != sum(in_dims) {sum_d}",
                                        node.id, node.out_dim
                                    ));
                                }
                            }
                        }
                    }
                    dims.insert(node.id.as_str(), node.out_dim);
                }
                if input_node_count != 1 {
                    errors.push(format!(
                        "DAG must have exactly 1 Input node (found {input_node_count})"
                    ));
                }
                match dims.get(output_node.as_str()) {
                    None => errors.push(format!("output_node `{output_node}` not found in nodes")),
                    Some(&od) if od != self.function.output_dim => errors.push(format!(
                        "output_node `{output_node}` out_dim {od} != function.output_dim {}",
                        self.function.output_dim
                    )),
                    _ => {}
                }
            }
            NeirV2Body::TensorGraph {
                nodes,
                output_node,
                memory_budget_bytes,
            } => {
                if nodes.is_empty() {
                    errors.push("TensorGraph body.nodes must be non-empty".to_string());
                }
                let mut shapes: HashMap<&str, Vec<usize>> = HashMap::new();
                let mut input_cnt = 0usize;
                let mut total_bytes = 0usize;
                for (idx, node) in nodes.iter().enumerate() {
                    if node.id.trim().is_empty() || shapes.contains_key(node.id.as_str()) {
                        errors.push(format!("Invalid or duplicate TensorGraph node id `{}`", node.id));
                        continue;
                    }
                    if node.shape.is_empty() || node.shape.contains(&0) {
                        errors.push(format!("TensorGraph node `{}` has invalid shape {:?}", node.id, node.shape));
                        continue;
                    }
                    let numel: usize = node.shape.iter().product();
                    total_bytes = total_bytes.saturating_add(numel.saturating_mul(8));

                    let mut in_shapes: Vec<&Vec<usize>> = Vec::with_capacity(node.inputs.len());
                    for inp in &node.inputs {
                        if let Some(sh) = shapes.get(inp.as_str()) {
                            in_shapes.push(sh);
                        } else {
                            errors.push(format!(
                                "TensorGraph node `{}` references unknown or non-topological input `{inp}`",
                                node.id
                            ));
                        }
                    }

                    match &node.op {
                        TensorOp::Input => {
                            input_cnt += 1;
                            if !node.inputs.is_empty() {
                                errors.push(format!("Input node `{}` must have 0 inputs", node.id));
                            }
                            if numel != self.function.input_dim {
                                errors.push(format!(
                                    "Input node `{}` numel {numel} != function.input_dim {}",
                                    node.id, self.function.input_dim
                                ));
                            }
                        }
                        TensorOp::Constant { values } => {
                            if !node.inputs.is_empty() {
                                errors.push(format!("Constant node `{}` must have 0 inputs", node.id));
                            }
                            if values.len() != numel {
                                errors.push(format!(
                                    "Constant node `{}` values len {} != shape numel {numel}",
                                    node.id,
                                    values.len()
                                ));
                            }
                            for (j, &v) in values.iter().enumerate() {
                                check_canonical_f64(v, &format!("nodes[{idx}].values[{j}]"), &mut errors);
                            }
                        }
                        TensorOp::MatMul => {
                            if in_shapes.len() != 2 || in_shapes[0].len() != 2 || in_shapes[1].len() != 2 || node.shape.len() != 2 {
                                errors.push(format!("MatMul node `{}` requires two 2D inputs and 2D output", node.id));
                            } else if in_shapes[0][1] != in_shapes[1][0]
                                || node.shape[0] != in_shapes[0][0]
                                || node.shape[1] != in_shapes[1][1]
                            {
                                errors.push(format!(
                                    "MatMul node `{}` shape mismatch: {:?} @ {:?} != {:?}",
                                    node.id, in_shapes[0], in_shapes[1], node.shape
                                ));
                            }
                        }
                        TensorOp::Add | TensorOp::Mul => {
                            if in_shapes.len() != 2 || in_shapes[0] != in_shapes[1] || in_shapes[0] != &node.shape {
                                errors.push(format!("Elementwise binary node `{}` shape mismatch", node.id));
                            }
                        }
                        TensorOp::Scale { factor } => {
                            check_canonical_f64(*factor, &format!("nodes[{idx}].factor"), &mut errors);
                            if in_shapes.len() != 1 || in_shapes[0] != &node.shape {
                                errors.push(format!("Scale node `{}` shape mismatch", node.id));
                            }
                        }
                        TensorOp::Transpose2D => {
                            if in_shapes.len() != 1 || in_shapes[0].len() != 2 || node.shape.len() != 2
                                || node.shape[0] != in_shapes[0][1] || node.shape[1] != in_shapes[0][0]
                            {
                                errors.push(format!("Transpose2D node `{}` shape mismatch", node.id));
                            }
                        }
                        TensorOp::ConcatLastAxis => {
                            if in_shapes.is_empty() || node.shape.len() != 2 {
                                errors.push(format!("ConcatLastAxis node `{}` requires >=1 2D inputs", node.id));
                            } else {
                                let rows = node.shape[0];
                                let mut col_sum = 0usize;
                                for sh in &in_shapes {
                                    if sh.len() != 2 || sh[0] != rows {
                                        errors.push(format!("ConcatLastAxis node `{}` row mismatch", node.id));
                                    } else {
                                        col_sum += sh[1];
                                    }
                                }
                                if col_sum != node.shape[1] {
                                    errors.push(format!("ConcatLastAxis node `{}` col sum mismatch", node.id));
                                }
                            }
                        }
                        TensorOp::Activation { activation } => {
                            if activation.is_smooth() {
                                has_smooth_op = true;
                            }
                            if let DagActivation::Softplus { beta } = activation {
                                check_canonical_f64(*beta, &format!("nodes[{idx}].beta"), &mut errors);
                                if *beta <= 0.0 {
                                    errors.push(format!("Softplus beta <= 0 in node `{}`", node.id));
                                }
                            }
                            if in_shapes.len() != 1 || in_shapes[0] != &node.shape {
                                errors.push(format!("Activation node `{}` shape mismatch", node.id));
                            }
                        }
                        TensorOp::LayerNorm { eps } | TensorOp::RMSNorm { eps } => {
                            has_smooth_op = true;
                            check_canonical_f64(*eps, &format!("nodes[{idx}].eps"), &mut errors);
                            if *eps <= 0.0 {
                                errors.push(format!("Norm eps must be > 0 in node `{}`", node.id));
                            }
                            if in_shapes.len() != 1 || in_shapes[0] != &node.shape || node.shape.len() != 2 {
                                errors.push(format!("Norm node `{}` requires 2D input/output of equal shape", node.id));
                            }
                        }
                        TensorOp::Softmax => {
                            has_smooth_op = true;
                            if in_shapes.len() != 1 || in_shapes[0] != &node.shape || node.shape.len() != 2 {
                                errors.push(format!("Softmax node `{}` requires 2D input/output of equal shape", node.id));
                            }
                        }
                        TensorOp::ScaledDotProductAttention
                        | TensorOp::CausalScaledDotProductAttention => {
                            has_smooth_op = true;
                            if in_shapes.len() != 3
                                || in_shapes[0].len() != 2
                                || in_shapes[1].len() != 2
                                || in_shapes[2].len() != 2
                                || node.shape.len() != 2
                            {
                                errors.push(format!("Attention node `{}` requires 3 2D inputs [Q, K, V]", node.id));
                            } else {
                                let (sq, dk) = (in_shapes[0][0], in_shapes[0][1]);
                                let (sk, dk2) = (in_shapes[1][0], in_shapes[1][1]);
                                let (sk2, dv) = (in_shapes[2][0], in_shapes[2][1]);
                                let causal_bad = matches!(node.op, TensorOp::CausalScaledDotProductAttention) && sq != sk;
                                if dk != dk2 || sk != sk2 || node.shape[0] != sq || node.shape[1] != dv || causal_bad {
                                    errors.push(format!(
                                        "Attention node `{}` shape mismatch: Q={:?}, K={:?}, V={:?}, out={:?}",
                                        node.id, in_shapes[0], in_shapes[1], in_shapes[2], node.shape
                                    ));
                                }
                            }
                        }
                        TensorOp::GaussianNoise { mean, std, .. } => {
                            has_smooth_op = true;
                            check_canonical_f64(*mean, &format!("nodes[{idx}].mean"), &mut errors);
                            check_canonical_f64(*std, &format!("nodes[{idx}].std"), &mut errors);
                            if *std < 0.0 {
                                errors.push(format!("GaussianNoise std < 0 in node `{}`", node.id));
                            }
                            if !node.inputs.is_empty() {
                                errors.push(format!("GaussianNoise node `{}` must have 0 inputs", node.id));
                            }
                        }
                    }
                    shapes.insert(node.id.as_str(), node.shape.clone());
                }
                if input_cnt != 1 {
                    errors.push(format!("TensorGraph must have exactly 1 Input node (found {input_cnt})"));
                }
                if let Some(budget) = memory_budget_bytes {
                    if total_bytes > *budget {
                        errors.push(format!(
                            "TensorGraph static memory usage {total_bytes} bytes exceeds memory_budget_bytes={budget}"
                        ));
                    }
                }
                match shapes.get(output_node.as_str()) {
                    None => errors.push(format!("output_node `{output_node}` not found in TensorGraph")),
                    Some(sh) => {
                        let out_numel: usize = sh.iter().product();
                        if out_numel != self.function.output_dim {
                            errors.push(format!(
                                "output_node `{output_node}` numel {out_numel} != function.output_dim {}",
                                self.function.output_dim
                            ));
                        }
                    }
                }
            }
        }

        if !matches!(
            self.guarantees.claimed_level.as_str(),
            "analytic_exact"
                | "machine_precision"
                | "within_tolerance"
                | "empirical_only"
                | "unverified"
        ) {
            errors.push(format!(
                "Unsupported guarantees.claimed_level `{}`",
                self.guarantees.claimed_level
            ));
        }
        if !matches!(
            self.guarantees.domain_scope.as_str(),
            "all_real_space" | "id_box_only"
        ) {
            errors.push(format!(
                "Unsupported guarantees.domain_scope `{}`",
                self.guarantees.domain_scope
            ));
        }
        if self.guarantees.outside_domain_guarantee != "none_unknown" {
            errors.push("guarantees.outside_domain_guarantee must be `none_unknown`".to_string());
        }
        if self.guarantees.formal_proof_status != "lean_algebraic_core_only"
            && self.guarantees.formal_proof_status != "unproven"
        {
            errors.push(format!(
                "Unsupported formal_proof_status `{}`",
                self.guarantees.formal_proof_status
            ));
        }
        if !matches!(
            self.provenance.origin_kind.as_str(),
            "cerune_hir"
                | "relu_mlp_weights"
                | "deep_relu_mlp_weights"
                | "smooth_mlp_weights"
                | "multi_output_mlp_weights"
                | "upgraded_neir_v1"
                | "edited_neir"
        ) {
            errors.push(format!(
                "Unsupported provenance.origin_kind `{}`",
                self.provenance.origin_kind
            ));
        }

        // Anti-trust guarantee re-verification
        let mut effective = self.guarantees.claimed_level.clone();
        let mut downgraded_reason: Option<String> = None;
        if self.guarantees.claimed_level == "analytic_exact" {
            if negligible_bound > 0.0 || self.semantics.approx_error_bound.unwrap_or(0.0) > 0.0 {
                errors.push(
                    "Claimed `analytic_exact` contradicts non-zero error upper bound".to_string(),
                );
                effective = "within_tolerance".to_string();
                downgraded_reason = Some("non-zero approximation error upper bound".to_string());
            } else if has_smooth_op || self.ir_kind == "smooth_hybrid" {
                errors.push(
                    "Claimed `analytic_exact` is invalid for `smooth_hybrid` (transcendental f64 activations); use `machine_precision` or `within_tolerance`"
                        .to_string(),
                );
                effective = "within_tolerance".to_string();
                downgraded_reason = Some("smooth transcendental activation".to_string());
            }
        }

        let content_digest_verified = match self.compute_digest() {
            Ok(expected) => {
                if self.content_digest_sha256 != expected {
                    errors.push(format!(
                        "content_digest_sha256 mismatch: file `{}`, recomputed `{expected}`",
                        self.content_digest_sha256
                    ));
                    false
                } else {
                    true
                }
            }
            Err(d) => {
                errors.push(format!("Digest computation failed: {}", d.message));
                false
            }
        };

        if let NeirV2Body::CpwlMultiOutput { reserved_lanes, .. } = &self.body {
            if !reserved_lanes.math_dead_indices.is_empty()
                && reserved_lanes.certification_method == "exact_l1_zero_margin"
                && reserved_lanes.safety_margin_delta == 0.0
            {
                warnings.push(
                    "AUDIT-1 notice: dead lanes certified with zero f64 margin (delta=0)".to_string(),
                );
            }
        }

        NeirV2VerifierReport {
            valid: errors.is_empty(),
            content_digest_verified,
            ir_kind: self.ir_kind.clone(),
            input_dim: self.function.input_dim,
            output_dim: self.function.output_dim,
            claimed_guarantee_level: self.guarantees.claimed_level.clone(),
            effective_guarantee_level: effective,
            downgraded_reason,
            warnings,
            errors,
        }
    }

    /// Standalone deterministic vector-output Interpreter (`bias_first_left_fold`).
    pub fn evaluate_vec(&self, x: &[f64]) -> Result<Vec<f64>, CompilerDiagnostic> {
        if x.len() != self.function.input_dim {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "neir_v2_interpreter",
                format!(
                    "Input length {} != function.input_dim {}",
                    x.len(),
                    self.function.input_dim
                ),
                None,
                None,
            ));
        }
        for (j, &v) in x.iter().enumerate() {
            if !v.is_finite() {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "neir_v2_interpreter",
                    format!("Non-finite input x[{j}] = {v}"),
                    None,
                    None,
                ));
            }
        }

        match &self.body {
            NeirV2Body::CpwlMultiOutput {
                global_a,
                global_b,
                planes,
                ..
            } => {
                let d_out = self.function.output_dim;
                let mut out = vec![0.0_f64; d_out];
                for o in 0..d_out {
                    let mut acc = global_b[o];
                    for j in 0..self.function.input_dim {
                        acc += global_a[o][j] * x[j];
                    }
                    out[o] = acc;
                }
                for p in planes {
                    let mut z = p.offset;
                    for j in 0..self.function.input_dim {
                        z += p.normal[j] * x[j];
                    }
                    if z > 0.0 {
                        for o in 0..d_out {
                            out[o] += p.output_slopes[o] * z;
                        }
                    }
                }
                for v in &mut out {
                    if *v == 0.0 {
                        *v = 0.0;
                    }
                }
                Ok(out)
            }
            NeirV2Body::CpwlDeepDag {
                nodes, output_node, ..
            }
            | NeirV2Body::SmoothHybrid {
                nodes, output_node, ..
            } => {
                let mut vals: HashMap<&str, Vec<f64>> = HashMap::with_capacity(nodes.len());
                for node in nodes {
                    let v = match &node.op {
                        DagOp::Input => x.to_vec(),
                        DagOp::Affine {
                            in_dim,
                            out_dim,
                            weight,
                            bias,
                        } => {
                            let inp = vals.get(node.inputs[0].as_str()).ok_or_else(|| {
                                CompilerDiagnostic::new(
                                    FailureCategory::UnverifiableOrGuaranteeFailure,
                                    "neir_v2_interpreter",
                                    format!("Missing input for node `{}`", node.id),
                                    None,
                                    None,
                                )
                            })?;
                            let mut next = vec![0.0_f64; *out_dim];
                            for r in 0..*out_dim {
                                let base = r * *in_dim;
                                let mut acc = bias[r];
                                for c in 0..*in_dim {
                                    acc += weight[base + c] * inp[c];
                                }
                                next[r] = if acc == 0.0 { 0.0 } else { acc };
                            }
                            next
                        }
                        DagOp::Activation { activation } => {
                            let inp = vals.get(node.inputs[0].as_str()).ok_or_else(|| {
                                CompilerDiagnostic::new(
                                    FailureCategory::UnverifiableOrGuaranteeFailure,
                                    "neir_v2_interpreter",
                                    format!("Missing input for node `{}`", node.id),
                                    None,
                                    None,
                                )
                            })?;
                            inp.iter()
                                .map(|&z| {
                                    let y = activation.eval(z);
                                    if y == 0.0 { 0.0 } else { y }
                                })
                                .collect()
                        }
                        DagOp::Add => {
                            let a = vals.get(node.inputs[0].as_str()).unwrap();
                            let b = vals.get(node.inputs[1].as_str()).unwrap();
                            a.iter()
                                .zip(b.iter())
                                .map(|(&va, &vb)| {
                                    let s = va + vb;
                                    if s == 0.0 { 0.0 } else { s }
                                })
                                .collect()
                        }
                        DagOp::Concat => {
                            let mut out = Vec::with_capacity(node.out_dim);
                            for inp_id in &node.inputs {
                                out.extend_from_slice(vals.get(inp_id.as_str()).unwrap());
                            }
                            out
                        }
                    };
                    vals.insert(node.id.as_str(), v);
                }
                vals.remove(output_node.as_str()).ok_or_else(|| {
                    CompilerDiagnostic::new(
                        FailureCategory::UnverifiableOrGuaranteeFailure,
                        "neir_v2_interpreter",
                        format!("output_node `{output_node}` missing after evaluation"),
                        None,
                        None,
                    )
                })
            }
            NeirV2Body::TensorGraph {
                nodes, output_node, ..
            } => {
                let mut vals: HashMap<&str, (Vec<usize>, Vec<f64>)> =
                    HashMap::with_capacity(nodes.len());
                for node in nodes {
                    let data = match &node.op {
                        TensorOp::Input => x.to_vec(),
                        TensorOp::Constant { values } => values.clone(),
                        TensorOp::MatMul => {
                            let (sh_a, a) = &vals[node.inputs[0].as_str()];
                            let (sh_b, b) = &vals[node.inputs[1].as_str()];
                            let (m, k, n) = (sh_a[0], sh_a[1], sh_b[1]);
                            let mut out = vec![0.0_f64; m * n];
                            for i in 0..m {
                                for j in 0..n {
                                    let mut acc = 0.0_f64;
                                    for p in 0..k {
                                        acc += a[i * k + p] * b[p * n + j];
                                    }
                                    out[i * n + j] = if acc == 0.0 { 0.0 } else { acc };
                                }
                            }
                            out
                        }
                        TensorOp::Add => {
                            let (_, a) = &vals[node.inputs[0].as_str()];
                            let (_, b) = &vals[node.inputs[1].as_str()];
                            a.iter()
                                .zip(b.iter())
                                .map(|(&u, &v)| {
                                    let s = u + v;
                                    if s == 0.0 { 0.0 } else { s }
                                })
                                .collect()
                        }
                        TensorOp::Mul => {
                            let (_, a) = &vals[node.inputs[0].as_str()];
                            let (_, b) = &vals[node.inputs[1].as_str()];
                            a.iter()
                                .zip(b.iter())
                                .map(|(&u, &v)| {
                                    let p = u * v;
                                    if p == 0.0 { 0.0 } else { p }
                                })
                                .collect()
                        }
                        TensorOp::Scale { factor } => {
                            let (_, a) = &vals[node.inputs[0].as_str()];
                            a.iter()
                                .map(|&u| {
                                    let p = u * *factor;
                                    if p == 0.0 { 0.0 } else { p }
                                })
                                .collect()
                        }
                        TensorOp::Transpose2D => {
                            let (sh, a) = &vals[node.inputs[0].as_str()];
                            let (r, c) = (sh[0], sh[1]);
                            let mut out = vec![0.0_f64; r * c];
                            for i in 0..r {
                                for j in 0..c {
                                    out[j * r + i] = a[i * c + j];
                                }
                            }
                            out
                        }
                        TensorOp::ConcatLastAxis => {
                            let rows = node.shape[0];
                            let total_cols = node.shape[1];
                            let mut out = vec![0.0_f64; rows * total_cols];
                            let mut col_off = 0usize;
                            for inp_id in &node.inputs {
                                let (sh, a) = &vals[inp_id.as_str()];
                                let c = sh[1];
                                for r in 0..rows {
                                    for j in 0..c {
                                        out[r * total_cols + col_off + j] = a[r * c + j];
                                    }
                                }
                                col_off += c;
                            }
                            out
                        }
                        TensorOp::Activation { activation } => {
                            let (_, a) = &vals[node.inputs[0].as_str()];
                            a.iter()
                                .map(|&z| {
                                    let y = activation.eval(z);
                                    if y == 0.0 { 0.0 } else { y }
                                })
                                .collect()
                        }
                        TensorOp::LayerNorm { eps } => {
                            let (sh, a) = &vals[node.inputs[0].as_str()];
                            let (rows, cols) = (sh[0], sh[1]);
                            let inv_c = 1.0 / (cols as f64);
                            let mut out = vec![0.0_f64; rows * cols];
                            for r in 0..rows {
                                let base = r * cols;
                                let mut sum = 0.0;
                                for c in 0..cols {
                                    sum += a[base + c];
                                }
                                let mean = sum * inv_c;
                                let mut var_sum = 0.0;
                                for c in 0..cols {
                                    let d = a[base + c] - mean;
                                    var_sum += d * d;
                                }
                                let inv_std = 1.0 / (var_sum * inv_c + *eps).sqrt();
                                for c in 0..cols {
                                    let y = (a[base + c] - mean) * inv_std;
                                    out[base + c] = if y == 0.0 { 0.0 } else { y };
                                }
                            }
                            out
                        }
                        TensorOp::RMSNorm { eps } => {
                            let (sh, a) = &vals[node.inputs[0].as_str()];
                            let (rows, cols) = (sh[0], sh[1]);
                            let inv_c = 1.0 / (cols as f64);
                            let mut out = vec![0.0_f64; rows * cols];
                            for r in 0..rows {
                                let base = r * cols;
                                let mut sq_sum = 0.0;
                                for c in 0..cols {
                                    sq_sum += a[base + c] * a[base + c];
                                }
                                let inv_rms = 1.0 / (sq_sum * inv_c + *eps).sqrt();
                                for c in 0..cols {
                                    let y = a[base + c] * inv_rms;
                                    out[base + c] = if y == 0.0 { 0.0 } else { y };
                                }
                            }
                            out
                        }
                        TensorOp::Softmax => {
                            let (sh, a) = &vals[node.inputs[0].as_str()];
                            row_softmax_2d(a, sh[0], sh[1])
                        }
                        TensorOp::ScaledDotProductAttention => {
                            let (sh_q, q) = &vals[node.inputs[0].as_str()];
                            let (sh_k, k) = &vals[node.inputs[1].as_str()];
                            let (sh_v, v) = &vals[node.inputs[2].as_str()];
                            let (sq, dk, sk, dv) = (sh_q[0], sh_q[1], sh_k[0], sh_v[1]);
                            let scale = 1.0 / (dk as f64).sqrt();
                            let mut scores = vec![0.0_f64; sq * sk];
                            for i in 0..sq {
                                for j in 0..sk {
                                    let mut acc = 0.0;
                                    for p in 0..dk {
                                        acc += q[i * dk + p] * k[j * dk + p];
                                    }
                                    scores[i * sk + j] = acc * scale;
                                }
                            }
                            let weights = row_softmax_2d(&scores, sq, sk);
                            let mut out = vec![0.0_f64; sq * dv];
                            for i in 0..sq {
                                for j in 0..dv {
                                    let mut acc = 0.0;
                                    for p in 0..sk {
                                        acc += weights[i * sk + p] * v[p * dv + j];
                                    }
                                    out[i * dv + j] = if acc == 0.0 { 0.0 } else { acc };
                                }
                            }
                            out
                        }
                        TensorOp::CausalScaledDotProductAttention => {
                            let (sh_q, q) = &vals[node.inputs[0].as_str()];
                            let (_, k) = &vals[node.inputs[1].as_str()];
                            let (sh_v, v) = &vals[node.inputs[2].as_str()];
                            let (seq, dk, dv) = (sh_q[0], sh_q[1], sh_v[1]);
                            let scale = 1.0 / (dk as f64).sqrt();
                            let mut weights = vec![0.0_f64; seq * seq];
                            for i in 0..seq {
                                let mut max_s = f64::NEG_INFINITY;
                                for j in 0..=i {
                                    let mut acc = 0.0;
                                    for p in 0..dk {
                                        acc += q[i * dk + p] * k[j * dk + p];
                                    }
                                    let sc = acc * scale;
                                    weights[i * seq + j] = sc;
                                    if sc > max_s {
                                        max_s = sc;
                                    }
                                }
                                let mut sum_e = 0.0;
                                for j in 0..=i {
                                    let e = (weights[i * seq + j] - max_s).exp();
                                    weights[i * seq + j] = e;
                                    sum_e += e;
                                }
                                for j in 0..=i {
                                    weights[i * seq + j] /= sum_e;
                                }
                            }
                            let mut out = vec![0.0_f64; seq * dv];
                            for i in 0..seq {
                                for j in 0..dv {
                                    let mut acc = 0.0;
                                    for p in 0..=i {
                                        acc += weights[i * seq + p] * v[p * dv + j];
                                    }
                                    out[i * dv + j] = if acc == 0.0 { 0.0 } else { acc };
                                }
                            }
                            out
                        }
                        TensorOp::GaussianNoise { seed, mean, std } => {
                            let numel: usize = node.shape.iter().product();
                            park_miller_box_muller(*seed, numel, *mean, *std)
                        }
                    };
                    vals.insert(node.id.as_str(), (node.shape.clone(), data));
                }
                vals.remove(output_node.as_str())
                    .map(|(_, d)| d)
                    .ok_or_else(|| {
                        CompilerDiagnostic::new(
                            FailureCategory::UnverifiableOrGuaranteeFailure,
                            "neir_v2_interpreter",
                            format!("output_node `{output_node}` missing after TensorGraph eval"),
                            None,
                            None,
                        )
                    })
            }
        }
    }

    // -----------------------------------------------------------------------
    // Bidirectional Bridges (v1 -> v2, DeepReLUMLP, SmoothMLP, Multi-Output)
    // -----------------------------------------------------------------------

    /// Lossless upgrade from `nerune-neir-v1` (`cpwl_1layer`) to `nerune-neir-v2` (`cpwl_multi_output`, `output_dim = 1`).
    pub fn from_v1(v1: &NeirDocument) -> Result<Self, CompilerDiagnostic> {
        let planes: Vec<MultiOutputPlane> = v1
            .body
            .planes
            .iter()
            .map(|p| MultiOutputPlane {
                plane_id: p.plane_id.clone(),
                normal: p.normal.clone(),
                offset: p.offset,
                output_slopes: vec![p.output_slope],
                raw_unit_index: p.raw_unit_index,
                raw_weight_norm: p.raw_weight_norm,
            })
            .collect();
        let mut history = v1.provenance.history.clone();
        history.push(TransformStep {
            step: history.len(),
            pass: "upgrade_neir_v1_to_v2".to_string(),
            input_digests: vec![v1.content_digest_sha256.clone()],
            notes: "Lossless scalar cpwl_1layer -> cpwl_multi_output (output_dim=1)".to_string(),
        });
        NeirV2Document {
            schema: NEIR_SCHEMA_V2.to_string(),
            ir_kind: "cpwl_multi_output".to_string(),
            function: NeirV2FunctionSig {
                name: v1.function.name.clone(),
                input_dim: v1.function.input_dim,
                output_dim: 1,
                param_names: v1.function.param_names.clone(),
                output_names: vec!["y0".to_string()],
            },
            domain: v1.domain.clone(),
            semantics: NeirV2Semantics {
                precision: v1.semantics.precision.clone(),
                real_vs_float: v1.semantics.real_vs_float.clone(),
                accumulation_order: v1.semantics.accumulation_order.clone(),
                approx_error_bound: v1.semantics.bundle_approx_error_bound,
            },
            body: NeirV2Body::CpwlMultiOutput {
                global_a: vec![v1.body.global_a.clone()],
                global_b: vec![v1.body.global_b],
                planes,
                reserved_lanes: v1.body.reserved_lanes.clone(),
                negligible_error_upper_bound: v1.body.negligible_error_upper_bound,
            },
            guarantees: v1.guarantees.clone(),
            provenance: NeirProvenance {
                origin_kind: "upgraded_neir_v1".to_string(),
                source_digest_sha256: v1.provenance.source_digest_sha256.clone(),
                parent_neir_digest_sha256: Some(v1.content_digest_sha256.clone()),
                model_digest_sha256: v1.provenance.model_digest_sha256.clone(),
                tool_version: NERUNE_COMPILER_VERSION.to_string(),
                cerune_rev: v1.provenance.cerune_rev.clone(),
                history,
            },
            diagnostics: v1.diagnostics.clone(),
            content_digest_sha256: String::new(),
        }
        .finalize()
    }

    /// Extract a multi-layer `DeepReLUMLP` into `nerune-neir-v2` (`cpwl_deep_dag`) with IBP dead-chain certification.
    pub fn from_deep_relu_mlp(
        mlp: &DeepReLUMLP,
        fn_name: impl Into<String>,
        domain_radius: f64,
        model_digest: Option<String>,
    ) -> Result<Self, CompilerDiagnostic> {
        if mlp.layers.is_empty() {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "deep_to_neir_v2",
                "DeepReLUMLP must have at least 1 layer".to_string(),
                None,
                None,
            ));
        }
        let d_in = mlp.d_in;
        let d_out = mlp.layers.last().unwrap().out_dim;
        let mut nodes = Vec::with_capacity(1 + mlp.layers.len() * 2);
        nodes.push(DagNode {
            id: "x".to_string(),
            op: DagOp::Input,
            inputs: Vec::new(),
            out_dim: d_in,
        });
        let mut prev_id = "x".to_string();
        for (li, lay) in mlp.layers.iter().enumerate() {
            let aff_id = format!("L{li}_affine");
            nodes.push(DagNode {
                id: aff_id.clone(),
                op: DagOp::Affine {
                    in_dim: lay.in_dim,
                    out_dim: lay.out_dim,
                    weight: lay.weight.clone(),
                    bias: lay.bias.clone(),
                },
                inputs: vec![prev_id],
                out_dim: lay.out_dim,
            });
            if lay.is_relu {
                let act_id = format!("L{li}_relu");
                nodes.push(DagNode {
                    id: act_id.clone(),
                    op: DagOp::Activation {
                        activation: DagActivation::ReLU,
                    },
                    inputs: vec![aff_id],
                    out_dim: lay.out_dim,
                });
                prev_id = act_id;
            } else {
                prev_id = aff_id;
            }
        }
        let n_hidden = mlp.hidden_depth();
        let mut certified_chains: Vec<Vec<usize>> = Vec::new();
        if n_hidden > 0 {
            let min_w = mlp.layers[..n_hidden]
                .iter()
                .map(|l| l.out_dim)
                .min()
                .unwrap_or(0);
            for k in 0..min_w {
                let cand = vec![k; n_hidden];
                let cert = certify_deep_dead_chain(mlp, &cand, domain_radius);
                if cert.certified {
                    certified_chains.push(cand);
                }
            }
        }
        NeirV2Document {
            schema: NEIR_SCHEMA_V2.to_string(),
            ir_kind: "cpwl_deep_dag".to_string(),
            function: NeirV2FunctionSig {
                name: fn_name.into(),
                input_dim: d_in,
                output_dim: d_out,
                param_names: (0..d_in).map(|i| format!("x{i}")).collect(),
                output_names: (0..d_out).map(|i| format!("y{i}")).collect(),
            },
            domain: DomainSpec {
                kind: "l_inf_box".to_string(),
                dim: d_in,
                radius: domain_radius,
                outside_status: "unknown".to_string(),
            },
            semantics: NeirV2Semantics {
                precision: "ieee754_binary64".to_string(),
                real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
                accumulation_order: "bias_first_left_fold".to_string(),
                approx_error_bound: Some(0.0),
            },
            body: NeirV2Body::CpwlDeepDag {
                nodes,
                output_node: prev_id,
                deep_dead_chains: certified_chains,
                quasi_dead_units: Vec::new(),
                sharpness_gamma: None,
            },
            guarantees: NeirGuarantees {
                claimed_level: "machine_precision".to_string(),
                domain_scope: "id_box_only".to_string(),
                outside_domain_guarantee: "none_unknown".to_string(),
                formal_proof_status: "lean_algebraic_core_only".to_string(),
                open_obligations: vec![
                    "OPEN-3: FloatLib Binary 11 52 f64 rounding proof".to_string(),
                    "OPEN-5: Multi-layer L>=2 canonical inverse extraction normal form".to_string(),
                ],
            },
            provenance: NeirProvenance {
                origin_kind: "deep_relu_mlp_weights".to_string(),
                source_digest_sha256: None,
                parent_neir_digest_sha256: None,
                model_digest_sha256: model_digest.clone(),
                tool_version: NERUNE_COMPILER_VERSION.to_string(),
                cerune_rev: Some(CERUNE_PINNED_REV.to_string()),
                history: vec![TransformStep {
                    step: 0,
                    pass: "deep_relu_mlp_to_neir_v2".to_string(),
                    input_digests: model_digest.into_iter().collect(),
                    notes: "Exact layer-preserving DAG extraction with IBP dead-chain certification"
                        .to_string(),
                }],
            },
            diagnostics: Vec::new(),
            content_digest_sha256: String::new(),
        }
        .finalize()
    }

    /// Lower a sequential `cpwl_deep_dag` back to `DeepReLUMLP` (explicitly rejects branching/residual DAGs).
    pub fn to_deep_relu_mlp(&self) -> Result<DeepReLUMLP, CompilerDiagnostic> {
        let NeirV2Body::CpwlDeepDag {
            nodes, output_node, ..
        } = &self.body
        else {
            return Err(CompilerDiagnostic::new(
                FailureCategory::LoweringFailure,
                "neir_v2_to_deep_mlp",
                format!("Expected cpwl_deep_dag, got `{}`", self.ir_kind),
                None,
                None,
            ));
        };
        let mut layers: Vec<DeepDenseLayer> = Vec::new();
        let mut idx = 0usize;
        if nodes.is_empty() || !matches!(nodes[0].op, DagOp::Input) {
            return Err(CompilerDiagnostic::new(
                FailureCategory::LoweringFailure,
                "neir_v2_to_deep_mlp",
                "Expected Input as first node".to_string(),
                None,
                None,
            ));
        }
        let mut expected_prev = nodes[0].id.as_str();
        idx += 1;
        while idx < nodes.len() {
            let n = &nodes[idx];
            match &n.op {
                DagOp::Affine {
                    in_dim,
                    out_dim,
                    weight,
                    bias,
                } => {
                    if n.inputs.len() != 1 || n.inputs[0] != expected_prev {
                        return Err(CompilerDiagnostic::new(
                            FailureCategory::LoweringFailure,
                            "neir_v2_to_deep_mlp",
                            format!(
                                "Non-sequential DAG edge at `{}` cannot lower to sequential DeepReLUMLP",
                                n.id
                            ),
                            None,
                            None,
                        ));
                    }
                    let mut is_relu = false;
                    expected_prev = n.id.as_str();
                    if idx + 1 < nodes.len() {
                        if let DagOp::Activation {
                            activation: DagActivation::ReLU,
                        } = &nodes[idx + 1].op
                        {
                            if nodes[idx + 1].inputs.len() == 1
                                && nodes[idx + 1].inputs[0] == expected_prev
                            {
                                is_relu = true;
                                expected_prev = nodes[idx + 1].id.as_str();
                                idx += 1;
                            }
                        }
                    }
                    layers.push(DeepDenseLayer {
                        in_dim: *in_dim,
                        out_dim: *out_dim,
                        weight: weight.clone(),
                        bias: bias.clone(),
                        is_relu,
                    });
                }
                _ => {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::LoweringFailure,
                        "neir_v2_to_deep_mlp",
                        format!(
                            "DAG node `{}` ({:?}) is not a sequential Affine/ReLU layer",
                            n.id, n.op
                        ),
                        None,
                        None,
                    ));
                }
            }
            idx += 1;
        }
        if expected_prev != output_node.as_str() {
            return Err(CompilerDiagnostic::new(
                FailureCategory::LoweringFailure,
                "neir_v2_to_deep_mlp",
                "output_node is not the terminal sequential layer".to_string(),
                None,
                None,
            ));
        }
        Ok(DeepReLUMLP {
            d_in: self.function.input_dim,
            layers,
        })
    }

    /// Extract a `SmoothMLP` (`Softplus`, `SiLU`, `GELU`) into `nerune-neir-v2` (`smooth_hybrid`).
    pub fn from_smooth_mlp(
        mlp: &SmoothMLP,
        fn_name: impl Into<String>,
        domain_radius: f64,
        sharpness_gamma: Option<f64>,
        approx_error_bound: f64,
        model_digest: Option<String>,
    ) -> Result<Self, CompilerDiagnostic> {
        let act = match mlp.activation {
            SmoothActivation::Softplus { beta } => DagActivation::Softplus { beta },
            SmoothActivation::SiLU => DagActivation::SiLU,
            SmoothActivation::GELU => DagActivation::GELU,
        };
        let nodes = vec![
            DagNode {
                id: "x".to_string(),
                op: DagOp::Input,
                inputs: Vec::new(),
                out_dim: mlp.d_in,
            },
            DagNode {
                id: "L0_affine".to_string(),
                op: DagOp::Affine {
                    in_dim: mlp.d_in,
                    out_dim: mlp.hidden_dim,
                    weight: mlp.w1.clone(),
                    bias: mlp.b1.clone(),
                },
                inputs: vec!["x".to_string()],
                out_dim: mlp.hidden_dim,
            },
            DagNode {
                id: "L0_smooth".to_string(),
                op: DagOp::Activation { activation: act },
                inputs: vec!["L0_affine".to_string()],
                out_dim: mlp.hidden_dim,
            },
            DagNode {
                id: "L1_readout".to_string(),
                op: DagOp::Affine {
                    in_dim: mlp.hidden_dim,
                    out_dim: 1,
                    weight: mlp.w2.clone(),
                    bias: vec![mlp.b2],
                },
                inputs: vec!["L0_smooth".to_string()],
                out_dim: 1,
            },
        ];
        NeirV2Document {
            schema: NEIR_SCHEMA_V2.to_string(),
            ir_kind: "smooth_hybrid".to_string(),
            function: NeirV2FunctionSig {
                name: fn_name.into(),
                input_dim: mlp.d_in,
                output_dim: 1,
                param_names: (0..mlp.d_in).map(|i| format!("x{i}")).collect(),
                output_names: vec!["y0".to_string()],
            },
            domain: DomainSpec {
                kind: "l_inf_box".to_string(),
                dim: mlp.d_in,
                radius: domain_radius,
                outside_status: "unknown".to_string(),
            },
            semantics: NeirV2Semantics {
                precision: "ieee754_binary64".to_string(),
                real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
                accumulation_order: "bias_first_left_fold".to_string(),
                approx_error_bound: Some(approx_error_bound),
            },
            body: NeirV2Body::SmoothHybrid {
                nodes,
                output_node: "L1_readout".to_string(),
                deep_dead_chains: Vec::new(),
                quasi_dead_units: Vec::new(),
                sharpness_gamma,
            },
            guarantees: NeirGuarantees {
                claimed_level: if approx_error_bound == 0.0 {
                    "machine_precision".to_string()
                } else {
                    "within_tolerance".to_string()
                },
                domain_scope: "id_box_only".to_string(),
                outside_domain_guarantee: "none_unknown".to_string(),
                formal_proof_status: "lean_algebraic_core_only".to_string(),
                open_obligations: vec![
                    "OPEN-2: Mathlib transcendental SmoothActCert proof".to_string(),
                    "OPEN-3: FloatLib Binary 11 52 f64 rounding proof".to_string(),
                ],
            },
            provenance: NeirProvenance {
                origin_kind: "smooth_mlp_weights".to_string(),
                source_digest_sha256: None,
                parent_neir_digest_sha256: None,
                model_digest_sha256: model_digest.clone(),
                tool_version: NERUNE_COMPILER_VERSION.to_string(),
                cerune_rev: Some(CERUNE_PINNED_REV.to_string()),
                history: vec![TransformStep {
                    step: 0,
                    pass: "smooth_mlp_to_neir_v2".to_string(),
                    input_digests: model_digest.into_iter().collect(),
                    notes: "Exact SmoothMLP extraction into smooth_hybrid NEIR v2".to_string(),
                }],
            },
            diagnostics: Vec::new(),
            content_digest_sha256: String::new(),
        }
        .finalize()
    }

    /// Lower a 1-hidden-layer `smooth_hybrid` NEIR v2 back to `SmoothMLP`.
    pub fn to_smooth_mlp(&self) -> Result<SmoothMLP, CompilerDiagnostic> {
        let NeirV2Body::SmoothHybrid { nodes, .. } = &self.body else {
            return Err(CompilerDiagnostic::new(
                FailureCategory::LoweringFailure,
                "neir_v2_to_smooth_mlp",
                format!("Expected smooth_hybrid, got `{}`", self.ir_kind),
                None,
                None,
            ));
        };
        if nodes.len() != 4 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::LoweringFailure,
                "neir_v2_to_smooth_mlp",
                format!(
                    "Expected 4-node 1-hidden-layer SmoothMLP DAG, got {} nodes",
                    nodes.len()
                ),
                None,
                None,
            ));
        }
        let (DagOp::Input, DagOp::Affine { in_dim, out_dim, weight: w1, bias: b1 }, DagOp::Activation { activation }, DagOp::Affine { out_dim: out2, weight: w2, bias: b2, .. }) =
            (&nodes[0].op, &nodes[1].op, &nodes[2].op, &nodes[3].op)
        else {
            return Err(CompilerDiagnostic::new(
                FailureCategory::LoweringFailure,
                "neir_v2_to_smooth_mlp",
                "DAG does not match Input -> Affine -> SmoothActivation -> Affine(1)".to_string(),
                None,
                None,
            ));
        };
        if *out2 != 1 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::LoweringFailure,
                "neir_v2_to_smooth_mlp",
                format!("SmoothMLP requires scalar output_dim=1, got {out2}"),
                None,
                None,
            ));
        }
        let act = match *activation {
            DagActivation::Softplus { beta } => SmoothActivation::Softplus { beta },
            DagActivation::SiLU => SmoothActivation::SiLU,
            DagActivation::GELU => SmoothActivation::GELU,
            other => {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::LoweringFailure,
                    "neir_v2_to_smooth_mlp",
                    format!("Unsupported SmoothMLP activation `{other:?}`"),
                    None,
                    None,
                ));
            }
        };
        Ok(SmoothMLP {
            d_in: *in_dim,
            hidden_dim: *out_dim,
            activation: act,
            w1: w1.clone(),
            b1: b1.clone(),
            w2: w2.clone(),
            b2: b2[0],
        })
    }

    /// Extract a multi-output (`output_dim >= 1`) 1-hidden-layer ReLU `ModelArtifactV1` into
    /// `cpwl_multi_output` NEIR v2 with Theorem T8 f64 dead safety margin.
    pub fn from_multi_output_1layer_model(
        model: &ModelArtifactV1,
        fn_name: impl Into<String>,
        domain_radius: f64,
    ) -> Result<Self, CompilerDiagnostic> {
        if model.layers.len() != 2
            || model.layers[0].activation != "relu"
            || model.layers[1].activation != "identity"
        {
            return Err(CompilerDiagnostic::new(
                FailureCategory::LoweringFailure,
                "multi_output_to_neir_v2",
                "Expected 2-layer [relu, identity] ModelArtifactV1".to_string(),
                None,
                None,
            ));
        }
        let l0 = &model.layers[0];
        let l1 = &model.layers[1];
        let d_in = l0.in_dim;
        let h = l0.out_dim;
        let d_out = l1.out_dim;

        let mut global_a = vec![vec![0.0_f64; d_in]; d_out];
        let mut global_b = l1.bias.clone();
        let mut planes: Vec<MultiOutputPlane> = Vec::new();
        let mut math_dead_indices: Vec<usize> = Vec::new();
        let mut max_delta = 0.0_f64;

        for i in 0..h {
            let base = i * d_in;
            let row = &l0.weight[base..base + d_in];
            let l1_nrm: f64 = row.iter().map(|v| v.abs()).sum();
            let l2_nrm = l2_norm(row);
            let b_i = l0.bias[i];
            let max_pre = domain_radius * l1_nrm + b_i;
            let min_pre = -domain_radius * l1_nrm + b_i;
            let delta = recommended_f64_dead_margin(d_in, domain_radius, l1_nrm, b_i);

            if max_pre <= -delta {
                math_dead_indices.push(i);
                max_delta = max_delta.max(delta);
                continue;
            }
            if l2_nrm == 0.0 {
                if b_i > 0.0 {
                    for o in 0..d_out {
                        global_b[o] += l1.weight[o * h + i] * b_i;
                    }
                }
                continue;
            }
            let slopes: Vec<f64> = (0..d_out).map(|o| l1.weight[o * h + i]).collect();
            if slopes.iter().all(|&s| s == 0.0) {
                continue;
            }
            if min_pre >= delta {
                for o in 0..d_out {
                    for j in 0..d_in {
                        global_a[o][j] += slopes[o] * row[j];
                    }
                    global_b[o] += slopes[o] * b_i;
                }
                continue;
            }
            let normal: Vec<f64> = row.iter().map(|v| v / l2_nrm).collect();
            let output_slopes: Vec<f64> = slopes.iter().map(|s| s * l2_nrm).collect();
            planes.push(MultiOutputPlane {
                plane_id: format!("P{}", planes.len()),
                normal,
                offset: b_i / l2_nrm,
                output_slopes,
                raw_unit_index: Some(i),
                raw_weight_norm: Some(l2_nrm),
            });
        }

        let cert_method = if math_dead_indices.is_empty() {
            "none"
        } else {
            "l1_with_f64_margin"
        };

        NeirV2Document {
            schema: NEIR_SCHEMA_V2.to_string(),
            ir_kind: "cpwl_multi_output".to_string(),
            function: NeirV2FunctionSig {
                name: fn_name.into(),
                input_dim: d_in,
                output_dim: d_out,
                param_names: (0..d_in).map(|i| format!("x{i}")).collect(),
                output_names: (0..d_out).map(|i| format!("y{i}")).collect(),
            },
            domain: DomainSpec {
                kind: "l_inf_box".to_string(),
                dim: d_in,
                radius: domain_radius,
                outside_status: "unknown".to_string(),
            },
            semantics: NeirV2Semantics {
                precision: "ieee754_binary64".to_string(),
                real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
                accumulation_order: "bias_first_left_fold".to_string(),
                approx_error_bound: Some(0.0),
            },
            body: NeirV2Body::CpwlMultiOutput {
                global_a,
                global_b,
                planes,
                reserved_lanes: NeirReservedLanes {
                    math_dead_indices,
                    safety_margin_delta: max_delta,
                    certification_method: cert_method.to_string(),
                },
                negligible_error_upper_bound: 0.0,
            },
            guarantees: NeirGuarantees {
                claimed_level: "machine_precision".to_string(),
                domain_scope: "id_box_only".to_string(),
                outside_domain_guarantee: "none_unknown".to_string(),
                formal_proof_status: "lean_algebraic_core_only".to_string(),
                open_obligations: vec![
                    "OPEN-3: FloatLib Binary 11 52 f64 rounding proof".to_string(),
                ],
            },
            provenance: NeirProvenance {
                origin_kind: "multi_output_mlp_weights".to_string(),
                source_digest_sha256: None,
                parent_neir_digest_sha256: None,
                model_digest_sha256: Some(model.content_digest_sha256.clone()),
                tool_version: NERUNE_COMPILER_VERSION.to_string(),
                cerune_rev: Some(CERUNE_PINNED_REV.to_string()),
                history: vec![TransformStep {
                    step: 0,
                    pass: "multi_output_model_to_neir_v2".to_string(),
                    input_digests: vec![model.content_digest_sha256.clone()],
                    notes: "Exact multi-output CPWL extraction with Theorem T8 dead safety margin"
                        .to_string(),
                }],
            },
            diagnostics: Vec::new(),
            content_digest_sha256: String::new(),
        }
        .finalize()
    }

    /// Analytically lower `cpwl_multi_output` NEIR v2 to a 2-layer `ModelArtifactV1`.
    pub fn to_multi_output_1layer_model(
        &self,
        reserved_dead_lanes: usize,
    ) -> Result<ModelArtifactV1, CompilerDiagnostic> {
        let NeirV2Body::CpwlMultiOutput {
            global_a,
            global_b,
            planes,
            ..
        } = &self.body
        else {
            return Err(CompilerDiagnostic::new(
                FailureCategory::LoweringFailure,
                "neir_v2_to_multi_output_model",
                format!("Expected cpwl_multi_output, got `{}`", self.ir_kind),
                None,
                None,
            ));
        };
        let d_in = self.function.input_dim;
        let d_out = self.function.output_dim;

        // Collect non-zero affine rows: each non-zero global_a[o] needs a +/- pair (2 hidden units)
        let mut affine_rows: Vec<(usize, f64, Vec<f64>)> = Vec::new();
        for (o, row) in global_a.iter().enumerate() {
            let nrm = l2_norm(row);
            if nrm > 0.0 {
                let a_hat: Vec<f64> = row.iter().map(|v| v / nrm).collect();
                affine_rows.push((o, nrm, a_hat));
            }
        }
        let h = affine_rows.len() * 2 + planes.len() + reserved_dead_lanes;
        let mut w1 = Vec::with_capacity(h * d_in);
        let mut b1 = Vec::with_capacity(h);
        let mut w2 = vec![0.0_f64; d_out * h];

        let mut u = 0usize;
        for (o, nrm, a_hat) in &affine_rows {
            w1.extend_from_slice(a_hat);
            b1.push(0.0);
            w2[o * h + u] = *nrm;
            u += 1;
            for v in a_hat {
                w1.push(-*v);
            }
            b1.push(0.0);
            w2[o * h + u] = -*nrm;
            u += 1;
        }
        for p in planes {
            w1.extend_from_slice(&p.normal);
            b1.push(p.offset);
            for o in 0..d_out {
                w2[o * h + u] = p.output_slopes[o];
            }
            u += 1;
        }
        let mut reserved_indices = Vec::with_capacity(reserved_dead_lanes);
        for _ in 0..reserved_dead_lanes {
            reserved_indices.push(u);
            w1.extend(std::iter::repeat_n(0.0, d_in));
            b1.push(-50.0);
            u += 1;
        }

        let model = ModelArtifactV1 {
            schema: crate::neir::MODEL_SCHEMA_V1.to_string(),
            model_kind: "deep_relu_mlp".to_string(),
            precision: "ieee754_binary64".to_string(),
            accumulation_order: "bias_first_left_fold".to_string(),
            d_in,
            d_out,
            layers: vec![
                ModelLayerV1 {
                    in_dim: d_in,
                    out_dim: h,
                    activation: "relu".to_string(),
                    activation_param: None,
                    weight: w1,
                    bias: b1,
                    freeze_mask: None,
                },
                ModelLayerV1 {
                    in_dim: h,
                    out_dim: d_out,
                    activation: "identity".to_string(),
                    activation_param: None,
                    weight: w2,
                    bias: global_b.clone(),
                    freeze_mask: None,
                },
            ],
            training_metadata: None,
            reserved_metadata: if reserved_indices.is_empty() {
                None
            } else {
                Some(ReservedMetadataV1 {
                    reserved_dead_lanes: reserved_indices,
                    deep_dead_chains: Vec::new(),
                    dead_lane_bias: Some(-50.0),
                })
            },
            provenance: ModelProvenanceV1 {
                created_by: "neir_v2_analytic_lowering".to_string(),
                parent_model_digest_sha256: self.provenance.model_digest_sha256.clone(),
                neir_digest_sha256: Some(self.content_digest_sha256.clone()),
            },
            content_digest_sha256: String::new(),
        };
        model.finalize()
    }

    /// Build a Pre-Norm Transformer Block (`nerune-neir-v2`, `ir_kind = "tensor_graph"`)
    /// matching Nerune Library's `src/nn/transformer.ceru` 1-to-1:
    ///   h1 = x + Attn(LN(x) W_q, LN(x) W_k, LN(x) W_v) W_o
    ///   h2 = h1 + GELU(LN(h1) W_1) W_2
    #[allow(clippy::too_many_arguments)]
    pub fn from_transformer_block(
        fn_name: impl Into<String>,
        seq_len: usize,
        d_model: usize,
        d_ff: usize,
        eps: f64,
        w_q: Vec<f64>,
        w_k: Vec<f64>,
        w_v: Vec<f64>,
        w_o: Vec<f64>,
        w_1: Vec<f64>,
        w_2: Vec<f64>,
        domain_radius: f64,
        memory_budget_bytes: Option<usize>,
    ) -> Result<Self, CompilerDiagnostic> {
        let io_dim = seq_len * d_model;
        let nodes = vec![
            TensorGraphNode {
                id: "x".to_string(),
                op: TensorOp::Input,
                inputs: Vec::new(),
                shape: vec![seq_len, d_model],
            },
            TensorGraphNode {
                id: "w_q".to_string(),
                op: TensorOp::Constant { values: w_q },
                inputs: Vec::new(),
                shape: vec![d_model, d_model],
            },
            TensorGraphNode {
                id: "w_k".to_string(),
                op: TensorOp::Constant { values: w_k },
                inputs: Vec::new(),
                shape: vec![d_model, d_model],
            },
            TensorGraphNode {
                id: "w_v".to_string(),
                op: TensorOp::Constant { values: w_v },
                inputs: Vec::new(),
                shape: vec![d_model, d_model],
            },
            TensorGraphNode {
                id: "w_o".to_string(),
                op: TensorOp::Constant { values: w_o },
                inputs: Vec::new(),
                shape: vec![d_model, d_model],
            },
            TensorGraphNode {
                id: "w_1".to_string(),
                op: TensorOp::Constant { values: w_1 },
                inputs: Vec::new(),
                shape: vec![d_model, d_ff],
            },
            TensorGraphNode {
                id: "w_2".to_string(),
                op: TensorOp::Constant { values: w_2 },
                inputs: Vec::new(),
                shape: vec![d_ff, d_model],
            },
            TensorGraphNode {
                id: "ln1".to_string(),
                op: TensorOp::LayerNorm { eps },
                inputs: vec!["x".to_string()],
                shape: vec![seq_len, d_model],
            },
            TensorGraphNode {
                id: "q".to_string(),
                op: TensorOp::MatMul,
                inputs: vec!["ln1".to_string(), "w_q".to_string()],
                shape: vec![seq_len, d_model],
            },
            TensorGraphNode {
                id: "k".to_string(),
                op: TensorOp::MatMul,
                inputs: vec!["ln1".to_string(), "w_k".to_string()],
                shape: vec![seq_len, d_model],
            },
            TensorGraphNode {
                id: "v".to_string(),
                op: TensorOp::MatMul,
                inputs: vec!["ln1".to_string(), "w_v".to_string()],
                shape: vec![seq_len, d_model],
            },
            TensorGraphNode {
                id: "ctx".to_string(),
                op: TensorOp::ScaledDotProductAttention,
                inputs: vec!["q".to_string(), "k".to_string(), "v".to_string()],
                shape: vec![seq_len, d_model],
            },
            TensorGraphNode {
                id: "attn_out".to_string(),
                op: TensorOp::MatMul,
                inputs: vec!["ctx".to_string(), "w_o".to_string()],
                shape: vec![seq_len, d_model],
            },
            TensorGraphNode {
                id: "h1".to_string(),
                op: TensorOp::Add,
                inputs: vec!["x".to_string(), "attn_out".to_string()],
                shape: vec![seq_len, d_model],
            },
            TensorGraphNode {
                id: "ln2".to_string(),
                op: TensorOp::LayerNorm { eps },
                inputs: vec!["h1".to_string()],
                shape: vec![seq_len, d_model],
            },
            TensorGraphNode {
                id: "ff1".to_string(),
                op: TensorOp::MatMul,
                inputs: vec!["ln2".to_string(), "w_1".to_string()],
                shape: vec![seq_len, d_ff],
            },
            TensorGraphNode {
                id: "gelu".to_string(),
                op: TensorOp::Activation {
                    activation: DagActivation::GELU,
                },
                inputs: vec!["ff1".to_string()],
                shape: vec![seq_len, d_ff],
            },
            TensorGraphNode {
                id: "ff2".to_string(),
                op: TensorOp::MatMul,
                inputs: vec!["gelu".to_string(), "w_2".to_string()],
                shape: vec![seq_len, d_model],
            },
            TensorGraphNode {
                id: "h2".to_string(),
                op: TensorOp::Add,
                inputs: vec!["h1".to_string(), "ff2".to_string()],
                shape: vec![seq_len, d_model],
            },
        ];

        NeirV2Document {
            schema: NEIR_SCHEMA_V2.to_string(),
            ir_kind: "tensor_graph".to_string(),
            function: NeirV2FunctionSig {
                name: fn_name.into(),
                input_dim: io_dim,
                output_dim: io_dim,
                param_names: (0..io_dim).map(|i| format!("x{i}")).collect(),
                output_names: (0..io_dim).map(|i| format!("y{i}")).collect(),
            },
            domain: DomainSpec {
                kind: "l_inf_box".to_string(),
                dim: io_dim,
                radius: domain_radius,
                outside_status: "unknown".to_string(),
            },
            semantics: NeirV2Semantics {
                precision: "ieee754_binary64".to_string(),
                real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
                accumulation_order: "bias_first_left_fold".to_string(),
                approx_error_bound: Some(0.0),
            },
            body: NeirV2Body::TensorGraph {
                nodes,
                output_node: "h2".to_string(),
                memory_budget_bytes,
            },
            guarantees: NeirGuarantees {
                claimed_level: "machine_precision".to_string(),
                domain_scope: "id_box_only".to_string(),
                outside_domain_guarantee: "none_unknown".to_string(),
                formal_proof_status: "unproven".to_string(),
                open_obligations: vec![
                    "OPEN-3: FloatLib Binary 11 52 f64 rounding proof".to_string(),
                ],
            },
            provenance: NeirProvenance {
                origin_kind: "edited_neir".to_string(),
                source_digest_sha256: None,
                parent_neir_digest_sha256: None,
                model_digest_sha256: None,
                tool_version: NERUNE_COMPILER_VERSION.to_string(),
                cerune_rev: Some(CERUNE_PINNED_REV.to_string()),
                history: vec![TransformStep {
                    step: 0,
                    pass: "from_transformer_block".to_string(),
                    input_digests: Vec::new(),
                    notes: format!(
                        "Pre-Norm Transformer Block (seq_len={seq_len}, d_model={d_model}, d_ff={d_ff})"
                    ),
                }],
            },
            diagnostics: Vec::new(),
            content_digest_sha256: String::new(),
        }
        .finalize()
    }

    /// Exact static resource cost accounting (params, activations, static bytes, FLOPs, dead lanes).
    /// Matches Python `phase10c_resource_cost_model::estimate_neir_v2_tensor_graph_cost` 1:1.
    pub fn estimate_resource_cost(&self) -> NeirV2ResourceCost {
        match &self.body {
            NeirV2Body::CpwlMultiOutput {
                planes,
                reserved_lanes,
                ..
            } => {
                let d_in = self.function.input_dim;
                let d_out = self.function.output_dim;
                let h = planes.len() + reserved_lanes.math_dead_indices.len();
                let params = d_out * d_in + d_out + h * (d_in + 1 + d_out);
                let acts = d_in + h + d_out;
                let flops = 2 * d_out * d_in + h * (2 * d_in + 2 * d_out + 1);
                NeirV2ResourceCost {
                    param_count: params,
                    activation_floats: acts,
                    static_memory_bytes: (params + acts) * 8,
                    estimated_flops: flops,
                    reserved_dead_lanes: reserved_lanes.math_dead_indices.len(),
                }
            }
            NeirV2Body::CpwlDeepDag { nodes, .. } | NeirV2Body::SmoothHybrid { nodes, .. } => {
                let mut params = 0usize;
                let mut acts = 0usize;
                let mut flops = 0usize;
                for n in nodes {
                    acts += n.out_dim;
                    match &n.op {
                        DagOp::Affine { in_dim, out_dim, .. } => {
                            params += in_dim * out_dim + out_dim;
                            flops += 2 * in_dim * out_dim + out_dim;
                        }
                        DagOp::Activation { .. } | DagOp::Add => flops += n.out_dim,
                        DagOp::Input | DagOp::Concat => {}
                    }
                }
                NeirV2ResourceCost {
                    param_count: params,
                    activation_floats: acts,
                    static_memory_bytes: (params + acts) * 8,
                    estimated_flops: flops,
                    reserved_dead_lanes: 0,
                }
            }
            NeirV2Body::TensorGraph { nodes, .. } => {
                let mut shapes: HashMap<&str, &Vec<usize>> = HashMap::new();
                let mut params = 0usize;
                let mut acts = 0usize;
                let mut flops = 0usize;
                for n in nodes {
                    let numel: usize = n.shape.iter().product();
                    match &n.op {
                        TensorOp::Constant { .. } => params += numel,
                        _ => acts += numel,
                    }
                    match &n.op {
                        TensorOp::MatMul => {
                            if let (Some(sa), Some(sb)) = (
                                shapes.get(n.inputs[0].as_str()),
                                shapes.get(n.inputs[1].as_str()),
                            ) {
                                flops += 2 * sa[0] * sa[1] * sb[1];
                            }
                        }
                        TensorOp::Add
                        | TensorOp::Mul
                        | TensorOp::Scale { .. }
                        | TensorOp::Activation { .. } => flops += numel,
                        TensorOp::LayerNorm { .. }
                        | TensorOp::RMSNorm { .. }
                        | TensorOp::Softmax => flops += 5 * numel,
                        TensorOp::ScaledDotProductAttention
                        | TensorOp::CausalScaledDotProductAttention => {
                            if let (Some(sq), Some(sk), Some(sv)) = (
                                shapes.get(n.inputs[0].as_str()),
                                shapes.get(n.inputs[1].as_str()),
                                shapes.get(n.inputs[2].as_str()),
                            ) {
                                flops += 2 * sq[0] * sk[0] * sq[1]
                                    + 5 * sq[0] * sk[0]
                                    + 2 * sq[0] * sk[0] * sv[1];
                            }
                        }
                        TensorOp::Input
                        | TensorOp::Constant { .. }
                        | TensorOp::Transpose2D
                        | TensorOp::ConcatLastAxis
                        | TensorOp::GaussianNoise { .. } => {}
                    }
                    shapes.insert(n.id.as_str(), &n.shape);
                }
                NeirV2ResourceCost {
                    param_count: params,
                    activation_floats: acts,
                    static_memory_bytes: (params + acts) * 8,
                    estimated_flops: flops,
                    reserved_dead_lanes: 0,
                }
            }
        }
    }

    /// Human-readable decompiler / explain view of any NEIR v2 document:
    /// prints structure, pseudocode/dataflow, static memory usage, and automatic
    /// edit-safety diagnostics grounded in Lean 4 counterexamples (CE1–CE11).
    pub fn explain_human_readable(&self) -> String {
        let rep = self.verify();
        let mut out = String::new();
        out.push_str(&format!(
            "=== NEIR v2 Explain: {} ===\n",
            self.function.name
        ));
        out.push_str(&format!(
            "Kind       : {} ({} -> {})\n",
            self.ir_kind, self.function.input_dim, self.function.output_dim
        ));
        out.push_str(&format!(
            "Domain     : [-{}, {}]^{} (outside: {})\n",
            self.domain.radius, self.domain.radius, self.domain.dim, self.domain.outside_status
        ));
        out.push_str(&format!(
            "Semantics  : {} | order={} | valid={} | digest_ok={}\n",
            self.semantics.precision,
            self.semantics.accumulation_order,
            rep.valid,
            rep.content_digest_verified
        ));
        out.push_str(&format!(
            "Guarantees : claimed={} -> effective={} | proof={}\n",
            rep.claimed_guarantee_level,
            rep.effective_guarantee_level,
            self.guarantees.formal_proof_status
        ));

        let mut warnings: Vec<String> = Vec::new();
        warnings.push(format!(
            "[CE1] Domain-scoped: guarantees hold only on [-{}, {}]^{}; OOD is unknown.",
            self.domain.radius, self.domain.radius, self.domain.dim
        ));

        out.push_str("\n--- Human-Readable Structure ---\n");
        match &self.body {
            NeirV2Body::CpwlMultiOutput {
                global_a,
                global_b,
                planes,
                reserved_lanes,
                ..
            } => {
                out.push_str(&format!(
                    "Affine base: {} outputs (global_b={:?}, global_a rows={})\n",
                    self.function.output_dim,
                    global_b,
                    global_a.len()
                ));
                out.push_str(&format!("Hinge rules ({}):\n", planes.len()));
                for (i, p) in planes.iter().enumerate() {
                    out.push_str(&format!(
                        "  [{i}] if (dot({:?}, x) + {:.6} > 0) then y += {:?} * (n·x + c)\n",
                        p.normal, p.offset, p.output_slopes
                    ));
                }
                out.push_str(&format!(
                    "Reserved dead lanes: {:?} (cert={}, margin_delta={:.3e})\n",
                    reserved_lanes.math_dead_indices,
                    reserved_lanes.certification_method,
                    reserved_lanes.safety_margin_delta
                ));
                if !reserved_lanes.math_dead_indices.is_empty()
                    && reserved_lanes.safety_margin_delta == 0.0
                {
                    warnings.push(
                        "[CE3] Zero f64 safety margin on dead lanes; prefer Theorem T8 margin delta > 0."
                            .to_string(),
                    );
                }
            }
            NeirV2Body::CpwlDeepDag {
                nodes, output_node, ..
            }
            | NeirV2Body::SmoothHybrid {
                nodes, output_node, ..
            } => {
                for n in nodes {
                    let op_desc = match &n.op {
                        DagOp::Input => "Input".to_string(),
                        DagOp::Affine {
                            in_dim, out_dim, ..
                        } => format!("Affine({in_dim}->{out_dim})"),
                        DagOp::Activation { activation } => format!("Activation({activation:?})"),
                        DagOp::Add => "Add".to_string(),
                        DagOp::Concat => "Concat".to_string(),
                    };
                    out.push_str(&format!(
                        "  {} = {}({})  // dim={}\n",
                        n.id,
                        op_desc,
                        n.inputs.join(", "),
                        n.out_dim
                    ));
                }
                out.push_str(&format!("Return: {output_node}\n"));
            }
            NeirV2Body::TensorGraph {
                nodes,
                output_node,
                memory_budget_bytes,
            } => {
                let mut total_bytes = 0usize;
                let mut const_count = 0usize;
                let mut ln_count = 0usize;
                let mut full_attn_count = 0usize;
                let mut causal_attn_count = 0usize;
                let mut noise_seeds: Vec<i64> = Vec::new();

                for n in nodes {
                    let numel: usize = n.shape.iter().product();
                    total_bytes = total_bytes.saturating_add(numel.saturating_mul(8));
                    match &n.op {
                        TensorOp::Constant { .. } => {
                            const_count += 1;
                        }
                        op => {
                            let op_name = match op {
                                TensorOp::Input => "Input".to_string(),
                                TensorOp::MatMul => "MatMul".to_string(),
                                TensorOp::Add => "Add".to_string(),
                                TensorOp::Mul => "Mul".to_string(),
                                TensorOp::Scale { factor } => format!("Scale({factor:.6})"),
                                TensorOp::Transpose2D => "Transpose2D".to_string(),
                                TensorOp::ConcatLastAxis => "ConcatLastAxis".to_string(),
                                TensorOp::Activation { activation } => {
                                    format!("Activation({activation:?})")
                                }
                                TensorOp::LayerNorm { eps } => {
                                    ln_count += 1;
                                    format!("LayerNorm(eps={eps:.1e})")
                                }
                                TensorOp::RMSNorm { eps } => format!("RMSNorm(eps={eps:.1e})"),
                                TensorOp::Softmax => "Softmax".to_string(),
                                TensorOp::ScaledDotProductAttention => {
                                    full_attn_count += 1;
                                    "ScaledDotProductAttention".to_string()
                                }
                                TensorOp::CausalScaledDotProductAttention => {
                                    causal_attn_count += 1;
                                    "CausalScaledDotProductAttention".to_string()
                                }
                                TensorOp::GaussianNoise { seed, mean, std } => {
                                    noise_seeds.push(*seed);
                                    format!("GaussianNoise(seed={seed}, mean={mean}, std={std})")
                                }
                                TensorOp::Constant { .. } => unreachable!(),
                            };
                            out.push_str(&format!(
                                "  {} = {}({})  // shape={:?}\n",
                                n.id,
                                op_name,
                                n.inputs.join(", "),
                                n.shape
                            ));
                        }
                    }
                }
                out.push_str(&format!(
                    "Return: {output_node}  (constants={const_count}, static_mem={total_bytes} B, budget={:?})\n",
                    memory_budget_bytes
                ));

                if let Ok(circ) = self.extract_transformer_circuits() {
                    let qk_norm: f64 = circ.w_qk.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let ov_norm: f64 = circ.w_ov.iter().map(|v| v * v).sum::<f64>().sqrt();
                    out.push_str(&format!(
                        "Transformer Circuits (gauge-invariant): ||W_QK||_F={qk_norm:.6}, ||W_OV||_F={ov_norm:.6}\n"
                    ));
                }
                if ln_count > 0 {
                    warnings.push(format!(
                        "[CE4/CE5/CE10] Contains {ln_count} LayerNorm node(s): eps>0 breaks scale invariance (CE4); single-coordinate edits upstream of LayerNorm couple across features/logits (CE5/CE10)."
                    ));
                }
                if full_attn_count > 0 {
                    warnings.push(format!(
                        "[CE6] Contains {full_attn_count} unmasked ScaledDotProductAttention node(s): future tokens leak into past token outputs."
                    ));
                }
                if causal_attn_count >= 2 {
                    warnings.push(format!(
                        "[CE11] Multi-layer Causal Attention ({causal_attn_count} layers): edits in earlier layers keep past positions (t < t0) at 0.0 but propagate to future positions (t > t0) via downstream causal attention."
                    ));
                }
                if !noise_seeds.is_empty() {
                    warnings.push(format!(
                        "[Deterministic PRNG] Stochastic nodes pinned to explicit Park-Miller Box-Muller seeds {:?}.",
                        noise_seeds
                    ));
                }
            }
        }

        out.push_str("\n--- Safety & Editability Diagnostics ---\n");
        for w in &warnings {
            out.push_str(&format!("  * {w}\n"));
        }
        if !self.guarantees.open_obligations.is_empty() {
            out.push_str("\n--- Open Proof Obligations ---\n");
            for ob in &self.guarantees.open_obligations {
                out.push_str(&format!("  - {ob}\n"));
            }
        }
        out
    }
}
