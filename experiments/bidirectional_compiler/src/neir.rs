//! Nerune IR (NEIR) v1 standalone file format (`.neir`) and Model Artifact v1 (`.model.json`).
//!
//! Responsibilities:
//!   - Deterministic, canonical UTF-8 JSON serialization (`nerune-neir-v1`, `nerune-model-v1`)
//!   - Pure-Rust FIPS-180-4 SHA-256 content digests (`sha256:<64 hex>`) with zero extra crates
//!   - Strict numerical hygiene (rejects NaN / ±Infinity, normalizes -0.0 -> +0.0)
//!   - Independent NEIR Verifier that NEVER blindly trusts embedded guarantee labels
//!   - Independent NEIR Interpreter (bias-first left-fold, matching Quantelia `matvec_affine_f64`)
//!   - Lossless conversion / migration to and from legacy `ModelSemanticIR` and `ExportedPythonModelFixture`

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::deep_model::{DeepDenseLayer, DeepReLUMLP};
use crate::diagnostics::{CompilerDiagnostic, FailureCategory, SpanInfo};
use crate::model::{ExportedPythonModelFixture, ReLUMLP};
use crate::semantic_ir::{
    BoundaryPlane, DomainSpec, ModelSemanticIR, PlaneBundle, UnitStateCounts, l2_norm,
};
use crate::smooth_model::{SmoothActivation, SmoothMLP};

pub const NEIR_SCHEMA_V1: &str = "nerune-neir-v1";
pub const MODEL_SCHEMA_V1: &str = "nerune-model-v1";
pub const NERUNE_COMPILER_VERSION: &str = "nerune-compiler-v0.1";
pub const CERUNE_PINNED_REV: &str = "d9ff142b1f1882f743fcca953ad175165273318e";

// ---------------------------------------------------------------------------
// Pure-Rust FIPS-180-4 SHA-256 (zero external crate dependency)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

pub struct Sha256Hasher {
    state: [u32; 8],
    buffer: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buffer: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress_block(h: &mut [u32; 8], chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = need.min(data.len());
            self.buffer[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buffer;
                Self::compress_block(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            Self::compress_block(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buffer[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buffer;
            Self::compress_block(&mut self.state, &blk);
            self.buf_len = 0;
        }
        for b in &mut self.buffer[self.buf_len..56] {
            *b = 0;
        }
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buffer;
        Self::compress_block(&mut self.state, &blk);

        let mut out = String::with_capacity(64);
        for word in self.state {
            out.push_str(&format!("{word:08x}"));
        }
        out
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256Hasher::new();
    hasher.update(data);
    hasher.finalize_hex()
}

pub fn sha256_prefixed(data: &[u8]) -> String {
    format!("sha256:{}", sha256_hex(data))
}

pub fn sha256_file_prefixed(path: &std::path::Path) -> std::io::Result<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256Hasher::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("sha256:{}", hasher.finalize_hex()))
}

/// Canonicalize a single IEEE-754 f64: reject NaN/±Infinity and normalize `-0.0 -> 0.0`.
pub fn canonicalize_f64(v: f64, label: &str) -> Result<f64, CompilerDiagnostic> {
    if !v.is_finite() {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "neir_numeric_hygiene",
            format!("Non-finite f64 value `{v}` rejected at `{label}`"),
            None,
            None,
        ));
    }
    if v == 0.0 {
        Ok(0.0_f64)
    } else {
        Ok(v)
    }
}

pub fn canonicalize_vec_f64(xs: &[f64], label: &str) -> Result<Vec<f64>, CompilerDiagnostic> {
    xs.iter()
        .enumerate()
        .map(|(i, &v)| canonicalize_f64(v, &format!("{label}[{i}]")))
        .collect()
}

/// Deterministic pretty JSON serialization (LF line endings + trailing newline).
pub fn to_canonical_json_string<T: Serialize>(value: &T) -> Result<String, CompilerDiagnostic> {
    let mut s = serde_json::to_string_pretty(value).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "neir_serialize",
            format!("Failed to serialize artifact to canonical JSON: {e}"),
            None,
            None,
        )
    })?;
    if !s.ends_with('\n') {
        s.push('\n');
    }
    Ok(s)
}

/// Compute `f64` dead-unit safety margin per Lean Theorem T8 (`rounded_dead_cert_margin_sound`).
/// For dot(w, x) + b over [-R, R]^d_in, accounts for bias-first left-fold rounding + L1 summation.
pub fn recommended_f64_dead_margin(d_in: usize, radius: f64, l1_norm: f64, bias: f64) -> f64 {
    let scale = radius * l1_norm + bias.abs();
    ((d_in + 2) as f64) * f64::EPSILON * scale.max(1.0)
}

// ---------------------------------------------------------------------------
// NEIR v1 (`nerune-neir-v1`, `.neir`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActiveRepresentation {
    ExactPlanes,
    Bundles,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeirFunctionSig {
    pub name: String,
    pub input_dim: usize,
    pub output_dim: usize,
    pub param_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeirSemantics {
    pub precision: String,
    pub real_vs_float: String,
    pub accumulation_order: String,
    pub active_representation: ActiveRepresentation,
    pub bundle_approx_error_bound: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeirReservedLanes {
    pub math_dead_indices: Vec<usize>,
    pub safety_margin_delta: f64,
    pub certification_method: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeirCpwlBody {
    pub global_a: Vec<f64>,
    pub global_b: f64,
    pub planes: Vec<BoundaryPlane>,
    pub bundles: Vec<PlaneBundle>,
    pub reserved_lanes: NeirReservedLanes,
    pub unit_state_counts: Option<UnitStateCounts>,
    pub negligible_error_upper_bound: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeirGuarantees {
    pub claimed_level: String,
    pub domain_scope: String,
    pub outside_domain_guarantee: String,
    pub formal_proof_status: String,
    pub open_obligations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransformStep {
    pub step: usize,
    pub pass: String,
    pub input_digests: Vec<String>,
    pub notes: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeirProvenance {
    pub origin_kind: String,
    pub source_digest_sha256: Option<String>,
    pub parent_neir_digest_sha256: Option<String>,
    pub model_digest_sha256: Option<String>,
    pub tool_version: String,
    pub cerune_rev: Option<String>,
    pub history: Vec<TransformStep>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeirDocument {
    pub schema: String,
    pub ir_kind: String,
    pub function: NeirFunctionSig,
    pub domain: DomainSpec,
    pub semantics: NeirSemantics,
    pub body: NeirCpwlBody,
    pub guarantees: NeirGuarantees,
    pub provenance: NeirProvenance,
    pub diagnostics: Vec<CompilerDiagnostic>,
    pub content_digest_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeirVerifierReport {
    pub valid: bool,
    pub content_digest_verified: bool,
    pub claimed_guarantee_level: String,
    pub effective_guarantee_level: String,
    pub downgraded_reason: Option<String>,
    pub max_bundle_cos_spread: f64,
    pub max_bundle_offset_spread: f64,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
}

impl NeirDocument {
    /// Compute canonical SHA-256 digest over the document with `content_digest_sha256` blanked.
    pub fn compute_digest(&self) -> Result<String, CompilerDiagnostic> {
        let mut copy = self.clone();
        copy.content_digest_sha256.clear();
        let canonical = to_canonical_json_string(&copy)?;
        Ok(sha256_prefixed(canonical.as_bytes()))
    }

    /// Normalize numeric values (`-0.0 -> 0.0`, reject NaN/Inf) and stamp canonical SHA-256.
    pub fn finalize(mut self) -> Result<Self, CompilerDiagnostic> {
        self.domain.radius = canonicalize_f64(self.domain.radius, "domain.radius")?;
        if let Some(b) = self.semantics.bundle_approx_error_bound {
            self.semantics.bundle_approx_error_bound =
                Some(canonicalize_f64(b, "semantics.bundle_approx_error_bound")?);
        }
        self.body.global_a = canonicalize_vec_f64(&self.body.global_a, "body.global_a")?;
        self.body.global_b = canonicalize_f64(self.body.global_b, "body.global_b")?;
        for (i, p) in self.body.planes.iter_mut().enumerate() {
            p.normal = canonicalize_vec_f64(&p.normal, &format!("body.planes[{i}].normal"))?;
            p.offset = canonicalize_f64(p.offset, &format!("body.planes[{i}].offset"))?;
            p.output_slope =
                canonicalize_f64(p.output_slope, &format!("body.planes[{i}].output_slope"))?;
            if let Some(rn) = p.raw_weight_norm {
                p.raw_weight_norm =
                    Some(canonicalize_f64(rn, &format!("body.planes[{i}].raw_weight_norm"))?);
            }
        }
        for (i, b) in self.body.bundles.iter_mut().enumerate() {
            b.normal = canonicalize_vec_f64(&b.normal, &format!("body.bundles[{i}].normal"))?;
            b.offset = canonicalize_f64(b.offset, &format!("body.bundles[{i}].offset"))?;
            b.total_output_slope = canonicalize_f64(
                b.total_output_slope,
                &format!("body.bundles[{i}].total_output_slope"),
            )?;
            b.max_cos_spread =
                canonicalize_f64(b.max_cos_spread, &format!("body.bundles[{i}].max_cos_spread"))?;
            b.max_offset_spread = canonicalize_f64(
                b.max_offset_spread,
                &format!("body.bundles[{i}].max_offset_spread"),
            )?;
        }
        self.body.reserved_lanes.safety_margin_delta = canonicalize_f64(
            self.body.reserved_lanes.safety_margin_delta,
            "body.reserved_lanes.safety_margin_delta",
        )?;
        self.body.negligible_error_upper_bound = canonicalize_f64(
            self.body.negligible_error_upper_bound,
            "body.negligible_error_upper_bound",
        )?;
        self.content_digest_sha256 = self.compute_digest()?;
        Ok(self)
    }

    /// Deterministic Printer to `.neir` JSON text.
    pub fn to_neir_text(&self) -> Result<String, CompilerDiagnostic> {
        let rep = self.verify();
        if !rep.valid {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "neir_printer",
                format!("Refusing to print invalid NEIR document: {}", rep.errors.join("; ")),
                None,
                None,
            ));
        }
        to_canonical_json_string(self)
    }

    /// Strict Parser from `.neir` JSON text (always runs Verifier before returning!).
    pub fn from_neir_text(text: &str) -> Result<(Self, NeirVerifierReport), CompilerDiagnostic> {
        let doc: NeirDocument = serde_json::from_str(text).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "neir_parser",
                format!("Invalid NEIR JSON syntax or schema violation: {e}"),
                None,
                None,
            )
        })?;
        let report = doc.verify();
        if !report.valid {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "neir_verifier",
                format!("NEIR verification failed: {}", report.errors.join("; ")),
                None,
                None,
            ));
        }
        Ok((doc, report))
    }

    /// Independent NEIR Verifier:
    ///   - Checks schema, version, ir_kind, finiteness, `-0.0` canonicality, unit normals,
    ///     bundle membership, domain contract, and SHA-256 digest.
    ///   - NEVER blindly trusts `guarantees.claimed_level`; downgrades or rejects inconsistent claims!
    pub fn verify(&self) -> NeirVerifierReport {
        let mut errors: Vec<String> = Vec::new();
        let mut warnings: Vec<String> = Vec::new();

        if self.schema != NEIR_SCHEMA_V1 {
            errors.push(format!(
                "Unsupported NEIR schema `{}` (expected `{NEIR_SCHEMA_V1}`)",
                self.schema
            ));
        }
        if self.ir_kind != "cpwl_1layer" {
            errors.push(format!(
                "Unsupported ir_kind `{}` (only `cpwl_1layer` is implemented in v1)",
                self.ir_kind
            ));
        }
        if self.function.name.trim().is_empty() {
            errors.push("function.name must be non-empty".to_string());
        }
        if self.function.input_dim == 0 {
            errors.push("function.input_dim must be >= 1".to_string());
        }
        if self.function.output_dim != 1 {
            errors.push(format!(
                "function.output_dim={} unsupported in NEIR v1 (expected 1)",
                self.function.output_dim
            ));
        }
        if self.function.param_names.len() != self.function.input_dim {
            errors.push(format!(
                "param_names length {} != input_dim {}",
                self.function.param_names.len(),
                self.function.input_dim
            ));
        } else {
            let mut seen = HashSet::new();
            for p in &self.function.param_names {
                if p.trim().is_empty() || !seen.insert(p.as_str()) {
                    errors.push(format!("Invalid or duplicate parameter name `{p}`"));
                }
            }
        }

        if self.domain.kind != "l_inf_box" {
            errors.push(format!("Unsupported domain.kind `{}`", self.domain.kind));
        }
        if self.domain.dim != self.function.input_dim {
            errors.push(format!(
                "domain.dim {} != function.input_dim {}",
                self.domain.dim, self.function.input_dim
            ));
        }
        if !self.domain.radius.is_finite() || self.domain.radius <= 0.0 {
            errors.push(format!(
                "domain.radius must be finite and > 0 (got {})",
                self.domain.radius
            ));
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
        if let Some(bound) = self.semantics.bundle_approx_error_bound {
            if !bound.is_finite() || bound < 0.0 {
                errors.push(format!(
                    "semantics.bundle_approx_error_bound must be finite >= 0 (got {bound})"
                ));
            } else if bound == 0.0 && bound.is_sign_negative() {
                errors.push("Non-canonical -0.0 at semantics.bundle_approx_error_bound".to_string());
            }
        }

        if self.body.global_a.len() != self.function.input_dim {
            errors.push(format!(
                "body.global_a length {} != input_dim {}",
                self.body.global_a.len(),
                self.function.input_dim
            ));
        }
        for (j, &v) in self.body.global_a.iter().enumerate() {
            if !v.is_finite() {
                errors.push(format!("Non-finite body.global_a[{j}]"));
            } else if v == 0.0 && v.is_sign_negative() {
                errors.push(format!("Non-canonical -0.0 at body.global_a[{j}]"));
            }
        }
        if !self.body.global_b.is_finite() {
            errors.push("Non-finite body.global_b".to_string());
        } else if self.body.global_b == 0.0 && self.body.global_b.is_sign_negative() {
            errors.push("Non-canonical -0.0 at body.global_b".to_string());
        }

        let mut plane_ids = HashSet::new();
        for (i, p) in self.body.planes.iter().enumerate() {
            if p.plane_id.trim().is_empty() || !plane_ids.insert(p.plane_id.as_str()) {
                errors.push(format!("Invalid or duplicate plane_id `{}`", p.plane_id));
            }
            if p.normal.len() != self.function.input_dim {
                errors.push(format!(
                    "planes[{i}].normal len {} != input_dim {}",
                    p.normal.len(),
                    self.function.input_dim
                ));
            } else {
                for (j, &v) in p.normal.iter().enumerate() {
                    if !v.is_finite() {
                        errors.push(format!("Non-finite planes[{i}].normal[{j}]"));
                    } else if v == 0.0 && v.is_sign_negative() {
                        errors.push(format!("Non-canonical -0.0 at planes[{i}].normal[{j}]"));
                    }
                }
                let nrm = l2_norm(&p.normal);
                if (nrm - 1.0).abs() > 1.0e-7 {
                    errors.push(format!(
                        "planes[{i}] normal is not unit-normalized (||n||_2 = {nrm})"
                    ));
                }
            }
            if !p.offset.is_finite() || !p.output_slope.is_finite() {
                errors.push(format!("Non-finite offset or slope in planes[{i}]"));
            } else {
                if p.offset == 0.0 && p.offset.is_sign_negative() {
                    errors.push(format!("Non-canonical -0.0 at planes[{i}].offset"));
                }
                if p.output_slope == 0.0 && p.output_slope.is_sign_negative() {
                    errors.push(format!("Non-canonical -0.0 at planes[{i}].output_slope"));
                }
            }
            if let Some(rn) = p.raw_weight_norm {
                if !rn.is_finite() || rn <= 0.0 {
                    errors.push(format!("Invalid raw_weight_norm in planes[{i}]"));
                }
            }
        }

        let mut bundle_ids = HashSet::new();
        let mut max_cos_spread = 0.0_f64;
        let mut max_offset_spread = 0.0_f64;
        for (i, b) in self.body.bundles.iter().enumerate() {
            if b.bundle_id.trim().is_empty() || !bundle_ids.insert(b.bundle_id.as_str()) {
                errors.push(format!("Invalid or duplicate bundle_id `{}`", b.bundle_id));
            }
            if b.normal.len() != self.function.input_dim {
                errors.push(format!("bundles[{i}].normal dim mismatch"));
            } else {
                for (j, &v) in b.normal.iter().enumerate() {
                    if !v.is_finite() {
                        errors.push(format!("Non-finite bundles[{i}].normal[{j}]"));
                    } else if v == 0.0 && v.is_sign_negative() {
                        errors.push(format!("Non-canonical -0.0 at bundles[{i}].normal[{j}]"));
                    }
                }
                let nrm = l2_norm(&b.normal);
                if !nrm.is_finite() || (nrm - 1.0).abs() > 1.0e-7 {
                    errors.push(format!(
                        "bundles[{i}] normal is not unit-normalized (||n||_2 = {nrm})"
                    ));
                }
            }
            if !b.offset.is_finite()
                || !b.total_output_slope.is_finite()
                || !b.max_cos_spread.is_finite()
                || b.max_cos_spread < 0.0
                || !b.max_offset_spread.is_finite()
                || b.max_offset_spread < 0.0
            {
                errors.push(format!("Invalid numeric fields in bundles[{i}]"));
            } else {
                if b.offset == 0.0 && b.offset.is_sign_negative() {
                    errors.push(format!("Non-canonical -0.0 at bundles[{i}].offset"));
                }
                if b.total_output_slope == 0.0 && b.total_output_slope.is_sign_negative() {
                    errors.push(format!("Non-canonical -0.0 at bundles[{i}].total_output_slope"));
                }
                if b.max_cos_spread == 0.0 && b.max_cos_spread.is_sign_negative() {
                    errors.push(format!("Non-canonical -0.0 at bundles[{i}].max_cos_spread"));
                }
                if b.max_offset_spread == 0.0 && b.max_offset_spread.is_sign_negative() {
                    errors.push(format!("Non-canonical -0.0 at bundles[{i}].max_offset_spread"));
                }
            }
            max_cos_spread = max_cos_spread.max(b.max_cos_spread);
            max_offset_spread = max_offset_spread.max(b.max_offset_spread);
            for pid in &b.member_plane_ids {
                if !plane_ids.contains(pid.as_str()) {
                    errors.push(format!(
                        "bundles[{i}] references unknown plane_id `{pid}`"
                    ));
                }
            }
        }

        if !self.body.negligible_error_upper_bound.is_finite()
            || self.body.negligible_error_upper_bound < 0.0
        {
            errors.push("body.negligible_error_upper_bound must be finite >= 0".to_string());
        } else if self.body.negligible_error_upper_bound == 0.0
            && self.body.negligible_error_upper_bound.is_sign_negative()
        {
            errors.push("Non-canonical -0.0 at body.negligible_error_upper_bound".to_string());
        }
        if !self.body.reserved_lanes.safety_margin_delta.is_finite()
            || self.body.reserved_lanes.safety_margin_delta < 0.0
        {
            errors.push("reserved_lanes.safety_margin_delta must be finite >= 0".to_string());
        } else if self.body.reserved_lanes.safety_margin_delta == 0.0
            && self.body.reserved_lanes.safety_margin_delta.is_sign_negative()
        {
            errors.push("Non-canonical -0.0 at reserved_lanes.safety_margin_delta".to_string());
        }
        if !matches!(
            self.body.reserved_lanes.certification_method.as_str(),
            "none" | "exact_l1_zero_margin" | "l1_with_f64_margin" | "ibp_f64_margin"
        ) {
            errors.push(format!(
                "Unsupported reserved_lanes.certification_method `{}`",
                self.body.reserved_lanes.certification_method
            ));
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
            errors.push(format!(
                "guarantees.outside_domain_guarantee must be `none_unknown` (got `{}`)",
                self.guarantees.outside_domain_guarantee
            ));
        }
        if self.guarantees.formal_proof_status != "lean_algebraic_core_only"
            && self.guarantees.formal_proof_status != "unproven"
        {
            errors.push(format!(
                "Unsupported or overclaimed formal_proof_status `{}`",
                self.guarantees.formal_proof_status
            ));
        }
        if !matches!(
            self.provenance.origin_kind.as_str(),
            "cerune_hir"
                | "relu_mlp_weights"
                | "deep_relu_mlp_weights"
                | "smooth_mlp_weights"
                | "migrated_legacy_semantic_ir_v2"
                | "edited_neir"
        ) {
            errors.push(format!(
                "Unsupported provenance.origin_kind `{}`",
                self.provenance.origin_kind
            ));
        }

        // Verify SHA-256 content digest
        let content_digest_verified = match self.compute_digest() {
            Ok(expected) => {
                if self.content_digest_sha256 != expected {
                    errors.push(format!(
                        "content_digest_sha256 mismatch: file has `{}`, recomputed `{expected}`",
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

        // Re-verify claimed guarantee level independently (NEVER trust file claims blindly!)
        let mut effective = self.guarantees.claimed_level.clone();
        let mut downgraded_reason: Option<String> = None;

        if self.guarantees.claimed_level == "analytic_exact" {
            if self.body.negligible_error_upper_bound > 0.0 {
                errors.push(format!(
                    "Claimed `analytic_exact` contradicts non-zero negligible_error_upper_bound={}",
                    self.body.negligible_error_upper_bound
                ));
                effective = "within_tolerance".to_string();
                downgraded_reason = Some("non-zero negligible_error_upper_bound".to_string());
            } else if self.semantics.active_representation == ActiveRepresentation::Bundles
                && (max_cos_spread > 1.0e-11 || max_offset_spread > 1.0e-11)
            {
                errors.push(format!(
                    "Claimed `analytic_exact` with active_representation=`bundles` but bundle spread is non-zero (cos={max_cos_spread:.3e}, offset={max_offset_spread:.3e})"
                ));
                effective = "within_tolerance".to_string();
                downgraded_reason = Some("non-zero bundle approximation spread".to_string());
            }
        }

        if !self.body.reserved_lanes.math_dead_indices.is_empty()
            && self.body.reserved_lanes.certification_method == "exact_l1_zero_margin"
            && self.body.reserved_lanes.safety_margin_delta == 0.0
        {
            warnings.push(
                "AUDIT-1 notice: dead lanes certified with zero f64 rounding margin (delta=0); re-verify with Theorem T8 safety margin before patching".to_string(),
            );
            if effective == "analytic_exact" {
                effective = "machine_precision".to_string();
                downgraded_reason = Some("zero-margin f64 dead certification (AUDIT-1)".to_string());
            }
        }

        NeirVerifierReport {
            valid: errors.is_empty(),
            content_digest_verified,
            claimed_guarantee_level: self.guarantees.claimed_level.clone(),
            effective_guarantee_level: effective,
            downgraded_reason,
            max_bundle_cos_spread: max_cos_spread,
            max_bundle_offset_spread: max_offset_spread,
            warnings,
            errors,
        }
    }

    /// Standalone deterministic NEIR Interpreter (bias-first left-fold, matching Quantelia).
    pub fn evaluate_one(&self, x: &[f64]) -> Result<f64, CompilerDiagnostic> {
        self.evaluate_with_mode(x, self.semantics.active_representation)
    }

    pub fn evaluate_with_mode(
        &self,
        x: &[f64],
        mode: ActiveRepresentation,
    ) -> Result<f64, CompilerDiagnostic> {
        if x.len() != self.function.input_dim {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "neir_interpreter",
                format!(
                    "Input dimension mismatch: expected {}, got {}",
                    self.function.input_dim,
                    x.len()
                ),
                None,
                None,
            ));
        }
        for (j, &v) in x.iter().enumerate() {
            if !v.is_finite() {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "neir_interpreter",
                    format!("Non-finite input x[{j}]={v}"),
                    None,
                    None,
                ));
            }
        }
        let mut out = self.body.global_b;
        for j in 0..self.function.input_dim {
            out += self.body.global_a[j] * x[j];
        }
        match mode {
            ActiveRepresentation::ExactPlanes => {
                for p in &self.body.planes {
                    let mut z = p.offset;
                    for j in 0..self.function.input_dim {
                        z += p.normal[j] * x[j];
                    }
                    if z > 0.0 {
                        out += p.output_slope * z;
                    }
                }
            }
            ActiveRepresentation::Bundles => {
                for b in &self.body.bundles {
                    let mut z = b.offset;
                    for j in 0..self.function.input_dim {
                        z += b.normal[j] * x[j];
                    }
                    if z > 0.0 {
                        out += b.total_output_slope * z;
                    }
                }
            }
        }
        Ok(if out == 0.0 { 0.0 } else { out })
    }

    /// Convert from existing `ModelSemanticIR` to canonical `.neir` (`NeirDocument`) losslessly.
    pub fn from_semantic_ir(
        ir: &ModelSemanticIR,
        active_rep: ActiveRepresentation,
        provenance: NeirProvenance,
        safety_margin_delta: f64,
        certification_method: impl Into<String>,
        diagnostics: Vec<CompilerDiagnostic>,
    ) -> Result<Self, CompilerDiagnostic> {
        let mut max_spread = 0.0_f64;
        for b in &ir.bundles {
            max_spread = max_spread
                .max(b.max_cos_spread)
                .max(b.max_offset_spread);
        }
        let bundle_approx_error_bound = if max_spread == 0.0 {
            Some(0.0)
        } else {
            // Conservative upper bound on bundle deviation over [-R, R]^d:
            // sum_b |v_b| * (R * sqrt(d) * sqrt(2 * max_cos_spread) + max_offset_spread)
            let d_sqrt = (ir.input_dim as f64).sqrt();
            let bound: f64 = ir
                .bundles
                .iter()
                .map(|b| {
                    let normal_err = (2.0 * b.max_cos_spread.max(0.0)).sqrt();
                    b.total_output_slope.abs()
                        * (ir.domain.radius * d_sqrt * normal_err + b.max_offset_spread)
                })
                .sum();
            Some(bound)
        };

        let domain_scope = if ir.origin_kind == "cerune_hir" && ir.math_dead_indices.is_empty() {
            "all_real_space".to_string()
        } else {
            "id_box_only".to_string()
        };

        let claimed_level = if active_rep == ActiveRepresentation::Bundles
            && max_spread > 1.0e-11
            && ir.guarantee_level == "analytic_exact"
        {
            "within_tolerance".to_string()
        } else {
            ir.guarantee_level.clone()
        };

        let canonical_domain_kind = match ir.domain.kind.as_str() {
            "l_inf_box" | "hypercube" => "l_inf_box".to_string(),
            other => {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "neir_from_semantic_ir",
                    format!("Unsupported legacy domain.kind `{other}`"),
                    None,
                    None,
                ));
            }
        };
        let mut domain = ir.domain.clone();
        domain.kind = canonical_domain_kind;

        let doc = NeirDocument {
            schema: NEIR_SCHEMA_V1.to_string(),
            ir_kind: "cpwl_1layer".to_string(),
            function: NeirFunctionSig {
                name: ir.function_name.clone(),
                input_dim: ir.input_dim,
                output_dim: 1,
                param_names: ir.param_names.clone(),
            },
            domain,
            semantics: NeirSemantics {
                precision: "ieee754_binary64".to_string(),
                real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
                accumulation_order: "bias_first_left_fold".to_string(),
                active_representation: active_rep,
                bundle_approx_error_bound,
            },
            body: NeirCpwlBody {
                global_a: ir.global_a.clone(),
                global_b: ir.global_b,
                planes: ir.planes.clone(),
                bundles: ir.bundles.clone(),
                reserved_lanes: NeirReservedLanes {
                    math_dead_indices: ir.math_dead_indices.clone(),
                    safety_margin_delta,
                    certification_method: certification_method.into(),
                },
                unit_state_counts: ir.unit_state_counts.clone(),
                negligible_error_upper_bound: ir.negligible_error_upper_bound,
            },
            guarantees: NeirGuarantees {
                claimed_level,
                domain_scope,
                outside_domain_guarantee: "none_unknown".to_string(),
                formal_proof_status: "lean_algebraic_core_only".to_string(),
                open_obligations: vec![
                    "OPEN-1".to_string(),
                    "OPEN-3".to_string(),
                    "OPEN-4".to_string(),
                ],
            },
            provenance,
            diagnostics,
            content_digest_sha256: String::new(),
        };
        doc.finalize()
    }

    /// Lossless bridge back to internal `ModelSemanticIR` for existing compiler passes.
    pub fn to_semantic_ir(&self) -> Result<ModelSemanticIR, CompilerDiagnostic> {
        let rep = self.verify();
        if !rep.valid {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "neir_to_legacy_ir",
                format!("Cannot lower invalid NEIR document: {}", rep.errors.join("; ")),
                None,
                None,
            ));
        }
        let mut legacy_domain = self.domain.clone();
        legacy_domain.kind = "hypercube".to_string();
        Ok(ModelSemanticIR {
            ir_version: self.schema.clone(),
            function_name: self.function.name.clone(),
            input_dim: self.function.input_dim,
            param_names: self.function.param_names.clone(),
            domain: legacy_domain,
            global_a: self.body.global_a.clone(),
            global_b: self.body.global_b,
            planes: self.body.planes.clone(),
            bundles: self.body.bundles.clone(),
            math_dead_indices: self.body.reserved_lanes.math_dead_indices.clone(),
            unit_state_counts: self.body.unit_state_counts.clone(),
            negligible_error_upper_bound: self.body.negligible_error_upper_bound,
            origin_kind: self.provenance.origin_kind.clone(),
            guarantee_level: rep.effective_guarantee_level,
        })
    }
}

// ---------------------------------------------------------------------------
// Backend-Neutral Model Artifact v1 (`nerune-model-v1`, `.model.json`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelLayerV1 {
    pub in_dim: usize,
    pub out_dim: usize,
    pub activation: String, // "identity" | "relu" | "softplus" | "silu" | "gelu_tanh"
    pub activation_param: Option<f64>,
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
    pub freeze_mask: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingMetadataV1 {
    pub origin: String,
    pub seed: Option<u64>,
    pub optimizer: Option<String>,
    pub loss: Option<String>,
    pub epochs: Option<usize>,
    pub notes: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReservedMetadataV1 {
    pub reserved_dead_lanes: Vec<usize>,
    pub deep_dead_chains: Vec<Vec<usize>>,
    pub dead_lane_bias: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelProvenanceV1 {
    pub created_by: String,
    pub parent_model_digest_sha256: Option<String>,
    pub neir_digest_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelArtifactV1 {
    pub schema: String,
    pub model_kind: String, // "relu_mlp_1layer" | "deep_relu_mlp" | "smooth_mlp"
    pub precision: String,
    pub accumulation_order: String,
    pub d_in: usize,
    pub d_out: usize,
    pub layers: Vec<ModelLayerV1>,
    pub training_metadata: Option<TrainingMetadataV1>,
    pub reserved_metadata: Option<ReservedMetadataV1>,
    pub provenance: ModelProvenanceV1,
    pub content_digest_sha256: String,
}

impl ModelArtifactV1 {
    pub fn compute_digest(&self) -> Result<String, CompilerDiagnostic> {
        let mut copy = self.clone();
        copy.content_digest_sha256.clear();
        let canonical = to_canonical_json_string(&copy)?;
        Ok(sha256_prefixed(canonical.as_bytes()))
    }

    pub fn finalize(mut self) -> Result<Self, CompilerDiagnostic> {
        for (li, layer) in self.layers.iter_mut().enumerate() {
            layer.weight = canonicalize_vec_f64(&layer.weight, &format!("layers[{li}].weight"))?;
            layer.bias = canonicalize_vec_f64(&layer.bias, &format!("layers[{li}].bias"))?;
            if let Some(p) = layer.activation_param {
                layer.activation_param =
                    Some(canonicalize_f64(p, &format!("layers[{li}].activation_param"))?);
            }
        }
        if let Some(rm) = self.reserved_metadata.as_mut() {
            if let Some(b) = rm.dead_lane_bias {
                rm.dead_lane_bias = Some(canonicalize_f64(b, "reserved_metadata.dead_lane_bias")?);
            }
        }
        self.content_digest_sha256 = self.compute_digest()?;
        Ok(self)
    }

    pub fn verify(&self) -> Result<(), CompilerDiagnostic> {
        if self.schema != MODEL_SCHEMA_V1 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "model_verifier",
                format!("Unsupported model schema `{}`", self.schema),
                None,
                None,
            ));
        }
        if self.precision != "ieee754_binary64" || self.accumulation_order != "bias_first_left_fold"
        {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "model_verifier",
                "Model precision/accumulation_order mismatch".to_string(),
                None,
                None,
            ));
        }
        if self.layers.is_empty() {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "model_verifier",
                "Model must have at least 1 layer".to_string(),
                None,
                None,
            ));
        }
        let mut expected_in = self.d_in;
        for (i, l) in self.layers.iter().enumerate() {
            if l.in_dim != expected_in || l.out_dim == 0 {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "model_verifier",
                    format!("Layer {i} dimension chain broken"),
                    None,
                    None,
                ));
            }
            if l.weight.len() != l.out_dim * l.in_dim || l.bias.len() != l.out_dim {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "model_verifier",
                    format!("Layer {i} weight/bias length mismatch"),
                    None,
                    None,
                ));
            }
            for &v in l.weight.iter().chain(&l.bias) {
                if !v.is_finite() {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::UnverifiableOrGuaranteeFailure,
                        "model_verifier",
                        format!("Non-finite parameter in layer {i}"),
                        None,
                        None,
                    ));
                }
            }
            expected_in = l.out_dim;
        }
        if expected_in != self.d_out {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "model_verifier",
                format!("Final layer out_dim {expected_in} != d_out {}", self.d_out),
                None,
                None,
            ));
        }
        let expected_digest = self.compute_digest()?;
        if self.content_digest_sha256 != expected_digest {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "model_verifier",
                format!(
                    "Model content_digest_sha256 mismatch: file `{}`, recomputed `{expected_digest}`",
                    self.content_digest_sha256
                ),
                None,
                None,
            ));
        }
        Ok(())
    }

    pub fn from_json_text(text: &str) -> Result<Self, CompilerDiagnostic> {
        let m: Self = serde_json::from_str(text).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "model_parser",
                format!("Failed to parse ModelArtifactV1: {e}"),
                None,
                None,
            )
        })?;
        m.verify()?;
        Ok(m)
    }

    pub fn to_json_text(&self) -> Result<String, CompilerDiagnostic> {
        self.verify()?;
        to_canonical_json_string(self)
    }

    pub fn from_relu_mlp(
        mlp: &ReLUMLP,
        training_metadata: Option<TrainingMetadataV1>,
        reserved_metadata: Option<ReservedMetadataV1>,
        provenance: ModelProvenanceV1,
    ) -> Result<Self, CompilerDiagnostic> {
        Self {
            schema: MODEL_SCHEMA_V1.to_string(),
            model_kind: "relu_mlp_1layer".to_string(),
            precision: "ieee754_binary64".to_string(),
            accumulation_order: "bias_first_left_fold".to_string(),
            d_in: mlp.d_in,
            d_out: 1,
            layers: vec![
                ModelLayerV1 {
                    in_dim: mlp.d_in,
                    out_dim: mlp.hidden_dim,
                    activation: "relu".to_string(),
                    activation_param: None,
                    weight: mlp.w1.clone(),
                    bias: mlp.b1.clone(),
                    freeze_mask: None,
                },
                ModelLayerV1 {
                    in_dim: mlp.hidden_dim,
                    out_dim: 1,
                    activation: "identity".to_string(),
                    activation_param: None,
                    weight: mlp.w2.clone(),
                    bias: vec![mlp.b2],
                    freeze_mask: None,
                },
            ],
            training_metadata,
            reserved_metadata,
            provenance,
            content_digest_sha256: String::new(),
        }
        .finalize()
    }

    pub fn to_relu_mlp(&self) -> Result<ReLUMLP, CompilerDiagnostic> {
        self.verify()?;
        if self.model_kind != "relu_mlp_1layer"
            || self.layers.len() != 2
            || self.layers[0].activation != "relu"
            || self.layers[1].activation != "identity"
            || self.d_out != 1
        {
            return Err(CompilerDiagnostic::new(
                FailureCategory::LoweringFailure,
                "model_to_relu_mlp",
                format!(
                    "Model kind `{}` with {} layers is not a 1-hidden-layer scalar ReLUMLP",
                    self.model_kind,
                    self.layers.len()
                ),
                None,
                None,
            ));
        }
        Ok(ReLUMLP {
            d_in: self.d_in,
            hidden_dim: self.layers[0].out_dim,
            w1: self.layers[0].weight.clone(),
            b1: self.layers[0].bias.clone(),
            w2: self.layers[1].weight.clone(),
            b2: self.layers[1].bias[0],
        })
    }

    pub fn from_deep_relu_mlp(
        deep: &DeepReLUMLP,
        reserved_metadata: Option<ReservedMetadataV1>,
        provenance: ModelProvenanceV1,
    ) -> Result<Self, CompilerDiagnostic> {
        let layers: Vec<ModelLayerV1> = deep
            .layers
            .iter()
            .map(|l| ModelLayerV1 {
                in_dim: l.in_dim,
                out_dim: l.out_dim,
                activation: if l.is_relu {
                    "relu".to_string()
                } else {
                    "identity".to_string()
                },
                activation_param: None,
                weight: l.weight.clone(),
                bias: l.bias.clone(),
                freeze_mask: None,
            })
            .collect();
        let d_out = layers.last().map(|l| l.out_dim).unwrap_or(1);
        Self {
            schema: MODEL_SCHEMA_V1.to_string(),
            model_kind: "deep_relu_mlp".to_string(),
            precision: "ieee754_binary64".to_string(),
            accumulation_order: "bias_first_left_fold".to_string(),
            d_in: deep.d_in,
            d_out,
            layers,
            training_metadata: None,
            reserved_metadata,
            provenance,
            content_digest_sha256: String::new(),
        }
        .finalize()
    }

    pub fn to_deep_relu_mlp(&self) -> Result<DeepReLUMLP, CompilerDiagnostic> {
        self.verify()?;
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let is_relu = match l.activation.as_str() {
                "relu" => true,
                "identity" => false,
                other => {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::LoweringFailure,
                        "model_to_deep_relu_mlp",
                        format!("Unsupported activation `{other}` for DeepReLUMLP"),
                        None,
                        None,
                    ));
                }
            };
            layers.push(DeepDenseLayer {
                in_dim: l.in_dim,
                out_dim: l.out_dim,
                weight: l.weight.clone(),
                bias: l.bias.clone(),
                is_relu,
            });
        }
        Ok(DeepReLUMLP {
            d_in: self.d_in,
            layers,
        })
    }

    pub fn from_smooth_mlp(
        smooth: &SmoothMLP,
        provenance: ModelProvenanceV1,
    ) -> Result<Self, CompilerDiagnostic> {
        let (act_name, act_param) = match smooth.activation {
            SmoothActivation::Softplus { beta } => ("softplus".to_string(), Some(beta)),
            SmoothActivation::SiLU => ("silu".to_string(), None),
            SmoothActivation::GELU => ("gelu_tanh".to_string(), None),
        };
        Self {
            schema: MODEL_SCHEMA_V1.to_string(),
            model_kind: "smooth_mlp".to_string(),
            precision: "ieee754_binary64".to_string(),
            accumulation_order: "bias_first_left_fold".to_string(),
            d_in: smooth.d_in,
            d_out: 1,
            layers: vec![
                ModelLayerV1 {
                    in_dim: smooth.d_in,
                    out_dim: smooth.hidden_dim,
                    activation: act_name,
                    activation_param: act_param,
                    weight: smooth.w1.clone(),
                    bias: smooth.b1.clone(),
                    freeze_mask: None,
                },
                ModelLayerV1 {
                    in_dim: smooth.hidden_dim,
                    out_dim: 1,
                    activation: "identity".to_string(),
                    activation_param: None,
                    weight: smooth.w2.clone(),
                    bias: vec![smooth.b2],
                    freeze_mask: None,
                },
            ],
            training_metadata: None,
            reserved_metadata: None,
            provenance,
            content_digest_sha256: String::new(),
        }
        .finalize()
    }

    /// Lossless migration from legacy `ExportedPythonModelFixture` (refuses to fabricate missing fields).
    pub fn from_legacy_python_fixture(
        fx: &ExportedPythonModelFixture,
    ) -> Result<Self, CompilerDiagnostic> {
        let mlp = fx.clone().into_model();
        Self::from_relu_mlp(
            &mlp,
            Some(TrainingMetadataV1 {
                origin: fx.origin.clone(),
                seed: Some(fx.seed),
                optimizer: None,
                loss: None,
                epochs: None,
                notes: format!("Migrated losslessly from legacy Python fixture `{}`", fx.name),
            }),
            None,
            ModelProvenanceV1 {
                created_by: "nerune-neir-migrate-v1".to_string(),
                parent_model_digest_sha256: None,
                neir_digest_sha256: None,
            },
        )
    }
}

/// Lossless migration from legacy `ModelSemanticIR` JSON (e.g. extracted from `observations_v0`).
/// Never fabricates provenance fields that were absent in the legacy format.
pub fn migrate_legacy_semantic_ir_json(text: &str) -> Result<NeirDocument, CompilerDiagnostic> {
    let legacy: ModelSemanticIR = serde_json::from_str(text).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "neir_migrate_legacy",
            format!("Failed to parse legacy ModelSemanticIR JSON: {e}"),
            None,
            None,
        )
    })?;
    let legacy_digest = sha256_prefixed(text.as_bytes());
    let prov = NeirProvenance {
        origin_kind: "migrated_legacy_semantic_ir_v2".to_string(),
        source_digest_sha256: None,
        parent_neir_digest_sha256: None,
        model_digest_sha256: None,
        tool_version: NERUNE_COMPILER_VERSION.to_string(),
        cerune_rev: None,
        history: vec![TransformStep {
            step: 0,
            pass: "migrate_legacy_semantic_ir_v2_to_neir_v1".to_string(),
            input_digests: vec![legacy_digest],
            notes: format!(
                "Lossless migration from legacy ir_version=`{}` (origin_kind=`{}`); absent fields kept null",
                legacy.ir_version, legacy.origin_kind
            ),
        }],
    };
    let cert_method = if legacy.math_dead_indices.is_empty() {
        "none"
    } else {
        "exact_l1_zero_margin"
    };
    NeirDocument::from_semantic_ir(
        &legacy,
        ActiveRepresentation::ExactPlanes,
        prov,
        0.0,
        cert_method,
        Vec::new(),
    )
}

/// Helper to create a clean sorted map for deterministic JSON metadata objects.
pub fn metadata_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

/// Utility for checking `SpanInfo` validity (imported for consistency across modules).
pub fn span_is_ordered(s: &SpanInfo) -> bool {
    s.start <= s.end
}
