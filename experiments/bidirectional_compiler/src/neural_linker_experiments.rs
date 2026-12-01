//! Comparative micro-prototypes for the 3 Neural Linker frontiers:
//!   - Frontier 1 (Transformer Linker): Multi-layer Pre-Norm Causal Transformer dead-lane
//!     linking + Spherical Cauchy-Schwarz disjointness (`cos(u1, u2) <= 2*tau^2 - 1`) +
//!     CE11 intermediate-layer coupling rejection.
//!   - Frontier 2 (Issue #4 `.ciir` Text Object Format): Human-readable `.ciir` text syntax
//!     printer & parser for `NeuralObject` with exact round-trip and text-edit -> link flow.
//!   - Frontier 3 (Serial / Pipeline Linking `M_A -> M_B`): Cross-layer symbol Export/Import
//!     linking (`Layer 0 -> Layer 1`) with unresolved-import rejection & dangling-dependency
//!     protection on deallocation.

use crate::neural_linker::{NeuralObject, ObjectOrigin};
use crate::semantic_ir::{BoundaryPlane, dot, l2_norm};

// ============================================================================
// Frontier 1: Transformer Causal LM Linker + Spherical Disjointness + CE11
// ============================================================================

#[derive(Debug, Clone)]
pub struct MiniCausalLayer {
    pub d_model: usize,
    pub d_ff: usize,
    pub eps: f64,
    /// Row-major [d_model, d_model]
    pub w_q: Vec<f64>,
    pub w_k: Vec<f64>,
    pub w_v: Vec<f64>,
    pub w_o: Vec<f64>,
    /// Row-major [d_model, d_ff]
    pub w_1: Vec<f64>,
    /// [d_ff]
    pub b_1: Vec<f64>,
    /// Row-major [d_ff, d_model]
    pub w_2: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct MiniTwoLayerCausalLM {
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub tok_emb: Vec<f64>, // [vocab_size, d_model]
    pub pos_emb: Vec<f64>, // [max_seq, d_model]
    pub l0: MiniCausalLayer,
    pub l1: MiniCausalLayer,
    pub w_lm: Vec<f64>, // [d_model, vocab_size]
}

#[derive(Debug, Clone, PartialEq)]
pub struct TransformerDeadLaneObject {
    pub symbol: String,
    pub target_layer: usize, // 0 = intermediate (CE11 hazard!), 1 = final layer (safe)
    /// Unit-normalized LN(h)/sqrt(d) trigger key vector (||u||_2 == 1).
    pub trigger_unit_key: Vec<f64>,
    /// Cosine trigger threshold tau in (0, 1), e.g. 0.99.
    pub cosine_threshold: f64,
    pub target_token_id: usize,
    pub logit_boost: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TransformerLinkError {
    DownstreamAttentionCouplingCE11 {
        symbol: String,
        layer: usize,
    },
    SphericalTriggerConflict {
        new_symbol: String,
        existing_symbol: String,
        cosine_similarity: f64,
        max_safe_cosine: f64,
    },
    CapacityExhausted {
        symbol: String,
    },
    UnresolvedSymbol {
        symbol: String,
    },
}

/// Spherical Cauchy-Schwarz disjointness check for two unit trigger vectors on the unit ball
/// `||z||_2 <= 1` (which ALWAYS contains `LN(h) / sqrt(d)` even for `eps > 0`!).
///
/// Exact theorem: if `u1 . u2 <= tau1*tau2 - sqrt((1 - tau1^2)*(1 - tau2^2))`
/// (which simplifies to `2*tau^2 - 1` when `tau1 == tau2 == tau`), then NO vector `z` with
/// `||z||_2 <= 1` can simultaneously satisfy `u1.z > tau1` and `u2.z > tau2` in ANY dimension `d`.
pub fn spherical_max_safe_cosine(tau1: f64, tau2: f64) -> f64 {
    let s1 = (1.0 - tau1 * tau1).max(0.0).sqrt();
    let s2 = (1.0 - tau2 * tau2).max(0.0).sqrt();
    tau1 * tau2 - s1 * s2
}

fn lcg_vec(seed: &mut u64, n: usize, scale: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*seed >> 11) as f64) / ((1u64 << 53) as f64); // [0, 1)
        out.push((2.0 * u - 1.0) * scale);
    }
    out
}

fn row_layer_norm(x: &[f64], rows: usize, d: usize, eps: f64) -> Vec<f64> {
    let mut out = vec![0.0; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mean = row.iter().sum::<f64>() / (d as f64);
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (d as f64);
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..d {
            out[r * d + c] = (row[c] - mean) * inv;
        }
    }
    out
}

fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0;
            for p in 0..k {
                acc += a[r * k + p] * b[p * n + c];
            }
            out[r * n + c] = acc;
        }
    }
    out
}

impl MiniCausalLayer {
    pub fn init(seed: &mut u64, d_model: usize, d_ff: usize, reserved_lanes: usize) -> Self {
        let mut w_1 = lcg_vec(seed, d_model * d_ff, 0.25);
        let mut b_1 = vec![0.0; d_ff];
        let mut w_2 = lcg_vec(seed, d_ff * d_model, 0.25);
        for lane in (d_ff - reserved_lanes)..d_ff {
            for r in 0..d_model {
                w_1[r * d_ff + lane] = 0.0;
            }
            b_1[lane] = -50.0;
            for c in 0..d_model {
                w_2[lane * d_model + c] = 0.0;
            }
        }
        Self {
            d_model,
            d_ff,
            eps: 1.0e-5,
            w_q: lcg_vec(seed, d_model * d_model, 0.25),
            w_k: lcg_vec(seed, d_model * d_model, 0.25),
            w_v: lcg_vec(seed, d_model * d_model, 0.25),
            w_o: lcg_vec(seed, d_model * d_model, 0.25),
            w_1,
            b_1,
            w_2,
        }
    }

    /// Returns `(h_out, ln2_input)` where `ln2_input` is `[seq_len, d_model]` right before FFN.
    pub fn forward_with_ln2(&self, x: &[f64], seq_len: usize) -> (Vec<f64>, Vec<f64>) {
        let d = self.d_model;
        let ln1 = row_layer_norm(x, seq_len, d, self.eps);
        let q = matmul(&ln1, &self.w_q, seq_len, d, d);
        let k = matmul(&ln1, &self.w_k, seq_len, d, d);
        let v = matmul(&ln1, &self.w_v, seq_len, d, d);
        let scale = 1.0 / (d as f64).sqrt();

        let mut ctx = vec![0.0; seq_len * d];
        for i in 0..seq_len {
            let mut scores = vec![0.0; i + 1];
            let mut max_s = f64::NEG_INFINITY;
            for j in 0..=i {
                let s = dot(&q[i * d..(i + 1) * d], &k[j * d..(j + 1) * d]) * scale;
                scores[j] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0;
            for j in 0..=i {
                scores[j] = (scores[j] - max_s).exp();
                sum_e += scores[j];
            }
            for j in 0..=i {
                let w = scores[j] / sum_e;
                for c in 0..d {
                    ctx[i * d + c] += w * v[j * d + c];
                }
            }
        }
        let attn = matmul(&ctx, &self.w_o, seq_len, d, d);
        let h1: Vec<f64> = x.iter().zip(&attn).map(|(a, b)| a + b).collect();
        let ln2 = row_layer_norm(&h1, seq_len, d, self.eps);
        let mut ff1 = matmul(&ln2, &self.w_1, seq_len, d, self.d_ff);
        for t in 0..seq_len {
            for j in 0..self.d_ff {
                let v = ff1[t * self.d_ff + j] + self.b_1[j];
                ff1[t * self.d_ff + j] = if v > 0.0 { v } else { 0.0 };
            }
        }
        let ff2 = matmul(&ff1, &self.w_2, seq_len, self.d_ff, d);
        let h2: Vec<f64> = h1.iter().zip(&ff2).map(|(a, b)| a + b).collect();
        (h2, ln2)
    }
}

impl MiniTwoLayerCausalLM {
    pub fn init(seed_val: u64, vocab_size: usize, max_seq: usize, d_model: usize, d_ff: usize, reserved_lanes: usize) -> Self {
        let mut seed = seed_val;
        Self {
            vocab_size,
            d_model,
            d_ff,
            tok_emb: lcg_vec(&mut seed, vocab_size * d_model, 0.5),
            pos_emb: lcg_vec(&mut seed, max_seq * d_model, 0.3),
            l0: MiniCausalLayer::init(&mut seed, d_model, d_ff, reserved_lanes),
            l1: MiniCausalLayer::init(&mut seed, d_model, d_ff, reserved_lanes),
            w_lm: lcg_vec(&mut seed, d_model * vocab_size, 0.3),
        }
    }

    pub fn forward_logits_and_final_ln2(&self, tokens: &[usize]) -> (Vec<f64>, Vec<f64>) {
        let seq = tokens.len();
        let d = self.d_model;
        let mut x = vec![0.0; seq * d];
        for (t, &tid) in tokens.iter().enumerate() {
            for c in 0..d {
                x[t * d + c] = self.tok_emb[tid * d + c] + self.pos_emb[t * d + c];
            }
        }
        let (h0, _) = self.l0.forward_with_ln2(&x, seq);
        let (h1, ln2_l1) = self.l1.forward_with_ln2(&h0, seq);
        let logits = matmul(&h1, &self.w_lm, seq, d, self.vocab_size);
        (logits, ln2_l1)
    }

    /// Extracts the unit-normalized `LN(h) / sqrt(d)` key at the last token of `tokens` for layer 1.
    pub fn capture_final_trigger_key(&self, tokens: &[usize]) -> Vec<f64> {
        let (_, ln2) = self.forward_logits_and_final_ln2(tokens);
        let d = self.d_model;
        let last = &ln2[(tokens.len() - 1) * d..tokens.len() * d];
        let n = l2_norm(last);
        last.iter().map(|v| v / n).collect()
    }
}

pub struct TransformerLinker {
    pub lm: MiniTwoLayerCausalLM,
    pub free_l1_lanes: Vec<usize>,
    pub active: Vec<(TransformerDeadLaneObject, usize)>,
}

impl TransformerLinker {
    pub fn new(lm: MiniTwoLayerCausalLM, reserved_lanes: usize) -> Self {
        let start = lm.d_ff - reserved_lanes;
        Self {
            free_l1_lanes: (start..lm.d_ff).collect(),
            lm,
            active: Vec::new(),
        }
    }

    pub fn link_object(
        &mut self,
        obj: TransformerDeadLaneObject,
        allow_uncompensated_ce11: bool,
    ) -> Result<usize, TransformerLinkError> {
        if obj.target_layer == 0 && !allow_uncompensated_ce11 {
            return Err(TransformerLinkError::DownstreamAttentionCouplingCE11 {
                symbol: obj.symbol,
                layer: 0,
            });
        }
        // Spherical Cauchy-Schwarz conflict check against all active L1 triggers!
        for (existing, _) in &self.active {
            let cos = dot(&existing.trigger_unit_key, &obj.trigger_unit_key);
            let max_safe = spherical_max_safe_cosine(existing.cosine_threshold, obj.cosine_threshold);
            if cos > max_safe {
                return Err(TransformerLinkError::SphericalTriggerConflict {
                    new_symbol: obj.symbol,
                    existing_symbol: existing.symbol.clone(),
                    cosine_similarity: cos,
                    max_safe_cosine: max_safe,
                });
            }
        }
        let Some(lane) = self.free_l1_lanes.pop() else {
            return Err(TransformerLinkError::CapacityExhausted { symbol: obj.symbol });
        };

        // Analytic rank-1 dead-lane synthesis:
        //   pre = (u / sqrt(d)) . ln2 - tau  ==>  fires ONLY when cos(u, ln2) > tau!
        //   out = w_2[lane, :] = alpha * w_lm[:, target_tok] / ||w_lm[:, target_tok]||^2
        let d = self.lm.d_model;
        let sqrt_d = (d as f64).sqrt();
        let layer = if obj.target_layer == 0 {
            &mut self.lm.l0
        } else {
            &mut self.lm.l1
        };
        for r in 0..d {
            layer.w_1[r * layer.d_ff + lane] = obj.trigger_unit_key[r] / sqrt_d;
        }
        layer.b_1[lane] = -obj.cosine_threshold;

        // Compute normalized column of w_lm for target_token_id
        let v = self.lm.vocab_size;
        let mut col = vec![0.0; d];
        for r in 0..d {
            col[r] = self.lm.w_lm[r * v + obj.target_token_id];
        }
        let col_sq: f64 = col.iter().map(|c| c * c).sum();
        let active_val = (1.0 - obj.cosine_threshold).max(1.0e-6);
        let scale = obj.logit_boost / (active_val * col_sq.max(1.0e-12));
        for c in 0..d {
            layer.w_2[lane * d + c] = col[c] * scale;
        }
        self.active.push((obj, lane));
        Ok(lane)
    }

    pub fn unlink(&mut self, symbol: &str) -> Result<usize, TransformerLinkError> {
        let Some(pos) = self.active.iter().position(|(o, _)| o.symbol == symbol) else {
            return Err(TransformerLinkError::UnresolvedSymbol {
                symbol: symbol.to_string(),
            });
        };
        let (obj, lane) = self.active.remove(pos);
        let d = self.lm.d_model;
        let layer = if obj.target_layer == 0 {
            &mut self.lm.l0
        } else {
            &mut self.lm.l1
        };
        for r in 0..d {
            layer.w_1[r * layer.d_ff + lane] = 0.0;
        }
        layer.b_1[lane] = -50.0;
        for c in 0..d {
            layer.w_2[lane * d + c] = 0.0;
        }
        self.free_l1_lanes.push(lane);
        Ok(lane)
    }
}

// ============================================================================
// Frontier 2: Issue #4 Dedicated `.ciir` Text Object Format (Print & Parse)
// ============================================================================

fn fmt_f64_vec(vs: &[f64]) -> String {
    let inner: Vec<String> = vs.iter().map(|v| format!("{v:?}")).collect();
    format!("[{}]", inner.join(", "))
}

/// Prints a `NeuralObject` in Nerune's human-readable `.ciir` text syntax (Issue #4).
pub fn print_ciir_object(obj: &NeuralObject) -> String {
    let mut out = String::new();
    out.push_str(&format!("ciir v1 object \"{}\" {{\n", obj.symbol));
    match &obj.origin {
        ObjectOrigin::CompiledFromCeruneHir { function_name } => {
            out.push_str(&format!("  origin cerune_hir \"{function_name}\";\n"));
        }
        ObjectOrigin::ExtractedFromModel {
            source_label,
            bundle_ids,
        } => {
            let bs = bundle_ids.join(",");
            out.push_str(&format!("  origin extracted \"{source_label}\" \"{bs}\";\n"));
        }
        ObjectOrigin::Constructed => {
            out.push_str("  origin constructed;\n");
        }
    }
    out.push_str(&format!("  input_dim {};\n", obj.input_dim));
    out.push_str(&format!("  domain hypercube radius {:?};\n", obj.domain_radius));
    out.push_str(&format!("  global_b {:?};\n", obj.delta_global_b));
    out.push_str(&format!("  global_a {};\n", fmt_f64_vec(&obj.delta_global_a)));
    for p in &obj.planes {
        out.push_str(&format!(
            "  plane {} normal {} offset {:?} slope {:?};\n",
            p.plane_id,
            fmt_f64_vec(&p.normal),
            p.offset,
            p.output_slope
        ));
    }
    out.push_str("}\n");
    out
}

fn parse_f64_vec(s: &str) -> Result<Vec<f64>, String> {
    let trimmed = s.trim();
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return Err(format!("Expected vector '[...]', got `{trimmed}`"));
    }
    let inner = trimmed[1..trimmed.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    inner
        .split(',')
        .map(|tok| {
            tok.trim()
                .parse::<f64>()
                .map_err(|e| format!("Invalid f64 `{tok}`: {e}"))
        })
        .collect()
}

fn unquote(s: &str) -> Result<String, String> {
    let t = s.trim();
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        Ok(t[1..t.len() - 1].to_string())
    } else {
        Err(format!("Expected quoted string, got `{t}`"))
    }
}

/// Parses Nerune `.ciir` text syntax back into a `NeuralObject`.
pub fn parse_ciir_object(text: &str) -> Result<NeuralObject, String> {
    let mut symbol: Option<String> = None;
    let mut origin = ObjectOrigin::Constructed;
    let mut input_dim: Option<usize> = None;
    let mut domain_radius: Option<f64> = None;
    let mut delta_global_b: f64 = 0.0;
    let mut delta_global_a: Option<Vec<f64>> = None;
    let mut planes = Vec::new();
    let mut closed = false;

    for raw_line in text.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("ciir v1 object ") && line.ends_with('{') {
            let rest = line["ciir v1 object ".len()..line.len() - 1].trim();
            symbol = Some(unquote(rest)?);
            continue;
        }
        if line == "}" {
            closed = true;
            break;
        }
        let stmt = line
            .strip_suffix(';')
            .ok_or_else(|| format!("Missing ';' on line: `{line}`"))?
            .trim();
        if let Some(rest) = stmt.strip_prefix("origin ") {
            if let Some(fn_q) = rest.strip_prefix("cerune_hir ") {
                origin = ObjectOrigin::CompiledFromCeruneHir {
                    function_name: unquote(fn_q)?,
                };
            } else if let Some(ext) = rest.strip_prefix("extracted ") {
                let parts: Vec<&str> = ext.split_whitespace().collect();
                if parts.len() != 2 {
                    return Err(format!("Malformed extracted origin: `{stmt}`"));
                }
                let src = unquote(parts[0])?;
                let bs_str = unquote(parts[1])?;
                let bundle_ids = if bs_str.is_empty() {
                    Vec::new()
                } else {
                    bs_str.split(',').map(|s| s.to_string()).collect()
                };
                origin = ObjectOrigin::ExtractedFromModel {
                    source_label: src,
                    bundle_ids,
                };
            } else if rest == "constructed" {
                origin = ObjectOrigin::Constructed;
            } else {
                return Err(format!("Unknown origin: `{rest}`"));
            }
        } else if let Some(rest) = stmt.strip_prefix("input_dim ") {
            input_dim = Some(rest.trim().parse::<usize>().map_err(|e| e.to_string())?);
        } else if let Some(rest) = stmt.strip_prefix("domain hypercube radius ") {
            domain_radius = Some(rest.trim().parse::<f64>().map_err(|e| e.to_string())?);
        } else if let Some(rest) = stmt.strip_prefix("global_b ") {
            delta_global_b = rest.trim().parse::<f64>().map_err(|e| e.to_string())?;
        } else if let Some(rest) = stmt.strip_prefix("global_a ") {
            delta_global_a = Some(parse_f64_vec(rest)?);
        } else if let Some(rest) = stmt.strip_prefix("plane ") {
            let n_idx = rest.find(" normal ").ok_or("Missing `normal` in plane")?;
            let o_idx = rest.find(" offset ").ok_or("Missing `offset` in plane")?;
            let s_idx = rest.find(" slope ").ok_or("Missing `slope` in plane")?;
            let plane_id = rest[..n_idx].trim().to_string();
            let normal = parse_f64_vec(&rest[n_idx + 8..o_idx])?;
            let offset = rest[o_idx + 8..s_idx]
                .trim()
                .parse::<f64>()
                .map_err(|e| e.to_string())?;
            let output_slope = rest[s_idx + 7..]
                .trim()
                .parse::<f64>()
                .map_err(|e| e.to_string())?;
            planes.push(BoundaryPlane {
                plane_id,
                normal,
                offset,
                output_slope,
                raw_unit_index: None,
                raw_weight_norm: None,
                source_hir_node_id: None,
                source_span: None,
            });
        } else {
            return Err(format!("Unknown `.ciir` statement: `{stmt}`"));
        }
    }

    if !closed {
        return Err("Unclosed `.ciir` object block (missing `}`)".to_string());
    }
    let sym = symbol.ok_or("Missing `ciir v1 object` header")?;
    let dim = input_dim.ok_or("Missing `input_dim`")?;
    let rad = domain_radius.ok_or("Missing `domain hypercube radius`")?;
    let ga = delta_global_a.unwrap_or_else(|| vec![0.0; dim]);
    if ga.len() != dim {
        return Err(format!("global_a len {} != input_dim {}", ga.len(), dim));
    }
    for p in &planes {
        if p.normal.len() != dim {
            return Err(format!("plane {} normal len {} != input_dim {}", p.plane_id, p.normal.len(), dim));
        }
    }
    Ok(NeuralObject {
        symbol: sym,
        origin,
        input_dim: dim,
        domain_radius: rad,
        delta_global_b,
        delta_global_a: ga,
        planes,
    })
}

// ============================================================================
// Frontier 3: Serial / Pipeline Linking (`M_A -> M_B` across 2 Hidden Layers)
// ============================================================================

/// 2-hidden-layer ReLU MLP supporting cross-layer Export/Import symbol linking:
///   h0 = ReLU(W0 * x + b0)
///   h1 = ReLU(W1 * h0 + b1)
///   y  = w_out . h1 + b_out
#[derive(Debug, Clone)]
pub struct TwoLayerPipelineMLP {
    pub d_in: usize,
    pub h0_dim: usize,
    pub h1_dim: usize,
    pub w0: Vec<f64>,    // [h0_dim, d_in]
    pub b0: Vec<f64>,    // [h0_dim]
    pub w1: Vec<f64>,    // [h1_dim, h0_dim]
    pub b1: Vec<f64>,    // [h1_dim]
    pub w_out: Vec<f64>, // [h1_dim]
    pub b_out: f64,
}

impl TwoLayerPipelineMLP {
    pub fn forward(&self, x: &[f64]) -> f64 {
        let mut h0 = vec![0.0; self.h0_dim];
        for i in 0..self.h0_dim {
            let pre = dot(&self.w0[i * self.d_in..(i + 1) * self.d_in], x) + self.b0[i];
            h0[i] = if pre > 0.0 { pre } else { 0.0 };
        }
        let mut y = self.b_out;
        for j in 0..self.h1_dim {
            let pre = dot(&self.w1[j * self.h0_dim..(j + 1) * self.h0_dim], &h0) + self.b1[j];
            if pre > 0.0 {
                y += self.w_out[j] * pre;
            }
        }
        y
    }
}

#[derive(Debug, Clone)]
pub struct Layer0FeatureObject {
    pub export_symbol: String,
    pub normal: Vec<f64>,
    pub offset: f64,
}

#[derive(Debug, Clone)]
pub struct Layer1ConsumerObject {
    pub symbol: String,
    pub import_symbol: String,
    pub weight_on_import: f64,
    pub bias: f64,
    pub out_slope: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PipelineLinkError {
    DuplicateExport { symbol: String },
    UnresolvedImport { consumer: String, import_symbol: String },
    DanglingDependency { provider: String, dependent: String },
    CapacityExhausted { layer: usize },
}

pub struct PipelineLinker {
    pub model: TwoLayerPipelineMLP,
    free_l0: Vec<usize>,
    free_l1: Vec<usize>,
    exports: Vec<(String, usize)>,                 // (export_symbol, l0_slot)
    consumers: Vec<(String, String, usize)>,       // (consumer_sym, imported_sym, l1_slot)
}

impl PipelineLinker {
    /// Creates a 2-layer host with `base_h0 / base_h1` active base units plus
    /// column-isolated `res_l0 / res_l1` reserved dead slots.
    pub fn with_reserved_host(base: &TwoLayerPipelineMLP, res_l0: usize, res_l1: usize) -> Self {
        let new_h0 = base.h0_dim + res_l0;
        let new_h1 = base.h1_dim + res_l1;
        let mut w0 = base.w0.clone();
        w0.extend(std::iter::repeat_n(0.0, res_l0 * base.d_in));
        let mut b0 = base.b0.clone();
        b0.extend(std::iter::repeat_n(-50.0, res_l0));

        // Expand W1 from [base_h1, base_h0] -> [new_h1, new_h0] with 0.0 on all reserved columns & rows!
        let mut w1 = vec![0.0; new_h1 * new_h0];
        for r in 0..base.h1_dim {
            for c in 0..base.h0_dim {
                w1[r * new_h0 + c] = base.w1[r * base.h0_dim + c];
            }
        }
        let mut b1 = base.b1.clone();
        b1.extend(std::iter::repeat_n(-50.0, res_l1));
        let mut w_out = base.w_out.clone();
        w_out.extend(std::iter::repeat_n(0.0, res_l1));

        Self {
            model: TwoLayerPipelineMLP {
                d_in: base.d_in,
                h0_dim: new_h0,
                h1_dim: new_h1,
                w0,
                b0,
                w1,
                b1,
                w_out,
                b_out: base.b_out,
            },
            free_l0: (base.h0_dim..new_h0).collect(),
            free_l1: (base.h1_dim..new_h1).collect(),
            exports: Vec::new(),
            consumers: Vec::new(),
        }
    }

    pub fn link_provider(&mut self, obj: &Layer0FeatureObject) -> Result<usize, PipelineLinkError> {
        if self.exports.iter().any(|(s, _)| s == &obj.export_symbol) {
            return Err(PipelineLinkError::DuplicateExport {
                symbol: obj.export_symbol.clone(),
            });
        }
        let Some(slot) = self.free_l0.pop() else {
            return Err(PipelineLinkError::CapacityExhausted { layer: 0 });
        };
        let d = self.model.d_in;
        for c in 0..d {
            self.model.w0[slot * d + c] = obj.normal[c];
        }
        self.model.b0[slot] = obj.offset;
        self.exports.push((obj.export_symbol.clone(), slot));
        Ok(slot)
    }

    pub fn link_consumer(&mut self, obj: &Layer1ConsumerObject) -> Result<usize, PipelineLinkError> {
        let Some(&(_, provider_slot)) = self.exports.iter().find(|(s, _)| s == &obj.import_symbol) else {
            return Err(PipelineLinkError::UnresolvedImport {
                consumer: obj.symbol.clone(),
                import_symbol: obj.import_symbol.clone(),
            });
        };
        let Some(slot1) = self.free_l1.pop() else {
            return Err(PipelineLinkError::CapacityExhausted { layer: 1 });
        };
        let h0 = self.model.h0_dim;
        for c in 0..h0 {
            self.model.w1[slot1 * h0 + c] = 0.0;
        }
        self.model.w1[slot1 * h0 + provider_slot] = obj.weight_on_import;
        self.model.b1[slot1] = obj.bias;
        self.model.w_out[slot1] = obj.out_slope;
        self.consumers
            .push((obj.symbol.clone(), obj.import_symbol.clone(), slot1));
        Ok(slot1)
    }

    pub fn unlink_provider(&mut self, export_symbol: &str) -> Result<(), PipelineLinkError> {
        if let Some((dep, _, _)) = self.consumers.iter().find(|(_, imp, _)| imp == export_symbol) {
            return Err(PipelineLinkError::DanglingDependency {
                provider: export_symbol.to_string(),
                dependent: dep.clone(),
            });
        }
        let pos = self
            .exports
            .iter()
            .position(|(s, _)| s == export_symbol)
            .ok_or_else(|| PipelineLinkError::UnresolvedImport {
                consumer: "<unlink>".to_string(),
                import_symbol: export_symbol.to_string(),
            })?;
        let (_, slot) = self.exports.remove(pos);
        let d = self.model.d_in;
        for c in 0..d {
            self.model.w0[slot * d + c] = 0.0;
        }
        self.model.b0[slot] = -50.0;
        self.free_l0.push(slot);
        Ok(())
    }

    pub fn unlink_consumer(&mut self, symbol: &str) -> Result<(), PipelineLinkError> {
        let pos = self
            .consumers
            .iter()
            .position(|(s, _, _)| s == symbol)
            .ok_or_else(|| PipelineLinkError::UnresolvedImport {
                consumer: symbol.to_string(),
                import_symbol: "<consumer>".to_string(),
            })?;
        let (_, _, slot1) = self.consumers.remove(pos);
        let h0 = self.model.h0_dim;
        for c in 0..h0 {
            self.model.w1[slot1 * h0 + c] = 0.0;
        }
        self.model.b1[slot1] = -50.0;
        self.model.w_out[slot1] = 0.0;
        self.free_l1.push(slot1);
        Ok(())
    }
}
