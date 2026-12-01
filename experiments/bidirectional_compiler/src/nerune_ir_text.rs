//! Unified 3-Tier Nerune IR Text Syntax (Issue #4):
//!   - S2: Algorithmic IR (`.arir`) — high-level rules, causal variables, domain & E/I/B contracts
//!   - S1: Circuit IR     (`.ciir`) — relocatable neural objects, planes, bundles, slot requirements
//!   - S0: Operational IR (`.opir`) — static-shape Tensor DAG, f64 reduction order, memory budget
//!
//! All 3 dialects share common lexical conventions (`//` comments, `<dialect> v1 <kind> "<name>" { ... }`,
//! `[...]` numeric vectors, `;`-terminated statements), lossless `print <-> parse` round-trips,
//! independent tier-level evaluators, and analytic S2 -> S1 -> S0 lowering with cross-tier parity.

use serde::{Deserialize, Serialize};

use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::hir_to_ir::compile_hir_to_semantic_ir;
use crate::model::ReLUMLP;
use crate::neural_linker::{NeuralObject, ObjectOrigin, RESERVED_DEAD_BIAS};
use crate::neural_linker_experiments::{parse_ciir_object, print_ciir_object};
use crate::nn_to_ir::make_deterministic_probe_grid;
use crate::semantic_ir::{BoundaryPlane, dot, l2_norm};

// ============================================================================
// S2: Algorithmic IR (`.arir`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArirRule {
    pub rule_id: String,
    pub normal: Vec<f64>,
    pub offset: f64,
    pub slope: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArirDocument {
    pub name: String,
    pub origin_kind: String,
    pub origin_ref: String,
    pub param_names: Vec<String>,
    pub domain_radius: f64,
    pub base_bias: f64,
    pub base_linear: Vec<f64>,
    pub rules: Vec<ArirRule>,
    pub guarantee: String,
}

impl ArirDocument {
    /// Compiles real Cerune source via `cerune_lang::compile_to_ir` into S2 Algorithmic IR (`.arir`).
    pub fn from_cerune_source(
        name: impl Into<String>,
        cerune_src: &str,
        fn_name: &str,
        domain_radius: f64,
    ) -> Result<Self, CompilerDiagnostic> {
        let hir = cerune_lang::compile_to_ir(cerune_src).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::SourceSyntaxOrTypeError,
                "nerune_ir_text",
                format!("Cerune frontend rejected source: {e:?}"),
                None,
                None,
            )
        })?;
        let ir = compile_hir_to_semantic_ir(&hir, fn_name, domain_radius)?;
        let rules = ir
            .planes
            .iter()
            .enumerate()
            .map(|(i, p)| ArirRule {
                rule_id: format!("R{i}"),
                normal: p.normal.clone(),
                offset: p.offset,
                slope: p.output_slope,
            })
            .collect();
        Ok(Self {
            name: name.into(),
            origin_kind: "cerune_hir".to_string(),
            origin_ref: fn_name.to_string(),
            param_names: ir.param_names,
            domain_radius,
            base_bias: ir.global_b,
            base_linear: ir.global_a,
            rules,
            guarantee: "analytic_exact".to_string(),
        })
    }

    /// Lifts an S1 Circuit IR object (`.ciir`) back into S2 Algorithmic IR (`.arir`).
    pub fn lift_from_ciir(obj: &NeuralObject) -> Self {
        let (origin_kind, origin_ref) = match &obj.origin {
            ObjectOrigin::CompiledFromCeruneHir { function_name } => {
                ("cerune_hir".to_string(), function_name.clone())
            }
            ObjectOrigin::ExtractedFromModel { source_label, .. } => {
                ("extracted".to_string(), source_label.clone())
            }
            ObjectOrigin::Constructed => ("constructed".to_string(), obj.symbol.clone()),
        };
        let param_names = (0..obj.input_dim).map(|i| format!("x{i}")).collect();
        let rules = obj
            .planes
            .iter()
            .enumerate()
            .map(|(i, p)| ArirRule {
                rule_id: format!("R{i}"),
                normal: p.normal.clone(),
                offset: p.offset,
                slope: p.output_slope,
            })
            .collect();
        Self {
            name: obj.symbol.clone(),
            origin_kind,
            origin_ref,
            param_names,
            domain_radius: obj.domain_radius,
            base_bias: obj.delta_global_b,
            base_linear: obj.delta_global_a.clone(),
            rules,
            guarantee: "lifted_from_ciir".to_string(),
        }
    }

    /// Independent S2 algorithmic evaluator.
    pub fn eval(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.param_names.len());
        let mut acc = self.base_bias + dot(&self.base_linear, x);
        for r in &self.rules {
            let cond = dot(&r.normal, x) + r.offset;
            if cond > 0.0 {
                acc += r.slope * cond;
            }
        }
        acc
    }

    /// Lowers S2 Algorithmic IR (`.arir`) into S1 Circuit IR (`.ciir` / `NeuralObject`).
    pub fn lower_to_ciir(&self) -> NeuralObject {
        let origin = if self.origin_kind == "cerune_hir" {
            ObjectOrigin::CompiledFromCeruneHir {
                function_name: self.origin_ref.clone(),
            }
        } else {
            ObjectOrigin::Constructed
        };
        let planes = self
            .rules
            .iter()
            .enumerate()
            .map(|(i, r)| BoundaryPlane {
                plane_id: format!("P{i}"),
                normal: r.normal.clone(),
                offset: r.offset,
                output_slope: r.slope,
                raw_unit_index: None,
                raw_weight_norm: None,
                source_hir_node_id: None,
                source_span: None,
            })
            .collect();
        NeuralObject {
            symbol: self.name.clone(),
            origin,
            input_dim: self.param_names.len(),
            domain_radius: self.domain_radius,
            delta_global_b: self.base_bias,
            delta_global_a: self.base_linear.clone(),
            planes,
        }
    }
}

fn fmt_f64_vec(vs: &[f64]) -> String {
    let parts: Vec<String> = vs.iter().map(|v| format!("{v:?}")).collect();
    format!("[{}]", parts.join(", "))
}

fn parse_f64_vec(s: &str) -> Result<Vec<f64>, String> {
    let t = s.trim();
    if !t.starts_with('[') || !t.ends_with(']') {
        return Err(format!("Expected '[...]', got `{t}`"));
    }
    let inner = t[1..t.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    inner
        .split(',')
        .map(|tok| tok.trim().parse::<f64>().map_err(|e| format!("Invalid f64 `{tok}`: {e}")))
        .collect()
}

fn parse_usize_vec(s: &str) -> Result<Vec<usize>, String> {
    let t = s.trim();
    if !t.starts_with('[') || !t.ends_with(']') {
        return Err(format!("Expected '[...]', got `{t}`"));
    }
    let inner = t[1..t.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    inner
        .split(',')
        .map(|tok| tok.trim().parse::<usize>().map_err(|e| format!("Invalid usize `{tok}`: {e}")))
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

/// Prints S2 Algorithmic IR in Nerune's dedicated `.arir` text syntax.
pub fn print_arir(doc: &ArirDocument) -> String {
    let mut out = String::new();
    out.push_str(&format!("arir v1 algorithm \"{}\" {{\n", doc.name));
    out.push_str(&format!("  origin {} \"{}\";\n", doc.origin_kind, doc.origin_ref));
    let params = doc
        .param_names
        .iter()
        .map(|p| format!("{p}: f64"))
        .collect::<Vec<_>>()
        .join(", ");
    out.push_str(&format!("  inputs ({params}) -> f64;\n"));
    out.push_str(&format!("  domain hypercube radius {:?};\n", doc.domain_radius));
    out.push_str(&format!("  guarantee {};\n", doc.guarantee));
    out.push_str(&format!("  base_bias {:?};\n", doc.base_bias));
    out.push_str(&format!("  base_linear {};\n", fmt_f64_vec(&doc.base_linear)));
    for r in &doc.rules {
        out.push_str(&format!(
            "  rule {} when dot({}, x) + {:?} > 0.0 add {:?};\n",
            r.rule_id,
            fmt_f64_vec(&r.normal),
            r.offset,
            r.slope
        ));
    }
    out.push_str("}\n");
    out
}

/// Parses Nerune `.arir` text syntax into `ArirDocument`.
pub fn parse_arir(text: &str) -> Result<ArirDocument, String> {
    let mut name: Option<String> = None;
    let mut origin_kind = "constructed".to_string();
    let mut origin_ref = String::new();
    let mut param_names: Vec<String> = Vec::new();
    let mut domain_radius: Option<f64> = None;
    let mut guarantee = "unknown".to_string();
    let mut base_bias = 0.0_f64;
    let mut base_linear: Option<Vec<f64>> = None;
    let mut rules = Vec::new();
    let mut closed = false;

    for raw_line in text.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("arir v1 algorithm ") && line.ends_with('{') {
            let rest = line["arir v1 algorithm ".len()..line.len() - 1].trim();
            name = Some(unquote(rest)?);
            continue;
        }
        if line == "}" {
            closed = true;
            break;
        }
        let stmt = line
            .strip_suffix(';')
            .ok_or_else(|| format!("Missing ';' on `.arir` line: `{line}`"))?
            .trim();
        if let Some(rest) = stmt.strip_prefix("origin ") {
            let mut parts = rest.splitn(2, ' ');
            origin_kind = parts.next().ok_or("Missing origin kind")?.trim().to_string();
            origin_ref = unquote(parts.next().ok_or("Missing origin ref")?)?;
        } else if let Some(rest) = stmt.strip_prefix("inputs (") {
            let close = rest.find(')').ok_or("Missing ')' in inputs")?;
            let inside = rest[..close].trim();
            param_names = if inside.is_empty() {
                Vec::new()
            } else {
                inside
                    .split(',')
                    .map(|p| {
                        p.split(':')
                            .next()
                            .unwrap_or("")
                            .trim()
                            .to_string()
                    })
                    .collect()
            };
        } else if let Some(rest) = stmt.strip_prefix("domain hypercube radius ") {
            domain_radius = Some(rest.trim().parse::<f64>().map_err(|e| e.to_string())?);
        } else if let Some(rest) = stmt.strip_prefix("guarantee ") {
            guarantee = rest.trim().to_string();
        } else if let Some(rest) = stmt.strip_prefix("base_bias ") {
            base_bias = rest.trim().parse::<f64>().map_err(|e| e.to_string())?;
        } else if let Some(rest) = stmt.strip_prefix("base_linear ") {
            base_linear = Some(parse_f64_vec(rest)?);
        } else if let Some(rest) = stmt.strip_prefix("rule ") {
            let w_idx = rest.find(" when dot(").ok_or("Missing `when dot(` in rule")?;
            let x_idx = rest.find(", x) + ").ok_or("Missing `, x) + ` in rule")?;
            let g_idx = rest.find(" > 0.0 add ").ok_or("Missing ` > 0.0 add ` in rule")?;
            let rule_id = rest[..w_idx].trim().to_string();
            let normal = parse_f64_vec(&rest[w_idx + 10..x_idx])?;
            let offset = rest[x_idx + 7..g_idx]
                .trim()
                .parse::<f64>()
                .map_err(|e| e.to_string())?;
            let slope = rest[g_idx + 11..]
                .trim()
                .parse::<f64>()
                .map_err(|e| e.to_string())?;
            rules.push(ArirRule {
                rule_id,
                normal,
                offset,
                slope,
            });
        } else {
            return Err(format!("Unknown `.arir` statement: `{stmt}`"));
        }
    }

    if !closed {
        return Err("Unclosed `.arir` block (missing `}`)".to_string());
    }
    let nm = name.ok_or("Missing `arir v1 algorithm` header")?;
    let rad = domain_radius.ok_or("Missing `domain hypercube radius`")?;
    let bl = base_linear.unwrap_or_else(|| vec![0.0; param_names.len()]);
    if bl.len() != param_names.len() {
        return Err(format!(
            "base_linear len {} != inputs len {}",
            bl.len(),
            param_names.len()
        ));
    }
    for r in &rules {
        if r.normal.len() != param_names.len() {
            return Err(format!(
                "rule {} normal len {} != inputs len {}",
                r.rule_id,
                r.normal.len(),
                param_names.len()
            ));
        }
    }
    Ok(ArirDocument {
        name: nm,
        origin_kind,
        origin_ref,
        param_names,
        domain_radius: rad,
        base_bias,
        base_linear: bl,
        rules,
        guarantee,
    })
}

// ============================================================================
// S0: Operational IR (`.opir`) — Static-Shape Tensor DAG + Memory Budget
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpirNodeKind {
    Input,
    Param { values: Vec<f64> },
    /// `out[r, c] = sum_k a[r, k] * b[k, c]` (exact left-fold)
    MatMul { lhs: String, rhs: String },
    /// Broadcast row/vector addition `a + b`
    Add { lhs: String, rhs: String },
    /// Elementwise ReLU
    ReLU { src: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpirNode {
    pub id: String,
    pub shape: Vec<usize>,
    pub kind: OpirNodeKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpirDocument {
    pub name: String,
    pub reduction_order: String,
    pub memory_budget_bytes: usize,
    pub output_id: String,
    pub nodes: Vec<OpirNode>,
}

impl OpirDocument {
    /// Total f64 tensor storage across all nodes (8 bytes/f64).
    pub fn estimated_memory_bytes(&self) -> usize {
        self.nodes
            .iter()
            .map(|n| n.shape.iter().copied().product::<usize>() * 8)
            .sum()
    }

    /// Lowers a 1-hidden-layer `ReLUMLP` into an explicit S0 Operational IR (`.opir`) Tensor DAG.
    pub fn from_relu_mlp(
        name: impl Into<String>,
        mlp: &ReLUMLP,
        memory_budget_bytes: usize,
    ) -> Result<Self, String> {
        let d = mlp.d_in;
        let h = mlp.hidden_dim;
        // Store W1 transposed as [d, h] so `x [1, d] @ W1_T [d, h] = pre [1, h]`
        let mut w1_t = vec![0.0; d * h];
        for r in 0..h {
            for c in 0..d {
                w1_t[c * h + r] = mlp.w1[r * d + c];
            }
        }
        let nodes = vec![
            OpirNode {
                id: "x".to_string(),
                shape: vec![1, d],
                kind: OpirNodeKind::Input,
            },
            OpirNode {
                id: "w1_t".to_string(),
                shape: vec![d, h],
                kind: OpirNodeKind::Param { values: w1_t },
            },
            OpirNode {
                id: "b1".to_string(),
                shape: vec![1, h],
                kind: OpirNodeKind::Param {
                    values: mlp.b1.clone(),
                },
            },
            OpirNode {
                id: "w2".to_string(),
                shape: vec![h, 1],
                kind: OpirNodeKind::Param {
                    values: mlp.w2.clone(),
                },
            },
            OpirNode {
                id: "b2".to_string(),
                shape: vec![1, 1],
                kind: OpirNodeKind::Param {
                    values: vec![mlp.b2],
                },
            },
            OpirNode {
                id: "mm1".to_string(),
                shape: vec![1, h],
                kind: OpirNodeKind::MatMul {
                    lhs: "x".to_string(),
                    rhs: "w1_t".to_string(),
                },
            },
            OpirNode {
                id: "pre1".to_string(),
                shape: vec![1, h],
                kind: OpirNodeKind::Add {
                    lhs: "mm1".to_string(),
                    rhs: "b1".to_string(),
                },
            },
            OpirNode {
                id: "act1".to_string(),
                shape: vec![1, h],
                kind: OpirNodeKind::ReLU {
                    src: "pre1".to_string(),
                },
            },
            OpirNode {
                id: "mm2".to_string(),
                shape: vec![1, 1],
                kind: OpirNodeKind::MatMul {
                    lhs: "act1".to_string(),
                    rhs: "w2".to_string(),
                },
            },
            OpirNode {
                id: "y".to_string(),
                shape: vec![1, 1],
                kind: OpirNodeKind::Add {
                    lhs: "mm2".to_string(),
                    rhs: "b2".to_string(),
                },
            },
        ];
        let doc = Self {
            name: name.into(),
            reduction_order: "bias_first_left_fold".to_string(),
            memory_budget_bytes,
            output_id: "y".to_string(),
            nodes,
        };
        let used = doc.estimated_memory_bytes();
        if used > memory_budget_bytes {
            return Err(format!(
                "Operational IR memory budget exceeded: required {used} bytes > budget {memory_budget_bytes} bytes"
            ));
        }
        Ok(doc)
    }

    /// Lowers an S1 Circuit IR object (`.ciir`) directly to S0 Operational IR (`.opir`).
    pub fn lower_from_ciir(
        obj: &NeuralObject,
        reserved_dead_lanes: usize,
        memory_budget_bytes: usize,
    ) -> Result<Self, String> {
        let d = obj.input_dim;
        let hidden = obj.required_slots() + reserved_dead_lanes;
        let mut w1 = Vec::with_capacity(hidden * d);
        let mut b1 = Vec::with_capacity(hidden);
        let mut w2 = Vec::with_capacity(hidden);
        for p in &obj.planes {
            w1.extend_from_slice(&p.normal);
            b1.push(p.offset);
            w2.push(p.output_slope);
        }
        if obj.has_global_affine() {
            let norm = l2_norm(&obj.delta_global_a);
            for &v in &obj.delta_global_a {
                w1.push(v / norm);
            }
            b1.push(0.0);
            w2.push(norm);
            for &v in &obj.delta_global_a {
                w1.push(-v / norm);
            }
            b1.push(0.0);
            w2.push(-norm);
        }
        for _ in 0..reserved_dead_lanes {
            w1.extend(std::iter::repeat_n(0.0, d));
            b1.push(RESERVED_DEAD_BIAS);
            w2.push(0.0);
        }
        let mlp = ReLUMLP {
            d_in: d,
            hidden_dim: hidden,
            w1,
            b1,
            w2,
            b2: obj.delta_global_b,
        };
        Self::from_relu_mlp(&obj.symbol, &mlp, memory_budget_bytes)
    }

    /// Independent S0 Operational IR interpreter with static-shape & memory-budget enforcement.
    pub fn eval(&self, x_in: &[f64]) -> Result<Vec<f64>, String> {
        let used = self.estimated_memory_bytes();
        if used > self.memory_budget_bytes {
            return Err(format!(
                "Memory budget exceeded at eval: {used} > {}",
                self.memory_budget_bytes
            ));
        }
        let mut env: std::collections::HashMap<String, (Vec<usize>, Vec<f64>)> =
            std::collections::HashMap::new();
        for node in &self.nodes {
            let expected_len: usize = node.shape.iter().copied().product();
            let vals = match &node.kind {
                OpirNodeKind::Input => {
                    if x_in.len() != expected_len {
                        return Err(format!(
                            "Input `{}` expects {} floats, got {}",
                            node.id,
                            expected_len,
                            x_in.len()
                        ));
                    }
                    x_in.to_vec()
                }
                OpirNodeKind::Param { values } => {
                    if values.len() != expected_len {
                        return Err(format!(
                            "Param `{}` shape expects {}, got {}",
                            node.id,
                            expected_len,
                            values.len()
                        ));
                    }
                    values.clone()
                }
                OpirNodeKind::MatMul { lhs, rhs } => {
                    let (ls, lv) = env
                        .get(lhs)
                        .ok_or_else(|| format!("Undefined node `{lhs}`"))?;
                    let (rs, rv) = env
                        .get(rhs)
                        .ok_or_else(|| format!("Undefined node `{rhs}`"))?;
                    if ls.len() != 2 || rs.len() != 2 || ls[1] != rs[0] {
                        return Err(format!("MatMul shape mismatch: {ls:?} @ {rs:?}"));
                    }
                    let (m, k, n) = (ls[0], ls[1], rs[1]);
                    if node.shape != vec![m, n] {
                        return Err(format!("MatMul output shape {:?} != [{m}, {n}]", node.shape));
                    }
                    let mut out = vec![0.0; m * n];
                    for r in 0..m {
                        for c in 0..n {
                            let mut acc = 0.0;
                            for p in 0..k {
                                acc += lv[r * k + p] * rv[p * n + c];
                            }
                            out[r * n + c] = acc;
                        }
                    }
                    out
                }
                OpirNodeKind::Add { lhs, rhs } => {
                    let (ls, lv) = env
                        .get(lhs)
                        .ok_or_else(|| format!("Undefined node `{lhs}`"))?;
                    let (rs, rv) = env
                        .get(rhs)
                        .ok_or_else(|| format!("Undefined node `{rhs}`"))?;
                    if ls != rs || *ls != node.shape {
                        return Err(format!("Add shape mismatch: {ls:?} + {rs:?} -> {:?}", node.shape));
                    }
                    lv.iter().zip(rv).map(|(a, b)| a + b).collect()
                }
                OpirNodeKind::ReLU { src } => {
                    let (ss, sv) = env
                        .get(src)
                        .ok_or_else(|| format!("Undefined node `{src}`"))?;
                    if *ss != node.shape {
                        return Err(format!("ReLU shape mismatch: {ss:?} -> {:?}", node.shape));
                    }
                    sv.iter().map(|&v| if v > 0.0 { v } else { 0.0 }).collect()
                }
            };
            env.insert(node.id.clone(), (node.shape.clone(), vals));
        }
        env.get(&self.output_id)
            .map(|(_, v)| v.clone())
            .ok_or_else(|| format!("Undefined output node `{}`", self.output_id))
    }
}

/// Prints S0 Operational IR in Nerune's dedicated `.opir` text syntax.
pub fn print_opir(doc: &OpirDocument) -> String {
    let mut out = String::new();
    out.push_str(&format!("opir v1 graph \"{}\" {{\n", doc.name));
    out.push_str(&format!("  reduction_order {};\n", doc.reduction_order));
    out.push_str(&format!("  memory_budget_bytes {};\n", doc.memory_budget_bytes));
    for n in &doc.nodes {
        let shape = format!(
            "[{}]",
            n.shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        match &n.kind {
            OpirNodeKind::Input => {
                out.push_str(&format!("  input %{} : tensor<f64, {}>;\n", n.id, shape));
            }
            OpirNodeKind::Param { values } => {
                out.push_str(&format!(
                    "  param %{} : tensor<f64, {}> = {};\n",
                    n.id,
                    shape,
                    fmt_f64_vec(values)
                ));
            }
            OpirNodeKind::MatMul { lhs, rhs } => {
                out.push_str(&format!(
                    "  %{} : tensor<f64, {}> = matmul(%{}, %{});\n",
                    n.id, shape, lhs, rhs
                ));
            }
            OpirNodeKind::Add { lhs, rhs } => {
                out.push_str(&format!(
                    "  %{} : tensor<f64, {}> = add(%{}, %{});\n",
                    n.id, shape, lhs, rhs
                ));
            }
            OpirNodeKind::ReLU { src } => {
                out.push_str(&format!(
                    "  %{} : tensor<f64, {}> = relu(%{});\n",
                    n.id, shape, src
                ));
            }
        }
    }
    out.push_str(&format!("  output %{};\n", doc.output_id));
    out.push_str("}\n");
    out
}

fn parse_tensor_type(s: &str) -> Result<Vec<usize>, String> {
    let t = s.trim();
    let inner = t
        .strip_prefix("tensor<f64,")
        .and_then(|r| r.strip_suffix('>'))
        .ok_or_else(|| format!("Expected `tensor<f64, [...]>` got `{t}`"))?;
    parse_usize_vec(inner)
}

fn parse_ref(s: &str) -> Result<String, String> {
    s.trim()
        .strip_prefix('%')
        .map(|r| r.to_string())
        .ok_or_else(|| format!("Expected `%id`, got `{s}`"))
}

/// Parses Nerune `.opir` text syntax into `OpirDocument`.
pub fn parse_opir(text: &str) -> Result<OpirDocument, String> {
    let mut name: Option<String> = None;
    let mut reduction_order = "bias_first_left_fold".to_string();
    let mut memory_budget_bytes: Option<usize> = None;
    let mut output_id: Option<String> = None;
    let mut nodes = Vec::new();
    let mut closed = false;

    for raw_line in text.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("opir v1 graph ") && line.ends_with('{') {
            let rest = line["opir v1 graph ".len()..line.len() - 1].trim();
            name = Some(unquote(rest)?);
            continue;
        }
        if line == "}" {
            closed = true;
            break;
        }
        let stmt = line
            .strip_suffix(';')
            .ok_or_else(|| format!("Missing ';' on `.opir` line: `{line}`"))?
            .trim();
        if let Some(rest) = stmt.strip_prefix("reduction_order ") {
            reduction_order = rest.trim().to_string();
        } else if let Some(rest) = stmt.strip_prefix("memory_budget_bytes ") {
            memory_budget_bytes = Some(rest.trim().parse::<usize>().map_err(|e| e.to_string())?);
        } else if let Some(rest) = stmt.strip_prefix("output ") {
            output_id = Some(parse_ref(rest)?);
        } else if let Some(rest) = stmt.strip_prefix("input ") {
            let (id_part, ty_part) = rest
                .split_once(':')
                .ok_or("Missing `:` in input declaration")?;
            nodes.push(OpirNode {
                id: parse_ref(id_part)?,
                shape: parse_tensor_type(ty_part)?,
                kind: OpirNodeKind::Input,
            });
        } else if let Some(rest) = stmt.strip_prefix("param ") {
            let (lhs, val_part) = rest
                .split_once('=')
                .ok_or("Missing `=` in param declaration")?;
            let (id_part, ty_part) = lhs
                .split_once(':')
                .ok_or("Missing `:` in param declaration")?;
            nodes.push(OpirNode {
                id: parse_ref(id_part)?,
                shape: parse_tensor_type(ty_part)?,
                kind: OpirNodeKind::Param {
                    values: parse_f64_vec(val_part)?,
                },
            });
        } else if stmt.starts_with('%') {
            let (lhs, rhs) = stmt
                .split_once('=')
                .ok_or("Missing `=` in opir node assignment")?;
            let (id_part, ty_part) = lhs.split_once(':').ok_or("Missing `:` in opir node")?;
            let id = parse_ref(id_part)?;
            let shape = parse_tensor_type(ty_part)?;
            let rhs_t = rhs.trim();
            let kind = if let Some(args) = rhs_t
                .strip_prefix("matmul(")
                .and_then(|r| r.strip_suffix(')'))
            {
                let (a, b) = args.split_once(',').ok_or("Expected 2 args in matmul")?;
                OpirNodeKind::MatMul {
                    lhs: parse_ref(a)?,
                    rhs: parse_ref(b)?,
                }
            } else if let Some(args) = rhs_t
                .strip_prefix("add(")
                .and_then(|r| r.strip_suffix(')'))
            {
                let (a, b) = args.split_once(',').ok_or("Expected 2 args in add")?;
                OpirNodeKind::Add {
                    lhs: parse_ref(a)?,
                    rhs: parse_ref(b)?,
                }
            } else if let Some(arg) = rhs_t
                .strip_prefix("relu(")
                .and_then(|r| r.strip_suffix(')'))
            {
                OpirNodeKind::ReLU {
                    src: parse_ref(arg)?,
                }
            } else {
                return Err(format!("Unsupported `.opir` operation: `{rhs_t}`"));
            };
            nodes.push(OpirNode { id, shape, kind });
        } else {
            return Err(format!("Unknown `.opir` statement: `{stmt}`"));
        }
    }

    if !closed {
        return Err("Unclosed `.opir` block (missing `}`)".to_string());
    }
    Ok(OpirDocument {
        name: name.ok_or("Missing `opir v1 graph` header")?,
        reduction_order,
        memory_budget_bytes: memory_budget_bytes.ok_or("Missing `memory_budget_bytes`")?,
        output_id: output_id.ok_or("Missing `output`")?,
        nodes,
    })
}

// ============================================================================
// Cross-Tier Equivalence Verification (S2 .arir == S1 .ciir == S0 .opir)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThreeTierParityReport {
    pub probes_checked: usize,
    pub max_diff_arir_vs_ciir: f64,
    pub max_diff_ciir_vs_opir: f64,
    pub max_diff_arir_vs_opir: f64,
    pub opir_memory_bytes: usize,
    pub opir_memory_budget_bytes: usize,
    pub all_tiers_equivalent: bool,
}

pub fn verify_three_tier_equivalence(
    arir: &ArirDocument,
    ciir: &NeuralObject,
    opir: &OpirDocument,
    tol: f64,
) -> Result<ThreeTierParityReport, String> {
    let probes = make_deterministic_probe_grid(ciir.input_dim, ciir.domain_radius);
    let mut d_ac = 0.0_f64;
    let mut d_co = 0.0_f64;
    let mut d_ao = 0.0_f64;
    for x in &probes {
        let ya = arir.eval(x);
        let yc = ciir.eval_delta(x);
        let yo_vec = opir.eval(x)?;
        if yo_vec.len() != 1 {
            return Err(format!("Expected scalar S0 output, got len {}", yo_vec.len()));
        }
        let yo = yo_vec[0];
        d_ac = d_ac.max((ya - yc).abs());
        d_co = d_co.max((yc - yo).abs());
        d_ao = d_ao.max((ya - yo).abs());
    }
    let used = opir.estimated_memory_bytes();
    let ok = d_ac <= tol && d_co <= tol && d_ao <= tol && used <= opir.memory_budget_bytes;
    Ok(ThreeTierParityReport {
        probes_checked: probes.len(),
        max_diff_arir_vs_ciir: d_ac,
        max_diff_ciir_vs_opir: d_co,
        max_diff_arir_vs_opir: d_ao,
        opir_memory_bytes: used,
        opir_memory_budget_bytes: opir.memory_budget_bytes,
        all_tiers_equivalent: ok,
    })
}

/// Re-exports S1 `.ciir` print/parse alongside S2 `.arir` and S0 `.opir` for uniform API ergonomics.
pub fn print_ciir(obj: &NeuralObject) -> String {
    print_ciir_object(obj)
}

pub fn parse_ciir(text: &str) -> Result<NeuralObject, String> {
    parse_ciir_object(text)
}
