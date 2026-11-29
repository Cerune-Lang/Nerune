//! Explicit 7-category failure taxonomy and structured diagnostics for Nerune's
//! bidirectional compiler experiments. Never silently falls back across categories.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureCategory {
    /// Cerune frontend syntax/type/semantic diagnostic.
    SourceSyntaxOrTypeError,
    /// Valid Cerune HIR construct outside the supported pure numerical subset
    /// (e.g., loops, I/O, strings, dynamic arrays, general recursion).
    SourceExpressivenessOrUnsupportedConstruct,
    /// Pure numerical function outside the current IR's expressive scope
    /// (e.g., bilinear product x0 * x1 or quadratic x0 * x0 in 1-layer CPWL IR).
    IrRepresentationLimit,
    /// Mathematically inexpressible exactly in the target continuous ReLU MLP family
    /// (e.g., discontinuous step function).
    MathematicalInexpressibility,
    /// Valid Model Semantic IR, but target backend capacity (e.g., max_hidden_units)
    /// cannot fit it analytically without approximation.
    BackendCapacityLimit,
    /// Analytic lowering / partial patch failed under strict constraints (no silent fallback).
    LoweringFailure,
    /// Verification or guarantee contract failed (e.g., empty E/I, MAE > tol, OOD violation).
    UnverifiableOrGuaranteeFailure,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanInfo {
    pub source_id: usize,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompilerDiagnostic {
    pub category: FailureCategory,
    pub stage: String,
    pub message: String,
    pub hir_node_id: Option<usize>,
    pub span: Option<SpanInfo>,
}

impl CompilerDiagnostic {
    pub fn new(
        category: FailureCategory,
        stage: impl Into<String>,
        message: impl Into<String>,
        hir_node_id: Option<usize>,
        span: Option<cerune_lang::source::Span>,
    ) -> Self {
        Self {
            category,
            stage: stage.into(),
            message: message.into(),
            hir_node_id,
            span: span.map(|s| SpanInfo {
                source_id: s.source_id().index(),
                start: s.start(),
                end: s.end(),
            }),
        }
    }
}

impl std::fmt::Display for CompilerDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{:?} @ {}] {}", self.category, self.stage, self.message)
    }
}

impl std::error::Error for CompilerDiagnostic {}
