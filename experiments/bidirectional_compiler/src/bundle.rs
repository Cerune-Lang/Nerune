//! Cerune-inspired observation bundle writer for bidirectional compiler experiments.
//!
//! Saves every success and failure artifact cleanly (Source, HIR text, Model Semantic IR,
//! models, weight diffs, diagnostics, timings, and verification reports) with a manifest index.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::diagnostics::CompilerDiagnostic;
use crate::ir_to_nn::LoweringReport;
use crate::model::{ReLUMLP, WeightDiffSummary};
use crate::partial_patch::SemanticIrDiff;
use crate::semantic_ir::ModelSemanticIR;
use crate::verify::{EibVerificationReport, ThreeWayComparison};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageTimingsMs {
    pub source_to_hir_ms: Option<f64>,
    pub hir_to_ir_ms: Option<f64>,
    pub ir_to_nn_ms: Option<f64>,
    pub nn_to_ir_ms: Option<f64>,
    pub ir_to_source_ms: Option<f64>,
    pub partial_patch_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditRunObservation {
    pub strategy: String,
    pub succeeded: bool,
    pub diagnostic: Option<CompilerDiagnostic>,
    pub edited_model: Option<ReLUMLP>,
    pub weight_diff: Option<WeightDiffSummary>,
    pub id_eib: Option<EibVerificationReport>,
    pub ood_eib: Option<EibVerificationReport>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaseObservation {
    pub case_id: String,
    pub description: String,
    pub expected_outcome: String, // "success" | "expected_failure"
    pub actual_outcome: String,   // "success" | "failed"
    pub pipeline_route: String,
    pub source_before: Option<String>,
    pub hir_text_before: Option<String>,
    pub ir_before: Option<ModelSemanticIR>,
    pub lowering_report: Option<LoweringReport>,
    pub model_before: Option<ReLUMLP>,
    pub three_way_id: Option<ThreeWayComparison>,
    pub three_way_ood: Option<ThreeWayComparison>,
    pub extracted_ir: Option<ModelSemanticIR>,
    pub reconstructed_source: Option<String>,
    pub reconstructed_source_id_check: Option<ThreeWayComparison>,
    pub edited_source: Option<String>,
    pub edited_ir: Option<ModelSemanticIR>,
    pub ir_diff: Option<SemanticIrDiff>,
    pub edit_runs: Vec<EditRunObservation>,
    pub diagnostic: Option<CompilerDiagnostic>,
    pub timings_ms: StageTimingsMs,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub case_id: String,
    pub expected_outcome: String,
    pub actual_outcome: String,
    pub failure_category: Option<String>,
    pub artifact_file: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservationManifest {
    pub format_version: String,
    pub cerune_pinned_rev: String,
    pub backend: String,
    pub total_cases: usize,
    pub success_cases: usize,
    pub failure_cases: usize,
    pub cases: Vec<ManifestEntry>,
}

pub fn write_observation_bundle(
    out_dir: &Path,
    cerune_rev: &str,
    cases: &[CaseObservation],
) -> std::io::Result<()> {
    fs::create_dir_all(out_dir)?;
    let mut entries = Vec::with_capacity(cases.len());
    let mut succ = 0usize;
    let mut fail = 0usize;

    for c in cases {
        if c.actual_outcome == "success" {
            succ += 1;
        } else {
            fail += 1;
        }
        let filename = format!("{}.json", c.case_id);
        let json = serde_json::to_string_pretty(c).expect("serialize case observation");
        fs::write(out_dir.join(&filename), json)?;
        entries.push(ManifestEntry {
            case_id: c.case_id.clone(),
            expected_outcome: c.expected_outcome.clone(),
            actual_outcome: c.actual_outcome.clone(),
            failure_category: c
                .diagnostic
                .as_ref()
                .map(|d| format!("{:?}", d.category)),
            artifact_file: filename,
        });
    }

    let manifest = ObservationManifest {
        format_version: "nerune-bidir-observation-v0.1".to_string(),
        cerune_pinned_rev: cerune_rev.to_string(),
        backend: "single_layer_relu_mlp_analytic_v0.1".to_string(),
        total_cases: cases.len(),
        success_cases: succ,
        failure_cases: fail,
        cases: entries,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest).expect("serialize manifest");
    fs::write(out_dir.join("manifest.json"), manifest_json)?;
    Ok(())
}
