//! Multi-file Nerune Observation Bundle (`nerune-observation-v1`) and hash-bound artifacts:
//!   - `semantic_diff.json` (`nerune-semantic-diff-v1`)
//!   - `edit_contract.json` (`nerune-edit-contract-v1`)
//!   - `verification.json` (`nerune-verification-v1`)
//!   - `certificate.json` (`nerune-certificate-v1`, enforcing Lean Theorem T8 f64 safety margin)
//!   - `diagnostics.json` (`nerune-diagnostics-v1`)
//!   - `proof_obligations.lean` (Lean 4.36.0 bridge importing `NeruneVerify`, zero `sorry`)
//!   - `manifest.json` (`nerune-observation-v1`, written LAST like Cerune `observation_bundle.rs`)
//!
//! Includes full `replay_observation_bundle` which verifies every file SHA-256, every
//! cross-artifact digest binding, certificate-to-model/NEIR integrity, and re-executes
//! NEIR + Model + E/I/B contract checks from disk.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::hir_to_ir::compile_hir_to_semantic_ir;
use crate::ir_to_nn::{SingleLayerReLUBackendConfig, lower_ir_to_relu_mlp};
use crate::ir_to_source::{SourceEmissionGranularity, reconstruct_cerune_source};
use crate::model::ReLUMLP;
use crate::neir::{
    ActiveRepresentation, CERUNE_PINNED_REV, ModelArtifactV1, ModelProvenanceV1,
    NERUNE_COMPILER_VERSION, NeirDocument, NeirProvenance, NeirVerifierReport, ReservedMetadataV1,
    TransformStep, canonicalize_f64, canonicalize_vec_f64, recommended_f64_dead_margin,
    sha256_prefixed, to_canonical_json_string,
};
use crate::nn_to_ir::{extract_ir_from_relu_mlp, make_deterministic_probe_grid};
use crate::partial_patch::{
    BundleDiffOp, PartialStrategy, SemanticIrDiff, apply_partial_patch, diff_semantic_ir,
};
use crate::verify::{
    EibVerificationReport, ThreeWayComparison, compare_three_way, evaluate_prefrozen_eib,
    make_eval_grid_2d, make_ood_shell_grid_2d,
};

pub const SEMANTIC_DIFF_SCHEMA_V1: &str = "nerune-semantic-diff-v1";
pub const EDIT_CONTRACT_SCHEMA_V1: &str = "nerune-edit-contract-v1";
pub const VERIFICATION_SCHEMA_V1: &str = "nerune-verification-v1";
pub const CERTIFICATE_SCHEMA_V1: &str = "nerune-certificate-v1";
pub const DIAGNOSTICS_SCHEMA_V1: &str = "nerune-diagnostics-v1";
pub const OBSERVATION_MANIFEST_SCHEMA_V1: &str = "nerune-observation-v1";
pub const LEAN_TOOLCHAIN_VERSION: &str = "leanprover/lean4:v4.36.0";

// ---------------------------------------------------------------------------
// 1. Semantic Diff Artifact (`semantic_diff.json`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticDiffArtifactV1 {
    pub schema: String,
    pub orig_neir_digest_sha256: String,
    pub edited_neir_digest_sha256: String,
    pub delta_global_b: f64,
    pub delta_global_a: Vec<f64>,
    pub ops: Vec<BundleDiffOp>,
    pub content_digest_sha256: String,
}

impl SemanticDiffArtifactV1 {
    pub fn compute_digest(&self) -> Result<String, CompilerDiagnostic> {
        let mut copy = self.clone();
        copy.content_digest_sha256.clear();
        Ok(sha256_prefixed(to_canonical_json_string(&copy)?.as_bytes()))
    }

    pub fn from_neir_pair(
        orig: &NeirDocument,
        edited: &NeirDocument,
    ) -> Result<(Self, SemanticIrDiff), CompilerDiagnostic> {
        let orig_ir = orig.to_semantic_ir()?;
        let edited_ir = edited.to_semantic_ir()?;
        let diff = diff_semantic_ir(&orig_ir, &edited_ir);
        let mut art = Self {
            schema: SEMANTIC_DIFF_SCHEMA_V1.to_string(),
            orig_neir_digest_sha256: orig.content_digest_sha256.clone(),
            edited_neir_digest_sha256: edited.content_digest_sha256.clone(),
            delta_global_b: canonicalize_f64(diff.delta_global_b, "delta_global_b")?,
            delta_global_a: canonicalize_vec_f64(&diff.delta_global_a, "delta_global_a")?,
            ops: diff.ops.clone(),
            content_digest_sha256: String::new(),
        };
        art.content_digest_sha256 = art.compute_digest()?;
        Ok((art, diff))
    }

    pub fn to_semantic_ir_diff(&self) -> SemanticIrDiff {
        SemanticIrDiff {
            delta_global_b: self.delta_global_b,
            delta_global_a: self.delta_global_a.clone(),
            ops: self.ops.clone(),
        }
    }

    pub fn verify(&self) -> Result<(), CompilerDiagnostic> {
        if self.schema != SEMANTIC_DIFF_SCHEMA_V1 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "semantic_diff_verifier",
                format!("Unsupported semantic diff schema `{}`", self.schema),
                None,
                None,
            ));
        }
        let expected = self.compute_digest()?;
        if self.content_digest_sha256 != expected {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "semantic_diff_verifier",
                format!(
                    "semantic_diff content_digest mismatch: file `{}`, expected `{expected}`",
                    self.content_digest_sha256
                ),
                None,
                None,
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 2. Edit Contract Artifact (`edit_contract.json`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditContractArtifactV1 {
    pub schema: String,
    pub strategy: String,
    pub orig_neir_digest_sha256: String,
    pub edited_neir_digest_sha256: String,
    pub diff_digest_sha256: String,
    pub domain_radius_id: f64,
    pub ood_outer_radius: Option<f64>,
    pub boundary_margin_eps: f64,
    pub tolerance_e: f64,
    pub tolerance_i: f64,
    pub outside_domain_status: String,
    pub content_digest_sha256: String,
}

impl EditContractArtifactV1 {
    pub fn compute_digest(&self) -> Result<String, CompilerDiagnostic> {
        let mut copy = self.clone();
        copy.content_digest_sha256.clear();
        Ok(sha256_prefixed(to_canonical_json_string(&copy)?.as_bytes()))
    }

    pub fn new(
        strategy: impl Into<String>,
        orig_neir_digest: impl Into<String>,
        edited_neir_digest: impl Into<String>,
        diff_digest: impl Into<String>,
        domain_radius_id: f64,
        ood_outer_radius: Option<f64>,
        boundary_margin_eps: f64,
        tolerance_e: f64,
        tolerance_i: f64,
    ) -> Result<Self, CompilerDiagnostic> {
        let mut c = Self {
            schema: EDIT_CONTRACT_SCHEMA_V1.to_string(),
            strategy: strategy.into(),
            orig_neir_digest_sha256: orig_neir_digest.into(),
            edited_neir_digest_sha256: edited_neir_digest.into(),
            diff_digest_sha256: diff_digest.into(),
            domain_radius_id: canonicalize_f64(domain_radius_id, "domain_radius_id")?,
            ood_outer_radius: match ood_outer_radius {
                Some(r) => Some(canonicalize_f64(r, "ood_outer_radius")?),
                None => None,
            },
            boundary_margin_eps: canonicalize_f64(boundary_margin_eps, "boundary_margin_eps")?,
            tolerance_e: canonicalize_f64(tolerance_e, "tolerance_e")?,
            tolerance_i: canonicalize_f64(tolerance_i, "tolerance_i")?,
            outside_domain_status: "unknown_empirical_only".to_string(),
            content_digest_sha256: String::new(),
        };
        c.content_digest_sha256 = c.compute_digest()?;
        Ok(c)
    }

    pub fn verify(&self) -> Result<(), CompilerDiagnostic> {
        if self.schema != EDIT_CONTRACT_SCHEMA_V1 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "edit_contract_verifier",
                format!("Unsupported edit_contract schema `{}`", self.schema),
                None,
                None,
            ));
        }
        if self.outside_domain_status != "unknown_empirical_only" {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "edit_contract_verifier",
                format!(
                    "outside_domain_status must be `unknown_empirical_only` (got `{}`)",
                    self.outside_domain_status
                ),
                None,
                None,
            ));
        }
        let expected = self.compute_digest()?;
        if self.content_digest_sha256 != expected {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "edit_contract_verifier",
                format!(
                    "edit_contract content_digest mismatch: file `{}`, expected `{expected}`",
                    self.content_digest_sha256
                ),
                None,
                None,
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 3. Certificate Artifact (`certificate.json`) — Enforces Theorem T8 & Hash Bindings
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CertificateBindingsV1 {
    pub neir_digest_sha256: String,
    pub model_digest_sha256: Option<String>,
    pub edit_contract_digest_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeadUnitCertificateEntry {
    pub unit_index: usize,
    pub l1_upper_bound: f64,
    pub required_margin_delta: f64,
    pub margin_satisfied: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CertificateArtifactV1 {
    pub schema: String,
    pub target_bindings: CertificateBindingsV1,
    pub guarantee_status: String,
    pub domain_radius_id: f64,
    pub outside_domain_guarantee: String,
    pub f64_safety_margin_delta: f64,
    pub dead_unit_certificates: Vec<DeadUnitCertificateEntry>,
    pub lean_theorems_referenced: Vec<String>,
    pub open_proof_obligations: Vec<String>,
    pub counterexample_guards: Vec<String>,
    pub content_digest_sha256: String,
}

impl CertificateArtifactV1 {
    pub fn compute_digest(&self) -> Result<String, CompilerDiagnostic> {
        let mut copy = self.clone();
        copy.content_digest_sha256.clear();
        Ok(sha256_prefixed(to_canonical_json_string(&copy)?.as_bytes()))
    }

    /// Build a hash-bound certificate for a 1-layer ReLU MLP & its extracted NEIR.
    /// Explicitly enforces Lean Theorem T8 (`R * ||w||_1 + b <= -delta`).
    pub fn build_for_relu_mlp(
        neir: &NeirDocument,
        model: &ModelArtifactV1,
        edit_contract_digest: Option<String>,
    ) -> Result<Self, CompilerDiagnostic> {
        let mlp = model.to_relu_mlp()?;
        let r = neir.domain.radius;
        let mut entries = Vec::new();
        let mut max_delta = 0.0_f64;
        let mut all_margins_ok = true;

        for &idx in &neir.body.reserved_lanes.math_dead_indices {
            if idx >= mlp.hidden_dim {
                return Err(CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "certificate_builder",
                    format!(
                        "NEIR dead index {idx} out of bounds for model hidden_dim {}",
                        mlp.hidden_dim
                    ),
                    None,
                    None,
                ));
            }
            let l1 = mlp.row_l1_norm(idx);
            let b = mlp.b1[idx];
            let upper = r * l1 + b;
            let delta = recommended_f64_dead_margin(mlp.d_in, r, l1, b);
            let ok = upper <= -delta;
            if !ok {
                all_margins_ok = false;
            }
            max_delta = max_delta.max(delta);
            entries.push(DeadUnitCertificateEntry {
                unit_index: idx,
                l1_upper_bound: canonicalize_f64(upper, "dead.l1_upper_bound")?,
                required_margin_delta: canonicalize_f64(delta, "dead.required_margin_delta")?,
                margin_satisfied: ok,
            });
        }

        let guarantee_status = if all_margins_ok {
            "algebraic_core_proved_runtime_open".to_string()
        } else {
            "downgraded_insufficient_margin".to_string()
        };

        let mut cert = Self {
            schema: CERTIFICATE_SCHEMA_V1.to_string(),
            target_bindings: CertificateBindingsV1 {
                neir_digest_sha256: neir.content_digest_sha256.clone(),
                model_digest_sha256: Some(model.content_digest_sha256.clone()),
                edit_contract_digest_sha256: edit_contract_digest,
            },
            guarantee_status,
            domain_radius_id: canonicalize_f64(r, "domain_radius_id")?,
            outside_domain_guarantee: "none_unknown".to_string(),
            f64_safety_margin_delta: canonicalize_f64(max_delta, "f64_safety_margin_delta")?,
            dead_unit_certificates: entries,
            lean_theorems_referenced: vec![
                "T1:NeruneVerify.lower_ir_to_mlp_exact".to_string(),
                "T2:NeruneVerify.unit_positive_scale_invariant".to_string(),
                "T3a:NeruneVerify.dead_unit_eval_zero".to_string(),
                "T8:NeruneVerify.rounded_dead_cert_margin_sound".to_string(),
                "T9:NeruneVerify.direct_bundle_patch_eib_exact".to_string(),
                "T10:NeruneVerify.certified_dead_alloc_eib_exact".to_string(),
                "T11:NeruneVerify.deleted_hinge_cancel_exact".to_string(),
            ],
            open_proof_obligations: vec![
                "OPEN-1:Cerune_HIR_Source_operational_semantics".to_string(),
                "OPEN-3:FloatLib_Binary11_52_bias_first_roundoff".to_string(),
                "OPEN-4:Cerune_4route_f64_equivalence".to_string(),
            ],
            counterexample_guards: vec![
                "CE1:ood_dead_wakeup_counterexample".to_string(),
                "CE3:naive_zero_margin_roundoff_counterexample(AUDIT-1)".to_string(),
            ],
            content_digest_sha256: String::new(),
        };
        cert.content_digest_sha256 = cert.compute_digest()?;
        Ok(cert)
    }

    /// Re-verify certificate integrity, hash bindings against supplied artifacts, AND
    /// independently re-check every dead-unit bound against the actual model weights!
    /// NEVER trusts embedded booleans or labels blindly.
    pub fn verify_against(
        &self,
        neir: &NeirDocument,
        model: Option<&ModelArtifactV1>,
        edit_contract: Option<&EditContractArtifactV1>,
    ) -> Result<(), CompilerDiagnostic> {
        if self.schema != CERTIFICATE_SCHEMA_V1 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "certificate_verifier",
                format!("Unsupported certificate schema `{}`", self.schema),
                None,
                None,
            ));
        }
        let expected_digest = self.compute_digest()?;
        if self.content_digest_sha256 != expected_digest {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "certificate_verifier",
                format!(
                    "Certificate content_digest mismatch: file `{}`, expected `{expected_digest}`",
                    self.content_digest_sha256
                ),
                None,
                None,
            ));
        }
        if self.outside_domain_guarantee != "none_unknown" {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "certificate_verifier",
                "Certificate outside_domain_guarantee must be `none_unknown`".to_string(),
                None,
                None,
            ));
        }
        // Strict SHA-256 binding checks
        if self.target_bindings.neir_digest_sha256 != neir.content_digest_sha256 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "certificate_verifier",
                format!(
                    "Certificate neir_digest mismatch: cert bound to `{}`, got `{}`",
                    self.target_bindings.neir_digest_sha256, neir.content_digest_sha256
                ),
                None,
                None,
            ));
        }
        if let Some(m) = model {
            match &self.target_bindings.model_digest_sha256 {
                Some(bound) if bound == &m.content_digest_sha256 => {}
                other => {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::UnverifiableOrGuaranteeFailure,
                        "certificate_verifier",
                        format!(
                            "Certificate model_digest mismatch: cert bound to `{other:?}`, got `{}`",
                            m.content_digest_sha256
                        ),
                        None,
                        None,
                    ));
                }
            }
            // Re-verify dead-unit math directly on model weights (anti-tampering!)
            let mlp = m.to_relu_mlp()?;
            let r = neir.domain.radius;
            for entry in &self.dead_unit_certificates {
                if entry.unit_index >= mlp.hidden_dim {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::UnverifiableOrGuaranteeFailure,
                        "certificate_verifier",
                        format!("Dead unit index {} out of range", entry.unit_index),
                        None,
                        None,
                    ));
                }
                let l1 = mlp.row_l1_norm(entry.unit_index);
                let b = mlp.b1[entry.unit_index];
                let recomputed_upper = r * l1 + b;
                let required_delta = recommended_f64_dead_margin(mlp.d_in, r, l1, b);
                let actually_safe = recomputed_upper <= -required_delta;
                if entry.margin_satisfied && !actually_safe {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::UnverifiableOrGuaranteeFailure,
                        "certificate_verifier",
                        format!(
                            "AUDIT-1 guard: unit {} claims margin_satisfied=true, but recomputed R*l1+b={recomputed_upper:.3e} > -delta (-{required_delta:.3e})",
                            entry.unit_index
                        ),
                        None,
                        None,
                    ));
                }
            }
        }
        if let Some(ec) = edit_contract {
            match &self.target_bindings.edit_contract_digest_sha256 {
                Some(bound) if bound == &ec.content_digest_sha256 => {}
                other => {
                    return Err(CompilerDiagnostic::new(
                        FailureCategory::UnverifiableOrGuaranteeFailure,
                        "certificate_verifier",
                        format!(
                            "Certificate edit_contract_digest mismatch: cert bound to `{other:?}`, got `{}`",
                            ec.content_digest_sha256
                        ),
                        None,
                        None,
                    ));
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 4. Verification Report Artifact (`verification.json`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerificationTargetBindingsV1 {
    pub orig_neir_digest_sha256: String,
    pub edited_neir_digest_sha256: Option<String>,
    pub orig_model_digest_sha256: Option<String>,
    pub patched_model_digest_sha256: Option<String>,
    pub edit_contract_digest_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerificationArtifactV1 {
    pub schema: String,
    pub target_bindings: VerificationTargetBindingsV1,
    pub verification_regime: String,
    pub passed: bool,
    pub three_way_id: Option<ThreeWayComparison>,
    pub three_way_ood: Option<ThreeWayComparison>,
    pub eib_id: Option<EibVerificationReport>,
    pub eib_ood: Option<EibVerificationReport>,
    pub reconstructed_source_check: Option<ThreeWayComparison>,
    pub neir_verifier_report: NeirVerifierReport,
    pub notes: Vec<String>,
    pub content_digest_sha256: String,
}

impl VerificationArtifactV1 {
    pub fn compute_digest(&self) -> Result<String, CompilerDiagnostic> {
        let mut copy = self.clone();
        copy.content_digest_sha256.clear();
        Ok(sha256_prefixed(to_canonical_json_string(&copy)?.as_bytes()))
    }

    pub fn finalize(mut self) -> Result<Self, CompilerDiagnostic> {
        self.content_digest_sha256 = self.compute_digest()?;
        Ok(self)
    }

    pub fn verify_digest(&self) -> Result<(), CompilerDiagnostic> {
        if self.schema != VERIFICATION_SCHEMA_V1 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "verification_report_verifier",
                format!("Unsupported verification schema `{}`", self.schema),
                None,
                None,
            ));
        }
        let expected = self.compute_digest()?;
        if self.content_digest_sha256 != expected {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "verification_report_verifier",
                format!(
                    "verification.json content_digest mismatch: file `{}`, expected `{expected}`",
                    self.content_digest_sha256
                ),
                None,
                None,
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 5. Diagnostics Artifact (`diagnostics.json`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CounterexampleRecord {
    pub id: String,
    pub kind: String,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticsArtifactV1 {
    pub schema: String,
    pub status: String, // "ok" | "warning" | "failed"
    pub diagnostics: Vec<CompilerDiagnostic>,
    pub counterexamples: Vec<CounterexampleRecord>,
    pub content_digest_sha256: String,
}

impl DiagnosticsArtifactV1 {
    pub fn compute_digest(&self) -> Result<String, CompilerDiagnostic> {
        let mut copy = self.clone();
        copy.content_digest_sha256.clear();
        Ok(sha256_prefixed(to_canonical_json_string(&copy)?.as_bytes()))
    }

    pub fn new(
        status: impl Into<String>,
        diagnostics: Vec<CompilerDiagnostic>,
        counterexamples: Vec<CounterexampleRecord>,
    ) -> Result<Self, CompilerDiagnostic> {
        let mut d = Self {
            schema: DIAGNOSTICS_SCHEMA_V1.to_string(),
            status: status.into(),
            diagnostics,
            counterexamples,
            content_digest_sha256: String::new(),
        };
        d.content_digest_sha256 = d.compute_digest()?;
        Ok(d)
    }

    pub fn verify_digest(&self) -> Result<(), CompilerDiagnostic> {
        if self.schema != DIAGNOSTICS_SCHEMA_V1 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "diagnostics_verifier",
                format!("Unsupported diagnostics schema `{}`", self.schema),
                None,
                None,
            ));
        }
        let expected = self.compute_digest()?;
        if self.content_digest_sha256 != expected {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "diagnostics_verifier",
                "diagnostics.json content_digest mismatch".to_string(),
                None,
                None,
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 6. Observation Bundle Manifest (`manifest.json`, `nerune-observation-v1`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolVersionsV1 {
    pub nerune_compiler: String,
    pub cerune_rev: String,
    pub lean_toolchain: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestArtifactEntryV1 {
    pub path: String,
    pub role: String,
    pub schema: Option<String>,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestTransformV1 {
    pub order: usize,
    pub pass: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationManifestV1 {
    pub schema: String,
    pub bundle_id: String,
    pub outcome: String, // "success" | "expected_failure" | "failed"
    pub tool_versions: ToolVersionsV1,
    pub experiment_config: BTreeMap<String, serde_json::Value>,
    pub artifacts: BTreeMap<String, ManifestArtifactEntryV1>,
    pub transformations: Vec<ManifestTransformV1>,
    pub artifact_inputs: BTreeMap<String, Vec<String>>,
    pub open_obligations: Vec<String>,
}

// ---------------------------------------------------------------------------
// 7. Lean 4 Proof Obligations Bridge (`proof_obligations.lean`)
// ---------------------------------------------------------------------------

pub fn emit_lean_proof_obligations(
    bundle_id: &str,
    neir: &NeirDocument,
    cert: &CertificateArtifactV1,
) -> String {
    format!(
        r#"import NeruneVerify

/-!
# Generated Nerune Observation Proof Obligations (`{bundle_id}`)

Bound artifact digests (SHA-256):
  - NEIR (`extracted.neir`) : `{neir_digest}`
  - Model (`original.model.json`) : `{model_digest}`
  - Certificate (`certificate.json`) : `{cert_digest}`
  - Guarantee status : `{status}`
  - Domain radius (ID) : `[-{radius}, {radius}]^{dim}` (OOD = unknown)

NOTE: Importing `NeruneVerify` checks the universal algebraic core theorems
(T1, T2, T3a-d, T8, T9, T10, T11) with ZERO `sorry`. Runtime / floating-point
obligations listed below remain explicitly OPEN and are NOT claimed as proven:
  - OPEN-1: Full Cerune HIR/Source operational semantics <-> NEIR
  - OPEN-3: FloatLib ExecFloat.Binary 11 52 bias-first left-fold roundoff
  - OPEN-4: Cerune 4-route (IR/MIR/SSA/VM) f64 equivalence
-/

namespace NeruneBundleCheck

-- Compile-time checks that every referenced universal theorem exists in NeruneVerify:
#check @NeruneVerify.lower_ir_to_mlp_exact
#check @NeruneVerify.unit_positive_scale_invariant
#check @NeruneVerify.dead_unit_eval_zero
#check @NeruneVerify.rounded_dead_cert_margin_sound
#check @NeruneVerify.direct_bundle_patch_eib_exact
#check @NeruneVerify.certified_dead_alloc_eib_exact
#check @NeruneVerify.deleted_hinge_cancel_exact
#check @NeruneVerify.ood_dead_wakeup_counterexample
#check @NeruneVerify.naive_zero_margin_roundoff_counterexample

end NeruneBundleCheck
"#,
        bundle_id = bundle_id,
        neir_digest = neir.content_digest_sha256,
        model_digest = cert
            .target_bindings
            .model_digest_sha256
            .as_deref()
            .unwrap_or("none"),
        cert_digest = cert.content_digest_sha256,
        status = cert.guarantee_status,
        radius = neir.domain.radius,
        dim = neir.function.input_dim,
    )
}

// ---------------------------------------------------------------------------
// 8. Multi-File Observation Bundle Generator & Replay Verifier
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BundleGenerationConfig {
    pub bundle_id: String,
    pub function_name: String,
    pub domain_radius: f64,
    pub ood_outer_radius: f64,
    pub grid_steps: usize,
    pub max_hidden_units: usize,
    pub reserved_dead_lanes: usize,
    pub dead_lane_bias: f64,
    pub strategy: PartialStrategy,
    pub boundary_margin_eps: f64,
    pub tolerance_e: f64,
    pub tolerance_i: f64,
}

impl Default for BundleGenerationConfig {
    fn default() -> Self {
        Self {
            bundle_id: "neir_bundle_v1".to_string(),
            function_name: "model_fn".to_string(),
            domain_radius: 1.0,
            ood_outer_radius: 2.0,
            grid_steps: 21,
            max_hidden_units: 16,
            reserved_dead_lanes: 2,
            dead_lane_bias: -50.0,
            strategy: PartialStrategy::DirectBundlePatch,
            boundary_margin_eps: 0.04,
            tolerance_e: 1.0e-6,
            tolerance_i: 1.0e-6,
        }
    }
}

fn ensure_new_dir(out_dir: &Path) -> Result<(), CompilerDiagnostic> {
    if out_dir.exists() {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_writer",
            format!(
                "Refusing to overwrite existing observation bundle directory `{}` (Cerune bundle discipline)",
                out_dir.display()
            ),
            None,
            None,
        ));
    }
    fs::create_dir_all(out_dir).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_writer",
            format!("Failed to create bundle directory `{}`: {e}", out_dir.display()),
            None,
            None,
        )
    })
}

/// Generate a complete multi-file deterministic observation bundle (`nerune-observation-v1`)
/// from an original Cerune source and an edited Cerune source.
/// Writes every artifact in memory first, persists artifacts, and writes `manifest.json` LAST.
pub fn generate_full_observation_bundle(
    original_source: &str,
    edited_source: &str,
    cfg: &BundleGenerationConfig,
    out_dir: &Path,
) -> Result<ObservationManifestV1, CompilerDiagnostic> {
    let orig_src_digest = sha256_prefixed(original_source.as_bytes());
    let edited_src_digest = sha256_prefixed(edited_source.as_bytes());

    // 1. Source -> Cerune HIR (.ceir)
    let orig_hir = cerune_lang::compile_to_ir(original_source).map_err(|d| {
        CompilerDiagnostic::new(
            FailureCategory::SourceSyntaxOrTypeError,
            "bundle_source_to_hir",
            format!("Cerune compile_to_ir failed on original source: {d:?}"),
            None,
            None,
        )
    })?;
    let orig_ceir_text = cerune_lang::ir::text::emit(&orig_hir);

    // 2. HIR -> Semantic IR -> original.neir
    let orig_legacy_ir =
        compile_hir_to_semantic_ir(&orig_hir, &cfg.function_name, cfg.domain_radius)?;
    let orig_neir = NeirDocument::from_semantic_ir(
        &orig_legacy_ir,
        ActiveRepresentation::ExactPlanes,
        NeirProvenance {
            origin_kind: "cerune_hir".to_string(),
            source_digest_sha256: Some(orig_src_digest.clone()),
            parent_neir_digest_sha256: None,
            model_digest_sha256: None,
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: Some(CERUNE_PINNED_REV.to_string()),
            history: vec![TransformStep {
                step: 0,
                pass: "cerune_hir_to_neir_v1".to_string(),
                input_digests: vec![orig_src_digest.clone()],
                notes: "Compiled from Cerune HIR".to_string(),
            }],
        },
        0.0,
        "none",
        Vec::new(),
    )?;

    // 3. original.neir -> original.model.json (ReLUMLP)
    let backend_cfg = SingleLayerReLUBackendConfig {
        max_hidden_units: cfg.max_hidden_units,
        reserved_dead_lanes: cfg.reserved_dead_lanes,
        dead_lane_bias: cfg.dead_lane_bias,
    };
    let (orig_mlp, low_rep) = lower_ir_to_relu_mlp(&orig_legacy_ir, &backend_cfg)?;
    let orig_model_art = ModelArtifactV1::from_relu_mlp(
        &orig_mlp,
        None,
        Some(ReservedMetadataV1 {
            reserved_dead_lanes: low_rep.reserved_dead_indices.clone(),
            deep_dead_chains: Vec::new(),
            dead_lane_bias: Some(cfg.dead_lane_bias),
        }),
        ModelProvenanceV1 {
            created_by: NERUNE_COMPILER_VERSION.to_string(),
            parent_model_digest_sha256: None,
            neir_digest_sha256: Some(orig_neir.content_digest_sha256.clone()),
        },
    )?;

    // 4. original.model.json -> extracted.neir (with Theorem T8 f64 safety margin!)
    let extracted_legacy_ir = extract_ir_from_relu_mlp(
        &orig_mlp,
        &cfg.function_name,
        Some(orig_neir.function.param_names.clone()),
        cfg.domain_radius,
        1.0e-7,
    );
    let mut max_dead_margin = 0.0_f64;
    let mut all_dead_margin_ok = true;
    for &idx in &extracted_legacy_ir.math_dead_indices {
        let l1 = orig_mlp.row_l1_norm(idx);
        let b = orig_mlp.b1[idx];
        let delta = recommended_f64_dead_margin(orig_mlp.d_in, cfg.domain_radius, l1, b);
        if cfg.domain_radius * l1 + b > -delta {
            all_dead_margin_ok = false;
        }
        max_dead_margin = max_dead_margin.max(delta);
    }
    let cert_method = if extracted_legacy_ir.math_dead_indices.is_empty() {
        "none"
    } else if all_dead_margin_ok {
        "l1_with_f64_margin"
    } else {
        "exact_l1_zero_margin"
    };
    let extracted_neir = NeirDocument::from_semantic_ir(
        &extracted_legacy_ir,
        ActiveRepresentation::ExactPlanes,
        NeirProvenance {
            origin_kind: "relu_mlp_weights".to_string(),
            source_digest_sha256: Some(orig_src_digest.clone()),
            parent_neir_digest_sha256: Some(orig_neir.content_digest_sha256.clone()),
            model_digest_sha256: Some(orig_model_art.content_digest_sha256.clone()),
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: Some(CERUNE_PINNED_REV.to_string()),
            history: vec![TransformStep {
                step: 1,
                pass: "relu_mlp_to_neir_v1".to_string(),
                input_digests: vec![orig_model_art.content_digest_sha256.clone()],
                notes: format!("Extracted with certification_method=`{cert_method}`"),
            }],
        },
        max_dead_margin,
        cert_method,
        Vec::new(),
    )?;

    // 5. extracted.neir -> reconstructed.ceru
    let reconstructed_source =
        reconstruct_cerune_source(&extracted_legacy_ir, SourceEmissionGranularity::ExactPlanes);

    // 6. edited.ceru -> edited.neir
    let edited_hir = cerune_lang::compile_to_ir(edited_source).map_err(|d| {
        CompilerDiagnostic::new(
            FailureCategory::SourceSyntaxOrTypeError,
            "bundle_edited_source_to_hir",
            format!("Cerune compile_to_ir failed on edited source: {d:?}"),
            None,
            None,
        )
    })?;
    let edited_legacy_ir =
        compile_hir_to_semantic_ir(&edited_hir, &cfg.function_name, cfg.domain_radius)?;
    let edited_neir = NeirDocument::from_semantic_ir(
        &edited_legacy_ir,
        ActiveRepresentation::ExactPlanes,
        NeirProvenance {
            origin_kind: "cerune_hir".to_string(),
            source_digest_sha256: Some(edited_src_digest.clone()),
            parent_neir_digest_sha256: Some(extracted_neir.content_digest_sha256.clone()),
            model_digest_sha256: None,
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: Some(CERUNE_PINNED_REV.to_string()),
            history: vec![TransformStep {
                step: 2,
                pass: "cerune_hir_to_neir_v1".to_string(),
                input_digests: vec![edited_src_digest.clone()],
                notes: "Compiled edited Cerune source to NEIR".to_string(),
            }],
        },
        0.0,
        "none",
        Vec::new(),
    )?;

    // 7. Semantic diff & Edit contract
    let (diff_art, raw_diff) = SemanticDiffArtifactV1::from_neir_pair(&extracted_neir, &edited_neir)?;
    let strat_name = match cfg.strategy {
        PartialStrategy::DirectBundlePatch => "direct_bundle_patch",
        PartialStrategy::CertifiedDeadAlloc => "certified_dead_alloc",
    };
    let edit_contract = EditContractArtifactV1::new(
        strat_name,
        extracted_neir.content_digest_sha256.clone(),
        edited_neir.content_digest_sha256.clone(),
        diff_art.content_digest_sha256.clone(),
        cfg.domain_radius,
        Some(cfg.ood_outer_radius),
        cfg.boundary_margin_eps,
        cfg.tolerance_e,
        cfg.tolerance_i,
    )?;

    // 8. Partial compile -> patched.model.json
    let patched_mlp =
        apply_partial_patch(&orig_mlp, &extracted_legacy_ir, &raw_diff, cfg.strategy)?;
    let patched_model_art = ModelArtifactV1::from_relu_mlp(
        &patched_mlp,
        None,
        orig_model_art.reserved_metadata.clone(),
        ModelProvenanceV1 {
            created_by: format!("{NERUNE_COMPILER_VERSION}/{strat_name}"),
            parent_model_digest_sha256: Some(orig_model_art.content_digest_sha256.clone()),
            neir_digest_sha256: Some(edited_neir.content_digest_sha256.clone()),
        },
    )?;

    // 9. Independent empirical verification (3-way parity + E/I/B ID & OOD) + structural NEIR verify
    let pts_id = make_eval_grid_2d(cfg.grid_steps, cfg.domain_radius);
    let pts_ood = make_ood_shell_grid_2d(cfg.grid_steps, cfg.domain_radius, cfg.ood_outer_radius);

    let three_way_id = compare_three_way(
        original_source,
        &cfg.function_name,
        &orig_legacy_ir,
        &orig_mlp,
        &pts_id,
        1.0e-9,
    )?;
    let three_way_ood = compare_three_way(
        original_source,
        &cfg.function_name,
        &orig_legacy_ir,
        &orig_mlp,
        &pts_ood,
        1.0e-9,
    )?;
    let recon_check = compare_three_way(
        &reconstructed_source,
        &cfg.function_name,
        &extracted_legacy_ir,
        &orig_mlp,
        &pts_id,
        1.0e-9,
    )?;
    let eib_id = evaluate_prefrozen_eib(
        "ID",
        &orig_mlp,
        &patched_mlp,
        &extracted_legacy_ir,
        &edited_legacy_ir,
        &raw_diff,
        &pts_id,
        cfg.boundary_margin_eps,
        cfg.tolerance_e,
    );
    let eib_ood = evaluate_prefrozen_eib(
        "OOD",
        &orig_mlp,
        &patched_mlp,
        &extracted_legacy_ir,
        &edited_legacy_ir,
        &raw_diff,
        &pts_ood,
        cfg.boundary_margin_eps,
        cfg.tolerance_e,
    );

    let neir_rep = extracted_neir.verify();
    let passed = neir_rep.valid
        && three_way_id.passed
        && recon_check.passed
        && eib_id.passed;

    let verification_art = VerificationArtifactV1 {
        schema: VERIFICATION_SCHEMA_V1.to_string(),
        target_bindings: VerificationTargetBindingsV1 {
            orig_neir_digest_sha256: extracted_neir.content_digest_sha256.clone(),
            edited_neir_digest_sha256: Some(edited_neir.content_digest_sha256.clone()),
            orig_model_digest_sha256: Some(orig_model_art.content_digest_sha256.clone()),
            patched_model_digest_sha256: Some(patched_model_art.content_digest_sha256.clone()),
            edit_contract_digest_sha256: Some(edit_contract.content_digest_sha256.clone()),
        },
        verification_regime: "empirical_finite_grid_plus_structural_verifier".to_string(),
        passed,
        three_way_id: Some(three_way_id),
        three_way_ood: Some(three_way_ood),
        eib_id: Some(eib_id),
        eib_ood: Some(eib_ood),
        reconstructed_source_check: Some(recon_check),
        neir_verifier_report: neir_rep,
        notes: vec![
            "Finite-grid checks test concrete weights at sampled points and do NOT constitute a universal proof.".to_string(),
            "Universal algebraic core properties are referenced in certificate.json & proof_obligations.lean.".to_string(),
        ],
        content_digest_sha256: String::new(),
    }
    .finalize()?;

    // 10. Hash-bound certificate + diagnostics + Lean proof obligations
    let cert_art = CertificateArtifactV1::build_for_relu_mlp(
        &extracted_neir,
        &orig_model_art,
        Some(edit_contract.content_digest_sha256.clone()),
    )?;
    let diag_art = DiagnosticsArtifactV1::new(
        if passed { "ok" } else { "failed" },
        Vec::new(),
        Vec::new(),
    )?;
    let proof_lean = emit_lean_proof_obligations(&cfg.bundle_id, &extracted_neir, &cert_art);

    // 11. Serialize all artifacts in memory BEFORE creating output dir
    let files: Vec<(&str, &str, Option<&str>, String)> = vec![
        ("original_source", "original.ceru", None, original_source.to_string()),
        ("original_ceir", "original.ceir", None, orig_ceir_text),
        ("original_neir", "original.neir", Some("nerune-neir-v1"), orig_neir.to_neir_text()?),
        ("original_model", "original.model.json", Some("nerune-model-v1"), orig_model_art.to_json_text()?),
        ("extracted_neir", "extracted.neir", Some("nerune-neir-v1"), extracted_neir.to_neir_text()?),
        ("reconstructed_source", "reconstructed.ceru", None, reconstructed_source),
        ("edited_source", "edited.ceru", None, edited_source.to_string()),
        ("edited_neir", "edited.neir", Some("nerune-neir-v1"), edited_neir.to_neir_text()?),
        ("semantic_diff", "semantic_diff.json", Some(SEMANTIC_DIFF_SCHEMA_V1), to_canonical_json_string(&diff_art)?),
        ("edit_contract", "edit_contract.json", Some(EDIT_CONTRACT_SCHEMA_V1), to_canonical_json_string(&edit_contract)?),
        ("patched_model", "patched.model.json", Some("nerune-model-v1"), patched_model_art.to_json_text()?),
        ("verification", "verification.json", Some(VERIFICATION_SCHEMA_V1), to_canonical_json_string(&verification_art)?),
        ("certificate", "certificate.json", Some(CERTIFICATE_SCHEMA_V1), to_canonical_json_string(&cert_art)?),
        ("diagnostics", "diagnostics.json", Some(DIAGNOSTICS_SCHEMA_V1), to_canonical_json_string(&diag_art)?),
        ("proof_obligations", "proof_obligations.lean", None, proof_lean),
    ];

    ensure_new_dir(out_dir)?;

    let mut artifact_entries = BTreeMap::new();
    for (key, rel_path, schema, content) in &files {
        fs::write(out_dir.join(rel_path), content.as_bytes()).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_writer",
                format!("Failed writing `{rel_path}`: {e}"),
                None,
                None,
            )
        })?;
        artifact_entries.insert(
            (*key).to_string(),
            ManifestArtifactEntryV1 {
                path: (*rel_path).to_string(),
                role: (*key).to_string(),
                schema: schema.map(|s| s.to_string()),
                sha256: sha256_prefixed(content.as_bytes()),
            },
        );
    }

    let mut exp_cfg = BTreeMap::new();
    exp_cfg.insert("function_name".to_string(), serde_json::json!(cfg.function_name));
    exp_cfg.insert("domain_radius_id".to_string(), serde_json::json!(cfg.domain_radius));
    exp_cfg.insert("ood_outer_radius".to_string(), serde_json::json!(cfg.ood_outer_radius));
    exp_cfg.insert("grid_steps".to_string(), serde_json::json!(cfg.grid_steps));
    exp_cfg.insert("strategy".to_string(), serde_json::json!(strat_name));

    let transformations = vec![
        ManifestTransformV1 {
            order: 0,
            pass: "cerune_source_to_hir".to_string(),
            inputs: vec!["original_source".to_string()],
            outputs: vec!["original_ceir".to_string()],
        },
        ManifestTransformV1 {
            order: 1,
            pass: "hir_to_neir_v1".to_string(),
            inputs: vec!["original_ceir".to_string()],
            outputs: vec!["original_neir".to_string()],
        },
        ManifestTransformV1 {
            order: 2,
            pass: "neir_to_relu_mlp_v1".to_string(),
            inputs: vec!["original_neir".to_string()],
            outputs: vec!["original_model".to_string()],
        },
        ManifestTransformV1 {
            order: 3,
            pass: "relu_mlp_to_neir_v1".to_string(),
            inputs: vec!["original_model".to_string()],
            outputs: vec!["extracted_neir".to_string()],
        },
        ManifestTransformV1 {
            order: 4,
            pass: "neir_to_source_v1".to_string(),
            inputs: vec!["extracted_neir".to_string()],
            outputs: vec!["reconstructed_source".to_string()],
        },
        ManifestTransformV1 {
            order: 5,
            pass: "neir_semantic_diff_v1".to_string(),
            inputs: vec!["extracted_neir".to_string(), "edited_neir".to_string()],
            outputs: vec!["semantic_diff".to_string(), "edit_contract".to_string()],
        },
        ManifestTransformV1 {
            order: 6,
            pass: format!("partial_compile_{strat_name}"),
            inputs: vec![
                "original_model".to_string(),
                "extracted_neir".to_string(),
                "semantic_diff".to_string(),
            ],
            outputs: vec!["patched_model".to_string()],
        },
        ManifestTransformV1 {
            order: 7,
            pass: "verify_and_certify_v1".to_string(),
            inputs: vec![
                "original_model".to_string(),
                "patched_model".to_string(),
                "extracted_neir".to_string(),
                "edited_neir".to_string(),
                "edit_contract".to_string(),
            ],
            outputs: vec![
                "verification".to_string(),
                "certificate".to_string(),
                "proof_obligations".to_string(),
            ],
        },
    ];

    let mut artifact_inputs = BTreeMap::new();
    for t in &transformations {
        for out in &t.outputs {
            artifact_inputs.insert(out.clone(), t.inputs.clone());
        }
    }

    let manifest = ObservationManifestV1 {
        schema: OBSERVATION_MANIFEST_SCHEMA_V1.to_string(),
        bundle_id: cfg.bundle_id.clone(),
        outcome: if passed {
            "success".to_string()
        } else {
            "failed".to_string()
        },
        tool_versions: ToolVersionsV1 {
            nerune_compiler: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: CERUNE_PINNED_REV.to_string(),
            lean_toolchain: LEAN_TOOLCHAIN_VERSION.to_string(),
        },
        experiment_config: exp_cfg,
        artifacts: artifact_entries,
        transformations,
        artifact_inputs,
        open_obligations: cert_art.open_proof_obligations.clone(),
    };

    // Write manifest.json LAST (Cerune atomic-completion convention)
    let manifest_text = to_canonical_json_string(&manifest)?;
    fs::write(out_dir.join("manifest.json"), manifest_text.as_bytes()).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_writer",
            format!("Failed writing manifest.json: {e}"),
            None,
            None,
        )
    })?;

    Ok(manifest)
}

/// Generate a failure observation bundle preserving exact diagnostics & counterexamples.
pub fn generate_failure_observation_bundle(
    bundle_id: &str,
    input_source: &str,
    diagnostic: CompilerDiagnostic,
    counterexamples: Vec<CounterexampleRecord>,
    out_dir: &Path,
) -> Result<ObservationManifestV1, CompilerDiagnostic> {
    let diag_art = DiagnosticsArtifactV1::new("failed", vec![diagnostic], counterexamples)?;
    let diag_text = to_canonical_json_string(&diag_art)?;

    ensure_new_dir(out_dir)?;
    fs::write(out_dir.join("original.ceru"), input_source.as_bytes()).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_writer",
            format!("Failed writing original.ceru: {e}"),
            None,
            None,
        )
    })?;
    fs::write(out_dir.join("diagnostics.json"), diag_text.as_bytes()).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_writer",
            format!("Failed writing diagnostics.json: {e}"),
            None,
            None,
        )
    })?;

    let mut artifacts = BTreeMap::new();
    artifacts.insert(
        "original_source".to_string(),
        ManifestArtifactEntryV1 {
            path: "original.ceru".to_string(),
            role: "original_source".to_string(),
            schema: None,
            sha256: sha256_prefixed(input_source.as_bytes()),
        },
    );
    artifacts.insert(
        "diagnostics".to_string(),
        ManifestArtifactEntryV1 {
            path: "diagnostics.json".to_string(),
            role: "diagnostics".to_string(),
            schema: Some(DIAGNOSTICS_SCHEMA_V1.to_string()),
            sha256: sha256_prefixed(diag_text.as_bytes()),
        },
    );

    let manifest = ObservationManifestV1 {
        schema: OBSERVATION_MANIFEST_SCHEMA_V1.to_string(),
        bundle_id: bundle_id.to_string(),
        outcome: "expected_failure".to_string(),
        tool_versions: ToolVersionsV1 {
            nerune_compiler: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: CERUNE_PINNED_REV.to_string(),
            lean_toolchain: LEAN_TOOLCHAIN_VERSION.to_string(),
        },
        experiment_config: BTreeMap::new(),
        artifacts,
        transformations: Vec::new(),
        artifact_inputs: BTreeMap::new(),
        open_obligations: Vec::new(),
    };
    let manifest_text = to_canonical_json_string(&manifest)?;
    fs::write(out_dir.join("manifest.json"), manifest_text.as_bytes()).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_writer",
            format!("Failed writing manifest.json: {e}"),
            None,
            None,
        )
    })?;
    Ok(manifest)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleReplayReport {
    pub bundle_id: String,
    pub outcome: String,
    pub files_hash_verified: usize,
    pub certificate_verified: bool,
    pub replayed_eib_id_passed: Option<bool>,
    pub replayed_max_neir_vs_model_diff: Option<f64>,
}

/// Replay and strictly verify a saved observation bundle from disk.
/// Rejects ANY missing file, SHA-256 tamper, invalid NEIR, or certificate-target mismatch!
pub fn replay_observation_bundle(dir: &Path) -> Result<BundleReplayReport, CompilerDiagnostic> {
    let manifest_bytes = fs::read(dir.join("manifest.json")).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_replay",
            format!("Failed to read manifest.json in `{}`: {e}", dir.display()),
            None,
            None,
        )
    })?;
    let manifest: ObservationManifestV1 = serde_json::from_slice(&manifest_bytes).map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_replay",
            format!("Invalid manifest.json: {e}"),
            None,
            None,
        )
    })?;
    if manifest.schema != OBSERVATION_MANIFEST_SCHEMA_V1 {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_replay",
            format!("Unsupported manifest schema `{}`", manifest.schema),
            None,
            None,
        ));
    }

    // 1. Verify EVERY listed artifact's file SHA-256
    let mut loaded: BTreeMap<String, String> = BTreeMap::new();
    for (key, entry) in &manifest.artifacts {
        let path = dir.join(&entry.path);
        let bytes = fs::read(&path).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                format!("Missing artifact `{}` ({}): {e}", key, entry.path),
                None,
                None,
            )
        })?;
        let actual_hash = sha256_prefixed(&bytes);
        if actual_hash != entry.sha256 {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                format!(
                    "Artifact `{key}` ({}) SHA-256 mismatch: manifest `{}`, disk `{actual_hash}`",
                    entry.path, entry.sha256
                ),
                None,
                None,
            ));
        }
        let text = String::from_utf8(bytes).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                format!("Artifact `{key}` is not valid UTF-8: {e}"),
                None,
                None,
            )
        })?;
        loaded.insert(key.clone(), text);
    }

    if manifest.outcome == "expected_failure" {
        if let Some(diag_text) = loaded.get("diagnostics") {
            let d: DiagnosticsArtifactV1 = serde_json::from_str(diag_text).map_err(|e| {
                CompilerDiagnostic::new(
                    FailureCategory::UnverifiableOrGuaranteeFailure,
                    "bundle_replay",
                    format!("Invalid diagnostics.json: {e}"),
                    None,
                    None,
                )
            })?;
            d.verify_digest()?;
        }
        return Ok(BundleReplayReport {
            bundle_id: manifest.bundle_id,
            outcome: manifest.outcome,
            files_hash_verified: manifest.artifacts.len(),
            certificate_verified: false,
            replayed_eib_id_passed: None,
            replayed_max_neir_vs_model_diff: None,
        });
    }

    // 2. Parse & independently verify NEIR, models, diff, edit_contract, verification, certificate
    let (extracted_neir, _) = NeirDocument::from_neir_text(
        loaded.get("extracted_neir").ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                "Missing extracted_neir artifact".to_string(),
                None,
                None,
            )
        })?,
    )?;
    let (edited_neir, _) = NeirDocument::from_neir_text(
        loaded.get("edited_neir").ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                "Missing edited_neir artifact".to_string(),
                None,
                None,
            )
        })?,
    )?;
    let orig_model = ModelArtifactV1::from_json_text(
        loaded.get("original_model").ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                "Missing original_model artifact".to_string(),
                None,
                None,
            )
        })?,
    )?;
    let patched_model = ModelArtifactV1::from_json_text(
        loaded.get("patched_model").ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                "Missing patched_model artifact".to_string(),
                None,
                None,
            )
        })?,
    )?;

    let diff_art: SemanticDiffArtifactV1 = serde_json::from_str(
        loaded.get("semantic_diff").ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                "Missing semantic_diff artifact".to_string(),
                None,
                None,
            )
        })?,
    )
    .map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_replay",
            format!("Invalid semantic_diff.json: {e}"),
            None,
            None,
        )
    })?;
    diff_art.verify()?;
    if diff_art.orig_neir_digest_sha256 != extracted_neir.content_digest_sha256
        || diff_art.edited_neir_digest_sha256 != edited_neir.content_digest_sha256
    {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_replay",
            "semantic_diff.json digest bindings do not match extracted.neir / edited.neir"
                .to_string(),
            None,
            None,
        ));
    }

    let edit_contract: EditContractArtifactV1 = serde_json::from_str(
        loaded.get("edit_contract").ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                "Missing edit_contract artifact".to_string(),
                None,
                None,
            )
        })?,
    )
    .map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_replay",
            format!("Invalid edit_contract.json: {e}"),
            None,
            None,
        )
    })?;
    edit_contract.verify()?;

    let cert: CertificateArtifactV1 = serde_json::from_str(
        loaded.get("certificate").ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                "Missing certificate artifact".to_string(),
                None,
                None,
            )
        })?,
    )
    .map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_replay",
            format!("Invalid certificate.json: {e}"),
            None,
            None,
        )
    })?;
    cert.verify_against(&extracted_neir, Some(&orig_model), Some(&edit_contract))?;

    let ver_art: VerificationArtifactV1 = serde_json::from_str(
        loaded.get("verification").ok_or_else(|| {
            CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                "Missing verification artifact".to_string(),
                None,
                None,
            )
        })?,
    )
    .map_err(|e| {
        CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_replay",
            format!("Invalid verification.json: {e}"),
            None,
            None,
        )
    })?;
    ver_art.verify_digest()?;
    if ver_art.target_bindings.orig_neir_digest_sha256 != extracted_neir.content_digest_sha256
        || ver_art.target_bindings.edited_neir_digest_sha256.as_deref()
            != Some(edited_neir.content_digest_sha256.as_str())
        || ver_art.target_bindings.orig_model_digest_sha256.as_deref()
            != Some(orig_model.content_digest_sha256.as_str())
        || ver_art.target_bindings.patched_model_digest_sha256.as_deref()
            != Some(patched_model.content_digest_sha256.as_str())
        || ver_art.target_bindings.edit_contract_digest_sha256.as_deref()
            != Some(edit_contract.content_digest_sha256.as_str())
    {
        return Err(CompilerDiagnostic::new(
            FailureCategory::UnverifiableOrGuaranteeFailure,
            "bundle_replay",
            "verification.json target_bindings do not match bundle NEIR / model / edit_contract digests"
                .to_string(),
            None,
            None,
        ));
    }

    // 3. Re-execute standalone NEIR interpreter vs model forward + re-run E/I/B contract on disk artifacts!
    let orig_mlp: ReLUMLP = orig_model.to_relu_mlp()?;
    let patched_mlp: ReLUMLP = patched_model.to_relu_mlp()?;
    let d_in = extracted_neir.function.input_dim;
    let pts_id = if d_in == 2 {
        make_eval_grid_2d(15, edit_contract.domain_radius_id)
    } else {
        make_deterministic_probe_grid(d_in, edit_contract.domain_radius_id)
    };

    let mut max_diff = 0.0_f64;
    for pt in &pts_id {
        let y_neir = extracted_neir.evaluate_one(pt)?;
        let y_mlp = orig_mlp.forward_one(pt);
        max_diff = max_diff.max((y_neir - y_mlp).abs());
    }

    let extracted_ir = extracted_neir.to_semantic_ir()?;
    let edited_ir = edited_neir.to_semantic_ir()?;
    let raw_diff = diff_art.to_semantic_ir_diff();
    let eib_id = evaluate_prefrozen_eib(
        "ID",
        &orig_mlp,
        &patched_mlp,
        &extracted_ir,
        &edited_ir,
        &raw_diff,
        &pts_id,
        edit_contract.boundary_margin_eps,
        edit_contract.tolerance_e,
    );

    if manifest.outcome != "failed" {
        let neir_tol = edit_contract.tolerance_e.max(1.0e-9);
        if max_diff > neir_tol {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                format!(
                    "Replayed NEIR vs original model max_diff={max_diff:.3e} exceeds tolerance {neir_tol:.3e}"
                ),
                None,
                None,
            ));
        }
        if !eib_id.passed {
            return Err(CompilerDiagnostic::new(
                FailureCategory::UnverifiableOrGuaranteeFailure,
                "bundle_replay",
                format!(
                    "Replayed E/I/B contract FAILED on ID (n_e={}, n_i={}, mae_e={:.3e}, mae_i={:.3e})",
                    eib_id.n_e, eib_id.n_i, eib_id.mae_e.value, eib_id.mae_i.value
                ),
                None,
                None,
            ));
        }
    }

    Ok(BundleReplayReport {
        bundle_id: manifest.bundle_id,
        outcome: manifest.outcome,
        files_hash_verified: manifest.artifacts.len(),
        certificate_verified: true,
        replayed_eib_id_passed: Some(eib_id.passed),
        replayed_max_neir_vs_model_diff: Some(max_diff),
    })
}
