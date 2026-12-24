//! Independent Rust Verifier & Canonical Signer for Nerune Common Model Semantic IR v0.2.0
//! (`nerune-common-semantic-ir-v1`).
//!
//! Acts as an independent, strongly-typed trust boundary (gatekeeper) for S2 causal abstraction
//! and composition contracts emitted by Python discovery/compiler pipelines (`common_semantic_ir.py`,
//! `blind_semantic_compiler.py`, H5–H10 audits):
//!   - Pure-Rust FIPS-180-4 SHA-256 digest verification (`sha256:<64 lowercase hex>`)
//!   - Strict separation of binary pairwise agreement (`iia_pair`), full-vocabulary Top-1 agreement
//!     (`iia_top1`), and full-vocabulary probability distribution verification
//!     (`prob_distribution_verified`, `max_prob_l1_error`)
//!   - All 6 typed S2 anti-overclaim rejection codes enforced independently of Python.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::neir::sha256_prefixed;

pub const COMMON_IR_SCHEMA_V1: &str = "nerune-common-semantic-ir-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SemanticsLayer {
    #[serde(rename = "S0_operational")]
    S0Operational,
    #[serde(rename = "S1_geometric_circuit")]
    S1GeometricCircuit,
    #[serde(rename = "S2_causal_functional")]
    S2CausalFunctional,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum S2VariableKind {
    #[serde(rename = "finite_domain_subspace")]
    FiniteDomainSubspace,
    #[serde(rename = "open_vocab_entity_bridge")]
    OpenVocabEntityBridge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum S2EquivalenceQuotient {
    #[serde(rename = "shift_invariant_prob_distribution")]
    ShiftInvariantProbDistribution,
    #[serde(rename = "pairwise_logit_margin")]
    PairwiseLogitMargin,
    #[serde(rename = "raw_logit_vector")]
    RawLogitVector,
}

/// Typed anti-overclaim rejection codes (exact string parity with Python `RejectionCode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CommonIrRejectionCode {
    #[serde(rename = "UNSUPPORTED_RAW_LOGIT_S2_UNDER_FINAL_NORM")]
    UnsupportedRawLogitS2UnderFinalNorm,
    #[serde(rename = "UNVERIFIED_PROBE_ONLY_S2_CLAIM")]
    UnverifiedProbeOnlyS2Claim,
    #[serde(rename = "OVERCLAIMED_EXACT_S2_WITH_NONZERO_RESIDUAL")]
    OverclaimedExactS2WithNonzeroResidual,
    #[serde(rename = "OVERCLAIMED_EXACT_DISTRIBUTION_WITHOUT_VERIFICATION")]
    OverclaimedExactDistributionWithoutVerification,
    #[serde(rename = "UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY")]
    UnsupportedLowRankTransferForOpenVocabEntity,
    #[serde(rename = "OVERCLAIMED_EXACT_COMMUTATIVITY_FOR_OBLIQUE_SUBSPACES")]
    OverclaimedExactCommutativityForObliqueSubspaces,
    #[serde(rename = "REFUSE_S2_NON_IDENTIFIABLE_BASE_WEIGHTS")]
    RefuseS2NonIdentifiableBaseWeights,
    #[serde(rename = "OVERCLAIMED_GUARANTEE_LEVEL")]
    OverclaimedGuaranteeLevel,
    #[serde(rename = "REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY")]
    RefuseS2UnreliableBlindExtractionPurity,
}

pub const DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE: f64 = 0.70;
pub const DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT: f64 = 0.85;

impl CommonIrRejectionCode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::UnsupportedRawLogitS2UnderFinalNorm => {
                "UNSUPPORTED_RAW_LOGIT_S2_UNDER_FINAL_NORM"
            }
            Self::UnverifiedProbeOnlyS2Claim => "UNVERIFIED_PROBE_ONLY_S2_CLAIM",
            Self::OverclaimedExactS2WithNonzeroResidual => {
                "OVERCLAIMED_EXACT_S2_WITH_NONZERO_RESIDUAL"
            }
            Self::OverclaimedExactDistributionWithoutVerification => {
                "OVERCLAIMED_EXACT_DISTRIBUTION_WITHOUT_VERIFICATION"
            }
            Self::UnsupportedLowRankTransferForOpenVocabEntity => {
                "UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY"
            }
            Self::OverclaimedExactCommutativityForObliqueSubspaces => {
                "OVERCLAIMED_EXACT_COMMUTATIVITY_FOR_OBLIQUE_SUBSPACES"
            }
            Self::RefuseS2NonIdentifiableBaseWeights => "REFUSE_S2_NON_IDENTIFIABLE_BASE_WEIGHTS",
            Self::OverclaimedGuaranteeLevel => "OVERCLAIMED_GUARANTEE_LEVEL",
            Self::RefuseS2UnreliableBlindExtractionPurity => {
                "REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY"
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalSiteSpec {
    pub layer: i64,
    pub token_role: String,
    pub token_pos: Option<i64>,
}

/// Strongly-typed canonical S2 approximate abstraction contract matching Python field order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct S2ApproxAbstractionContract {
    pub schema: String,
    pub artifact_kind: String,
    pub semantics_layer: SemanticsLayer,
    pub model_id: String,
    pub circuit_origin: String,
    pub variable_name: String,
    pub variable_kind: S2VariableKind,
    pub equivalence_quotient: S2EquivalenceQuotient,
    pub final_norm_couples_vocab_logits: bool,
    #[serde(rename = "domain_D")]
    pub domain_d: String,
    pub outside_domain_status: String,
    pub sites: Vec<CausalSiteSpec>,
    pub intervention_kind: String,
    pub subspace_rank_r: Option<i64>,
    pub causal_intervention_verified: bool,
    pub iia_pair: f64,
    pub iia_top1: f64,
    pub unexplained_residual_rho: f64,
    pub unexplained_residual_rho_top1: f64,
    pub prob_distribution_verified: bool,
    pub max_prob_l1_error: Option<f64>,
    pub random_control_iia_pair: Option<f64>,
    pub source_leak_rate: Option<f64>,
    pub strict_exact_equivalence: bool,
    pub claims_zero_shot_unseen_entity_transfer: bool,
    pub content_digest_sha256: String,
}

impl S2ApproxAbstractionContract {
    /// Serializes to canonical pretty JSON (+ `\n`, matching Python `dumps_canonical_neir_json`)
    /// and attaches the FIPS-180-4 SHA-256 content digest.
    pub fn sign_canonical_json(&mut self) -> Result<String, String> {
        self.content_digest_sha256 = String::new();
        let mut blank = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize S2 contract: {e}"))?;
        blank.push('\n');
        let digest = sha256_prefixed(blank.as_bytes());
        self.content_digest_sha256 = digest.clone();
        let signed = blank.replacen(
            "\"content_digest_sha256\": \"\"",
            &format!("\"content_digest_sha256\": \"{digest}\""),
            1,
        );
        Ok(signed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommonIrVerificationReport {
    pub valid: bool,
    pub content_digest_verified: bool,
    pub digest_check_mode: String,
    pub artifact_kind: Option<String>,
    pub semantics_layer: Option<String>,
    pub rejection_codes: Vec<String>,
    pub errors: Vec<String>,
}

fn is_valid_sha256_prefixed(s: &str) -> bool {
    let Some(hex) = s.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn push_rejection(
    rejection_codes: &mut Vec<String>,
    errors: &mut Vec<String>,
    code: CommonIrRejectionCode,
    msg: String,
) {
    let cs = code.as_str().to_string();
    if !rejection_codes.contains(&cs) {
        rejection_codes.push(cs.clone());
    }
    errors.push(format!("{cs}: {msg}"));
}

fn verify_blind_quality_gate(
    val: &Value,
    label: &str,
    rejection_codes: &mut Vec<String>,
    errors: &mut Vec<String>,
) {
    let Some(gate) = val.as_object() else {
        errors.push(format!("{label} must be a JSON object"));
        return;
    };
    let cs = gate.get("causal_cut_score").and_then(Value::as_f64);
    let sh = gate.get("split_half_agreement").and_then(Value::as_f64);
    let min_cs = match gate.get("min_causal_cut_score") {
        None | Some(Value::Null) => Some(DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE),
        Some(v) => v.as_f64(),
    };
    let min_sh = match gate.get("min_split_half_agreement") {
        None | Some(Value::Null) => Some(DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT),
        Some(v) => v.as_f64(),
    };

    let mut valid_nums = true;
    if !cs.is_some_and(|v| v.is_finite() && (-1.0..=1.0).contains(&v)) {
        errors.push(format!(
            "{label}.causal_cut_score out of [-1, 1]: `{:?}`",
            gate.get("causal_cut_score")
        ));
        valid_nums = false;
    }
    if !sh.is_some_and(|v| v.is_finite() && (0.0..=1.0).contains(&v)) {
        errors.push(format!(
            "{label}.split_half_agreement out of [0, 1]: `{:?}`",
            gate.get("split_half_agreement")
        ));
        valid_nums = false;
    }
    if !min_cs.is_some_and(|v| v.is_finite() && v > 0.0 && v <= 1.0) {
        errors.push(format!(
            "{label}.min_causal_cut_score out of (0, 1]: `{:?}`",
            gate.get("min_causal_cut_score")
        ));
        valid_nums = false;
    }
    if !min_sh.is_some_and(|v| v.is_finite() && v > 0.5 && v <= 1.0) {
        errors.push(format!(
            "{label}.min_split_half_agreement out of (0.5, 1]: `{:?}`",
            gate.get("min_split_half_agreement")
        ));
        valid_nums = false;
    }
    if !valid_nums {
        return;
    }

    let (cs, sh, min_cs, min_sh) = (cs.unwrap(), sh.unwrap(), min_cs.unwrap(), min_sh.unwrap());
    let actual_pass = (cs >= min_cs - 1e-12) && (sh >= min_sh - 1e-12);
    if let Some(gp_val) = gate.get("gate_passed") {
        if gp_val.as_bool() != Some(actual_pass) {
            errors.push(format!(
                "{label}.gate_passed={gp_val} disagrees with label-free criteria \
                 (causal_cut_score={cs:.4} >= {min_cs:.4}, split_half_agreement={sh:.4} >= {min_sh:.4})"
            ));
        }
    }
    if gate.get("claims_transfer_ready").and_then(Value::as_bool) == Some(true) && !actual_pass {
        push_rejection(
            rejection_codes,
            errors,
            CommonIrRejectionCode::RefuseS2UnreliableBlindExtractionPurity,
            format!(
                "{label} claims_transfer_ready=true rejected because label-free self-audit failed \
                 (causal_cut_score={cs:.4} < {min_cs:.4} or split_half_agreement={sh:.4} < {min_sh:.4})"
            ),
        );
    }
}

fn verify_s2_approx_abstraction(
    obj: &serde_json::Map<String, Value>,
    layer: Option<&str>,
    rejection_codes: &mut Vec<String>,
    errors: &mut Vec<String>,
) {
    if layer != Some("S2_causal_functional") {
        errors.push(
            "s2_approx_abstraction_contract must declare semantics_layer = S2_causal_functional"
                .to_string(),
        );
    }
    if obj.get("outside_domain_status").and_then(Value::as_str) != Some("unknown_empirical_only") {
        errors.push(
            "s2_approx_abstraction_contract must declare outside_domain_status = unknown_empirical_only"
                .to_string(),
        );
    }
    if obj.get("causal_intervention_verified").and_then(Value::as_bool) != Some(true) {
        push_rejection(
            rejection_codes,
            errors,
            CommonIrRejectionCode::UnverifiedProbeOnlyS2Claim,
            "s2_approx_abstraction_contract requires causal_intervention_verified = true"
                .to_string(),
        );
    }

    let vkind = obj.get("variable_kind").and_then(Value::as_str);
    match vkind {
        Some("finite_domain_subspace") | Some("open_vocab_entity_bridge") => {}
        _ => errors.push(format!("Unsupported variable_kind `{vkind:?}`")),
    }

    let quot = obj.get("equivalence_quotient").and_then(Value::as_str);
    match quot {
        Some("shift_invariant_prob_distribution")
        | Some("pairwise_logit_margin")
        | Some("raw_logit_vector") => {}
        _ => errors.push(format!("Unsupported equivalence_quotient `{quot:?}`")),
    }

    let final_norm_couples = obj
        .get("final_norm_couples_vocab_logits")
        .and_then(Value::as_bool)
        == Some(true);
    if quot == Some("raw_logit_vector") && final_norm_couples {
        push_rejection(
            rejection_codes,
            errors,
            CommonIrRejectionCode::UnsupportedRawLogitS2UnderFinalNorm,
            "raw_logit_vector S2 equivalence is forbidden when final_norm_couples_vocab_logits = true (H3)"
                .to_string(),
        );
    }

    if vkind == Some("open_vocab_entity_bridge")
        && obj.get("intervention_kind").and_then(Value::as_str) == Some("low_rank_subspace")
        && obj
            .get("claims_zero_shot_unseen_entity_transfer")
            .and_then(Value::as_bool)
            == Some(true)
    {
        push_rejection(
            rejection_codes,
            errors,
            CommonIrRejectionCode::UnsupportedLowRankTransferForOpenVocabEntity,
            "open_vocab_entity_bridge cannot claim low-rank zero-shot unseen-entity transfer (H8)"
                .to_string(),
        );
    }

    match obj.get("sites").and_then(Value::as_array) {
        Some(sites) if !sites.is_empty() => {
            for (idx, st) in sites.iter().enumerate() {
                let valid_site = st.as_object().is_some_and(|m| {
                    m.get("layer").and_then(Value::as_i64).is_some()
                        && m.get("token_role")
                            .and_then(Value::as_str)
                            .is_some_and(|r| !r.is_empty())
                });
                if !valid_site {
                    errors.push(format!(
                        "sites[{idx}] must include integer `layer` and non-empty `token_role`"
                    ));
                }
            }
        }
        _ => errors.push("s2_approx_abstraction_contract must declare at least one causal site".to_string()),
    }

    let iia_pair = obj.get("iia_pair").and_then(Value::as_f64);
    let iia_top1 = obj.get("iia_top1").and_then(Value::as_f64);
    let rho = obj.get("unexplained_residual_rho").and_then(Value::as_f64);
    let rho_top1 = match obj.get("unexplained_residual_rho_top1") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && (0.0..=1.0).contains(&f) => Some(f),
            _ => {
                errors.push(format!("unexplained_residual_rho_top1 out of [0, 1]: `{v}`"));
                None
            }
        },
    };
    let prob_dist_verified = obj
        .get("prob_distribution_verified")
        .and_then(Value::as_bool)
        == Some(true);
    let max_prob_l1 = match obj.get("max_prob_l1_error") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && (0.0..=2.0).contains(&f) => Some(f),
            _ => {
                errors.push(format!("max_prob_l1_error out of [0, 2]: `{v}`"));
                None
            }
        },
    };

    if !iia_pair.is_some_and(|v| v.is_finite() && (0.0..=1.0).contains(&v)) {
        errors.push(format!("iia_pair out of [0, 1]: `{:?}`", obj.get("iia_pair")));
    }
    if !iia_top1.is_some_and(|v| v.is_finite() && (0.0..=1.0).contains(&v)) {
        errors.push(format!("iia_top1 out of [0, 1]: `{:?}`", obj.get("iia_top1")));
    }
    if !rho.is_some_and(|v| v.is_finite() && (0.0..=1.0).contains(&v)) {
        errors.push(format!(
            "unexplained_residual_rho out of [0, 1]: `{:?}`",
            obj.get("unexplained_residual_rho")
        ));
    }

    if let (Some(t1), Some(rt1)) = (iia_top1, rho_top1) {
        if (rt1 - (1.0 - t1)).abs() > 1e-6 {
            errors.push(format!(
                "Top-1 residual mismatch: unexplained_residual_rho_top1={rt1} != 1 - iia_top1={}",
                1.0 - t1
            ));
        }
    }
    if prob_dist_verified && max_prob_l1.is_none() {
        errors.push("prob_distribution_verified = true requires numeric max_prob_l1_error".to_string());
    }

    let strict_exact = obj
        .get("strict_exact_equivalence")
        .and_then(Value::as_bool)
        == Some(true);

    if let (Some(p), Some(r)) = (iia_pair, rho) {
        if (r - (1.0 - p)).abs() > 1e-6 {
            errors.push(format!(
                "Residual mismatch: unexplained_residual_rho={r} != 1 - iia_pair={}",
                1.0 - p
            ));
        }
        if strict_exact && r > 1e-6 {
            push_rejection(
                rejection_codes,
                errors,
                CommonIrRejectionCode::OverclaimedExactS2WithNonzeroResidual,
                format!("strict_exact_equivalence forbidden when unexplained_residual_rho={r} > 0 (H6)"),
            );
        }
    }

    if let (Some(p), Some(t1)) = (iia_pair, iia_top1) {
        if t1 > p + 1e-6 {
            errors.push(format!(
                "Monotonicity violation: iia_top1={t1} exceeds iia_pair={p}"
            ));
        }
    }

    if strict_exact
        && matches!(
            quot,
            Some("shift_invariant_prob_distribution") | Some("raw_logit_vector")
        )
    {
        let q_str = quot.unwrap_or("unknown");
        if let Some(t1) = iia_top1 {
            if t1 < 1.0 - 1e-6 {
                push_rejection(
                    rejection_codes,
                    errors,
                    CommonIrRejectionCode::OverclaimedExactS2WithNonzeroResidual,
                    format!(
                        "strict_exact_equivalence under `{q_str}` forbidden when iia_top1={t1} < 1.0 \
                         (binary pairwise match does not prove full-vocabulary equivalence)"
                    ),
                );
            }
        }
        if !prob_dist_verified || max_prob_l1.is_none() {
            push_rejection(
                rejection_codes,
                errors,
                CommonIrRejectionCode::OverclaimedExactDistributionWithoutVerification,
                format!(
                    "strict_exact_equivalence under `{q_str}` requires prob_distribution_verified = true \
                     and max_prob_l1_error <= 1e-6 (pairwise/Top-1 agreement does not verify full distribution)"
                ),
            );
        } else if let Some(l1) = max_prob_l1 {
            if l1 > 1e-6 {
                push_rejection(
                    rejection_codes,
                    errors,
                    CommonIrRejectionCode::OverclaimedExactS2WithNonzeroResidual,
                    format!(
                        "strict_exact_equivalence under `{q_str}` forbidden when max_prob_l1_error={l1} > 0"
                    ),
                );
            }
        }
    }
}

fn verify_s2_composition(
    obj: &serde_json::Map<String, Value>,
    layer: Option<&str>,
    rejection_codes: &mut Vec<String>,
    errors: &mut Vec<String>,
) {
    if layer != Some("S2_causal_functional") {
        errors.push(
            "s2_composition_contract must declare semantics_layer = S2_causal_functional"
                .to_string(),
        );
    }
    if obj.get("outside_domain_status").and_then(Value::as_str) != Some("unknown_empirical_only") {
        errors.push(
            "s2_composition_contract must declare outside_domain_status = unknown_empirical_only"
                .to_string(),
        );
    }

    let ckind = obj.get("composition_kind").and_then(Value::as_str);
    match ckind {
        Some("parallel_2var") | Some("parallel_3var") => {
            let comm_norm = obj
                .get("commutator_fro_norm")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            if obj.get("claims_exact_commutativity").and_then(Value::as_bool) == Some(true)
                && comm_norm > 1e-6
            {
                push_rejection(
                    rejection_codes,
                    errors,
                    CommonIrRejectionCode::OverclaimedExactCommutativityForObliqueSubspaces,
                    format!(
                        "claims_exact_commutativity forbidden when commutator_fro_norm={comm_norm} > 0 (H7)"
                    ),
                );
            }
            if ckind == Some("parallel_2var") {
                if let (Some(r1), Some(r2), Some(r12)) = (
                    obj.get("rho_1").and_then(Value::as_f64),
                    obj.get("rho_2").and_then(Value::as_f64),
                    obj.get("rho_12").and_then(Value::as_f64),
                ) {
                    let actual_ok = r12 <= r1 + r2 + 1e-9;
                    if obj.get("satisfies_additive_bound").and_then(Value::as_bool) != Some(actual_ok)
                    {
                        errors.push(
                            "satisfies_additive_bound flag disagrees with rho_12 <= rho_1 + rho_2"
                                .to_string(),
                        );
                    }
                }
            } else if let (Some(r1), Some(r2), Some(r3), Some(r123)) = (
                obj.get("rho_1").and_then(Value::as_f64),
                obj.get("rho_2").and_then(Value::as_f64),
                obj.get("rho_3").and_then(Value::as_f64),
                obj.get("rho_123").and_then(Value::as_f64),
            ) {
                let actual_ok = r123 <= r1 + r2 + r3 + 1e-9;
                if obj.get("satisfies_additive_bound").and_then(Value::as_bool) != Some(actual_ok) {
                    errors.push(
                        "satisfies_additive_bound flag disagrees with rho_123 <= rho_1 + rho_2 + rho_3"
                            .to_string(),
                    );
                }
            }
        }
        Some("serial_hybrid_natural_to_added") => {
            if obj.get("read_only_base_weights").and_then(Value::as_bool) != Some(true) {
                errors.push(
                    "serial_hybrid_natural_to_added must enforce read_only_base_weights = true"
                        .to_string(),
                );
            }
            if !obj
                .get("hybrid_iia_pair")
                .and_then(Value::as_f64)
                .is_some_and(f64::is_finite)
            {
                errors.push(
                    "serial_hybrid_natural_to_added must report numeric hybrid_iia_pair"
                        .to_string(),
                );
            }
        }
        Some("serial_2hop_bridge") => {
            let bv = obj.get("bridge_variable_kind").and_then(Value::as_str);
            if !matches!(
                bv,
                Some("finite_domain_subspace") | Some("open_vocab_entity_bridge")
            ) {
                errors.push(format!("Invalid bridge_variable_kind `{bv:?}`"));
            }
            if bv == Some("open_vocab_entity_bridge")
                && obj
                    .get("claims_low_rank_unseen_transfer")
                    .and_then(Value::as_bool)
                    == Some(true)
            {
                push_rejection(
                    rejection_codes,
                    errors,
                    CommonIrRejectionCode::UnsupportedLowRankTransferForOpenVocabEntity,
                    "open_vocab_entity_bridge serial_2hop_bridge cannot claim low-rank unseen transfer (H8)"
                        .to_string(),
                );
            }
        }
        _ => errors.push(format!("Unsupported composition_kind `{ckind:?}`")),
    }
}

/// Verifies a parsed Common Semantic IR JSON object (`raw_text = Some(...)` performs full
/// byte-exact FIPS-180-4 SHA-256 verification against the canonical file text; `raw_text = None`
/// validates digest formatting and all semantic/anti-overclaim invariants for embedded objects).
pub fn verify_common_ir_value(
    val: &Value,
    raw_text: Option<&str>,
) -> CommonIrVerificationReport {
    let mut errors: Vec<String> = Vec::new();
    let mut rejection_codes: Vec<String> = Vec::new();

    let Some(obj) = val.as_object() else {
        return CommonIrVerificationReport {
            valid: false,
            content_digest_verified: false,
            digest_check_mode: "none".to_string(),
            artifact_kind: None,
            semantics_layer: None,
            rejection_codes,
            errors: vec!["Common Semantic IR document must be a JSON object".to_string()],
        };
    };

    if obj.get("schema").and_then(Value::as_str) != Some(COMMON_IR_SCHEMA_V1) {
        errors.push(format!(
            "Unsupported schema `{:?}` (expected `{COMMON_IR_SCHEMA_V1}`)",
            obj.get("schema")
        ));
    }

    let kind = obj.get("artifact_kind").and_then(Value::as_str);
    let layer = obj.get("semantics_layer").and_then(Value::as_str);

    if !matches!(
        layer,
        Some("S0_operational") | Some("S1_geometric_circuit") | Some("S2_causal_functional")
    ) {
        errors.push(format!("Invalid semantics_layer `{layer:?}`"));
    }

    match kind {
        Some("s2_approx_abstraction_contract") => {
            verify_s2_approx_abstraction(obj, layer, &mut rejection_codes, &mut errors);
        }
        Some("s2_composition_contract") => {
            verify_s2_composition(obj, layer, &mut rejection_codes, &mut errors);
        }
        Some("target_model_profile") => {
            if layer != Some("S0_operational") {
                errors.push("target_model_profile must declare S0_operational".to_string());
            }
            if obj
                .get("execution_contract")
                .and_then(|v| v.get("read_only_base_weights"))
                .and_then(Value::as_bool)
                != Some(true)
            {
                errors.push("target_model_profile must enforce read_only_base_weights = true".to_string());
            }
        }
        Some("common_semantic_spec") => {
            if layer != Some("S2_causal_functional") {
                errors.push("common_semantic_spec must declare S2_causal_functional".to_string());
            }
            if let Some(gate_val) = obj.get("blind_quality_gate").filter(|v| !v.is_null()) {
                verify_blind_quality_gate(
                    gate_val,
                    "blind_quality_gate",
                    &mut rejection_codes,
                    &mut errors,
                );
            }
            if let Some(vgates_val) = obj.get("variable_quality_gates").filter(|v| !v.is_null()) {
                match vgates_val.as_array() {
                    Some(arr) if !arr.is_empty() => {
                        for (idx, vg) in arr.iter().enumerate() {
                            let label = vg
                                .as_object()
                                .and_then(|m| m.get("variable_name"))
                                .and_then(Value::as_str)
                                .map(|s| format!("variable_quality_gates[{s}]"))
                                .unwrap_or_else(|| format!("variable_quality_gates[idx_{idx}]"));
                            verify_blind_quality_gate(
                                vg,
                                &label,
                                &mut rejection_codes,
                                &mut errors,
                            );
                        }
                    }
                    _ => errors.push(
                        "variable_quality_gates must be a non-empty list when present".to_string(),
                    ),
                }
            }
        }
        Some("lowered_circuit_ir") => {
            if layer != Some("S1_geometric_circuit") {
                errors.push("lowered_circuit_ir must declare S1_geometric_circuit".to_string());
            }
            let act_kind = obj
                .get("activation_lowering")
                .and_then(|v| v.get("activation_kind"))
                .and_then(Value::as_str);
            let claimed = obj
                .get("guarantees")
                .and_then(|v| v.get("claimed_level"))
                .and_then(Value::as_str);
            if act_kind == Some("gelu_new") && claimed == Some("analytic_exact") {
                push_rejection(
                    &mut rejection_codes,
                    &mut errors,
                    CommonIrRejectionCode::OverclaimedGuaranteeLevel,
                    "lowered_circuit_ir on gelu_new cannot claim analytic_exact".to_string(),
                );
            }
        }
        Some("compilation_rejection")
        | Some("reverse_computation_graph")
        | Some("reverse_semantic_extraction") => {}
        _ => errors.push(format!("Unsupported artifact_kind `{kind:?}`")),
    }

    let digest_str = obj
        .get("content_digest_sha256")
        .and_then(Value::as_str)
        .unwrap_or("");
    let mut digest_ok = is_valid_sha256_prefixed(digest_str);
    let digest_mode: String;
    if !digest_ok {
        errors.push(format!("Malformed content_digest_sha256 `{digest_str}`"));
        digest_mode = "malformed".to_string();
    } else if let Some(raw) = raw_text {
        digest_mode = "raw_text_sha256".to_string();
        let marker = format!("\"content_digest_sha256\": \"{digest_str}\"");
        if !raw.contains(&marker) {
            errors.push("Non-canonical formatting: content_digest_sha256 marker not found".to_string());
            digest_ok = false;
        } else {
            let blanked = raw.replacen(&marker, "\"content_digest_sha256\": \"\"", 1);
            let recomputed = sha256_prefixed(blanked.as_bytes());
            if recomputed != digest_str {
                errors.push(format!(
                    "Digest mismatch: stored `{digest_str}` != recomputed `{recomputed}`"
                ));
                digest_ok = false;
            }
        }
    } else {
        digest_mode = "format_only_embedded".to_string();
    }

    CommonIrVerificationReport {
        valid: errors.is_empty(),
        content_digest_verified: digest_ok,
        digest_check_mode: digest_mode,
        artifact_kind: kind.map(str::to_string),
        semantics_layer: layer.map(str::to_string),
        rejection_codes,
        errors,
    }
}

/// Parses and fully verifies a standalone Common Semantic IR JSON document text (including
/// byte-exact FIPS-180-4 SHA-256 verification).
pub fn verify_common_ir_json_str(raw_text: &str) -> CommonIrVerificationReport {
    match serde_json::from_str::<Value>(raw_text) {
        Ok(val) => verify_common_ir_value(&val, Some(raw_text)),
        Err(e) => CommonIrVerificationReport {
            valid: false,
            content_digest_verified: false,
            digest_check_mode: "parse_error".to_string(),
            artifact_kind: None,
            semantics_layer: None,
            rejection_codes: Vec::new(),
            errors: vec![format!("JSON parse error: {e}")],
        },
    }
}
