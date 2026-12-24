//! Integration & cross-language verification tests for Common Semantic IR v0.2.0
//! (`nerune-common-semantic-ir-v1`) in Rust.
//!
//! Independently verifies:
//!   1. All 6 typed S2 anti-overclaim rejection codes (including GPT-2 IOI 24/24 vs 22/24,
//!      Top-1 == 1.0 without full-vocabulary distribution verification, nonzero L1 error,
//!      raw_logit_vector under final LayerNorm, probe-only S2, open-vocab low-rank transfer,
//!      and oblique commutativity).
//!   2. Byte-exact FIPS-180-4 SHA-256 tamper detection.
//!   3. Cross-language verification of ALL recorded Python-generated S2 contracts from
//!      H9 / H9b / H10 / closed-loop blind semantic compiler JSONs!

use std::fs;
use std::path::PathBuf;

use nerune_bidir_exp::common_semantic_ir::{
    COMMON_IR_SCHEMA_V1, CausalSiteSpec, CommonIrRejectionCode, S2ApproxAbstractionContract,
    S2EquivalenceQuotient, S2VariableKind, SemanticsLayer, verify_common_ir_json_str,
    verify_common_ir_value,
};
use nerune_bidir_exp::neir::sha256_prefixed;
use serde_json::{Value, json};

fn sign_value_pretty(mut val: Value) -> String {
    if let Some(obj) = val.as_object_mut() {
        obj.insert(
            "content_digest_sha256".to_string(),
            Value::String(String::new()),
        );
    }
    let mut blank = serde_json::to_string_pretty(&val).unwrap();
    blank.push('\n');
    let digest = sha256_prefixed(blank.as_bytes());
    blank.replacen(
        "\"content_digest_sha256\": \"\"",
        &format!("\"content_digest_sha256\": \"{digest}\""),
        1,
    )
}

fn base_gpt2_ioi_contract() -> S2ApproxAbstractionContract {
    S2ApproxAbstractionContract {
        schema: COMMON_IR_SCHEMA_V1.to_string(),
        artifact_kind: "s2_approx_abstraction_contract".to_string(),
        semantics_layer: SemanticsLayer::S2CausalFunctional,
        model_id: "openai-community/gpt2".to_string(),
        circuit_origin: "natural_pretrained".to_string(),
        variable_name: "IO_POSITION".to_string(),
        variable_kind: S2VariableKind::FiniteDomainSubspace,
        equivalence_quotient: S2EquivalenceQuotient::ShiftInvariantProbDistribution,
        final_norm_couples_vocab_logits: true,
        domain_d: "heldout_unseen_name_pairs_IOI_24swaps".to_string(),
        outside_domain_status: "unknown_empirical_only".to_string(),
        sites: vec![CausalSiteSpec {
            layer: 8,
            token_role: "END".to_string(),
            token_pos: None,
        }],
        intervention_kind: "low_rank_subspace".to_string(),
        subspace_rank_r: Some(2),
        causal_intervention_verified: true,
        iia_pair: 1.0,
        iia_top1: 22.0 / 24.0,
        unexplained_residual_rho: 0.0,
        unexplained_residual_rho_top1: 2.0 / 24.0,
        prob_distribution_verified: false,
        max_prob_l1_error: None,
        random_control_iia_pair: Some(0.0),
        source_leak_rate: Some(0.0),
        strict_exact_equivalence: false,
        claims_zero_shot_unseen_entity_transfer: true,
        content_digest_sha256: String::new(),
    }
}

#[test]
fn test_rust_verifier_enforces_strict_distribution_separation_and_gpt2_ioi_regression() {
    // 1. Valid GPT-2 IOI (24/24 binary pair, 22/24 full-vocab Top-1, strict=false) passes!
    let mut ok = base_gpt2_ioi_contract();
    let ok_txt = ok.sign_canonical_json().unwrap();
    let rep_ok = verify_common_ir_json_str(&ok_txt);
    assert!(rep_ok.valid, "Expected valid GPT-2 IOI contract: {:?}", rep_ok.errors);
    assert!(rep_ok.content_digest_verified);

    // 1b. 1-byte tamper in raw JSON breaks SHA-256 verification!
    let tampered_bytes = ok_txt.replacen("IO_POSITION", "IO_POSITIOX", 1);
    let rep_tamper = verify_common_ir_json_str(&tampered_bytes);
    assert!(!rep_tamper.valid);
    assert!(!rep_tamper.content_digest_verified);

    // 2. Regression: forcing strict_exact_equivalence=true on GPT-2 IOI (24/24 pair vs 22/24 Top-1)
    //    must be rejected with BOTH nonzero residual AND unverified distribution codes!
    let mut bad_ioi = base_gpt2_ioi_contract();
    bad_ioi.strict_exact_equivalence = true;
    let bad_ioi_txt = bad_ioi.sign_canonical_json().unwrap();
    let rep_ioi = verify_common_ir_json_str(&bad_ioi_txt);
    assert!(!rep_ioi.valid);
    assert!(
        rep_ioi
            .rejection_codes
            .contains(&CommonIrRejectionCode::OverclaimedExactS2WithNonzeroResidual.as_str().to_string())
    );
    assert!(
        rep_ioi
            .rejection_codes
            .contains(&CommonIrRejectionCode::OverclaimedExactDistributionWithoutVerification.as_str().to_string())
    );

    // 3. Even iia_pair=1.0 AND iia_top1=1.0 without prob_distribution_verified=true must reject strict=true!
    let mut bad_top1 = base_gpt2_ioi_contract();
    bad_top1.iia_top1 = 1.0;
    bad_top1.unexplained_residual_rho_top1 = 0.0;
    bad_top1.strict_exact_equivalence = true;
    let bad_top1_txt = bad_top1.sign_canonical_json().unwrap();
    let rep_top1 = verify_common_ir_json_str(&bad_top1_txt);
    assert!(!rep_top1.valid);
    assert!(
        rep_top1
            .rejection_codes
            .contains(&CommonIrRejectionCode::OverclaimedExactDistributionWithoutVerification.as_str().to_string())
    );

    // 4. Verified distribution with nonzero L1 error (0.05) still rejects strict=true!
    let mut bad_l1 = base_gpt2_ioi_contract();
    bad_l1.iia_top1 = 1.0;
    bad_l1.unexplained_residual_rho_top1 = 0.0;
    bad_l1.prob_distribution_verified = true;
    bad_l1.max_prob_l1_error = Some(0.05);
    bad_l1.strict_exact_equivalence = true;
    let rep_l1 = verify_common_ir_json_str(&bad_l1.sign_canonical_json().unwrap());
    assert!(!rep_l1.valid);
    assert!(
        rep_l1
            .rejection_codes
            .contains(&CommonIrRejectionCode::OverclaimedExactS2WithNonzeroResidual.as_str().to_string())
    );

    // 5. Verified exact distribution (max_prob_l1_error == 0.0, iia_pair == iia_top1 == 1.0) allows strict=true!
    let mut exact = base_gpt2_ioi_contract();
    exact.iia_top1 = 1.0;
    exact.unexplained_residual_rho_top1 = 0.0;
    exact.prob_distribution_verified = true;
    exact.max_prob_l1_error = Some(0.0);
    exact.strict_exact_equivalence = true;
    let rep_exact = verify_common_ir_json_str(&exact.sign_canonical_json().unwrap());
    assert!(rep_exact.valid, "Expected exact distribution contract to pass: {:?}", rep_exact.errors);

    // 6. Explicitly scoped pairwise_logit_margin allows strict=true when iia_pair==1.0 even with Top-1=22/24!
    let mut pair_scoped = base_gpt2_ioi_contract();
    pair_scoped.equivalence_quotient = S2EquivalenceQuotient::PairwiseLogitMargin;
    pair_scoped.strict_exact_equivalence = true;
    let rep_pair = verify_common_ir_json_str(&pair_scoped.sign_canonical_json().unwrap());
    assert!(rep_pair.valid, "Expected pairwise_logit_margin contract to pass: {:?}", rep_pair.errors);
}

#[test]
fn test_rust_verifier_enforces_all_remaining_s2_anti_overclaim_codes() {
    // H3: raw_logit_vector under final_norm_couples_vocab_logits=true
    let mut bad_raw = base_gpt2_ioi_contract();
    bad_raw.equivalence_quotient = S2EquivalenceQuotient::RawLogitVector;
    let rep_raw = verify_common_ir_json_str(&bad_raw.sign_canonical_json().unwrap());
    assert!(!rep_raw.valid);
    assert!(
        rep_raw
            .rejection_codes
            .contains(&CommonIrRejectionCode::UnsupportedRawLogitS2UnderFinalNorm.as_str().to_string())
    );

    // H5: probe-only S2 without causal_intervention_verified=true
    let mut bad_probe = base_gpt2_ioi_contract();
    bad_probe.causal_intervention_verified = false;
    let rep_probe = verify_common_ir_json_str(&bad_probe.sign_canonical_json().unwrap());
    assert!(!rep_probe.valid);
    assert!(
        rep_probe
            .rejection_codes
            .contains(&CommonIrRejectionCode::UnverifiedProbeOnlyS2Claim.as_str().to_string())
    );

    // H8 1C: open_vocab_entity_bridge claiming low-rank zero-shot unseen-entity transfer
    let mut bad_ov = base_gpt2_ioi_contract();
    bad_ov.variable_kind = S2VariableKind::OpenVocabEntityBridge;
    bad_ov.intervention_kind = "low_rank_subspace".to_string();
    bad_ov.claims_zero_shot_unseen_entity_transfer = true;
    let rep_ov = verify_common_ir_json_str(&bad_ov.sign_canonical_json().unwrap());
    assert!(!rep_ov.valid);
    assert!(
        rep_ov
            .rejection_codes
            .contains(&CommonIrRejectionCode::UnsupportedLowRankTransferForOpenVocabEntity.as_str().to_string())
    );

    // H7: parallel_2var claiming exact commutativity for oblique subspaces
    let bad_comm_txt = sign_value_pretty(json!({
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "s2_composition_contract",
        "semantics_layer": "S2_causal_functional",
        "composition_kind": "parallel_2var",
        "model_id": "openai-community/gpt2",
        "domain_D": "IOI",
        "outside_domain_status": "unknown_empirical_only",
        "commutator_fro_norm": 0.443,
        "claims_exact_commutativity": true,
        "rho_1": 0.54,
        "rho_2": 0.92,
        "rho_12": 0.0,
        "satisfies_additive_bound": true,
        "content_digest_sha256": ""
    }));
    let rep_comm = verify_common_ir_json_str(&bad_comm_txt);
    assert!(!rep_comm.valid);
    assert!(
        rep_comm
            .rejection_codes
            .contains(&CommonIrRejectionCode::OverclaimedExactCommutativityForObliqueSubspaces.as_str().to_string())
    );
}

#[test]
fn test_cross_language_rust_verifies_all_recorded_python_s2_contracts() {
    let py_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("model_semantic_ir");

    let recorded_sources: Vec<(&str, Vec<Vec<&str>>)> = vec![
        (
            "observations_semantics_h9_blind_discovery.json",
            vec![
                vec!["models", "gpt2_small", "stage3_unsealed_unseen_audit", "emitted_s2_contract"],
                vec!["models", "qwen25_0_5b", "stage3_unsealed_unseen_audit", "emitted_s2_contract"],
            ],
        ),
        (
            "observations_semantics_h9b_multitemplate.json",
            vec![
                vec!["models", "gpt2_small", "stage3_unseen_template_and_names_audit", "emitted_s2_contract"],
                vec!["models", "qwen25_0_5b", "stage3_unseen_template_and_names_audit", "emitted_s2_contract"],
            ],
        ),
        (
            "observations_semantics_h10_blind_multihop_bridge.json",
            vec![
                vec!["models", "gpt2_small", "stage3_unsealed_unseen_audit", "emitted_s2_contract"],
                vec!["models", "qwen25_0_5b", "stage3_unsealed_unseen_audit", "emitted_s2_contract"],
            ],
        ),
        (
            "observations_blind_semantic_compiler.json",
            vec![
                vec!["models", "gpt2_small", "stage3_compiled_overlay_bundle", "s2_discovered_contract"],
                vec!["models", "gpt2_small", "stage3_compiled_overlay_bundle", "s2_composition_contract"],
                vec!["models", "qwen25_0_5b", "stage3_compiled_overlay_bundle", "s2_discovered_contract"],
                vec!["models", "qwen25_0_5b", "stage3_compiled_overlay_bundle", "s2_composition_contract"],
            ],
        ),
        (
            "observations_blind_multihop_compiler.json",
            vec![
                vec!["models", "gpt2_small", "stage3_compiled_overlay_bundle", "s2_discovered_contract"],
                vec!["models", "gpt2_small", "stage3_compiled_overlay_bundle", "s2_composition_contract"],
                vec!["models", "qwen2.5_0.5b", "stage3_compiled_overlay_bundle", "s2_discovered_contract"],
                vec!["models", "qwen2.5_0.5b", "stage3_compiled_overlay_bundle", "s2_composition_contract"],
            ],
        ),
        (
            "observations_issue1_sycophancy_repair.json",
            vec![
                vec!["stage2_and_3_compiled_overlay_bundle", "s2_discovered_contract"],
                vec!["stage2_and_3_compiled_overlay_bundle", "s2_composition_contract"],
            ],
        ),
        (
            "observations_cycle2_s2_compositional_transfer.json",
            vec![
                vec!["sources", "qwen2.5_0.5b", "part2_two_var_extraction", "comp_spec_doc"],
                vec!["sources", "gpt2_small", "part2_two_var_extraction", "comp_spec_doc"],
            ],
        ),
        (
            "observations_cycle3_zerorail_and_3var_s2.json",
            vec![
                vec!["track2_adaptive_erdos_renyi_connectivity", "models", "qwen2.5_0.5b", "signed_spec_doc"],
                vec!["track2_three_variable_8state_s2", "source_qwen25_blind_multisite", "signed_3var_s2_spec", "doc"],
                vec!["track2_k3_categorical_s2", "signed_k3_s2_spec", "doc"],
            ],
        ),
    ];

    let mut verified_count = 0usize;
    for (filename, paths) in recorded_sources {
        let p = py_dir.join(filename);
        assert!(p.exists(), "Expected recorded Python observation file `{}`", p.display());
        let root: Value = serde_json::from_str(&fs::read_to_string(&p).unwrap()).unwrap();
        for key_path in paths {
            let mut cur = &root;
            for k in &key_path {
                cur = cur.get(*k).unwrap_or_else(|| {
                    panic!("Missing key `{k}` along `{key_path:?}` in `{filename}`")
                });
            }
            let rep = verify_common_ir_value(cur, None);
            assert!(
                rep.valid && rep.content_digest_verified,
                "Rust verifier rejected Python contract in `{filename}` ({key_path:?}): {:?}",
                rep.errors
            );
            verified_count += 1;
        }
    }
    // Also verify all 3 parallel_3var composition contracts in Cycle 3 observations!
    let c3_root: Value = serde_json::from_str(
        &fs::read_to_string(py_dir.join("observations_cycle3_zerorail_and_3var_s2.json")).unwrap(),
    )
    .unwrap();
    let c3_transfers = c3_root["track2_three_variable_8state_s2"]["cross_model_transfers"]
        .as_array()
        .unwrap();
    assert_eq!(c3_transfers.len(), 3);
    for tr in c3_transfers {
        let rep = verify_common_ir_value(&tr["s2_3var_composition_contract"]["doc"], None);
        assert!(
            rep.valid && rep.content_digest_verified,
            "Rust verifier rejected Cycle 3 parallel_3var contract: {:?}",
            rep.errors
        );
        verified_count += 1;
    }
    assert_eq!(verified_count, 24);
}

#[test]
fn test_rust_verifier_enforces_label_free_s2_blind_purity_gate() {
    // 1. High-quality blind extraction (e.g., Qwen2.5-0.5B cut=0.943, split_half=1.00) passes!
    let ok_txt = sign_value_pretty(json!({
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "common_semantic_spec",
        "semantics_layer": "S2_causal_functional",
        "spec_id": "cycle2_qwen_high_purity",
        "blind_quality_gate": {
            "causal_cut_score": 0.9434,
            "split_half_agreement": 1.0,
            "min_causal_cut_score": 0.70,
            "min_split_half_agreement": 0.85,
            "gate_passed": true,
            "claims_transfer_ready": true
        },
        "content_digest_sha256": ""
    }));
    let rep_ok = verify_common_ir_json_str(&ok_txt);
    assert!(rep_ok.valid, "Expected high-purity blind spec to pass: {:?}", rep_ok.errors);
    assert!(rep_ok.content_digest_verified);

    // 2. Low-purity blind extraction (e.g., noisy GPT-2 L8 cut=0.589) claiming transfer-ready MUST reject!
    let bad_txt = sign_value_pretty(json!({
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "common_semantic_spec",
        "semantics_layer": "S2_causal_functional",
        "spec_id": "cycle2_gpt2_low_purity_overclaim",
        "blind_quality_gate": {
            "causal_cut_score": 0.5893,
            "split_half_agreement": 0.775,
            "min_causal_cut_score": 0.70,
            "min_split_half_agreement": 0.85,
            "gate_passed": false,
            "claims_transfer_ready": true
        },
        "content_digest_sha256": ""
    }));
    let rep_bad = verify_common_ir_json_str(&bad_txt);
    assert!(!rep_bad.valid);
    assert!(rep_bad.content_digest_verified);
    assert!(
        rep_bad.rejection_codes.contains(
            &CommonIrRejectionCode::RefuseS2UnreliableBlindExtractionPurity
                .as_str()
                .to_string()
        )
    );

    // 3. Honestly quarantined low-purity record (claims_transfer_ready=false, gate_passed=false) is valid as an audit record!
    let quar_txt = sign_value_pretty(json!({
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "common_semantic_spec",
        "semantics_layer": "S2_causal_functional",
        "spec_id": "cycle2_gpt2_quarantined_audit",
        "blind_quality_gate": {
            "causal_cut_score": 0.5893,
            "split_half_agreement": 0.775,
            "min_causal_cut_score": 0.70,
            "min_split_half_agreement": 0.85,
            "gate_passed": false,
            "claims_transfer_ready": false
        },
        "content_digest_sha256": ""
    }));
    let rep_q = verify_common_ir_json_str(&quar_txt);
    assert!(rep_q.valid, "Expected quarantined audit spec to verify: {:?}", rep_q.errors);

    // 4. Multi-variable quality gates: one weak variable fails the whole compositional transfer!
    let bad_multi_txt = sign_value_pretty(json!({
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "common_semantic_spec",
        "semantics_layer": "S2_causal_functional",
        "spec_id": "cycle2_2var_one_weak",
        "variable_quality_gates": [
            {
                "variable_name": "IO_POSITION",
                "causal_cut_score": 0.94,
                "split_half_agreement": 1.0,
                "gate_passed": true,
                "claims_transfer_ready": true
            },
            {
                "variable_name": "SUBJECT_GENDER",
                "causal_cut_score": 0.52,
                "split_half_agreement": 0.70,
                "gate_passed": false,
                "claims_transfer_ready": true
            }
        ],
        "content_digest_sha256": ""
    }));
    let rep_multi = verify_common_ir_json_str(&bad_multi_txt);
    assert!(!rep_multi.valid);
    assert!(
        rep_multi.rejection_codes.contains(
            &CommonIrRejectionCode::RefuseS2UnreliableBlindExtractionPurity
                .as_str()
                .to_string()
        )
    );
}
