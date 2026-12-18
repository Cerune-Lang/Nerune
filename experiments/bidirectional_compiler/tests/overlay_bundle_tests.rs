use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use nerune_bidir_exp::common_semantic_ir::{
    COMMON_IR_SCHEMA_V1, CausalSiteSpec, CommonIrRejectionCode, S2ApproxAbstractionContract,
    S2EquivalenceQuotient, S2VariableKind, SemanticsLayer,
};
use nerune_bidir_exp::neir::{
    NeirGuarantees, NeirProvenance, Sha256Hasher, sha256_file_prefixed, sha256_prefixed,
    to_canonical_json_string,
};
use nerune_bidir_exp::neir_v2::{
    DagActivation, DagNode, DagOp, NEIR_SCHEMA_V2, NeirV2Body, NeirV2Document, NeirV2FunctionSig,
    NeirV2Semantics,
};
use nerune_bidir_exp::overlay_bundle::{
    OVERLAY_SCHEMA_V1, list_zip_entry_names, verify_overlay_bundle_dir,
};
use nerune_bidir_exp::semantic_ir::DomainSpec;

fn make_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Builds a minimal valid stored (method=0) ZIP archive matching Python `np.savez` layout.
fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for (name, data) in entries {
        let offset = out.len() as u32;
        let name_b = name.as_bytes();
        let len = data.len() as u32;
        // Local File Header
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method = stored
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&0u32.to_le_bytes()); // crc32 (unused by directory listing)
        out.extend_from_slice(&len.to_le_bytes()); // comp size
        out.extend_from_slice(&len.to_le_bytes()); // uncomp size
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_b);
        out.extend_from_slice(data);

        // Central Directory Header
        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&20u16.to_le_bytes()); // version made by
        cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
        cd.extend_from_slice(&0u16.to_le_bytes()); // flags
        cd.extend_from_slice(&0u16.to_le_bytes()); // method
        cd.extend_from_slice(&0u16.to_le_bytes()); // mod time
        cd.extend_from_slice(&0u16.to_le_bytes()); // mod date
        cd.extend_from_slice(&0u32.to_le_bytes()); // crc32
        cd.extend_from_slice(&len.to_le_bytes());
        cd.extend_from_slice(&len.to_le_bytes());
        cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes()); // extra len
        cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
        cd.extend_from_slice(&0u16.to_le_bytes()); // disk start
        cd.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        cd.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        cd.extend_from_slice(&offset.to_le_bytes());
        cd.extend_from_slice(name_b);
    }
    let cd_offset = out.len() as u32;
    let cd_size = cd.len() as u32;
    out.extend_from_slice(&cd);
    // EOCD
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn sign_manifest_json(mut val: serde_json::Value) -> String {
    val["content_digest_sha256"] = serde_json::Value::String(String::new());
    let mut blank = serde_json::to_string_pretty(&val).unwrap();
    if !blank.ends_with('\n') {
        blank.push('\n');
    }
    let digest = sha256_prefixed(blank.as_bytes());
    blank.replacen(
        "\"content_digest_sha256\": \"\"",
        &format!("\"content_digest_sha256\": \"{digest}\""),
        1,
    )
}

fn make_minimal_neir_v2(base_weights_sha256: &str) -> String {
    let doc = NeirV2Document {
        schema: NEIR_SCHEMA_V2.to_string(),
        ir_kind: "smooth_hybrid".to_string(),
        function: NeirV2FunctionSig {
            name: "synthetic_overlay_l11".to_string(),
            input_dim: 2,
            output_dim: 2,
            param_names: vec!["x0".to_string(), "x1".to_string()],
            output_names: vec!["y0".to_string(), "y1".to_string()],
        },
        domain: DomainSpec {
            kind: "l_inf_box".to_string(),
            dim: 2,
            radius: 1.0,
            outside_status: "unknown".to_string(),
        },
        semantics: NeirV2Semantics {
            precision: "ieee754_binary64".to_string(),
            real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
            accumulation_order: "bias_first_left_fold".to_string(),
            approx_error_bound: Some(1e-4),
        },
        body: NeirV2Body::SmoothHybrid {
            nodes: vec![
                DagNode {
                    id: "in".to_string(),
                    op: DagOp::Input,
                    inputs: vec![],
                    out_dim: 2,
                },
                DagNode {
                    id: "h_aff".to_string(),
                    op: DagOp::Affine {
                        in_dim: 2,
                        out_dim: 2,
                        weight: vec![1.0, 0.0, 0.0, 1.0],
                        bias: vec![0.0, 0.0],
                    },
                    inputs: vec!["in".to_string()],
                    out_dim: 2,
                },
                DagNode {
                    id: "h_act".to_string(),
                    op: DagOp::Activation {
                        activation: DagActivation::GELU,
                    },
                    inputs: vec!["h_aff".to_string()],
                    out_dim: 2,
                },
                DagNode {
                    id: "out".to_string(),
                    op: DagOp::Affine {
                        in_dim: 2,
                        out_dim: 2,
                        weight: vec![1.0, 0.0, 0.0, 1.0],
                        bias: vec![0.0, 0.0],
                    },
                    inputs: vec!["h_act".to_string()],
                    out_dim: 2,
                },
            ],
            output_node: "out".to_string(),
            deep_dead_chains: vec![],
            quasi_dead_units: vec![],
            sharpness_gamma: Some(120.0),
        },
        guarantees: NeirGuarantees {
            claimed_level: "within_tolerance".to_string(),
            domain_scope: "id_box_only".to_string(),
            outside_domain_guarantee: "none_unknown".to_string(),
            formal_proof_status: "unproven".to_string(),
            open_obligations: vec![],
        },
        provenance: NeirProvenance {
            origin_kind: "smooth_mlp_weights".to_string(),
            source_digest_sha256: None,
            parent_neir_digest_sha256: None,
            model_digest_sha256: Some(base_weights_sha256.to_string()),
            tool_version: "nerune-test".to_string(),
            cerune_rev: None,
            history: vec![],
        },
        diagnostics: vec![],
        content_digest_sha256: String::new(),
    }
    .finalize()
    .unwrap();
    to_canonical_json_string(&doc).unwrap()
}

#[test]
fn test_streaming_sha256_matches_in_memory_across_block_boundaries() {
    let dir = make_temp_dir("nerune_sha256_stream");
    for &len in &[0usize, 1, 55, 56, 63, 64, 65, 127, 128, 129, 100_000] {
        let data: Vec<u8> = (0..len).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let expected = sha256_prefixed(&data);
        let mut h = Sha256Hasher::new();
        for chunk in data.chunks(17) {
            h.update(chunk);
        }
        assert_eq!(format!("sha256:{}", h.finalize_hex()), expected);

        let fpath = dir.join(format!("blob_{len}.bin"));
        fs::write(&fpath, &data).unwrap();
        assert_eq!(sha256_file_prefixed(&fpath).unwrap(), expected);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_synthetic_overlay_bundle_verify_and_tamper_rejections() {
    let root = make_temp_dir("nerune_overlay_audit");
    let base_dir = root.join("base_model");
    let bundle_dir = root.join("overlay_bundle");
    fs::create_dir_all(&base_dir).unwrap();
    fs::create_dir_all(&bundle_dir).unwrap();

    // Base weights file (read-only)
    let base_weights_path = base_dir.join("model.safetensors");
    fs::write(&base_weights_path, b"NERUNE_READONLY_BASE_WEIGHTS_MOCK_PAYLOAD_001").unwrap();
    let base_sha = sha256_file_prefixed(&base_weights_path).unwrap();

    // added_ffn_slots.npz (valid stored ZIP with l11_w1/b1/w2)
    let npz_bytes = build_stored_zip(&[
        ("l11_w1.npy", b"NUMPY_W1"),
        ("l11_b1.npy", b"NUMPY_B1"),
        ("l11_w2.npy", b"NUMPY_W2"),
    ]);
    assert_eq!(
        list_zip_entry_names(&npz_bytes).unwrap(),
        vec!["l11_w1.npy", "l11_b1.npy", "l11_w2.npy"]
    );
    fs::write(bundle_dir.join("added_ffn_slots.npz"), &npz_bytes).unwrap();
    let npz_sha = sha256_prefixed(&npz_bytes);

    // neir_v2_circuit.neir bound to base_sha
    let neir_txt = make_minimal_neir_v2(&base_sha);
    fs::write(bundle_dir.join("neir_v2_circuit.neir"), neir_txt.as_bytes()).unwrap();
    let neir_sha = sha256_prefixed(neir_txt.as_bytes());

    // Valid signed S2 contract (strict_exact_equivalence = false)
    let mut s2 = S2ApproxAbstractionContract {
        schema: COMMON_IR_SCHEMA_V1.to_string(),
        artifact_kind: "s2_approx_abstraction_contract".to_string(),
        semantics_layer: SemanticsLayer::S2CausalFunctional,
        model_id: "openai-community/gpt2".to_string(),
        circuit_origin: "natural_pretrained".to_string(),
        variable_name: "IO_POSITION".to_string(),
        variable_kind: S2VariableKind::FiniteDomainSubspace,
        domain_d: "unseen_IOI".to_string(),
        outside_domain_status: "unknown_empirical_only".to_string(),
        sites: vec![CausalSiteSpec {
            layer: 8,
            token_role: "END".to_string(),
            token_pos: None,
        }],
        intervention_kind: "low_rank_subspace".to_string(),
        subspace_rank_r: Some(2),
        equivalence_quotient: S2EquivalenceQuotient::ShiftInvariantProbDistribution,
        final_norm_couples_vocab_logits: true,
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
    };
    let s2_txt = s2.sign_canonical_json().unwrap();
    fs::write(bundle_dir.join("s2_discovered_contract.json"), s2_txt.as_bytes()).unwrap();
    let s2_sha = sha256_prefixed(s2_txt.as_bytes());

    let manifest_val = serde_json::json!({
        "schema": OVERLAY_SCHEMA_V1,
        "name": "Synthetic-GPT2-Overlay",
        "target_family": "gpt2_small",
        "base_model_id": "openai-community/gpt2",
        "base_model_path": base_dir.display().to_string(),
        "base_weights_sha256": base_sha,
        "slot_kind": "standard_ffn",
        "added_layers": [11],
        "added_ffn_units": 2,
        "added_params": 10,
        "files": {
            "added_ffn_slots_npz": { "path": "added_ffn_slots.npz", "sha256": npz_sha },
            "neir_v2_circuit": { "path": "neir_v2_circuit.neir", "sha256": neir_sha, "ir_kind": "smooth_hybrid" },
            "s2_discovered_contract": { "path": "s2_discovered_contract.json", "sha256": s2_sha }
        },
        "content_digest_sha256": ""
    });
    let manifest_txt = sign_manifest_json(manifest_val.clone());
    fs::write(bundle_dir.join("overlay_manifest.json"), manifest_txt.as_bytes()).unwrap();

    // 1. Happy path (including streaming base-weights verification)
    let rep = verify_overlay_bundle_dir(&bundle_dir, true, Some(&base_dir));
    assert!(rep.valid, "Expected valid overlay bundle, errors: {:?}", rep.errors);
    assert!(rep.manifest_digest_verified);
    assert!(rep.all_files_sha256_verified);
    assert!(rep.npz_structure_verified);
    assert_eq!(rep.npz_entry_count, 3);
    assert!(rep.neir_v2_verified);
    assert!(rep.neir_v2_model_digest_bound);
    assert!(rep.s2_contracts_verified);
    assert_eq!(rep.s2_contracts.len(), 1);
    assert_eq!(rep.base_weights_verified, Some(true));

    // 2. 1-byte tamper in added_ffn_slots.npz must fail closed
    let mut bad_npz = npz_bytes.clone();
    bad_npz[35] ^= 0x01;
    fs::write(bundle_dir.join("added_ffn_slots.npz"), &bad_npz).unwrap();
    let rep_npz = verify_overlay_bundle_dir(&bundle_dir, false, None);
    assert!(!rep_npz.valid);
    assert!(!rep_npz.all_files_sha256_verified);
    fs::write(bundle_dir.join("added_ffn_slots.npz"), &npz_bytes).unwrap();

    // 3. Re-signed overclaimed S2 contract (strict_exact_equivalence=true without distribution verification)
    //    must fail semantic verification even though ALL SHA-256 digests match!
    let mut bad_s2 = s2.clone();
    bad_s2.strict_exact_equivalence = true;
    let bad_s2_txt = bad_s2.sign_canonical_json().unwrap();
    fs::write(bundle_dir.join("s2_discovered_contract.json"), bad_s2_txt.as_bytes()).unwrap();
    let mut m_bad_s2 = manifest_val.clone();
    m_bad_s2["files"]["s2_discovered_contract"]["sha256"] =
        serde_json::Value::String(sha256_prefixed(bad_s2_txt.as_bytes()));
    fs::write(
        bundle_dir.join("overlay_manifest.json"),
        sign_manifest_json(m_bad_s2).as_bytes(),
    )
    .unwrap();
    let rep_s2 = verify_overlay_bundle_dir(&bundle_dir, false, None);
    assert!(!rep_s2.valid);
    assert!(rep_s2.manifest_digest_verified);
    assert!(rep_s2.all_files_sha256_verified);
    assert!(!rep_s2.s2_contracts_verified);
    assert!(
        rep_s2.s2_contracts[0]
            .rejection_codes
            .contains(&CommonIrRejectionCode::OverclaimedExactDistributionWithoutVerification.as_str().to_string())
    );
    // Restore valid S2 + manifest
    fs::write(bundle_dir.join("s2_discovered_contract.json"), s2_txt.as_bytes()).unwrap();
    fs::write(bundle_dir.join("overlay_manifest.json"), manifest_txt.as_bytes()).unwrap();

    // 4. Path traversal in manifest["files"] must be rejected
    let mut m_trav = manifest_val.clone();
    m_trav["files"]["evil"] = serde_json::json!({
        "path": "../base_model/model.safetensors",
        "sha256": base_sha,
    });
    fs::write(
        bundle_dir.join("overlay_manifest.json"),
        sign_manifest_json(m_trav).as_bytes(),
    )
    .unwrap();
    let rep_trav = verify_overlay_bundle_dir(&bundle_dir, false, None);
    assert!(!rep_trav.valid);
    assert!(rep_trav.errors.iter().any(|e| e.contains("Path traversal")));
    fs::write(bundle_dir.join("overlay_manifest.json"), manifest_txt.as_bytes()).unwrap();

    // 5. Multi-layer per-layer NEIR v2 circuit (`neir_v2_circuit_l16`) verifies when valid and fails closed when tampered
    let l16_neir_txt = make_minimal_neir_v2(&base_sha);
    fs::write(bundle_dir.join("neir_v2_circuit_l16.neir"), l16_neir_txt.as_bytes()).unwrap();
    let mut m_multi = manifest_val.clone();
    m_multi["files"]["neir_v2_circuit_l16"] = serde_json::json!({
        "path": "neir_v2_circuit_l16.neir",
        "sha256": sha256_prefixed(l16_neir_txt.as_bytes()),
        "ir_kind": "smooth_hybrid",
    });
    fs::write(
        bundle_dir.join("overlay_manifest.json"),
        sign_manifest_json(m_multi.clone()).as_bytes(),
    )
    .unwrap();
    let rep_multi = verify_overlay_bundle_dir(&bundle_dir, false, None);
    assert!(rep_multi.valid, "Expected valid multi-layer NEIR bundle: {:?}", rep_multi.errors);
    assert_eq!(rep_multi.neir_v2_circuits.len(), 2);
    assert!(rep_multi.neir_v2_circuits.iter().all(|c| c.valid && c.model_digest_bound));

    // Re-signed per-layer NEIR v2 bound to WRONG base_weights_sha256 must fail closed!
    let bad_l16_txt = make_minimal_neir_v2("sha256:0000000000000000000000000000000000000000000000000000000000000000");
    fs::write(bundle_dir.join("neir_v2_circuit_l16.neir"), bad_l16_txt.as_bytes()).unwrap();
    m_multi["files"]["neir_v2_circuit_l16"]["sha256"] =
        serde_json::Value::String(sha256_prefixed(bad_l16_txt.as_bytes()));
    fs::write(
        bundle_dir.join("overlay_manifest.json"),
        sign_manifest_json(m_multi).as_bytes(),
    )
    .unwrap();
    let rep_multi_bad = verify_overlay_bundle_dir(&bundle_dir, false, None);
    assert!(!rep_multi_bad.valid);
    assert!(!rep_multi_bad.neir_v2_model_digest_bound);
    let _ = fs::remove_file(bundle_dir.join("neir_v2_circuit_l16.neir"));
    fs::write(bundle_dir.join("overlay_manifest.json"), manifest_txt.as_bytes()).unwrap();

    // 6. Tampered base model weights must fail when --check-base-weights is enabled
    fs::write(&base_weights_path, b"MUTATED_BASE_WEIGHTS").unwrap();
    let rep_base = verify_overlay_bundle_dir(&bundle_dir, true, Some(&base_dir));
    assert!(!rep_base.valid);
    assert_eq!(rep_base.base_weights_verified, Some(false));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_optional_local_saved_overlay_bundles_audit_cleanly() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let models_dir = repo_root.join("artifacts").join("models");
    let candidates = [
        "Nerune-89M-nobunaga-common-ir",
        "Nerune-GPT2-Small-nobunaga",
        "Nerune-Qwen2.5-0.5B-nobunaga",
        "Nerune-GPT2-Small-blind-hybrid",
        "Nerune-Qwen2.5-0.5B-blind-hybrid",
        "Nerune-GPT2-Small-h10-bridge",
        "Nerune-Qwen2.5-0.5B-h10-bridge",
        "Nerune-Qwen2.5-0.5B-sycophancy-repair",
        "Nerune-Qwen2.5-0.5B-issue1-multiturn-repair",
        "Nerune-Qwen2.5-1.5B-sycophancy-repair",
        "Nerune-Qwen2.5-1.5B-issue1-multiturn-repair",
        "Nerune-SmolLM2-1.7B-sycophancy-repair",
        "Nerune-SmolLM2-1.7B-issue1-multiturn-repair",
        "Nerune-Qwen2.5-Coder-3B-Instruct-pi-overlay",
        "Nerune-Qwen2.5-Coder-7B-Instruct-pi-overlay",
    ];
    for name in candidates {
        let bdir = models_dir.join(name);
        if !bdir.join("overlay_manifest.json").is_file() {
            continue;
        }
        let rep = verify_overlay_bundle_dir(&bdir, false, None);
        assert!(
            rep.valid,
            "Local saved overlay bundle `{name}` failed Rust verify_overlay_bundle_dir: {:?}",
            rep.errors
        );
        assert!(rep.manifest_digest_verified);
        assert!(rep.all_files_sha256_verified);
        assert!(rep.npz_structure_verified);
        assert!(rep.neir_v2_verified);
        assert!(rep.neir_v2_model_digest_bound);
        assert!(rep.s2_contracts_verified);
    }
}
