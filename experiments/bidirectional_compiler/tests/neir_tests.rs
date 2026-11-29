//! Comprehensive integration & regression tests for Nerune IR (NEIR v1, `.neir`),
//! Model Artifact v1 (`.model.json`), hash-bound certificates, multi-file observation bundles,
//! legacy migration, Cerune 4-route cross-checks, and the `nerune-neir` CLI.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use nerune_bidir_exp::hir_to_ir::compile_hir_to_semantic_ir;
use nerune_bidir_exp::ir_to_nn::{SingleLayerReLUBackendConfig, lower_ir_to_relu_mlp};
use nerune_bidir_exp::ir_to_source::{SourceEmissionGranularity, reconstruct_cerune_source};
use nerune_bidir_exp::model::{ExportedPythonModelFixture, ReLUMLP};
use nerune_bidir_exp::neir::{
    ActiveRepresentation, CERUNE_PINNED_REV, ModelArtifactV1, ModelProvenanceV1,
    NERUNE_COMPILER_VERSION, NeirDocument, NeirProvenance, TransformStep, canonicalize_f64,
    migrate_legacy_semantic_ir_json, sha256_hex, sha256_prefixed,
};
use nerune_bidir_exp::neir_bundle::{
    BundleGenerationConfig, CertificateArtifactV1, CounterexampleRecord,
    SemanticDiffArtifactV1, generate_failure_observation_bundle, generate_full_observation_bundle,
    replay_observation_bundle,
};
use nerune_bidir_exp::nerune_lib_bridge::verify_model_on_nerune_library_four_routes;
use nerune_bidir_exp::nn_to_ir::extract_ir_from_relu_mlp;
use nerune_bidir_exp::partial_patch::{PartialStrategy, apply_partial_patch};
use nerune_bidir_exp::verify::{compare_three_way, evaluate_prefrozen_eib, make_eval_grid_2d};

const ORIG_SOURCE: &str = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn model_fn(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.25 + 0.30 * x0;
    acc = acc + 1.50 * relu(x0 - 0.20);
    acc = acc - 1.20 * relu((-x0) - 0.30);
    acc = acc + 1.00 * relu(x1 - 0.15);
    return acc;
}
"#;

const EDITED_SOURCE: &str = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn model_fn(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.25 + 0.30 * x0;
    acc = acc + 3.00 * relu(x0 - 0.20);
    acc = acc - 1.20 * relu((-x0) - 0.30);
    acc = acc + 1.00 * relu(x1 - 0.15);
    return acc;
}
"#;

const DELETED_HINGE_SOURCE: &str = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn model_fn(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.25 + 0.30 * x0;
    acc = acc + 1.50 * relu(x0 - 0.20);
    acc = acc - 1.20 * relu((-x0) - 0.30);
    return acc;
}
"#;

fn make_temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "nerune_neir_test_{label}_{}",
        std::process::id()
    ));
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("clean stale temp dir");
    }
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn build_neir_from_source(src: &str, radius: f64) -> NeirDocument {
    let hir = cerune_lang::compile_to_ir(src).expect("compile_to_ir");
    let ir = compile_hir_to_semantic_ir(&hir, "model_fn", radius).expect("hir_to_ir");
    let digest = sha256_prefixed(src.as_bytes());
    NeirDocument::from_semantic_ir(
        &ir,
        ActiveRepresentation::ExactPlanes,
        NeirProvenance {
            origin_kind: "cerune_hir".to_string(),
            source_digest_sha256: Some(digest.clone()),
            parent_neir_digest_sha256: None,
            model_digest_sha256: None,
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: Some(CERUNE_PINNED_REV.to_string()),
            history: vec![TransformStep {
                step: 0,
                pass: "test_hir_to_neir".to_string(),
                input_digests: vec![digest],
                notes: "test".to_string(),
            }],
        },
        0.0,
        "none",
        Vec::new(),
    )
    .expect("from_semantic_ir")
}

#[test]
fn test_neir_sha256_nist_vectors_and_numeric_hygiene() {
    // Official NIST FIPS-180-4 SHA-256 test vectors
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );

    // Numeric hygiene: reject NaN/±Inf, normalize -0.0 -> +0.0
    assert!(canonicalize_f64(f64::NAN, "nan").is_err());
    assert!(canonicalize_f64(f64::INFINITY, "inf").is_err());
    assert!(canonicalize_f64(f64::NEG_INFINITY, "ninf").is_err());
    let z = canonicalize_f64(-0.0_f64, "neg_zero").expect("normalize -0.0");
    assert_eq!(z, 0.0);
    assert!(!z.is_sign_negative());
}

#[test]
fn test_neir_deterministic_roundtrip_standalone_eval_and_four_route_parity() {
    let neir1 = build_neir_from_source(ORIG_SOURCE, 1.0);
    let neir2 = build_neir_from_source(ORIG_SOURCE, 1.0);
    let text1 = neir1.to_neir_text().expect("print neir1");
    let text2 = neir2.to_neir_text().expect("print neir2");
    assert_eq!(text1, text2, "NEIR serialization must be bit-for-bit deterministic");
    assert_eq!(neir1.content_digest_sha256, neir2.content_digest_sha256);

    // Reload from text & independently verify
    let (reloaded, rep) = NeirDocument::from_neir_text(&text1).expect("reload neir");
    assert!(rep.valid);
    assert!(rep.content_digest_verified);
    assert_eq!(reloaded, neir1);

    // Standalone NEIR -> NN -> Cerune 4-route Library execution parity
    let legacy_ir = reloaded.to_semantic_ir().expect("to_semantic_ir");
    let cfg = SingleLayerReLUBackendConfig {
        max_hidden_units: 16,
        reserved_dead_lanes: 2,
        dead_lane_bias: -50.0,
    };
    let (mlp, _) = lower_ir_to_relu_mlp(&legacy_ir, &cfg).expect("lower");
    let pts = make_eval_grid_2d(9, 1.0);

    let mut max_neir_vs_mlp = 0.0_f64;
    for pt in &pts {
        let y_neir = reloaded.evaluate_one(pt).expect("eval neir");
        let y_mlp = mlp.forward_one(pt);
        max_neir_vs_mlp = max_neir_vs_mlp.max((y_neir - y_mlp).abs());
    }
    assert!(
        max_neir_vs_mlp <= 1.0e-12,
        "Standalone NEIR interpreter vs MLP mismatch: {max_neir_vs_mlp}"
    );

    // Cross-check against Cerune 4 execution routes (IR / MIR / SSA / VM) via Nerune Library!
    let route_pts: Vec<Vec<f64>> = vec![
        vec![-0.8, -0.5],
        vec![0.0, 0.0],
        vec![0.5, 0.6],
        vec![0.9, -0.2],
    ];
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let route_res =
        verify_model_on_nerune_library_four_routes(crate_dir, &mlp, &route_pts, 1.0e-12)
            .expect("4 routes");
    assert!(route_res.routes_byte_identical, "All 4 Cerune routes must agree byte-for-byte");
    assert!(route_res.passed, "Cerune 4-route Nerune Library inference must match Rust NN");

    // Reconstruct Source from NEIR & verify 3-way parity
    let recon_src = reconstruct_cerune_source(&legacy_ir, SourceEmissionGranularity::ExactPlanes);
    let cmp = compare_three_way(&recon_src, "model_fn", &legacy_ir, &mlp, &pts, 1.0e-9)
        .expect("3-way recon");
    assert!(cmp.passed);
}

#[test]
fn test_neir_rejects_corrupted_invalid_overclaimed_and_audit1_violations() {
    let neir = build_neir_from_source(ORIG_SOURCE, 1.0);
    let valid_text = neir.to_neir_text().expect("valid text");

    // 1. Unknown schema / version rejected
    let bad_schema = valid_text.replace("nerune-neir-v1", "nerune-neir-v99");
    assert!(NeirDocument::from_neir_text(&bad_schema).is_err());

    // 2. Unsupported future ir_kind rejected (NEVER silently approximated)
    let bad_kind = valid_text.replace("cpwl_1layer", "cpwl_deep_dag");
    assert!(NeirDocument::from_neir_text(&bad_kind).is_err());

    // 3. Unknown extra field rejected (`deny_unknown_fields`)
    let extra_field = valid_text.replacen('{', "{\n  \"injected_field\": 123,", 1);
    assert!(NeirDocument::from_neir_text(&extra_field).is_err());

    // 4. Tampered numeric payload without digest update rejected
    let tampered = valid_text.replace("0.25", "0.99");
    assert!(NeirDocument::from_neir_text(&tampered).is_err());

    // 5. Tampered guarantee claim: claiming `analytic_exact` with non-zero negligible bound MUST fail
    let mut bad_claim = neir.clone();
    bad_claim.body.negligible_error_upper_bound = 1.0e-4;
    bad_claim.guarantees.claimed_level = "analytic_exact".to_string();
    bad_claim = bad_claim.finalize().expect("finalize");
    let rep = bad_claim.verify();
    assert!(!rep.valid, "Overclaimed analytic_exact must be rejected");
    assert_eq!(rep.effective_guarantee_level, "within_tolerance");

    // 6. Non-unit normal rejected
    let mut bad_normal = neir.clone();
    bad_normal.body.planes[0].normal[0] *= 3.0;
    bad_normal = bad_normal.finalize().expect("finalize");
    assert!(!bad_normal.verify().valid);

    // 7. Non-finite input to standalone interpreter rejected
    assert!(neir.evaluate_one(&[f64::NAN, 0.0]).is_err());
    assert!(neir.evaluate_one(&[f64::INFINITY, 0.0]).is_err());

    // 8. AUDIT-1 regression: naive zero-margin dead unit `w=[1.0, 1e-16, 1e-16], b=-1.0, R=1.0`
    // MUST be downgraded by CertificateArtifactV1 AND tampering `margin_satisfied=true` MUST be rejected!
    let audit1_mlp = ReLUMLP {
        d_in: 3,
        hidden_dim: 1,
        w1: vec![1.0, 1.0e-16, 1.0e-16],
        b1: vec![-1.0],
        w2: vec![1.0],
        b2: 0.0,
    };
    let audit1_model = ModelArtifactV1::from_relu_mlp(
        &audit1_mlp,
        None,
        None,
        ModelProvenanceV1 {
            created_by: "audit1_test".to_string(),
            parent_model_digest_sha256: None,
            neir_digest_sha256: None,
        },
    )
    .expect("model");
    let mut legacy_ir = extract_ir_from_relu_mlp(&audit1_mlp, "audit1_fn", None, 1.0, 1.0e-7);
    assert!(
        legacy_ir.math_dead_indices.is_empty(),
        "Extractor with Theorem T8 f64 margin must NOT certify unit 0 as MathematicallyDead"
    );
    // Simulate a legacy zero-margin IR claiming unit 0 is dead, to verify CertificateArtifactV1 defense-in-depth
    legacy_ir.math_dead_indices = vec![0];
    let audit1_neir = NeirDocument::from_semantic_ir(
        &legacy_ir,
        ActiveRepresentation::ExactPlanes,
        NeirProvenance {
            origin_kind: "relu_mlp_weights".to_string(),
            source_digest_sha256: None,
            parent_neir_digest_sha256: None,
            model_digest_sha256: Some(audit1_model.content_digest_sha256.clone()),
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: None,
            history: Vec::new(),
        },
        0.0,
        "exact_l1_zero_margin",
        Vec::new(),
    )
    .expect("audit1 neir");
    let cert = CertificateArtifactV1::build_for_relu_mlp(&audit1_neir, &audit1_model, None)
        .expect("cert");
    assert_eq!(cert.guarantee_status, "downgraded_insufficient_margin");
    assert!(!cert.dead_unit_certificates[0].margin_satisfied);

    // If an attacker tampers `margin_satisfied = true` and re-signs the cert digest,
    // `verify_against` MUST still catch it by recomputing against the model weights!
    let mut forged_cert = cert.clone();
    forged_cert.dead_unit_certificates[0].margin_satisfied = true;
    forged_cert.content_digest_sha256 = forged_cert.compute_digest().expect("forge digest");
    assert!(
        forged_cert
            .verify_against(&audit1_neir, Some(&audit1_model), None)
            .is_err(),
        "Forged margin_satisfied=true on AUDIT-1 unit MUST be rejected"
    );

    // 9. Certificate-to-target hash mismatch MUST be rejected
    let other_neir = build_neir_from_source(EDITED_SOURCE, 1.0);
    assert!(
        cert.verify_against(&other_neir, Some(&audit1_model), None)
            .is_err(),
        "Applying certificate to mismatched NEIR MUST be rejected"
    );
}

#[test]
fn test_neir_deleted_hinge_partial_patch_and_full_bundle_replay_tamper_detection() {
    // Verify AUDIT-3 deleted-hinge edit via NEIR diff + partial patch + E/I/B contract
    let orig_neir = build_neir_from_source(ORIG_SOURCE, 1.0);
    let del_neir = build_neir_from_source(DELETED_HINGE_SOURCE, 1.0);
    let orig_ir = orig_neir.to_semantic_ir().expect("orig ir");
    let del_ir = del_neir.to_semantic_ir().expect("del ir");
    let cfg = SingleLayerReLUBackendConfig {
        max_hidden_units: 16,
        reserved_dead_lanes: 2,
        dead_lane_bias: -50.0,
    };
    let (orig_mlp, _) = lower_ir_to_relu_mlp(&orig_ir, &cfg).expect("lower");
    let ext_legacy_ir = extract_ir_from_relu_mlp(&orig_mlp, "model_fn", None, 1.0, 1.0e-7);
    let ext_neir = NeirDocument::from_semantic_ir(
        &ext_legacy_ir,
        ActiveRepresentation::ExactPlanes,
        NeirProvenance {
            origin_kind: "relu_mlp_weights".to_string(),
            source_digest_sha256: None,
            parent_neir_digest_sha256: Some(orig_neir.content_digest_sha256.clone()),
            model_digest_sha256: None,
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: None,
            history: Vec::new(),
        },
        0.0,
        "l1_with_f64_margin",
        Vec::new(),
    )
    .expect("ext neir");
    let (_diff_art, raw_diff) =
        SemanticDiffArtifactV1::from_neir_pair(&ext_neir, &del_neir).expect("diff");
    let patched_mlp = apply_partial_patch(
        &orig_mlp,
        &ext_legacy_ir,
        &raw_diff,
        PartialStrategy::DirectBundlePatch,
    )
    .expect("patch deleted hinge");
    let pts = make_eval_grid_2d(15, 1.0);
    let eib = evaluate_prefrozen_eib(
        "ID",
        &orig_mlp,
        &patched_mlp,
        &ext_legacy_ir,
        &del_ir,
        &raw_diff,
        &pts,
        0.04,
        1.0e-6,
    );
    assert!(eib.passed, "Deleted-hinge E/I/B must pass via NEIR diff");
    assert_eq!(eib.mae_i.value, 0.0);

    // Full multi-file observation bundle generation + replay + overwrite refusal + tamper rejection
    let root = make_temp_dir("bundle");
    let bundle_dir = root.join("S1_bundle");
    let bcfg = BundleGenerationConfig {
        bundle_id: "S1_test_bundle".to_string(),
        grid_steps: 11,
        ..Default::default()
    };
    let manifest =
        generate_full_observation_bundle(ORIG_SOURCE, EDITED_SOURCE, &bcfg, &bundle_dir)
            .expect("generate bundle");
    assert_eq!(manifest.outcome, "success");
    assert_eq!(manifest.artifacts.len(), 15);
    assert!(bundle_dir.join("manifest.json").exists());
    assert!(bundle_dir.join("original.ceir").exists());
    assert!(bundle_dir.join("original.neir").exists());
    assert!(bundle_dir.join("extracted.neir").exists());
    assert!(bundle_dir.join("proof_obligations.lean").exists());

    // Refuses to overwrite existing directory (Cerune bundle discipline)
    assert!(
        generate_full_observation_bundle(ORIG_SOURCE, EDITED_SOURCE, &bcfg, &bundle_dir).is_err()
    );

    // Replay from disk passes all SHA-256, certificate bindings, and E/I/B re-execution
    let replay = replay_observation_bundle(&bundle_dir).expect("replay bundle");
    assert_eq!(replay.files_hash_verified, 15);
    assert!(replay.certificate_verified);
    assert_eq!(replay.replayed_eib_id_passed, Some(true));
    assert!(replay.replayed_max_neir_vs_model_diff.unwrap() <= 1.0e-12);

    // Tamper 1 byte in `patched.model.json` -> replay MUST fail!
    let pm_path = bundle_dir.join("patched.model.json");
    let pm_orig = fs::read_to_string(&pm_path).expect("read pm");
    fs::write(&pm_path, format!("{pm_orig} ")).expect("tamper pm");
    assert!(
        replay_observation_bundle(&bundle_dir).is_err(),
        "Tampered bundle artifact MUST fail replay"
    );

    // Failure bundle generation & replay
    let fail_dir = root.join("F3_failure_bundle");
    let nonlinear_src = "fn model_fn(x0: f64, x1: f64) -> f64 { return x0 * x1; }\n";
    let hir = cerune_lang::compile_to_ir(nonlinear_src).expect("hir");
    let diag = compile_hir_to_semantic_ir(&hir, "model_fn", 1.0).unwrap_err();
    let fman = generate_failure_observation_bundle(
        "F3_nonlinear",
        nonlinear_src,
        diag,
        vec![CounterexampleRecord {
            id: "F3-CE".to_string(),
            kind: "ir_representation_limit".to_string(),
            summary: "Bilinear product x0 * x1 is outside 1-layer CPWL NEIR".to_string(),
        }],
        &fail_dir,
    )
    .expect("failure bundle");
    assert_eq!(fman.outcome, "expected_failure");
    let freplay = replay_observation_bundle(&fail_dir).expect("replay failure bundle");
    assert_eq!(freplay.outcome, "expected_failure");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_legacy_migration_preserves_exact_semantics_without_fabrication() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));

    // 1. Migrate legacy `observations_v0/S1_source_to_nn_roundtrip_and_edit.json` -> `.neir`
    let obs_path = manifest_dir.join("observations_v0/S1_source_to_nn_roundtrip_and_edit.json");
    let obs_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&obs_path).expect("read S1")).expect("json");
    let legacy_ir_text = serde_json::to_string(&obs_val["ir_before"]).expect("extract ir_before");
    let legacy_ir: nerune_bidir_exp::semantic_ir::ModelSemanticIR =
        serde_json::from_str(&legacy_ir_text).expect("parse legacy ir");

    let migrated = migrate_legacy_semantic_ir_json(&legacy_ir_text).expect("migrate legacy ir");
    assert!(migrated.verify().valid);
    assert_eq!(migrated.provenance.origin_kind, "migrated_legacy_semantic_ir_v2");
    assert!(
        migrated.provenance.source_digest_sha256.is_none(),
        "Migration must NOT fabricate absent source_digest_sha256"
    );

    let pts = make_eval_grid_2d(21, 1.0);
    for pt in &pts {
        let y_old = legacy_ir.evaluate_one(pt);
        let y_new = migrated.evaluate_one(pt).expect("eval migrated");
        assert!(
            (y_old - y_new).abs() == 0.0,
            "Legacy migration must preserve exact f64 semantics: {y_old} vs {y_new}"
        );
    }

    // 2. Migrate legacy Python fixture `fixtures/python_trained_hinge_2d.json` -> `.model.json`
    let fx_path = manifest_dir.join("fixtures/python_trained_hinge_2d.json");
    let fx: ExportedPythonModelFixture =
        serde_json::from_str(&fs::read_to_string(&fx_path).expect("read fixture"))
            .expect("parse fixture");
    let orig_mlp = fx.clone().into_model();
    let migrated_model = ModelArtifactV1::from_legacy_python_fixture(&fx).expect("migrate fixture");
    let roundtrip_mlp = migrated_model.to_relu_mlp().expect("to_relu_mlp");
    assert_eq!(orig_mlp, roundtrip_mlp);
    assert!(
        migrated_model
            .training_metadata
            .as_ref()
            .unwrap()
            .optimizer
            .is_none(),
        "Migration must NOT fabricate absent optimizer"
    );
}

#[test]
fn test_nerune_neir_cli_end_to_end_workflow() {
    let bin = env!("CARGO_BIN_EXE_nerune-neir");
    let root = make_temp_dir("cli");

    let orig_ceru = root.join("orig.ceru");
    let edited_ceru = root.join("edited.ceru");
    fs::write(&orig_ceru, ORIG_SOURCE).expect("write orig.ceru");
    fs::write(&edited_ceru, EDITED_SOURCE).expect("write edited.ceru");

    let orig_neir = root.join("orig.neir");
    let edited_neir = root.join("edited.neir");
    let model_json = root.join("orig.model.json");
    let ext_neir = root.join("extracted.neir");
    let recon_ceru = root.join("recon.ceru");
    let diff_json = root.join("diff.json");
    let patched_json = root.join("patched.model.json");
    let contract_json = root.join("contract.json");
    let verify_json = root.join("verify.json");
    let bundle_dir = root.join("cli_bundle");

    let run_cli = |args: &[&str]| {
        let out = Command::new(bin).args(args).output().expect("spawn cli");
        assert!(
            out.status.success(),
            "CLI failed for {args:?}\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).to_string()
    };

    run_cli(&[
        "from-source",
        "--input",
        orig_ceru.to_str().unwrap(),
        "--fn",
        "model_fn",
        "--out",
        orig_neir.to_str().unwrap(),
    ]);
    run_cli(&[
        "from-source",
        "--input",
        edited_ceru.to_str().unwrap(),
        "--fn",
        "model_fn",
        "--out",
        edited_neir.to_str().unwrap(),
    ]);
    let inspect_out = run_cli(&["inspect", orig_neir.to_str().unwrap()]);
    assert!(inspect_out.contains("nerune-neir-v1"));

    let eval_out = run_cli(&["eval", orig_neir.to_str().unwrap(), "--point", "0.5,0.6"]);
    let y: f64 = eval_out.trim().parse().expect("parse eval float");
    // 0.25 + 0.30*0.5 + 1.50*(0.5-0.2) - 1.20*0 + 1.00*(0.6-0.15) = 0.25 + 0.15 + 0.45 + 0.45 = 1.30
    assert!((y - 1.30).abs() <= 1.0e-12, "Unexpected CLI eval output: {y}");

    run_cli(&["verify", orig_neir.to_str().unwrap()]);
    run_cli(&[
        "to-model",
        orig_neir.to_str().unwrap(),
        "--out",
        model_json.to_str().unwrap(),
    ]);
    run_cli(&[
        "extract",
        "--model",
        model_json.to_str().unwrap(),
        "--fn",
        "model_fn",
        "--out",
        ext_neir.to_str().unwrap(),
    ]);
    run_cli(&[
        "to-source",
        ext_neir.to_str().unwrap(),
        "--out",
        recon_ceru.to_str().unwrap(),
    ]);
    run_cli(&[
        "diff",
        "--orig",
        ext_neir.to_str().unwrap(),
        "--edited",
        edited_neir.to_str().unwrap(),
        "--out",
        diff_json.to_str().unwrap(),
    ]);
    run_cli(&[
        "patch",
        "--model",
        model_json.to_str().unwrap(),
        "--orig-neir",
        ext_neir.to_str().unwrap(),
        "--edited-neir",
        edited_neir.to_str().unwrap(),
        "--strategy",
        "direct",
        "--out-model",
        patched_json.to_str().unwrap(),
        "--out-contract",
        contract_json.to_str().unwrap(),
        "--out-verify",
        verify_json.to_str().unwrap(),
    ]);
    run_cli(&[
        "bundle",
        "--source",
        orig_ceru.to_str().unwrap(),
        "--edited",
        edited_ceru.to_str().unwrap(),
        "--fn",
        "model_fn",
        "--out-dir",
        bundle_dir.to_str().unwrap(),
        "--bundle-id",
        "cli_e2e_bundle",
    ]);
    let replay_out = run_cli(&["replay", bundle_dir.to_str().unwrap()]);
    assert!(replay_out.contains("\"certificate_verified\": true"));

    // Verify certificate mismatch via CLI returns non-zero exit code!
    let bad_verify = Command::new(bin)
        .args([
            "verify",
            edited_neir.to_str().unwrap(),
            "--certificate",
            bundle_dir.join("certificate.json").to_str().unwrap(),
        ])
        .output()
        .expect("spawn bad verify");
    assert!(
        !bad_verify.status.success(),
        "CLI verify MUST reject certificate applied to wrong NEIR"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_audit_regressions_t8_margin_mixed_sign_cancel_and_verifier_strictness() {
    use nerune_bidir_exp::ir_to_source::{SourceEmissionGranularity, reconstruct_cerune_source};
    use nerune_bidir_exp::model::ReLUMLP;
    use nerune_bidir_exp::nn_to_ir::extract_ir_from_relu_mlp;
    use nerune_bidir_exp::partial_patch::{
        BundleDiffOp, PartialStrategy, SemanticIrDiff, apply_partial_patch,
    };

    // 1. AUDIT-1: zero-margin unit (R * ||w||_1 + b == 0.0) MUST NOT be certified MathematicallyDead
    let zero_margin_mlp = ReLUMLP {
        d_in: 2,
        hidden_dim: 2,
        w1: vec![1.0, 0.0, 1.0, 0.0],
        b1: vec![-1.0, -50.0], // unit 0 has max_pre = 1*1 - 1 = 0.0 (unsafe in f64); unit 1 is safely dead
        w2: vec![1.0, 0.0],
        b2: 0.0,
    };
    let extracted_zm = extract_ir_from_relu_mlp(&zero_margin_mlp, "zm", None, 1.0, 0.0);
    assert!(
        !extracted_zm.math_dead_indices.contains(&0),
        "Unit 0 with zero f64 margin must NOT be certified MathematicallyDead"
    );
    assert!(
        extracted_zm.math_dead_indices.contains(&1),
        "Unit 1 with b=-50.0 must be certified MathematicallyDead"
    );

    // Fabricating unit 0 into math_dead_indices MUST be rejected by CertifiedDeadAlloc
    let mut forged_ir = extracted_zm.clone();
    forged_ir.math_dead_indices = vec![0];
    let dummy_diff = SemanticIrDiff {
        delta_global_b: 0.0,
        delta_global_a: vec![0.0, 0.0],
        ops: vec![BundleDiffOp::AddNewHinge {
            normal: vec![1.0, 0.0],
            offset: 0.0,
            slope: 1.0,
        }],
    };
    let alloc_err = apply_partial_patch(
        &zero_margin_mlp,
        &forged_ir,
        &dummy_diff,
        PartialStrategy::CertifiedDeadAlloc,
    )
    .expect_err("CertifiedDeadAlloc must reject zero-margin dead unit (AUDIT-1)");
    assert!(
        alloc_err.message.contains("AUDIT-1"),
        "Unexpected error: {}",
        alloc_err.message
    );

    // 2. Mixed-sign bundle full cancellation MUST zero all member w2 weights cleanly
    let mixed_mlp = ReLUMLP {
        d_in: 2,
        hidden_dim: 2,
        // Slightly different offsets within bundle merge tolerance (0.10) and opposite-sign slopes
        w1: vec![1.0, 0.0, 1.0, 0.0],
        b1: vec![-0.20, -0.22],
        w2: vec![2.0, -1.0],
        b2: 0.5,
    };
    let mixed_ir = extract_ir_from_relu_mlp(&mixed_mlp, "mixed", None, 1.0, 0.0);
    assert_eq!(mixed_ir.bundles.len(), 1, "Expected 2 nearby planes to merge into 1 bundle");
    let cancel_diff = SemanticIrDiff {
        delta_global_b: 0.0,
        delta_global_a: vec![0.0, 0.0],
        ops: vec![BundleDiffOp::ScaleSlope {
            orig_bundle_id: mixed_ir.bundles[0].bundle_id.clone(),
            normal: mixed_ir.bundles[0].normal.clone(),
            offset: mixed_ir.bundles[0].offset,
            delta_slope: -mixed_ir.bundles[0].total_output_slope,
        }],
    };
    let canceled = apply_partial_patch(
        &mixed_mlp,
        &mixed_ir,
        &cancel_diff,
        PartialStrategy::DirectBundlePatch,
    )
    .expect("direct cancel");
    assert_eq!(canceled.w2, vec![0.0, 0.0], "Full cancellation must zero every member's w2");

    // 3. ir_to_source emits bias_first_left_fold order
    let src = reconstruct_cerune_source(&mixed_ir, SourceEmissionGranularity::ExactPlanes);
    assert!(
        src.contains("relu((-0.2) + x0)") || src.contains("relu((-0.22) + x0)"),
        "Expected bias-first affine expression in reconstructed source:\n{src}"
    );

    // 4. NEIR verifier rejects unknown enum values and -0.0 in plane/bundle fields
    let mut doc = build_neir_from_source(ORIG_SOURCE, 1.0);
    doc.guarantees.claimed_level = "invented_level".to_string();
    assert!(!doc.verify().valid, "Must reject unknown claimed_level");

    let mut doc2 = build_neir_from_source(ORIG_SOURCE, 1.0);
    doc2.semantics.real_vs_float = "magic_real".to_string();
    assert!(!doc2.verify().valid, "Must reject unknown real_vs_float");

    let mut doc3 = build_neir_from_source(ORIG_SOURCE, 1.0);
    doc3.body.planes[0].output_slope = -0.0;
    assert!(!doc3.verify().valid, "Must reject -0.0 in plane output_slope");
}
