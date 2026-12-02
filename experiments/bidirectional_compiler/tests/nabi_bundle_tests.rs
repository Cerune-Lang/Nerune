use std::fs;
use std::path::PathBuf;

use nerune_bidir_exp::nabi_bundle::{
    ChatModelConfigV1, LinkedPipelineMetaV1, NabiLatchHeadMetaV1, SKILL_MANIFEST_SCHEMA_V1,
    SkillManifestMetaV1, TINY_CHAT_BUNDLE_SCHEMA_V1, TinyChatBundleManifestV1,
    verify_tiny_chat_bundle_dir,
};
use nerune_bidir_exp::neir::sha256_prefixed;
use nerune_bidir_exp::tokenizer::NeruneTokenizer;

fn make_temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "nerune_nabi_bundle_test_{name}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_bundle(dir: &PathBuf, manifest: &TinyChatBundleManifestV1, tok_json: &str, w: &[u8]) {
    fs::write(dir.join("tokenizer.ntok.json"), tok_json.as_bytes()).expect("write tokenizer");
    fs::write(dir.join("model_weights.npz"), w).expect("write weights");
    let raw = serde_json::to_string_pretty(manifest).expect("serialize manifest");
    fs::write(dir.join("manifest.json"), raw).expect("write manifest");
}

#[test]
fn test_verify_recency_srlatch_and_sharded_100skill_bundles() {
    let tok = NeruneTokenizer::byte_tokenizer();
    let (tok_json, tok_digest) = tok.to_canonical_json_and_digest();
    let weights_bytes = b"dummy-npz-payload-recency-srlatch";

    // 1. 5-Stage Recency BOS-Clock SR-Latch (layer_n_heads: [12*8, 13, 13, 13, 12])
    let rec_dir = make_temp_dir("recency");
    let rec_manifest = TinyChatBundleManifestV1 {
        schema: TINY_CHAT_BUNDLE_SCHEMA_V1.to_string(),
        model_config: ChatModelConfigV1 {
            vocab_size: tok.vocab_size,
            seq_len: 512,
            d_model: 768,
            n_heads: 12,
            d_ff: 3392,
            n_layers: 12,
            eps: 1e-5,
            tie_weights: true,
            reserved_dead_ffn_idx: Some(3071),
            storage_dtype: Some("float32".to_string()),
            layer_d_ff: Some(vec![
                3072, 3072, 3072, 3072, 3072, 3072, 3136, 3136, 3136, 3136, 3072, 3392,
            ]),
            layer_n_heads: Some(vec![12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 12]),
        },
        tokenizer_digest_sha256: tok_digest.clone(),
        weights_sha256: sha256_prefixed(weights_bytes),
        skill_manifest_meta: Some(SkillManifestMetaV1 {
            schema: SKILL_MANIFEST_SCHEMA_V1.to_string(),
            name: Some("nobunaga-89m-nabi-recency-srlatch-pack".to_string()),
            manifest_version: Some("5.0.0".to_string()),
            manifest_sha256: None,
            skills_count: Some(5),
            nabi_latch_heads: vec![NabiLatchHeadMetaV1 {
                mode: Some("recency_sr_latch_multiturn".to_string()),
                src_layer: 7,
                watch_layer: Some(8),
                watch_head_idx: Some(12),
                clock_layer: Some(9),
                clock_head_idx: Some(12),
                latch_layer: 10,
                dst_layer: 11,
                head_idx: 12,
                head_indices: Some(vec![12]),
                n_latch_heads: Some(1),
                num_payload_slots: 5,
                reset_lanes: Some(vec![3072, 3073]),
                active_gate_lanes: Some(vec![3074, 3075]),
                clock_cancel_lanes: Some(vec![3072, 3073]),
            }],
        }),
        linked_pipelines: vec![LinkedPipelineMetaV1 {
            symbol: "pipe::nobunaga_bio".to_string(),
            detector_layer: 7,
            multiturn_detector_layer: Some(6),
            multiturn_detector_lanes: vec![3072, 3073],
            generator_layer: 11,
            persistent_latch: true,
            latch_layer: Some(10),
            latch_head_idx: Some(12),
            latch_slot: Some(0),
            detector_lanes: vec![3072, 3073],
            generator_lanes: vec![3071, 3072],
        }],
    };
    write_bundle(&rec_dir, &rec_manifest, &tok_json, weights_bytes);
    let rep = verify_tiny_chat_bundle_dir(&rec_dir).expect("valid recency bundle");
    assert!(rep.sha256_verified);
    assert_eq!(rep.d_head, 64);
    assert_eq!(rep.extra_nabi_heads_total, 3);
    assert_eq!(rep.nabi_latch_modes, vec!["recency_sr_latch_multiturn"]);
    assert_eq!(rep.allocated_control_lanes, 6);
    assert_eq!(rep.allocated_detector_lanes, 4);
    let _ = fs::remove_dir_all(&rec_dir);

    // 2. 100-Skill Multi-Head Sharded SR-Latch (ceil(100 / 64) == 2 Latch Heads on L10!)
    let sh_dir = make_temp_dir("sharded100");
    let sh_manifest = TinyChatBundleManifestV1 {
        schema: TINY_CHAT_BUNDLE_SCHEMA_V1.to_string(),
        model_config: ChatModelConfigV1 {
            vocab_size: tok.vocab_size,
            seq_len: 512,
            d_model: 768,
            n_heads: 12,
            d_ff: 4288,
            n_layers: 12,
            eps: 1e-5,
            tie_weights: true,
            reserved_dead_ffn_idx: Some(3071),
            storage_dtype: Some("float32".to_string()),
            layer_d_ff: Some(vec![
                3072, 3072, 3072, 3072, 3072, 3072, 3072, 3072, 3328, 3136, 3072, 4288,
            ]),
            layer_n_heads: Some(vec![12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 14, 12]),
        },
        tokenizer_digest_sha256: tok_digest.clone(),
        weights_sha256: sha256_prefixed(weights_bytes),
        skill_manifest_meta: Some(SkillManifestMetaV1 {
            schema: SKILL_MANIFEST_SCHEMA_V1.to_string(),
            name: Some("nobunaga-89m-srlatch-scale-100".to_string()),
            manifest_version: Some("4.0.0".to_string()),
            manifest_sha256: None,
            skills_count: Some(100),
            nabi_latch_heads: vec![NabiLatchHeadMetaV1 {
                mode: Some("sr_latch_multiturn".to_string()),
                src_layer: 8,
                watch_layer: Some(9),
                watch_head_idx: Some(12),
                clock_layer: None,
                clock_head_idx: None,
                latch_layer: 10,
                dst_layer: 11,
                head_idx: 12,
                head_indices: Some(vec![12, 13]),
                n_latch_heads: Some(2),
                num_payload_slots: 100,
                reset_lanes: Some(vec![3072, 3073]),
                active_gate_lanes: None,
                clock_cancel_lanes: None,
            }],
        }),
        linked_pipelines: Vec::new(),
    };
    write_bundle(&sh_dir, &sh_manifest, &tok_json, weights_bytes);
    let sh_rep = verify_tiny_chat_bundle_dir(&sh_dir).expect("valid 100-skill sharded bundle");
    assert_eq!(sh_rep.extra_nabi_heads_total, 3);
    assert_eq!(sh_rep.effective_layer_n_heads[10], 14);
    let _ = fs::remove_dir_all(&sh_dir);
}

#[test]
fn test_fail_closed_rejects_tampering_and_invalid_nabi_bounds() {
    let tok = NeruneTokenizer::byte_tokenizer();
    let (tok_json, tok_digest) = tok.to_canonical_json_and_digest();
    let weights_bytes = b"weights-v1";
    let base = TinyChatBundleManifestV1 {
        schema: TINY_CHAT_BUNDLE_SCHEMA_V1.to_string(),
        model_config: ChatModelConfigV1 {
            vocab_size: tok.vocab_size,
            seq_len: 64,
            d_model: 24,
            n_heads: 3,
            d_ff: 48,
            n_layers: 5,
            eps: 1e-5,
            tie_weights: false,
            reserved_dead_ffn_idx: Some(31),
            storage_dtype: Some("float64".to_string()),
            layer_d_ff: Some(vec![32, 48, 48, 32, 48]),
            layer_n_heads: Some(vec![3, 4, 4, 4, 3]),
        },
        tokenizer_digest_sha256: tok_digest,
        weights_sha256: sha256_prefixed(weights_bytes),
        skill_manifest_meta: Some(SkillManifestMetaV1 {
            schema: SKILL_MANIFEST_SCHEMA_V1.to_string(),
            name: Some("tiny".to_string()),
            manifest_version: Some("5.0.0".to_string()),
            manifest_sha256: None,
            skills_count: Some(2),
            nabi_latch_heads: vec![NabiLatchHeadMetaV1 {
                mode: Some("recency_sr_latch_multiturn".to_string()),
                src_layer: 0,
                watch_layer: Some(1),
                watch_head_idx: Some(3),
                clock_layer: Some(2),
                clock_head_idx: Some(3),
                latch_layer: 3,
                dst_layer: 4,
                head_idx: 3,
                head_indices: Some(vec![3]),
                n_latch_heads: Some(1),
                num_payload_slots: 2,
                reset_lanes: Some(vec![32, 33]),
                active_gate_lanes: Some(vec![34, 35]),
                clock_cancel_lanes: Some(vec![32, 33]),
            }],
        }),
        linked_pipelines: Vec::new(),
    };

    // 1. Tampered weights must fail closed
    let d_tamper = make_temp_dir("tamper");
    write_bundle(&d_tamper, &base, &tok_json, b"TAMPERED-WEIGHTS");
    let err = verify_tiny_chat_bundle_dir(&d_tamper).unwrap_err();
    assert!(err.contains("Weights SHA-256 mismatch"), "got: {err}");
    let _ = fs::remove_dir_all(&d_tamper);

    // 2. Out-of-bounds head_idx must fail closed
    let mut bad_head = base.clone();
    bad_head.skill_manifest_meta.as_mut().unwrap().nabi_latch_heads[0].head_indices = Some(vec![4]);
    let err = bad_head.validate_nabi_invariants().unwrap_err();
    assert!(err.contains("head_index 4"), "got: {err}");

    // 3. Wrong shard count for 9 skills on d_head=8 must fail closed (requires ceil(9/8)=2)
    let mut bad_shard = base.clone();
    bad_shard.skill_manifest_meta.as_mut().unwrap().nabi_latch_heads[0].num_payload_slots = 9;
    let err = bad_shard.validate_nabi_invariants().unwrap_err();
    assert!(err.contains("n_latch_heads (1) != ceil(9/8) (2)"), "got: {err}");

    // 4. Out-of-bounds clock_cancel_lanes must fail closed
    let mut bad_lane = base.clone();
    bad_lane.skill_manifest_meta.as_mut().unwrap().nabi_latch_heads[0].clock_cancel_lanes = Some(vec![48]);
    let err = bad_lane.validate_nabi_invariants().unwrap_err();
    assert!(err.contains("clock_cancel_lane 48"), "got: {err}");
}
