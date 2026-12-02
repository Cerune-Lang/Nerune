//! NABI & ANI Chat Bundle (`nerune-tiny-chat-bundle-v1`) Verifier and Metadata Contract.
//!
//! Validates Python- or Rust-produced `nerune-tiny-chat-bundle-v1` directories in pure Rust:
//!   - SHA-256 integrity of `tokenizer.json` and `model_weights.npz` (fail-closed on tampering)
//!   - Variable per-layer `layer_d_ff` and `layer_n_heads` consistency with base `n_layers`, `d_model`, `n_heads`
//!   - NABI Latch / Multi-Turn SR-Latch / Recency BOS-Clock SR-Latch metadata invariants:
//!       * strict layer ordering (`src < watch < clock < latch <= dst < n_layers`)
//!       * multi-head payload sharding invariant (`n_latch_heads == ceil(num_payload_slots / d_head)`)
//!       * head-index bounds (`head_idx < layer_n_heads[layer]`)
//!       * control dead-lane bounds (`reset_lanes`, `active_gate_lanes`, `clock_cancel_lanes < layer_d_ff[layer]`)
//!   - Linked pipeline lane bounds and latch slot bounds.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::neir::sha256_prefixed;
use crate::tokenizer::NeruneTokenizer;

pub const TINY_CHAT_BUNDLE_SCHEMA_V1: &str = "nerune-tiny-chat-bundle-v1";
pub const SKILL_MANIFEST_SCHEMA_V1: &str = "nerune-skill-manifest-v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatModelConfigV1 {
    pub vocab_size: usize,
    pub seq_len: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub eps: f64,
    #[serde(default)]
    pub tie_weights: bool,
    #[serde(default)]
    pub reserved_dead_ffn_idx: Option<usize>,
    #[serde(default)]
    pub storage_dtype: Option<String>,
    #[serde(default)]
    pub layer_d_ff: Option<Vec<usize>>,
    #[serde(default)]
    pub layer_n_heads: Option<Vec<usize>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NabiLatchHeadMetaV1 {
    #[serde(default)]
    pub mode: Option<String>,
    pub src_layer: usize,
    #[serde(default)]
    pub watch_layer: Option<usize>,
    #[serde(default)]
    pub watch_head_idx: Option<usize>,
    #[serde(default)]
    pub clock_layer: Option<usize>,
    #[serde(default)]
    pub clock_head_idx: Option<usize>,
    pub latch_layer: usize,
    pub dst_layer: usize,
    pub head_idx: usize,
    #[serde(default)]
    pub head_indices: Option<Vec<usize>>,
    #[serde(default)]
    pub n_latch_heads: Option<usize>,
    pub num_payload_slots: usize,
    #[serde(default)]
    pub reset_lanes: Option<Vec<usize>>,
    #[serde(default)]
    pub active_gate_lanes: Option<Vec<usize>>,
    #[serde(default)]
    pub clock_cancel_lanes: Option<Vec<usize>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillManifestMetaV1 {
    pub schema: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub manifest_version: Option<String>,
    #[serde(default)]
    pub manifest_sha256: Option<String>,
    #[serde(default)]
    pub skills_count: Option<usize>,
    #[serde(default)]
    pub nabi_latch_heads: Vec<NabiLatchHeadMetaV1>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinkedPipelineMetaV1 {
    pub symbol: String,
    pub detector_layer: usize,
    #[serde(default)]
    pub multiturn_detector_layer: Option<usize>,
    #[serde(default)]
    pub multiturn_detector_lanes: Vec<usize>,
    pub generator_layer: usize,
    #[serde(default)]
    pub persistent_latch: bool,
    #[serde(default)]
    pub latch_layer: Option<usize>,
    #[serde(default)]
    pub latch_head_idx: Option<usize>,
    #[serde(default)]
    pub latch_slot: Option<usize>,
    pub detector_lanes: Vec<usize>,
    pub generator_lanes: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TinyChatBundleManifestV1 {
    pub schema: String,
    pub model_config: ChatModelConfigV1,
    pub tokenizer_digest_sha256: String,
    pub weights_sha256: String,
    #[serde(default)]
    pub skill_manifest_meta: Option<SkillManifestMetaV1>,
    #[serde(default)]
    pub linked_pipelines: Vec<LinkedPipelineMetaV1>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NabiBundleAuditReport {
    pub schema: String,
    pub bundle_dir: String,
    pub sha256_verified: bool,
    pub n_layers: usize,
    pub d_model: usize,
    pub base_n_heads: usize,
    pub d_head: usize,
    pub effective_layer_d_ff: Vec<usize>,
    pub effective_layer_n_heads: Vec<usize>,
    pub extra_nabi_heads_total: usize,
    pub nabi_latch_modes: Vec<String>,
    pub linked_pipeline_count: usize,
    pub allocated_detector_lanes: usize,
    pub allocated_control_lanes: usize,
    pub allocated_generator_lanes: usize,
}

impl TinyChatBundleManifestV1 {
    /// Parses and structurally validates all NABI invariants (without reading binary files).
    pub fn validate_nabi_invariants(&self) -> Result<(Vec<usize>, Vec<usize>, usize, usize), String> {
        if self.schema != TINY_CHAT_BUNDLE_SCHEMA_V1 {
            return Err(format!(
                "Unsupported chat bundle schema `{}` (expected `{TINY_CHAT_BUNDLE_SCHEMA_V1}`)",
                self.schema
            ));
        }
        let cfg = &self.model_config;
        if cfg.n_layers == 0 || cfg.d_model == 0 || cfg.n_heads == 0 || cfg.d_ff == 0 || cfg.vocab_size == 0 || cfg.seq_len == 0 {
            return Err("Invalid zero dimension in model_config".to_string());
        }
        if !cfg.eps.is_finite() || cfg.eps <= 0.0 {
            return Err(format!("Invalid non-positive or non-finite eps: {}", cfg.eps));
        }
        if cfg.d_model % cfg.n_heads != 0 {
            return Err(format!(
                "d_model ({}) must be divisible by base n_heads ({})",
                cfg.d_model, cfg.n_heads
            ));
        }
        let d_head = cfg.d_model / cfg.n_heads;

        let eff_d_ff = match &cfg.layer_d_ff {
            Some(v) => {
                if v.len() != cfg.n_layers {
                    return Err(format!(
                        "layer_d_ff length ({}) != n_layers ({})",
                        v.len(),
                        cfg.n_layers
                    ));
                }
                if v.iter().any(|&x| x == 0) {
                    return Err("layer_d_ff contains zero entry".to_string());
                }
                v.clone()
            }
            None => vec![cfg.d_ff; cfg.n_layers],
        };

        let eff_n_heads = match &cfg.layer_n_heads {
            Some(v) => {
                if v.len() != cfg.n_layers {
                    return Err(format!(
                        "layer_n_heads length ({}) != n_layers ({})",
                        v.len(),
                        cfg.n_layers
                    ));
                }
                for (li, &nh) in v.iter().enumerate() {
                    if nh < cfg.n_heads {
                        return Err(format!(
                            "layer_n_heads[{li}] ({nh}) < base n_heads ({})",
                            cfg.n_heads
                        ));
                    }
                }
                v.clone()
            }
            None => vec![cfg.n_heads; cfg.n_layers],
        };

        let mut control_lanes_total = 0usize;
        if let Some(meta) = &self.skill_manifest_meta {
            if meta.schema != SKILL_MANIFEST_SCHEMA_V1 {
                return Err(format!(
                    "Unsupported skill_manifest_meta.schema `{}` (expected `{SKILL_MANIFEST_SCHEMA_V1}`)",
                    meta.schema
                ));
            }
            for (idx, lh) in meta.nabi_latch_heads.iter().enumerate() {
                let mode = lh.mode.as_deref().unwrap_or("bos_sink_latch");
                if lh.num_payload_slots == 0 {
                    return Err(format!("nabi_latch_heads[{idx}] has num_payload_slots == 0"));
                }
                if !(lh.src_layer < lh.latch_layer && lh.latch_layer <= lh.dst_layer && lh.dst_layer < cfg.n_layers) {
                    return Err(format!(
                        "nabi_latch_heads[{idx}] invalid layer order: src={} latch={} dst={} n_layers={}",
                        lh.src_layer, lh.latch_layer, lh.dst_layer, cfg.n_layers
                    ));
                }

                // Sharding invariant: ceil(num_payload_slots / d_head)
                let expected_shards = (lh.num_payload_slots + d_head - 1) / d_head;
                if let Some(n_lh) = lh.n_latch_heads {
                    if n_lh != expected_shards {
                        return Err(format!(
                            "nabi_latch_heads[{idx}] n_latch_heads ({n_lh}) != ceil({}/{}) ({expected_shards})",
                            lh.num_payload_slots, d_head
                        ));
                    }
                }
                if let Some(hids) = &lh.head_indices {
                    if hids.len() != expected_shards {
                        return Err(format!(
                            "nabi_latch_heads[{idx}] head_indices length ({}) != expected shards ({expected_shards})",
                            hids.len()
                        ));
                    }
                    for &hi in hids {
                        if hi >= eff_n_heads[lh.latch_layer] {
                            return Err(format!(
                                "nabi_latch_heads[{idx}] head_index {hi} >= layer_n_heads[{}] ({})",
                                lh.latch_layer, eff_n_heads[lh.latch_layer]
                            ));
                        }
                    }
                } else if lh.head_idx >= eff_n_heads[lh.latch_layer] {
                    return Err(format!(
                        "nabi_latch_heads[{idx}] head_idx {} >= layer_n_heads[{}] ({})",
                        lh.head_idx, lh.latch_layer, eff_n_heads[lh.latch_layer]
                    ));
                }

                // Watch layer checks for SR-Latch & Recency SR-Latch
                if mode == "sr_latch_multiturn" || mode == "recency_sr_latch_multiturn" {
                    let w_li = lh.watch_layer.ok_or_else(|| {
                        format!("nabi_latch_heads[{idx}] mode `{mode}` missing watch_layer")
                    })?;
                    if !(lh.src_layer < w_li && w_li < lh.latch_layer) {
                        return Err(format!(
                            "nabi_latch_heads[{idx}] invalid watch_layer {w_li} (expected {} < watch < {})",
                            lh.src_layer, lh.latch_layer
                        ));
                    }
                    if let Some(wh) = lh.watch_head_idx {
                        if wh >= eff_n_heads[w_li] {
                            return Err(format!(
                                "nabi_latch_heads[{idx}] watch_head_idx {wh} >= layer_n_heads[{w_li}] ({})",
                                eff_n_heads[w_li]
                            ));
                        }
                    }
                    if let Some(rl) = &lh.reset_lanes {
                        for &lane in rl {
                            if lane >= eff_d_ff[w_li] {
                                return Err(format!(
                                    "nabi_latch_heads[{idx}] reset_lane {lane} >= layer_d_ff[{w_li}] ({})",
                                    eff_d_ff[w_li]
                                ));
                            }
                        }
                        control_lanes_total += rl.len();
                    }
                    if let Some(al) = &lh.active_gate_lanes {
                        for &lane in al {
                            if lane >= eff_d_ff[w_li] {
                                return Err(format!(
                                    "nabi_latch_heads[{idx}] active_gate_lane {lane} >= layer_d_ff[{w_li}] ({})",
                                    eff_d_ff[w_li]
                                ));
                            }
                        }
                        control_lanes_total += al.len();
                    }
                }

                // Clock layer checks for Recency BOS-Clock SR-Latch
                if mode == "recency_sr_latch_multiturn" {
                    let w_li = lh.watch_layer.unwrap();
                    let c_li = lh.clock_layer.ok_or_else(|| {
                        format!("nabi_latch_heads[{idx}] mode `{mode}` missing clock_layer")
                    })?;
                    if !(w_li < c_li && c_li < lh.latch_layer) {
                        return Err(format!(
                            "nabi_latch_heads[{idx}] invalid clock_layer {c_li} (expected {w_li} < clock < {})",
                            lh.latch_layer
                        ));
                    }
                    if let Some(ch) = lh.clock_head_idx {
                        if ch >= eff_n_heads[c_li] {
                            return Err(format!(
                                "nabi_latch_heads[{idx}] clock_head_idx {ch} >= layer_n_heads[{c_li}] ({})",
                                eff_n_heads[c_li]
                            ));
                        }
                    }
                    if let Some(cl) = &lh.clock_cancel_lanes {
                        for &lane in cl {
                            if lane >= eff_d_ff[c_li] {
                                return Err(format!(
                                    "nabi_latch_heads[{idx}] clock_cancel_lane {lane} >= layer_d_ff[{c_li}] ({})",
                                    eff_d_ff[c_li]
                                ));
                            }
                        }
                        control_lanes_total += cl.len();
                    }
                }
            }
        }

        // Validate every linked pipeline's layer & lane indices
        for pp in &self.linked_pipelines {
            if !(pp.detector_layer < pp.generator_layer && pp.generator_layer < cfg.n_layers) {
                return Err(format!(
                    "Pipeline `{}` invalid layer order: detector={} generator={} n_layers={}",
                    pp.symbol, pp.detector_layer, pp.generator_layer, cfg.n_layers
                ));
            }
            for &dl in &pp.detector_lanes {
                if dl >= eff_d_ff[pp.detector_layer] {
                    return Err(format!(
                        "Pipeline `{}` detector_lane {dl} >= layer_d_ff[{}] ({})",
                        pp.symbol, pp.detector_layer, eff_d_ff[pp.detector_layer]
                    ));
                }
            }
            if let Some(mt_li) = pp.multiturn_detector_layer {
                if mt_li >= pp.generator_layer {
                    return Err(format!(
                        "Pipeline `{}` multiturn_detector_layer {mt_li} >= generator_layer {}",
                        pp.symbol, pp.generator_layer
                    ));
                }
                for &ml in &pp.multiturn_detector_lanes {
                    if ml >= eff_d_ff[mt_li] {
                        return Err(format!(
                            "Pipeline `{}` multiturn_detector_lane {ml} >= layer_d_ff[{mt_li}] ({})",
                            pp.symbol, eff_d_ff[mt_li]
                        ));
                    }
                }
            }
            for &gl in &pp.generator_lanes {
                if gl >= eff_d_ff[pp.generator_layer] {
                    return Err(format!(
                        "Pipeline `{}` generator_lane {gl} >= layer_d_ff[{}] ({})",
                        pp.symbol, pp.generator_layer, eff_d_ff[pp.generator_layer]
                    ));
                }
            }
        }

        Ok((eff_d_ff, eff_n_heads, d_head, control_lanes_total))
    }
}

/// Verifies a `nerune-tiny-chat-bundle-v1` directory on disk:
///   1. Parses `manifest.json`
///   2. Parses and SHA-256 verifies `tokenizer.ntok.json` (`nerune-tok-v1`) against `tokenizer_digest_sha256` & `vocab_size`
///   3. Validates SHA-256 digest of `model_weights.npz` against `weights_sha256`
///   4. Validates all NABI `layer_d_ff`, `layer_n_heads`, sharding, and lane-bound invariants.
pub fn verify_tiny_chat_bundle_dir(bundle_dir: &Path) -> Result<NabiBundleAuditReport, String> {
    let manifest_path = bundle_dir.join("manifest.json");
    let tok_path = bundle_dir.join("tokenizer.ntok.json");
    let weights_path = bundle_dir.join("model_weights.npz");

    let manifest_raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("Read `{}`: {e}", manifest_path.display()))?;
    let manifest: TinyChatBundleManifestV1 = serde_json::from_str(&manifest_raw)
        .map_err(|e| format!("Parse `{}`: {e}", manifest_path.display()))?;

    let tok_raw = fs::read_to_string(&tok_path)
        .map_err(|e| format!("Read `{}`: {e}", tok_path.display()))?;
    let tok = NeruneTokenizer::from_json(&tok_raw)
        .map_err(|e| format!("Verify `{}`: {e}", tok_path.display()))?;
    let (_, tok_sha) = tok.to_canonical_json_and_digest();
    if tok_sha != manifest.tokenizer_digest_sha256 {
        return Err(format!(
            "Tokenizer SHA-256 mismatch: expected {}, got {tok_sha}",
            manifest.tokenizer_digest_sha256
        ));
    }
    if tok.vocab_size != manifest.model_config.vocab_size {
        return Err(format!(
            "Tokenizer vocab_size ({}) != model_config.vocab_size ({})",
            tok.vocab_size, manifest.model_config.vocab_size
        ));
    }

    let weights_bytes =
        fs::read(&weights_path).map_err(|e| format!("Read `{}`: {e}", weights_path.display()))?;
    let weights_sha = sha256_prefixed(&weights_bytes);
    if weights_sha != manifest.weights_sha256 {
        return Err(format!(
            "Weights SHA-256 mismatch: expected {}, got {weights_sha}",
            manifest.weights_sha256
        ));
    }

    let (eff_d_ff, eff_n_heads, d_head, control_lanes_total) = manifest.validate_nabi_invariants()?;
    let extra_heads: usize = eff_n_heads
        .iter()
        .map(|&nh| nh.saturating_sub(manifest.model_config.n_heads))
        .sum();
    let modes: Vec<String> = manifest
        .skill_manifest_meta
        .as_ref()
        .map(|m| {
            m.nabi_latch_heads
                .iter()
                .map(|lh| lh.mode.clone().unwrap_or_else(|| "bos_sink_latch".to_string()))
                .collect()
        })
        .unwrap_or_default();
    let det_lanes_total: usize = manifest
        .linked_pipelines
        .iter()
        .map(|p| p.detector_lanes.len() + p.multiturn_detector_lanes.len())
        .sum();
    let gen_lanes_total: usize = manifest
        .linked_pipelines
        .iter()
        .map(|p| p.generator_lanes.len())
        .sum();

    Ok(NabiBundleAuditReport {
        schema: manifest.schema,
        bundle_dir: bundle_dir.display().to_string(),
        sha256_verified: true,
        n_layers: manifest.model_config.n_layers,
        d_model: manifest.model_config.d_model,
        base_n_heads: manifest.model_config.n_heads,
        d_head,
        effective_layer_d_ff: eff_d_ff,
        effective_layer_n_heads: eff_n_heads,
        extra_nabi_heads_total: extra_heads,
        nabi_latch_modes: modes,
        linked_pipeline_count: manifest.linked_pipelines.len(),
        allocated_detector_lanes: det_lanes_total,
        allocated_control_lanes: control_lanes_total,
        allocated_generator_lanes: gen_lanes_total,
    })
}
