//! Independent Pure-Rust Verifier for Read-Only Circuit Overlay Bundles (`nerune-circuit-overlay-v1`).
//!
//! Audits Python-produced `nerune-circuit-overlay-v1` directories (GPT-2 Small, Nerune 89M,
//! Qwen2.5-0.5B, SmolLM2-135M — both `build-nobunaga` and `build-blind-hybrid`) with zero
//! Python runtime dependency:
//!   1. `overlay_manifest.json` schema, canonical raw-text FIPS-180-4 SHA-256 self-digest,
//!      required metadata fields, and stateful zero-rail bus layer ordering (`det < latch < emit`).
//!   2. Path-traversal protection and exact FIPS-180-4 SHA-256 verification for every file listed
//!      in `manifest["files"]`.
//!   3. Pure-Rust ZIP Central Directory inspection of `added_ffn_slots.npz`, checking that every
//!      declared `added_layers` FFN tensor triplet (`w1/b1/w2` or `w_gate/w_up/w_down`) and every
//!      `added_attn_layers` RoPE bus head tensor set (`w_q/b_q/w_k/b_k/w_v/w_o`) is present.
//!   4. Full independent `NeirV2Document::verify()` on `neir_v2_circuit.neir`, plus cross-check of
//!      `ir_kind` and `provenance.model_digest_sha256 == manifest.base_weights_sha256`.
//!   5. Full independent Common Semantic IR v0.2.0 (`verify_common_ir_json_str`) audit on every
//!      attached S2 contract (`s2_*` or `"schema": "nerune-common-semantic-ir-v1"`), enforcing
//!      byte-exact SHA-256 and all 6 anti-overclaim rejection rules.
//!   6. Optional streaming SHA-256 check of the read-only base model weights (`--check-base-weights`
//!      or `--base-model <dir>`) without loading the full weights into RAM.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::common_semantic_ir::{
    COMMON_IR_SCHEMA_V1, verify_common_ir_json_str,
};
use crate::neir::{Sha256Hasher, sha256_file_prefixed, sha256_prefixed};
use crate::neir_v2::NeirV2Document;

pub const OVERLAY_SCHEMA_V1: &str = "nerune-circuit-overlay-v1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayFileCheck {
    pub key: String,
    pub path: String,
    pub expected_sha256: String,
    pub actual_sha256: String,
    pub size_bytes: u64,
    pub sha256_verified: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayS2ContractCheck {
    pub key: String,
    pub path: String,
    pub artifact_kind: String,
    pub valid: bool,
    pub content_digest_verified: bool,
    pub rejection_codes: Vec<String>,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayNeirCircuitCheck {
    pub key: String,
    pub path: String,
    pub ir_kind: Option<String>,
    pub valid: bool,
    pub content_digest_verified: bool,
    pub model_digest_bound: bool,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayBundleAuditReport {
    pub valid: bool,
    pub schema: String,
    pub bundle_dir: String,
    pub name: String,
    pub target_family: String,
    pub slot_kind: String,
    pub base_model_id: String,
    pub base_weights_sha256: String,
    pub manifest_digest_verified: bool,
    pub all_files_sha256_verified: bool,
    pub npz_structure_verified: bool,
    pub npz_entry_count: usize,
    pub neir_v2_verified: bool,
    pub neir_v2_ir_kind: Option<String>,
    pub neir_v2_model_digest_bound: bool,
    pub neir_v2_circuits: Vec<OverlayNeirCircuitCheck>,
    pub s2_contracts_verified: bool,
    pub s2_contracts: Vec<OverlayS2ContractCheck>,
    pub files: Vec<OverlayFileCheck>,
    pub added_layers: Vec<usize>,
    pub added_attn_layers: Vec<usize>,
    pub added_ffn_units: usize,
    pub added_params: usize,
    pub base_weights_checked: bool,
    pub base_weights_verified: Option<bool>,
    pub base_weights_file: Option<String>,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
}

fn is_valid_sha256_prefixed(s: &str) -> bool {
    let Some(hex) = s.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn validate_safe_rel_path(rel: &str) -> Result<PathBuf, String> {
    if rel.is_empty() || rel.contains('\0') || rel.contains('\\') {
        return Err(format!("Unsafe relative file path `{rel}` in manifest"));
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(format!("Absolute path `{rel}` forbidden in overlay manifest"));
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) => {}
            _ => {
                return Err(format!(
                    "Path traversal or non-normal component `{rel}` forbidden in overlay manifest"
                ));
            }
        }
    }
    Ok(p.to_path_buf())
}

/// Parses ZIP Central Directory entries from raw `.npz` bytes with zero external crate deps.
pub fn list_zip_entry_names(bytes: &[u8]) -> Result<Vec<String>, String> {
    if bytes.len() < 22 {
        return Err("NPZ/ZIP archive is truncated (< 22 bytes)".to_string());
    }
    // Verify ZIP magic (local file header PK\x03\x04 or empty archive PK\x05\x06)
    if &bytes[0..4] != b"PK\x03\x04" && &bytes[0..4] != b"PK\x05\x06" {
        return Err("Invalid NPZ/ZIP magic header".to_string());
    }
    // Locate End of Central Directory (EOCD) signature PK\x05\x06 scanning backward
    let max_back = bytes.len().min(65_557);
    let min_start = bytes.len() - max_back;
    let mut eocd_pos: Option<usize> = None;
    let mut i = bytes.len() - 22;
    loop {
        if &bytes[i..i + 4] == b"PK\x05\x06" {
            let comment_len = u16::from_le_bytes([bytes[i + 20], bytes[i + 21]]) as usize;
            if i + 22 + comment_len == bytes.len() {
                eocd_pos = Some(i);
                break;
            }
        }
        if i == min_start {
            break;
        }
        i -= 1;
    }
    let eocd = eocd_pos.ok_or_else(|| "ZIP End of Central Directory (EOCD) not found".to_string())?;
    let total_entries = u16::from_le_bytes([bytes[eocd + 10], bytes[eocd + 11]]) as usize;
    let cd_size = u32::from_le_bytes([
        bytes[eocd + 12],
        bytes[eocd + 13],
        bytes[eocd + 14],
        bytes[eocd + 15],
    ]) as usize;
    let cd_offset = u32::from_le_bytes([
        bytes[eocd + 16],
        bytes[eocd + 17],
        bytes[eocd + 18],
        bytes[eocd + 19],
    ]) as usize;

    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| "ZIP Central Directory offset overflow".to_string())?;
    if cd_end > eocd {
        return Err("ZIP Central Directory extends past EOCD".to_string());
    }

    let mut names = Vec::with_capacity(total_entries);
    let mut pos = cd_offset;
    while pos < cd_end {
        if pos + 46 > cd_end || &bytes[pos..pos + 4] != b"PK\x01\x02" {
            return Err(format!("Malformed ZIP Central Directory entry at byte {pos}"));
        }
        let name_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[pos + 30], bytes[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([bytes[pos + 32], bytes[pos + 33]]) as usize;
        let name_start = pos + 46;
        let name_end = name_start + name_len;
        let next_pos = name_end + extra_len + comment_len;
        if next_pos > cd_end {
            return Err("Truncated ZIP Central Directory filename/extra field".to_string());
        }
        let name = std::str::from_utf8(&bytes[name_start..name_end])
            .map_err(|e| format!("Non-UTF8 entry name in NPZ archive: {e}"))?
            .to_string();
        names.push(name);
        pos = next_pos;
    }

    if names.len() != total_entries {
        return Err(format!(
            "ZIP entry count mismatch: parsed {} entries, EOCD claims {total_entries}",
            names.len()
        ));
    }
    Ok(names)
}

fn verify_manifest_raw_digest(raw_txt: &str, stored_digest: &str) -> Result<(), String> {
    if !is_valid_sha256_prefixed(stored_digest) {
        return Err(format!(
            "Invalid manifest content_digest_sha256 format `{stored_digest}`"
        ));
    }
    let marker = format!("\"content_digest_sha256\": \"{stored_digest}\"");
    if !raw_txt.contains(&marker) {
        return Err("Overlay manifest digest marker missing or non-canonical".to_string());
    }
    let blank = raw_txt.replacen(&marker, "\"content_digest_sha256\": \"\"", 1);
    let recomputed = sha256_prefixed(blank.as_bytes());
    if recomputed != stored_digest {
        return Err(format!(
            "Overlay manifest SHA-256 tamper detected: stored `{stored_digest}` != computed `{recomputed}`"
        ));
    }
    Ok(())
}

fn parse_usize_array(val: Option<&Value>, field: &str, errors: &mut Vec<String>) -> Vec<usize> {
    let Some(arr) = val.and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        match item.as_u64() {
            Some(n) => out.push(n as usize),
            None => errors.push(format!("{field}[{idx}] must be a non-negative integer")),
        }
    }
    out
}

fn resolve_base_weights_file(base_dir: &Path) -> Result<PathBuf, String> {
    if base_dir.is_file() {
        return Ok(base_dir.to_path_buf());
    }
    for cand in [
        "model.safetensors",
        "model.safetensors.index.json",
        "model_weights.npz",
    ] {
        let p = base_dir.join(cand);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err(format!(
        "No base weights file (`model.safetensors`, `model.safetensors.index.json`, or `model_weights.npz`) found in `{}`",
        base_dir.display()
    ))
}

fn sha256_base_weights_prefixed(wfile: &Path) -> Result<String, String> {
    let is_index = wfile
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s == "model.safetensors.index.json")
        .unwrap_or(false);
    if !is_index {
        return sha256_file_prefixed(wfile).map_err(|e| e.to_string());
    }
    let idx_bytes = fs::read(wfile).map_err(|e| format!("read {}: {e}", wfile.display()))?;
    let idx_val: Value = serde_json::from_slice(&idx_bytes)
        .map_err(|e| format!("parse {}: {e}", wfile.display()))?;
    let mut shards: BTreeSet<String> = BTreeSet::new();
    if let Some(wmap) = idx_val.get("weight_map").and_then(|v| v.as_object()) {
        for v in wmap.values() {
            if let Some(s) = v.as_str() {
                shards.insert(s.to_string());
            }
        }
    }
    if shards.is_empty() {
        return Err(format!(
            "Sharded index `{}` contains no shard filenames in `weight_map`",
            wfile.display()
        ));
    }
    let parent = wfile.parent().unwrap_or_else(|| Path::new("."));
    let mut hasher = Sha256Hasher::new();
    hasher.update(&idx_bytes);
    let mut buf = vec![0u8; 64 * 1024];
    for shard in shards {
        let safe_shard = validate_safe_rel_path(&shard)?;
        let sp = parent.join(&safe_shard);
        let mut f = fs::File::open(&sp).map_err(|e| format!("open shard {}: {e}", sp.display()))?;
        loop {
            let n = f.read(&mut buf).map_err(|e| format!("read shard {}: {e}", sp.display()))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
    }
    Ok(format!("sha256:{}", hasher.finalize_hex()))
}

/// Independently audits a `nerune-circuit-overlay-v1` bundle directory in pure Rust.
pub fn verify_overlay_bundle_dir(
    bundle_dir: &Path,
    check_base_weights: bool,
    base_model_override: Option<&Path>,
) -> OverlayBundleAuditReport {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let bundle_dir_str = bundle_dir.display().to_string();

    let empty_report = |errors: Vec<String>| OverlayBundleAuditReport {
        valid: false,
        schema: String::new(),
        bundle_dir: bundle_dir_str.clone(),
        name: String::new(),
        target_family: String::new(),
        slot_kind: String::new(),
        base_model_id: String::new(),
        base_weights_sha256: String::new(),
        manifest_digest_verified: false,
        all_files_sha256_verified: false,
        npz_structure_verified: false,
        npz_entry_count: 0,
        neir_v2_verified: false,
        neir_v2_ir_kind: None,
        neir_v2_model_digest_bound: false,
        neir_v2_circuits: Vec::new(),
        s2_contracts_verified: false,
        s2_contracts: Vec::new(),
        files: Vec::new(),
        added_layers: Vec::new(),
        added_attn_layers: Vec::new(),
        added_ffn_units: 0,
        added_params: 0,
        base_weights_checked: false,
        base_weights_verified: None,
        base_weights_file: None,
        warnings: Vec::new(),
        errors,
    };

    let manifest_path = bundle_dir.join("overlay_manifest.json");
    let raw_manifest = match fs::read_to_string(&manifest_path) {
        Ok(s) => s,
        Err(e) => {
            return empty_report(vec![format!(
                "Failed to read `{}`: {e}",
                manifest_path.display()
            )]);
        }
    };

    let manifest: Value = match serde_json::from_str(&raw_manifest) {
        Ok(v) => v,
        Err(e) => {
            return empty_report(vec![format!("Invalid JSON in overlay_manifest.json: {e}")]);
        }
    };
    let Some(obj) = manifest.as_object() else {
        return empty_report(vec!["overlay_manifest.json root must be a JSON object".to_string()]);
    };

    let schema = obj
        .get("schema")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if schema != OVERLAY_SCHEMA_V1 {
        errors.push(format!(
            "Unsupported overlay schema `{schema}` (expected `{OVERLAY_SCHEMA_V1}`)"
        ));
    }

    let stored_digest = obj
        .get("content_digest_sha256")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let manifest_digest_verified = match verify_manifest_raw_digest(&raw_manifest, stored_digest) {
        Ok(()) => true,
        Err(e) => {
            errors.push(e);
            false
        }
    };

    let name = obj
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if name.is_empty() {
        errors.push("Missing or empty `name` in overlay_manifest.json".to_string());
    }

    let target_family = obj
        .get("target_family")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if target_family.is_empty() {
        errors.push("Missing or empty `target_family` in overlay_manifest.json".to_string());
    }

    let slot_kind = obj
        .get("slot_kind")
        .and_then(|v| v.as_str())
        .unwrap_or("standard_ffn")
        .to_string();
    if !matches!(
        slot_kind.as_str(),
        "standard_ffn" | "native_bias_free_swiglu" | "stateful_zero_rail_swiglu"
    ) {
        errors.push(format!("Unsupported `slot_kind`: `{slot_kind}`"));
    }

    let base_model_id = obj
        .get("base_model_id")
        .or_else(|| obj.get("model_id"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if base_model_id.is_empty() {
        errors.push("Missing or empty `base_model_id` / `model_id`".to_string());
    }

    let base_weights_sha256 = obj
        .get("base_weights_sha256")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if !is_valid_sha256_prefixed(&base_weights_sha256) {
        errors.push(format!(
            "Invalid or missing `base_weights_sha256`: `{base_weights_sha256}`"
        ));
    }

    let added_layers = parse_usize_array(obj.get("added_layers"), "added_layers", &mut errors);
    if added_layers.is_empty() {
        errors.push("`added_layers` must be a non-empty array of layer indices".to_string());
    }
    let added_attn_layers =
        parse_usize_array(obj.get("added_attn_layers"), "added_attn_layers", &mut errors);

    let added_ffn_units = obj
        .get("added_ffn_units")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    if added_ffn_units == 0 {
        errors.push("`added_ffn_units` must be > 0".to_string());
    }
    let added_params = obj
        .get("added_params")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    if added_params == 0 {
        errors.push("`added_params` must be > 0".to_string());
    }

    // Stateful zero-rail bus invariants
    if slot_kind == "stateful_zero_rail_swiglu" {
        if added_attn_layers.is_empty() {
            errors.push("`stateful_zero_rail_swiglu` requires non-empty `added_attn_layers`".to_string());
        }
        let added_attn_heads = obj
            .get("added_attn_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        if added_attn_heads == 0 {
            errors.push("`stateful_zero_rail_swiglu` requires `added_attn_heads > 0`".to_string());
        }
        if let Some(bus) = obj.get("stateful_bus_metadata").and_then(|v| v.as_object()) {
            let det = bus.get("det_layer").and_then(|v| v.as_u64());
            let latch = bus.get("latch_layer").and_then(|v| v.as_u64());
            let emit = bus.get("emit_layer").and_then(|v| v.as_u64());
            match (det, latch, emit) {
                (Some(d), Some(l), Some(e)) => {
                    if !(d < l && l < e) {
                        errors.push(format!(
                            "Invalid stateful bus layer ordering: expected det({d}) < latch({l}) < emit({e})"
                        ));
                    }
                    if !added_layers.contains(&(d as usize)) || !added_layers.contains(&(e as usize)) {
                        errors.push(format!(
                            "stateful_bus_metadata det_layer ({d}) and emit_layer ({e}) must appear in added_layers"
                        ));
                    }
                    if !added_attn_layers.contains(&(l as usize)) {
                        errors.push(format!(
                            "stateful_bus_metadata latch_layer ({l}) must appear in added_attn_layers"
                        ));
                    }
                }
                _ => errors.push(
                    "stateful_bus_metadata missing integer `det_layer` / `latch_layer` / `emit_layer`"
                        .to_string(),
                ),
            }
        } else {
            errors.push("`stateful_zero_rail_swiglu` missing `stateful_bus_metadata` object".to_string());
        }
    }

    // Verify all declared files in manifest["files"]
    let mut file_checks: Vec<OverlayFileCheck> = Vec::new();
    let mut file_bytes_by_key: BTreeMap<String, (String, Vec<u8>)> = BTreeMap::new();
    let mut manifest_neir_ir_kinds: BTreeMap<String, String> = BTreeMap::new();
    let mut listed_rel_paths: HashSet<String> = HashSet::new();

    if let Some(files_map) = obj.get("files").and_then(|v| v.as_object()) {
        for req_key in ["added_ffn_slots_npz", "neir_v2_circuit"] {
            if !files_map.contains_key(req_key) {
                errors.push(format!("Missing required `files.{req_key}` entry in manifest"));
            }
        }
        // Iterate in deterministic sorted order
        let sorted_keys: Vec<&String> = {
            let mut ks: Vec<&String> = files_map.keys().collect();
            ks.sort();
            ks
        };
        for key in sorted_keys {
            let entry = &files_map[key];
            let Some(eobj) = entry.as_object() else {
                errors.push(format!("files.{key} must be a JSON object"));
                continue;
            };
            let rel_path_str = eobj
                .get("path")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let expected_sha = eobj
                .get("sha256")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if key == "neir_v2_circuit"
                || key.starts_with("neir_v2_circuit_")
                || rel_path_str.ends_with(".neir")
            {
                if let Some(kind_str) = eobj.get("ir_kind").and_then(|v| v.as_str()) {
                    manifest_neir_ir_kinds.insert(key.clone(), kind_str.to_string());
                }
            }
            if !is_valid_sha256_prefixed(&expected_sha) {
                errors.push(format!(
                    "files.{key}.sha256 invalid format: `{expected_sha}`"
                ));
            }
            let safe_rel = match validate_safe_rel_path(&rel_path_str) {
                Ok(p) => p,
                Err(e) => {
                    errors.push(format!("files.{key}: {e}"));
                    continue;
                }
            };
            listed_rel_paths.insert(rel_path_str.clone());
            let full_path = bundle_dir.join(&safe_rel);
            match fs::read(&full_path) {
                Ok(bytes) => {
                    let actual_sha = sha256_prefixed(&bytes);
                    let ok = actual_sha == expected_sha;
                    if !ok {
                        errors.push(format!(
                            "SHA-256 mismatch for `files.{key}` (`{rel_path_str}`): expected `{expected_sha}`, got `{actual_sha}`"
                        ));
                    }
                    file_checks.push(OverlayFileCheck {
                        key: key.clone(),
                        path: rel_path_str.clone(),
                        expected_sha256: expected_sha,
                        actual_sha256: actual_sha,
                        size_bytes: bytes.len() as u64,
                        sha256_verified: ok,
                    });
                    file_bytes_by_key.insert(key.clone(), (rel_path_str, bytes));
                }
                Err(e) => {
                    errors.push(format!(
                        "Failed to read `files.{key}` (`{}`): {e}",
                        full_path.display()
                    ));
                    file_checks.push(OverlayFileCheck {
                        key: key.clone(),
                        path: rel_path_str,
                        expected_sha256: expected_sha,
                        actual_sha256: String::new(),
                        size_bytes: 0,
                        sha256_verified: false,
                    });
                }
            }
        }
    } else {
        errors.push("Missing or non-object `files` table in overlay_manifest.json".to_string());
    }

    let all_files_sha256_verified = !file_checks.is_empty()
        && file_checks.iter().all(|f| f.sha256_verified)
        && file_bytes_by_key.contains_key("added_ffn_slots_npz")
        && file_bytes_by_key.contains_key("neir_v2_circuit");

    // Deep inspection of added_ffn_slots.npz ZIP entries
    let mut npz_structure_verified = false;
    let mut npz_entry_count = 0usize;
    if let Some((_, npz_bytes)) = file_bytes_by_key.get("added_ffn_slots_npz") {
        match list_zip_entry_names(npz_bytes) {
            Ok(names) => {
                npz_entry_count = names.len();
                let name_set: HashSet<&str> = names.iter().map(|s| s.as_str()).collect();
                let mut missing = Vec::new();
                let is_swiglu = matches!(
                    slot_kind.as_str(),
                    "native_bias_free_swiglu" | "stateful_zero_rail_swiglu"
                );
                for &li in &added_layers {
                    let expected_tensors: Vec<String> = if is_swiglu {
                        vec![
                            format!("l{li}_w_gate.npy"),
                            format!("l{li}_w_up.npy"),
                            format!("l{li}_w_down.npy"),
                        ]
                    } else {
                        vec![
                            format!("l{li}_w1.npy"),
                            format!("l{li}_b1.npy"),
                            format!("l{li}_w2.npy"),
                        ]
                    };
                    for t in expected_tensors {
                        if !name_set.contains(t.as_str()) {
                            missing.push(t);
                        }
                    }
                }
                for &ali in &added_attn_layers {
                    for suffix in ["w_q", "b_q", "w_k", "b_k", "w_v", "w_o"] {
                        let t = format!("attn_l{ali}_{suffix}.npy");
                        if !name_set.contains(t.as_str()) {
                            missing.push(t);
                        }
                    }
                }
                if missing.is_empty() {
                    npz_structure_verified = true;
                } else {
                    errors.push(format!(
                        "added_ffn_slots.npz missing expected tensor(s): {}",
                        missing.join(", ")
                    ));
                }
            }
            Err(e) => {
                errors.push(format!("added_ffn_slots.npz structural error: {e}"));
            }
        }
    }

    // Deep verification of primary `neir_v2_circuit` AND all attached per-layer `neir_v2_circuit_*` / `*.neir` files
    let mut neir_v2_circuits: Vec<OverlayNeirCircuitCheck> = Vec::new();
    let mut neir_v2_ir_kind: Option<String> = None;
    for (key, (rel_path, neir_bytes)) in &file_bytes_by_key {
        let is_neir = key == "neir_v2_circuit"
            || key.starts_with("neir_v2_circuit_")
            || rel_path.ends_with(".neir");
        if !is_neir {
            continue;
        }
        let mut c_ir_kind: Option<String> = None;
        let mut c_valid = false;
        let mut c_digest_ok = false;
        let mut c_bound = false;
        let mut c_errors: Vec<String> = Vec::new();
        match std::str::from_utf8(neir_bytes) {
            Ok(neir_txt) => match serde_json::from_str::<NeirV2Document>(neir_txt) {
                Ok(doc) => {
                    c_ir_kind = Some(doc.ir_kind.clone());
                    if key == "neir_v2_circuit" {
                        neir_v2_ir_kind = Some(doc.ir_kind.clone());
                    }
                    if let Some(expected_kind) = manifest_neir_ir_kinds.get(key) {
                        if expected_kind != &doc.ir_kind {
                            c_errors.push(format!(
                                "Manifest declares files.{key}.ir_kind=`{expected_kind}` but file has `{}`",
                                doc.ir_kind
                            ));
                        }
                    }
                    let vrep = doc.verify();
                    c_digest_ok = vrep.content_digest_verified;
                    if vrep.valid && vrep.content_digest_verified {
                        c_valid = c_errors.is_empty();
                    } else {
                        for err in vrep.errors {
                            c_errors.push(format!("{rel_path}: {err}"));
                        }
                        if !vrep.content_digest_verified {
                            c_errors.push(format!(
                                "{rel_path} internal content_digest_sha256 mismatch"
                            ));
                        }
                    }
                    match doc.provenance.model_digest_sha256.as_deref() {
                        Some(md) if md == base_weights_sha256 => {
                            c_bound = true;
                        }
                        Some(md) => {
                            c_errors.push(format!(
                                "{rel_path} provenance.model_digest_sha256 (`{md}`) != manifest base_weights_sha256 (`{base_weights_sha256}`)"
                            ));
                        }
                        None => {
                            c_errors.push(format!(
                                "{rel_path} missing provenance.model_digest_sha256 binding"
                            ));
                        }
                    }
                }
                Err(e) => {
                    c_errors.push(format!("Failed to deserialize {rel_path}: {e}"));
                }
            },
            Err(e) => c_errors.push(format!("{rel_path} is not valid UTF-8: {e}")),
        }
        for err in &c_errors {
            errors.push(err.clone());
        }
        neir_v2_circuits.push(OverlayNeirCircuitCheck {
            key: key.clone(),
            path: rel_path.clone(),
            ir_kind: c_ir_kind,
            valid: c_valid && c_bound && c_errors.is_empty(),
            content_digest_verified: c_digest_ok,
            model_digest_bound: c_bound,
            errors: c_errors,
        });
    }
    let neir_v2_verified = !neir_v2_circuits.is_empty()
        && neir_v2_circuits.iter().any(|c| c.key == "neir_v2_circuit")
        && neir_v2_circuits
            .iter()
            .all(|c| c.valid && c.content_digest_verified);
    let neir_v2_model_digest_bound = !neir_v2_circuits.is_empty()
        && neir_v2_circuits.iter().all(|c| c.model_digest_bound);

    // Deep verification of all attached Common Semantic IR v0.2.0 (`s2_*`) contracts
    let mut s2_contracts: Vec<OverlayS2ContractCheck> = Vec::new();
    for (key, (rel_path, bytes)) in &file_bytes_by_key {
        let is_s2_key = key.starts_with("s2_");
        let looks_like_json = rel_path.ends_with(".json");
        if !is_s2_key && !looks_like_json {
            continue;
        }
        let Ok(txt) = std::str::from_utf8(bytes) else {
            if is_s2_key {
                errors.push(format!("S2 contract `{rel_path}` is not valid UTF-8"));
            }
            continue;
        };
        let is_common_ir_doc = serde_json::from_str::<Value>(txt)
            .ok()
            .and_then(|v| {
                v.get("schema")
                    .and_then(|s| s.as_str())
                    .map(|s| s == COMMON_IR_SCHEMA_V1)
            })
            .unwrap_or(false);
        if !is_s2_key && !is_common_ir_doc {
            continue;
        }
        let s2_rep = verify_common_ir_json_str(txt);
        if !s2_rep.valid || !s2_rep.content_digest_verified {
            for err in &s2_rep.errors {
                errors.push(format!("S2 contract `files.{key}` (`{rel_path}`): {err}"));
            }
            if !s2_rep.content_digest_verified {
                errors.push(format!(
                    "S2 contract `files.{key}` (`{rel_path}`) content_digest_sha256 not verified"
                ));
            }
        }
        s2_contracts.push(OverlayS2ContractCheck {
            key: key.clone(),
            path: rel_path.clone(),
            artifact_kind: s2_rep.artifact_kind.unwrap_or_default(),
            valid: s2_rep.valid,
            content_digest_verified: s2_rep.content_digest_verified,
            rejection_codes: s2_rep.rejection_codes,
            errors: s2_rep.errors,
        });
    }
    let s2_contracts_verified = s2_contracts
        .iter()
        .all(|c| c.valid && c.content_digest_verified);

    // Warn on unlisted `s2_*.json` or `*.neir` files sitting in the bundle directory
    if let Ok(entries) = fs::read_dir(bundle_dir) {
        for ent in entries.flatten() {
            if let Some(fname) = ent.file_name().to_str() {
                if fname.starts_with("s2_") && fname.ends_with(".json") && !listed_rel_paths.contains(fname) {
                    warnings.push(format!(
                        "Unlisted S2 contract file `{fname}` found in bundle directory (not covered by overlay_manifest.json)"
                    ));
                } else if fname.ends_with(".neir") && !listed_rel_paths.contains(fname) {
                    warnings.push(format!(
                        "Unlisted NEIR v2 circuit file `{fname}` found in bundle directory (not covered by overlay_manifest.json)"
                    ));
                }
            }
        }
    }

    // Optional streaming verification of read-only base model weights
    let mut base_weights_checked = false;
    let mut base_weights_verified: Option<bool> = None;
    let mut base_weights_file: Option<String> = None;
    if check_base_weights || base_model_override.is_some() {
        base_weights_checked = true;
        let base_dir: Option<PathBuf> = if let Some(ov) = base_model_override {
            Some(ov.to_path_buf())
        } else {
            obj.get("base_model_path")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
        };
        match base_dir {
            Some(bdir) => match resolve_base_weights_file(&bdir) {
                Ok(wfile) => {
                    base_weights_file = Some(wfile.display().to_string());
                    match sha256_base_weights_prefixed(&wfile) {
                        Ok(actual) => {
                            let matched = actual == base_weights_sha256;
                            base_weights_verified = Some(matched);
                            if !matched {
                                errors.push(format!(
                                    "Read-only base weights SHA-256 mismatch for `{}`: expected `{base_weights_sha256}`, got `{actual}`",
                                    wfile.display()
                                ));
                            }
                        }
                        Err(e) => {
                            base_weights_verified = Some(false);
                            errors.push(format!(
                                "Failed to stream-hash base weights `{}`: {e}",
                                wfile.display()
                            ));
                        }
                    }
                }
                Err(e) => {
                    base_weights_verified = Some(false);
                    errors.push(e);
                }
            },
            None => {
                base_weights_verified = Some(false);
                errors.push("Cannot check base weights: missing `base_model_path` in manifest and no `--base-model` override".to_string());
            }
        }
    }

    let valid = errors.is_empty()
        && manifest_digest_verified
        && all_files_sha256_verified
        && npz_structure_verified
        && neir_v2_verified
        && neir_v2_model_digest_bound
        && s2_contracts_verified
        && base_weights_verified.unwrap_or(true);

    OverlayBundleAuditReport {
        valid,
        schema,
        bundle_dir: bundle_dir_str,
        name,
        target_family,
        slot_kind,
        base_model_id,
        base_weights_sha256,
        manifest_digest_verified,
        all_files_sha256_verified,
        npz_structure_verified,
        npz_entry_count,
        neir_v2_verified,
        neir_v2_ir_kind,
        neir_v2_model_digest_bound,
        neir_v2_circuits,
        s2_contracts_verified,
        s2_contracts,
        files: file_checks,
        added_layers,
        added_attn_layers,
        added_ffn_units,
        added_params,
        base_weights_checked,
        base_weights_verified,
        base_weights_file,
        warnings,
        errors,
    }
}
