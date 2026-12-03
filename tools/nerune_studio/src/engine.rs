//! Headless, unit-testable engine powering Nerune Studio Native IDE.
//!
//! Directly links `nerune_bidir_exp` in-process (zero subprocess latency for Source <-> IR <-> NN):
//!   1. Bidirectional pipeline: Cerune `.ceru` -> S2 `.arir` -> S1 `.ciir` -> S0 `.opir` -> `ReLUMLP`
//!      -> Reverse `extract_ir_from_relu_mlp` -> Reconstructed `.ceru` + `verify_three_tier_equivalence`.
//!   2. Interactive 2-module `.ciir` Neural Linker with Theorem T67 analytic l1-Farkas disjointness.
//!   3. 89M NABI Transformer bundle discovery (`artifacts/models/`), manifest circuit extraction,
//!      and pure-Rust SHA-256 + NABI invariant verification (`verify_tiny_chat_bundle_dir`).
//!   4. Optional Python `FastF32CausalLM` bridge for live 89M chat + NABI X-Ray telemetry.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use nerune_bidir_exp::ir_to_nn::{SingleLayerReLUBackendConfig, lower_ir_to_relu_mlp};
use nerune_bidir_exp::ir_to_source::{SourceEmissionGranularity, reconstruct_cerune_source};
use nerune_bidir_exp::model::ReLUMLP;
use nerune_bidir_exp::nabi_bundle::{
    NabiBundleAuditReport, TinyChatBundleManifestV1, verify_tiny_chat_bundle_dir,
};
use nerune_bidir_exp::nerune_ir_text::{
    ArirDocument, OpirDocument, ThreeTierParityReport, parse_arir, parse_ciir, print_arir,
    print_ciir, print_opir, verify_three_tier_equivalence,
};
use nerune_bidir_exp::neural_linker::{
    ConflictPolicy, LinkInput, NeuralObject, StaticLinkResult, link_static,
    objects_analytically_disjoint,
};
use nerune_bidir_exp::nn_to_ir::{extract_ir_from_relu_mlp, make_deterministic_probe_grid};
use nerune_bidir_exp::semantic_ir::{DomainSpec, ModelSemanticIR};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Built-in Cerune & Neural Linker Presets
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CerunePreset {
    pub name: &'static str,
    pub fn_name: &'static str,
    pub symbol: &'static str,
    pub domain_radius: f64,
    pub source: &'static str,
}

pub const CERUNE_PRESETS: &[CerunePreset] = &[
    CerunePreset {
        name: "2D Piecewise Hinge",
        fn_name: "piecewise_demo",
        symbol: "demo::piecewise_2d",
        domain_radius: 1.0,
        source: r#"fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}

fn piecewise_demo(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.25 + 0.5 * x0 - 0.3 * x1;
    acc = acc + 2.0 * relu(x0 - 0.4);
    acc = acc - 1.5 * relu(-x1 - 0.2);
    return acc;
}
"#,
    },
    CerunePreset {
        name: "Symmetric Tent / V-Wall",
        fn_name: "tent_wall",
        symbol: "demo::tent_wall",
        domain_radius: 1.0,
        source: r#"fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}

fn tent_wall(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.8;
    acc = acc - 2.0 * relu(x0 - 0.25);
    acc = acc - 2.0 * relu(-x0 - 0.25);
    acc = acc + 1.2 * relu(x1 - 0.3);
    return acc;
}
"#,
    },
    CerunePreset {
        name: "Diagonal Gate (2 Planes)",
        fn_name: "diag_gate",
        symbol: "demo::diag_gate",
        domain_radius: 1.0,
        source: r#"fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}

fn diag_gate(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = -0.2 + 0.1 * x0;
    acc = acc + 2.5 * relu(0.70710678 * x0 + 0.70710678 * x1 - 0.35);
    acc = acc - 1.8 * relu(-0.70710678 * x0 + 0.70710678 * x1 - 0.25);
    return acc;
}
"#,
    },
];

pub const DEFAULT_CIIR_A: &str = r#"ciir v1 object "rule::high_x0" {
  origin cerune_hir "rule_a";
  input_dim 2;
  domain hypercube radius 1.0;
  global_b 0.0;
  global_a [0.0, 0.0];
  plane P0 normal [1.0, 0.0] offset -0.4 slope 2.5;
}
"#;

pub const DEFAULT_CIIR_B_DISJOINT: &str = r#"ciir v1 object "rule::low_x0" {
  origin cerune_hir "rule_b";
  input_dim 2;
  domain hypercube radius 1.0;
  global_b 0.0;
  global_a [0.0, 0.0];
  plane P0 normal [-1.0, 0.0] offset -0.4 slope -1.75;
}
"#;

pub const DEFAULT_CIIR_B_OVERLAP: &str = r#"ciir v1 object "rule::overlap_diag" {
  origin cerune_hir "rule_overlap";
  input_dim 2;
  domain hypercube radius 1.0;
  global_b 0.0;
  global_a [0.0, 0.0];
  plane P0 normal [0.70710678, 0.70710678] offset -0.2 slope -2.0;
}
"#;

// ---------------------------------------------------------------------------
// Bidirectional Source <-> 3-Tier IR <-> ReLU MLP Snapshot
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CompilePipelineSnapshot {
    pub arir: ArirDocument,
    pub arir_text: String,
    pub ciir: NeuralObject,
    pub ciir_text: String,
    pub opir: OpirDocument,
    pub opir_text: String,
    pub parity: ThreeTierParityReport,
    pub mlp: ReLUMLP,
    pub affine_units: usize,
    pub hinge_units: usize,
    pub reserved_dead_units: usize,
    pub extracted_ir: ModelSemanticIR,
    pub reconstructed_cerune: String,
    pub reverse_max_abs_diff: f64,
    pub compile_elapsed_us: u128,
}

fn build_snapshot_from_arir(
    arir: ArirDocument,
    reserved_dead: usize,
    memory_budget_bytes: usize,
    t0: std::time::Instant,
) -> Result<CompilePipelineSnapshot, String> {
    let arir_text = print_arir(&arir);
    let ciir = arir.lower_to_ciir();
    let ciir_text = print_ciir(&ciir);
    let opir = OpirDocument::lower_from_ciir(&ciir, reserved_dead, memory_budget_bytes)?;
    let opir_text = print_opir(&opir);
    let parity = verify_three_tier_equivalence(&arir, &ciir, &opir, 1.0e-12)?;

    // Build ModelSemanticIR from ciir and analytically lower to ReLUMLP
    let sem_ir = ModelSemanticIR {
        ir_version: "nerune-neir-v1".to_string(),
        function_name: arir.origin_ref.clone(),
        origin_kind: arir.origin_kind.clone(),
        guarantee_level: arir.guarantee.clone(),
        domain: DomainSpec {
            kind: "hypercube".to_string(),
            dim: ciir.input_dim,
            radius: ciir.domain_radius,
            outside_status: "unverified".to_string(),
        },
        input_dim: ciir.input_dim,
        param_names: arir.param_names.clone(),
        global_b: ciir.delta_global_b,
        global_a: ciir.delta_global_a.clone(),
        planes: ciir.planes.clone(),
        bundles: Vec::new(),
        math_dead_indices: Vec::new(),
        unit_state_counts: None,
        negligible_error_upper_bound: 0.0,
    };
    let cfg = SingleLayerReLUBackendConfig {
        max_hidden_units: 128,
        reserved_dead_lanes: reserved_dead,
        dead_lane_bias: -50.0,
    };
    let (mlp, lower_rep) = lower_ir_to_relu_mlp(&sem_ir, &cfg).map_err(|d| d.message)?;

    // Reverse extraction: ReLUMLP -> ModelSemanticIR -> Reconstructed Cerune Source
    let extracted_ir = extract_ir_from_relu_mlp(
        &mlp,
        &arir.origin_ref,
        Some(arir.param_names.clone()),
        ciir.domain_radius,
        1.0e-12,
    );
    let reconstructed_cerune =
        reconstruct_cerune_source(&extracted_ir, SourceEmissionGranularity::ExactPlanes);

    let probes = make_deterministic_probe_grid(mlp.d_in, ciir.domain_radius);
    let mut rev_max = 0.0f64;
    for p in &probes {
        let y_nn = mlp.forward_one(p);
        let y_ir = extracted_ir.evaluate_one(p);
        let diff = (y_nn - y_ir).abs();
        if diff > rev_max {
            rev_max = diff;
        }
    }

    Ok(CompilePipelineSnapshot {
        arir,
        arir_text,
        ciir,
        ciir_text,
        opir,
        opir_text,
        parity,
        mlp,
        affine_units: lower_rep.affine_pair_units,
        hinge_units: lower_rep.hinge_units,
        reserved_dead_units: lower_rep.reserved_dead_units,
        extracted_ir,
        reconstructed_cerune,
        reverse_max_abs_diff: rev_max,
        compile_elapsed_us: t0.elapsed().as_micros(),
    })
}

/// Compiles Cerune `.ceru` source live through S2 `.arir` -> S1 `.ciir` -> S0 `.opir` -> `ReLUMLP`
/// and runs full reverse extraction + 3-tier equivalence verification.
pub fn compile_cerune_pipeline(
    symbol: &str,
    cerune_src: &str,
    fn_name: &str,
    domain_radius: f64,
    reserved_dead: usize,
    memory_budget_bytes: usize,
) -> Result<CompilePipelineSnapshot, String> {
    let t0 = std::time::Instant::now();
    let arir = ArirDocument::from_cerune_source(symbol, cerune_src, fn_name, domain_radius)
        .map_err(|d| format!("{:?}: {}", d.category, d.message))?;
    build_snapshot_from_arir(arir, reserved_dead, memory_budget_bytes, t0)
}

/// Compiles directly from edited S2 `.arir` text into S1 `.ciir`, S0 `.opir`, `ReLUMLP`, and Cerune.
pub fn compile_arir_pipeline(
    arir_text: &str,
    reserved_dead: usize,
    memory_budget_bytes: usize,
) -> Result<CompilePipelineSnapshot, String> {
    let t0 = std::time::Instant::now();
    let arir = parse_arir(arir_text)?;
    build_snapshot_from_arir(arir, reserved_dead, memory_budget_bytes, t0)
}

/// Compiles directly from edited S1 `.ciir` text by lifting to S2 `.arir` and lowering to S0 `.opir` & `ReLUMLP`.
pub fn compile_ciir_pipeline(
    ciir_text: &str,
    reserved_dead: usize,
    memory_budget_bytes: usize,
) -> Result<CompilePipelineSnapshot, String> {
    let t0 = std::time::Instant::now();
    let ciir = parse_ciir(ciir_text)?;
    let arir = ArirDocument::lift_from_ciir(&ciir);
    build_snapshot_from_arir(arir, reserved_dead, memory_budget_bytes, t0)
}

// ---------------------------------------------------------------------------
// Interactive 2-Module `.ciir` Neural Linker (Theorem T67 Farkas)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LinkerWorkspaceSnapshot {
    pub obj_a: NeuralObject,
    pub obj_b: NeuralObject,
    pub farkas_disjoint: bool,
    pub link_result: Result<StaticLinkResult, String>,
}

pub fn link_two_ciir_modules(
    ciir_a_text: &str,
    ciir_b_text: &str,
    policy: ConflictPolicy,
    domain_radius: f64,
    extra_reserved_dead: usize,
) -> Result<LinkerWorkspaceSnapshot, String> {
    let obj_a = parse_ciir(ciir_a_text).map_err(|e| format!("Module A parse error: {e}"))?;
    let obj_b = parse_ciir(ciir_b_text).map_err(|e| format!("Module B parse error: {e}"))?;
    if obj_a.input_dim != obj_b.input_dim {
        return Err(format!(
            "Input dim mismatch: Module A has d={} vs Module B d={}",
            obj_a.input_dim, obj_b.input_dim
        ));
    }
    let d = obj_a.input_dim;
    let farkas_disjoint = objects_analytically_disjoint(&obj_a, &obj_b, domain_radius);

    // Base host model with 2 reserved dead lanes
    let base_slots = obj_a.planes.len() + obj_b.planes.len() + 4 + extra_reserved_dead;
    let base_model = ReLUMLP {
        d_in: d,
        hidden_dim: base_slots,
        w1: vec![0.0; base_slots * d],
        b1: vec![-50.0; base_slots],
        w2: vec![0.0; base_slots],
        b2: 0.0,
    };
    let inputs = [
        LinkInput {
            object: &obj_a,
            relocation: None,
        },
        LinkInput {
            object: &obj_b,
            relocation: None,
        },
    ];
    let link_result = link_static(
        &base_model,
        &inputs,
        policy,
        domain_radius,
        extra_reserved_dead,
    )
    .map_err(|e| format!("{e:?}"));

    Ok(LinkerWorkspaceSnapshot {
        obj_a,
        obj_b,
        farkas_disjoint,
        link_result,
    })
}

// ---------------------------------------------------------------------------
// 89M NABI Transformer Bundle Discovery & Circuit Architecture Extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct NabiBundleEntry {
    pub name: String,
    pub dir: PathBuf,
    pub manifest: TinyChatBundleManifestV1,
    pub effective_layer_d_ff: Vec<usize>,
    pub effective_layer_n_heads: Vec<usize>,
    pub d_head: usize,
    pub extra_heads_total: usize,
    pub badge: String,
    pub audit_report: Option<Result<NabiBundleAuditReport, String>>,
}

/// Locates the Nerune repository root from the current directory or executable path.
pub fn detect_repo_root() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            if anc.join("artifacts").exists() || anc.join("experiments").join("bidirectional_compiler").exists() {
                return anc.to_path_buf();
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("experiments").join("bidirectional_compiler").exists() {
                return anc.to_path_buf();
            }
        }
    }
    PathBuf::from(".")
}

/// Scans `models_dir` for extracted `nerune-tiny-chat-bundle-v1` directories (fast manifest-only scan).
pub fn discover_nabi_bundles(models_dir: &Path) -> Vec<NabiBundleEntry> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(models_dir) else {
        return out;
    };
    let mut dirs: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir() && p.join("manifest.json").exists())
        .collect();
    dirs.sort();

    for dir in dirs {
        let Ok(raw) = fs::read_to_string(dir.join("manifest.json")) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_str::<TinyChatBundleManifestV1>(&raw) else {
            continue;
        };
        let Ok((eff_d_ff, eff_n_heads, d_head, _ctrl)) = manifest.validate_nabi_invariants() else {
            continue;
        };
        let extra_heads_total: usize = eff_n_heads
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
        let badge = if modes.iter().any(|m| m == "recency_sr_latch_multiturn") {
            "RECENCY SR-LATCH (v5)".to_string()
        } else if modes.iter().any(|m| m == "sr_latch_multiturn") {
            format!("SR-LATCH (v4 · {} skills)", manifest.linked_pipelines.len())
        } else if modes.iter().any(|m| m == "bos_sink_latch") {
            "BOS-SINK LATCH (v3)".to_string()
        } else if !manifest.linked_pipelines.is_empty() {
            format!("PIPELINE ({})", manifest.linked_pipelines.len())
        } else {
            "BASE / LINKED".to_string()
        };

        out.push(NabiBundleEntry {
            name: dir
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| dir.display().to_string()),
            dir,
            manifest,
            effective_layer_d_ff: eff_d_ff,
            effective_layer_n_heads: eff_n_heads,
            d_head,
            extra_heads_total,
            badge,
            audit_report: None,
        });
    }

    out.sort_by_key(|b| {
        let low = b.name.to_lowercase();
        let prio = if low.contains("recency") {
            0
        } else if low.ends_with("-srlatch") {
            1
        } else if low.contains("srlatch-scale-100") {
            2
        } else {
            3
        };
        (prio, low)
    });
    out
}

/// Runs full pure-Rust SHA-256 + NABI invariant audit on a bundle directory.
pub fn run_rust_bundle_audit(bundle_dir: &Path) -> Result<NabiBundleAuditReport, String> {
    verify_tiny_chat_bundle_dir(bundle_dir)
}

// ---------------------------------------------------------------------------
// Optional Local Python Chat + NABI X-Ray Bridge (One-Shot Subprocess Call)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NativeChatLatchInfo {
    pub name: String,
    pub state: String,
    pub layer: usize,
    pub head_idx: usize,
    pub bos_weight: f64,
    pub top_pos: usize,
    pub top_weight: f64,
    pub top_token_snippet: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NativeChatSkillFire {
    pub symbol: String,
    pub detector_fires: usize,
    pub multiturn_detector_fires: usize,
    pub generator_fires: usize,
    pub max_activation: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NativeChatTelemetry {
    pub sha256_verified: bool,
    pub monitored_lane_count: usize,
    pub total_dead_lane_fires: usize,
    pub zero_dead_lane_fires: bool,
    pub fired_skills: Vec<NativeChatSkillFire>,
    pub latch_attention: Vec<NativeChatLatchInfo>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NativeChatResponse {
    pub prompt: String,
    pub decoded_text: String,
    pub generated_tokens: usize,
    pub stop_reason: String,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub tok_per_sec: f64,
    pub telemetry: NativeChatTelemetry,
}

fn find_python_executable(repo_root: &Path) -> PathBuf {
    let win_venv = repo_root
        .join("experiments")
        .join("model_semantic_ir")
        .join(".venv")
        .join("Scripts")
        .join("python.exe");
    if win_venv.exists() {
        return win_venv;
    }
    let unix_venv = repo_root
        .join("experiments")
        .join("model_semantic_ir")
        .join(".venv")
        .join("bin")
        .join("python");
    if unix_venv.exists() {
        return unix_venv;
    }
    PathBuf::from("python")
}

/// Calls `nerune_chat_ui.NeruneChatApp` in a background worker to run 89M inference + live NABI X-Ray.
/// Uses UTF-8 stdin and ASCII-escaped JSON stdout (`ensure_ascii=True`) + `PYTHONUTF8=1` so
/// Japanese text can never mojibake on Windows CP932/Shift-JIS pipes.
pub fn run_native_chat_turn(
    repo_root: &Path,
    bundle_name: &str,
    message: &str,
    history: &[(String, String)],
    multi_turn: bool,
    max_new_tokens: usize,
) -> Result<NativeChatResponse, String> {
    let py = find_python_executable(repo_root);
    let hist_json: Vec<serde_json::Value> = history
        .iter()
        .map(|(u, a)| serde_json::json!({ "user": u, "assistant": a }))
        .collect();
    let req_json = serde_json::json!({
        "bundle_id": bundle_name,
        "message": message,
        "history": hist_json,
        "multi_turn": multi_turn,
        "max_new_tokens": max_new_tokens,
        "strategy": "greedy",
    })
    .to_string();

    let script = r#"
import json, sys
sys.path.insert(0, sys.argv[1])
from nerune_chat_ui import NeruneChatApp
raw_in = sys.stdin.buffer.read().decode("utf-8")
body = json.loads(raw_in)
app = NeruneChatApp(max_loaded_models=1)
res = app.handle_chat(body)
print(json.dumps(res, ensure_ascii=True))
"#;
    let mod_dir = repo_root.join("experiments").join("model_semantic_ir");
    let mut child = Command::new(&py)
        .current_dir(repo_root)
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .args(["-c", script, &mod_dir.to_string_lossy()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to launch Python worker ({}): {e}", py.display()))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(req_json.as_bytes())
            .map_err(|e| format!("Failed to send UTF-8 prompt to worker: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("Failed waiting for Python worker: {e}"))?;

    if !out.status.success() {
        return Err(format!(
            "Chat worker failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let last_line = stdout
        .lines()
        .rev()
        .find(|l| l.trim().starts_with('{'))
        .ok_or_else(|| format!("Unexpected worker output: {stdout}"))?;
    serde_json::from_str::<NativeChatResponse>(last_line)
        .map_err(|e| format!("Failed to parse chat telemetry JSON: {e}"))
}

// ---------------------------------------------------------------------------
// Headless Unit Tests (Run in CI without GPU / Display Server!)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_cerune_presets_compile_verify_and_roundtrip() {
        for preset in CERUNE_PRESETS {
            let snap = compile_cerune_pipeline(
                preset.symbol,
                preset.source,
                preset.fn_name,
                preset.domain_radius,
                2,
                8192,
            )
            .unwrap_or_else(|e| panic!("Preset `{}` failed: {e}", preset.name));
            assert!(snap.parity.all_tiers_equivalent, "Preset `{}` parity failed", preset.name);
            assert!(snap.parity.max_diff_arir_vs_opir <= 1.0e-12);
            assert!(snap.reverse_max_abs_diff <= 1.0e-12);
            assert_eq!(snap.reserved_dead_units, 2);
            assert!(snap.reconstructed_cerune.contains("fn "));

            // Editing S2 .arir and S1 .ciir directly must also roundtrip cleanly
            let snap_arir = compile_arir_pipeline(&snap.arir_text, 2, 8192).expect("arir compile");
            assert!(snap_arir.parity.all_tiers_equivalent);
            let snap_ciir = compile_ciir_pipeline(&snap.ciir_text, 2, 8192).expect("ciir compile");
            assert!(snap_ciir.parity.all_tiers_equivalent);
        }
    }

    #[test]
    fn test_neural_linker_t67_disjoint_and_overlap_policies() {
        // Disjoint pair succeeds under strictest RequireAnalyticDisjoint (Theorem T67)
        let ok = link_two_ciir_modules(
            DEFAULT_CIIR_A,
            DEFAULT_CIIR_B_DISJOINT,
            ConflictPolicy::RequireAnalyticDisjoint,
            1.0,
            2,
        )
        .expect("parse disjoint modules");
        assert!(ok.farkas_disjoint);
        assert!(ok.link_result.is_ok());

        // Overlapping pair MUST fail closed under RequireAnalyticDisjoint, and succeed under AllowAdditive
        let rej = link_two_ciir_modules(
            DEFAULT_CIIR_A,
            DEFAULT_CIIR_B_OVERLAP,
            ConflictPolicy::RequireAnalyticDisjoint,
            1.0,
            2,
        )
        .expect("parse overlap modules");
        assert!(!rej.farkas_disjoint);
        assert!(rej.link_result.is_err());

        let add = link_two_ciir_modules(
            DEFAULT_CIIR_A,
            DEFAULT_CIIR_B_OVERLAP,
            ConflictPolicy::AllowAdditive,
            1.0,
            2,
        )
        .expect("parse overlap additive");
        assert!(add.link_result.is_ok());
    }

    #[test]
    fn test_native_chat_worker_utf8_roundtrip_if_89m_present() {
        let root = detect_repo_root();
        let rec_dir = root.join("artifacts").join("models").join("Nerune-89M-JA-v0.1.0-recency");
        if !rec_dir.exists() {
            return;
        }
        let res = run_native_chat_turn(
            &root,
            "Nerune-89M-JA-v0.1.0-recency",
            "自己紹介してください。",
            &[],
            false,
            48,
        )
        .expect("live 89M UTF-8 chat worker");
        assert_eq!(
            res.decoded_text,
            "私はNeruneで学習された89Mパラメータの日本語モデルです。"
        );
        assert_eq!(res.stop_reason, "eos");
        assert!(res
            .telemetry
            .fired_skills
            .iter()
            .any(|s| s.symbol == "pipe::nerune_identity"));
    }
}
