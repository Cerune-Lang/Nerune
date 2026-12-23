//! Standalone Nerune IR (NEIR) CLI (`nerune-neir`).
//!
//! Subcommands:
//!   from-source  --input <file.ceru> --fn <name> [--radius R] --out <out.neir>
//!   extract      --model <model.json> --fn <name> [--radius R] --out <out.neir>
//!   inspect      <file.neir>
//!   eval         <file.neir> --point <x0,x1,...> [--mode exact_planes|bundles]
//!   verify       <file.neir> [--certificate <cert.json>] [--model <model.json>] [--edit-contract <ec.json>]
//!   to-source    <file.neir> --out <out.ceru> [--granularity exact_planes|bundles]
//!   to-model     <file.neir> --out <out.model.json> [--max-hidden N] [--reserved-dead K]
//!   diff         --orig <a.neir> --edited <b.neir> --out <semantic_diff.json>
//!   patch        --model <orig.model.json> --orig-neir <a.neir> --edited-neir <b.neir>
//!                --strategy direct|dead_alloc --out-model <patched.model.json>
//!                [--out-contract <edit_contract.json>] [--out-verify <verification.json>]
//!   bundle       --source <orig.ceru> --edited <edited.ceru> --fn <name> --out-dir <new_dir>
//!                [--strategy direct|dead_alloc] [--radius R] [--bundle-id ID]
//!   replay       <bundle_dir>
//!   migrate      --legacy-ir <legacy.json> --out <out.neir>
//!                | --legacy-fixture <fixture.json> --out <out.model.json>

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use nerune_bidir_exp::common_semantic_ir::verify_common_ir_json_str;
use nerune_bidir_exp::deep_model::{
    compile_multi_output_hir_to_deep_mlp, reconstruct_deep_cerune_source,
};
use nerune_bidir_exp::diff_verify::{
    DiffVerifyMode, DiffVerifyStatus, verify_differential_equivalence_hypercube,
};
use nerune_bidir_exp::hir_to_ir::compile_hir_to_semantic_ir;
use nerune_bidir_exp::identifiability::audit_local_identifiability;
use nerune_bidir_exp::ir_simplify::{
    CanonicalTier, simplify_deep_mlp_certified_with_tier,
};
use nerune_bidir_exp::ir_to_nn::{SingleLayerReLUBackendConfig, lower_ir_to_relu_mlp};
use nerune_bidir_exp::ir_to_source::{SourceEmissionGranularity, reconstruct_cerune_source};
use nerune_bidir_exp::looped_transformer::{
    compile_bounded_loop_hir_to_looped_model, verified_iwsp_verify_deep_candidate_sism,
    verified_iwsp_verify_looped_candidate_sism,
};
use nerune_bidir_exp::model::ExportedPythonModelFixture;
use nerune_bidir_exp::nabi_bundle::verify_tiny_chat_bundle_dir;
use nerune_bidir_exp::neir::{
    ActiveRepresentation, CERUNE_PINNED_REV, ModelArtifactV1, ModelProvenanceV1,
    NERUNE_COMPILER_VERSION, NeirDocument, NeirProvenance, ReservedMetadataV1, TransformStep,
    migrate_legacy_semantic_ir_json, recommended_f64_dead_margin, sha256_prefixed,
    to_canonical_json_string,
};
use nerune_bidir_exp::neir_bundle::{
    BundleGenerationConfig, CertificateArtifactV1, EditContractArtifactV1, SemanticDiffArtifactV1,
    VERIFICATION_SCHEMA_V1, VerificationArtifactV1, VerificationTargetBindingsV1,
    generate_full_observation_bundle, replay_observation_bundle,
};
use nerune_bidir_exp::neir_v2::{NEIR_SCHEMA_V2, NeirV2Document};
use nerune_bidir_exp::nerune_ir_text::{
    ArirDocument, OpirDocument, parse_arir, parse_ciir, parse_opir, print_arir, print_ciir,
    print_opir, verify_three_tier_equivalence,
};
use nerune_bidir_exp::neural_linker::{ConflictPolicy, LinkInput, NeuralObject, link_static};
use nerune_bidir_exp::nn_to_ir::extract_ir_from_relu_mlp;
use nerune_bidir_exp::overlay_bundle::verify_overlay_bundle_dir;
use nerune_bidir_exp::partial_patch::{PartialStrategy, apply_partial_patch};
use nerune_bidir_exp::verify::{evaluate_prefrozen_eib, make_eval_grid_2d};

fn print_usage() {
    eprintln!(
        "nerune-neir (Nerune IR v1 CLI)\n\
         Usage:\n\
           nerune-neir from-source --input <file.ceru> --fn <name> [--radius R] --out <out.neir>\n\
           nerune-neir extract     --model <model.json> --fn <name> [--radius R] --out <out.neir>\n\
           nerune-neir inspect     <file.neir>\n\
           nerune-neir eval        <file.neir> --point <x0,x1,...> [--mode exact_planes|bundles]\n\
           nerune-neir verify      <file.neir> [--certificate <cert.json>] [--model <model.json>] [--edit-contract <ec.json>]\n\
           nerune-neir to-source   <file.neir> --out <out.ceru> [--granularity exact_planes|bundles]\n\
           nerune-neir to-model    <file.neir> --out <out.model.json> [--max-hidden N] [--reserved-dead K]\n\
           nerune-neir diff        --orig <a.neir> --edited <b.neir> --out <semantic_diff.json>\n\
           nerune-neir patch       --model <m.json> --orig-neir <a.neir> --edited-neir <b.neir> --strategy direct|dead_alloc --out-model <out.json> [--out-contract <ec.json>] [--out-verify <ver.json>]\n\
           nerune-neir bundle      --source <orig.ceru> --edited <ed.ceru> --fn <name> --out-dir <dir> [--strategy direct|dead_alloc] [--radius R] [--bundle-id ID]\n\
           nerune-neir replay      <bundle_dir>\n\
           nerune-neir migrate     (--legacy-ir <legacy.json> | --legacy-fixture <fixture.json>) --out <out>\n\
           nerune-neir upgrade-v2  --input <v1.neir> --out <v2.neir>\n\
           nerune-neir explain     <file.neir>\n\
           nerune-neir emit-arir   --input <file.ceru> --fn <name> [--name <id>] [--radius R] --out <out.arir>\n\
           nerune-neir emit-ciir   --input <file.ceru|file.arir> [--fn <name>] [--symbol <sym>] [--radius R] --out <out.ciir>\n\
           nerune-neir emit-opir   --input <file.ciir|file.model.json> [--reserved-dead K] [--memory-budget B] --out <out.opir>\n\
           nerune-neir inspect-ir  <file.arir|file.ciir|file.opir>\n\
           nerune-neir inspect-ciir <file.ciir>\n\
           nerune-neir verify-tiers --arir <a.arir> --ciir <b.ciir> --opir <c.opir>\n\
           nerune-neir link        --base <base.model.json> --obj <a.ciir> [--obj <b.ciir> ...] [--policy reject_overlap|analytic_disjoint|additive] [--radius R] [--reserve K] --out-model <out.model.json> [--out-report <report.json>]\n\
           nerune-neir inspect-chat-bundle <bundle_dir>\n\
           nerune-neir verify-s2   <common_semantic_ir_contract.json>\n\
           nerune-neir verify-overlay <overlay_bundle_dir> [--check-base-weights] [--base-model <dir>]\n\
           nerune-neir compile-deep --input <file.ceru> --fn <f1[,f2,...]> [--max-depth L] [--radius R] --out-neir <out.neir> [--out-source <recon.ceru>]\n\
           nerune-neir diff-verify --lhs <a.neir> --rhs <b.neir> [--radius R] [--eps E] [--mode ibp|diff_ibp|zonotope] [--max-boxes N]\n\
           nerune-neir identifiability <file.neir> [--radius R] [--probes N]\n\
           nerune-neir verified-iwsp --mode deep|looped --spec <spec.ceru> --spec-fn <name> --candidate <cand.ceru> --cand-fn <name> --lo <v0,...> --hi <v0,...> [--eps E] [--max-boxes N] [--max-depth L] [--grid-n G]\n\
           nerune-neir simplify --input <file.ceru|file.neir> [--fn <name>] --lo <v0,...> --hi <v0,...> [--eps E] [--max-boxes N] [--max-depth L] [--out-source <simp.ceru>] [--out-neir <simp.neir>] [--audit-identifiability]"
    );
}

fn flag_vals(args: &[String], name: &str) -> Vec<String> {
    args.windows(2)
        .filter(|w| w[0] == name)
        .map(|w| w[1].clone())
        .collect()
}

fn flag_val(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn require_flag(args: &[String], name: &str) -> Result<String, String> {
    flag_val(args, name).ok_or_else(|| format!("Missing required flag `{name}`"))
}

fn parse_strategy(s: &str) -> Result<PartialStrategy, String> {
    match s {
        "direct" | "direct_bundle_patch" => Ok(PartialStrategy::DirectBundlePatch),
        "dead_alloc" | "certified_dead_alloc" => Ok(PartialStrategy::CertifiedDeadAlloc),
        other => Err(format!(
            "Unsupported strategy `{other}` (expected `direct` or `dead_alloc`)"
        )),
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Err("No subcommand provided".to_string());
    }
    let cmd = args[1].as_str();
    let rest = &args[2..];

    match cmd {
        "from-source" => {
            let input = require_flag(rest, "--input")?;
            let fn_name = require_flag(rest, "--fn")?;
            let out = require_flag(rest, "--out")?;
            let radius: f64 = flag_val(rest, "--radius")
                .map(|s| s.parse().map_err(|_| format!("Invalid --radius `{s}`")))
                .transpose()?
                .unwrap_or(1.0);
            let src = fs::read_to_string(&input).map_err(|e| format!("Read `{input}`: {e}"))?;
            let src_digest = sha256_prefixed(src.as_bytes());
            let hir = cerune_lang::compile_to_ir(&src)
                .map_err(|d| format!("Cerune compile_to_ir failed: {d:?}"))?;
            let legacy_ir =
                compile_hir_to_semantic_ir(&hir, &fn_name, radius).map_err(|d| d.to_string())?;
            let neir = NeirDocument::from_semantic_ir(
                &legacy_ir,
                ActiveRepresentation::ExactPlanes,
                NeirProvenance {
                    origin_kind: "cerune_hir".to_string(),
                    source_digest_sha256: Some(src_digest.clone()),
                    parent_neir_digest_sha256: None,
                    model_digest_sha256: None,
                    tool_version: NERUNE_COMPILER_VERSION.to_string(),
                    cerune_rev: Some(CERUNE_PINNED_REV.to_string()),
                    history: vec![TransformStep {
                        step: 0,
                        pass: "nerune_neir_from_source".to_string(),
                        input_digests: vec![src_digest],
                        notes: format!("Compiled function `{fn_name}` from Cerune HIR"),
                    }],
                },
                0.0,
                "none",
                Vec::new(),
            )
            .map_err(|d| d.to_string())?;
            let text = neir.to_neir_text().map_err(|d| d.to_string())?;
            fs::write(&out, text).map_err(|e| format!("Write `{out}`: {e}"))?;
            println!("Wrote NEIR `{out}` ({})", neir.content_digest_sha256);
            Ok(())
        }
        "extract" => {
            let model_path = require_flag(rest, "--model")?;
            let fn_name = require_flag(rest, "--fn")?;
            let out = require_flag(rest, "--out")?;
            let radius: f64 = flag_val(rest, "--radius")
                .map(|s| s.parse().map_err(|_| format!("Invalid --radius `{s}`")))
                .transpose()?
                .unwrap_or(1.0);
            let mtext =
                fs::read_to_string(&model_path).map_err(|e| format!("Read `{model_path}`: {e}"))?;
            let model_art = ModelArtifactV1::from_json_text(&mtext).map_err(|d| d.to_string())?;
            let mlp = model_art.to_relu_mlp().map_err(|d| d.to_string())?;
            let legacy_ir = extract_ir_from_relu_mlp(&mlp, &fn_name, None, radius, 1.0e-7);

            let mut max_margin = 0.0_f64;
            let mut all_ok = true;
            for &idx in &legacy_ir.math_dead_indices {
                let l1 = mlp.row_l1_norm(idx);
                let b = mlp.b1[idx];
                let delta = recommended_f64_dead_margin(mlp.d_in, radius, l1, b);
                if radius * l1 + b > -delta {
                    all_ok = false;
                }
                max_margin = max_margin.max(delta);
            }
            let cert_method = if legacy_ir.math_dead_indices.is_empty() {
                "none"
            } else if all_ok {
                "l1_with_f64_margin"
            } else {
                "exact_l1_zero_margin"
            };
            let neir = NeirDocument::from_semantic_ir(
                &legacy_ir,
                ActiveRepresentation::ExactPlanes,
                NeirProvenance {
                    origin_kind: "relu_mlp_weights".to_string(),
                    source_digest_sha256: None,
                    parent_neir_digest_sha256: None,
                    model_digest_sha256: Some(model_art.content_digest_sha256.clone()),
                    tool_version: NERUNE_COMPILER_VERSION.to_string(),
                    cerune_rev: Some(CERUNE_PINNED_REV.to_string()),
                    history: vec![TransformStep {
                        step: 0,
                        pass: "nerune_neir_extract".to_string(),
                        input_digests: vec![model_art.content_digest_sha256],
                        notes: format!("Extracted NEIR with certification_method=`{cert_method}`"),
                    }],
                },
                max_margin,
                cert_method,
                Vec::new(),
            )
            .map_err(|d| d.to_string())?;
            let text = neir.to_neir_text().map_err(|d| d.to_string())?;
            fs::write(&out, text).map_err(|e| format!("Write `{out}`: {e}"))?;
            println!("Extracted NEIR `{out}` ({})", neir.content_digest_sha256);
            Ok(())
        }
        "inspect" => {
            let path = rest.first().ok_or("Missing <file.neir>")?;
            let text = fs::read_to_string(path).map_err(|e| format!("Read `{path}`: {e}"))?;
            let schema_tag = serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .and_then(|v| v.get("schema").and_then(|s| s.as_str()).map(str::to_string));
            if schema_tag.as_deref() == Some(NEIR_SCHEMA_V2) {
                let (neir, rep) =
                    NeirV2Document::from_neir_text(&text).map_err(|d| d.to_string())?;
                let summary = serde_json::json!({
                    "schema": neir.schema,
                    "ir_kind": neir.ir_kind,
                    "function": neir.function,
                    "domain": neir.domain,
                    "semantics": neir.semantics,
                    "guarantees": neir.guarantees,
                    "verifier_report": rep,
                    "content_digest_sha256": neir.content_digest_sha256,
                });
                println!("{}", serde_json::to_string_pretty(&summary).unwrap());
                return Ok(());
            }
            let (neir, rep) = NeirDocument::from_neir_text(&text).map_err(|d| d.to_string())?;
            let summary = serde_json::json!({
                "schema": neir.schema,
                "ir_kind": neir.ir_kind,
                "function": neir.function,
                "domain": neir.domain,
                "semantics": neir.semantics,
                "planes_count": neir.body.planes.len(),
                "bundles_count": neir.body.bundles.len(),
                "reserved_dead_count": neir.body.reserved_lanes.math_dead_indices.len(),
                "guarantees": neir.guarantees,
                "verifier_report": rep,
                "content_digest_sha256": neir.content_digest_sha256,
            });
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            Ok(())
        }
        "eval" => {
            let path = rest.first().ok_or("Missing <file.neir>")?;
            let pt_str = require_flag(rest, "--point")?;
            let pt: Vec<f64> = pt_str
                .split(',')
                .map(|s| {
                    s.trim()
                        .parse::<f64>()
                        .map_err(|_| format!("Invalid coordinate `{s}`"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let text = fs::read_to_string(path).map_err(|e| format!("Read `{path}`: {e}"))?;
            let schema_tag = serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .and_then(|v| v.get("schema").and_then(|s| s.as_str()).map(str::to_string));
            if schema_tag.as_deref() == Some(NEIR_SCHEMA_V2) {
                let (neir, _) =
                    NeirV2Document::from_neir_text(&text).map_err(|d| d.to_string())?;
                let vals = neir.evaluate_vec(&pt).map_err(|d| d.to_string())?;
                if vals.len() == 1 {
                    println!("{:.17}", vals[0]);
                } else {
                    println!("{}", serde_json::to_string(&vals).unwrap());
                }
                return Ok(());
            }
            let (neir, _) = NeirDocument::from_neir_text(&text).map_err(|d| d.to_string())?;
            let mode = match flag_val(rest, "--mode").as_deref() {
                None => neir.semantics.active_representation,
                Some("exact_planes") => ActiveRepresentation::ExactPlanes,
                Some("bundles") => ActiveRepresentation::Bundles,
                Some(other) => return Err(format!("Invalid --mode `{other}`")),
            };
            let val = neir
                .evaluate_with_mode(&pt, mode)
                .map_err(|d| d.to_string())?;
            println!("{val:.17}");
            Ok(())
        }
        "verify" => {
            let path = rest.first().ok_or("Missing <file.neir>")?;
            let text = fs::read_to_string(path).map_err(|e| format!("Read `{path}`: {e}"))?;
            let schema_tag = serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .and_then(|v| v.get("schema").and_then(|s| s.as_str()).map(str::to_string));
            if schema_tag.as_deref() == Some(NEIR_SCHEMA_V2) {
                let (_, rep) =
                    NeirV2Document::from_neir_text(&text).map_err(|d| d.to_string())?;
                println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                return Ok(());
            }
            let (neir, rep) = NeirDocument::from_neir_text(&text).map_err(|d| d.to_string())?;
            let model_opt = match flag_val(rest, "--model") {
                Some(mp) => {
                    let mt = fs::read_to_string(&mp).map_err(|e| format!("Read `{mp}`: {e}"))?;
                    Some(ModelArtifactV1::from_json_text(&mt).map_err(|d| d.to_string())?)
                }
                None => None,
            };
            let ec_opt = match flag_val(rest, "--edit-contract") {
                Some(ep) => {
                    let et = fs::read_to_string(&ep).map_err(|e| format!("Read `{ep}`: {e}"))?;
                    let ec: EditContractArtifactV1 =
                        serde_json::from_str(&et).map_err(|e| format!("Parse `{ep}`: {e}"))?;
                    ec.verify().map_err(|d| d.to_string())?;
                    Some(ec)
                }
                None => None,
            };
            if let Some(cp) = flag_val(rest, "--certificate") {
                let ct = fs::read_to_string(&cp).map_err(|e| format!("Read `{cp}`: {e}"))?;
                let cert: CertificateArtifactV1 =
                    serde_json::from_str(&ct).map_err(|e| format!("Parse `{cp}`: {e}"))?;
                cert.verify_against(&neir, model_opt.as_ref(), ec_opt.as_ref())
                    .map_err(|d| d.to_string())?;
            }
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
            Ok(())
        }
        "to-source" => {
            let path = rest.first().ok_or("Missing <file.neir>")?;
            let out = require_flag(rest, "--out")?;
            let gran = match flag_val(rest, "--granularity").as_deref() {
                None | Some("exact_planes") => SourceEmissionGranularity::ExactPlanes,
                Some("bundles") => SourceEmissionGranularity::Bundles,
                Some(other) => return Err(format!("Invalid --granularity `{other}`")),
            };
            let text = fs::read_to_string(path).map_err(|e| format!("Read `{path}`: {e}"))?;
            let (neir, _) = NeirDocument::from_neir_text(&text).map_err(|d| d.to_string())?;
            let legacy_ir = neir.to_semantic_ir().map_err(|d| d.to_string())?;
            let src = reconstruct_cerune_source(&legacy_ir, gran);
            fs::write(&out, src).map_err(|e| format!("Write `{out}`: {e}"))?;
            println!("Reconstructed Cerune source `{out}`");
            Ok(())
        }
        "to-model" => {
            let path = rest.first().ok_or("Missing <file.neir>")?;
            let out = require_flag(rest, "--out")?;
            let max_hidden: usize = flag_val(rest, "--max-hidden")
                .map(|s| s.parse().map_err(|_| format!("Invalid --max-hidden `{s}`")))
                .transpose()?
                .unwrap_or(16);
            let reserved_dead: usize = flag_val(rest, "--reserved-dead")
                .map(|s| s.parse().map_err(|_| format!("Invalid --reserved-dead `{s}`")))
                .transpose()?
                .unwrap_or(2);
            let text = fs::read_to_string(path).map_err(|e| format!("Read `{path}`: {e}"))?;
            let (neir, _) = NeirDocument::from_neir_text(&text).map_err(|d| d.to_string())?;
            let legacy_ir = neir.to_semantic_ir().map_err(|d| d.to_string())?;
            let cfg = SingleLayerReLUBackendConfig {
                max_hidden_units: max_hidden,
                reserved_dead_lanes: reserved_dead,
                dead_lane_bias: -50.0,
            };
            let (mlp, rep) = lower_ir_to_relu_mlp(&legacy_ir, &cfg).map_err(|d| d.to_string())?;
            let art = ModelArtifactV1::from_relu_mlp(
                &mlp,
                None,
                Some(ReservedMetadataV1 {
                    reserved_dead_lanes: rep.reserved_dead_indices,
                    deep_dead_chains: Vec::new(),
                    dead_lane_bias: Some(-50.0),
                }),
                ModelProvenanceV1 {
                    created_by: NERUNE_COMPILER_VERSION.to_string(),
                    parent_model_digest_sha256: None,
                    neir_digest_sha256: Some(neir.content_digest_sha256),
                },
            )
            .map_err(|d| d.to_string())?;
            fs::write(&out, art.to_json_text().map_err(|d| d.to_string())?)
                .map_err(|e| format!("Write `{out}`: {e}"))?;
            println!("Wrote ModelArtifactV1 `{out}` ({})", art.content_digest_sha256);
            Ok(())
        }
        "diff" => {
            let orig_path = require_flag(rest, "--orig")?;
            let edited_path = require_flag(rest, "--edited")?;
            let out = require_flag(rest, "--out")?;
            let (orig, _) = NeirDocument::from_neir_text(
                &fs::read_to_string(&orig_path).map_err(|e| format!("Read `{orig_path}`: {e}"))?,
            )
            .map_err(|d| d.to_string())?;
            let (edited, _) = NeirDocument::from_neir_text(
                &fs::read_to_string(&edited_path)
                    .map_err(|e| format!("Read `{edited_path}`: {e}"))?,
            )
            .map_err(|d| d.to_string())?;
            let (diff_art, _) =
                SemanticDiffArtifactV1::from_neir_pair(&orig, &edited).map_err(|d| d.to_string())?;
            fs::write(&out, to_canonical_json_string(&diff_art).map_err(|d| d.to_string())?)
                .map_err(|e| format!("Write `{out}`: {e}"))?;
            println!("Wrote semantic diff `{out}` ({})", diff_art.content_digest_sha256);
            Ok(())
        }
        "patch" => {
            let model_path = require_flag(rest, "--model")?;
            let orig_path = require_flag(rest, "--orig-neir")?;
            let edited_path = require_flag(rest, "--edited-neir")?;
            let strategy = parse_strategy(&require_flag(rest, "--strategy")?)?;
            let out_model = require_flag(rest, "--out-model")?;

            let model_art = ModelArtifactV1::from_json_text(
                &fs::read_to_string(&model_path)
                    .map_err(|e| format!("Read `{model_path}`: {e}"))?,
            )
            .map_err(|d| d.to_string())?;
            let orig_mlp = model_art.to_relu_mlp().map_err(|d| d.to_string())?;
            let (orig_neir, orig_rep) = NeirDocument::from_neir_text(
                &fs::read_to_string(&orig_path).map_err(|e| format!("Read `{orig_path}`: {e}"))?,
            )
            .map_err(|d| d.to_string())?;
            let (edited_neir, _) = NeirDocument::from_neir_text(
                &fs::read_to_string(&edited_path)
                    .map_err(|e| format!("Read `{edited_path}`: {e}"))?,
            )
            .map_err(|d| d.to_string())?;

            let (diff_art, raw_diff) = SemanticDiffArtifactV1::from_neir_pair(&orig_neir, &edited_neir)
                .map_err(|d| d.to_string())?;
            let orig_ir = orig_neir.to_semantic_ir().map_err(|d| d.to_string())?;
            let edited_ir = edited_neir.to_semantic_ir().map_err(|d| d.to_string())?;

            let patched_mlp = apply_partial_patch(&orig_mlp, &orig_ir, &raw_diff, strategy)
                .map_err(|d| d.to_string())?;
            let strat_name = match strategy {
                PartialStrategy::DirectBundlePatch => "direct_bundle_patch",
                PartialStrategy::CertifiedDeadAlloc => "certified_dead_alloc",
            };
            let patched_art = ModelArtifactV1::from_relu_mlp(
                &patched_mlp,
                model_art.training_metadata.clone(),
                model_art.reserved_metadata.clone(),
                ModelProvenanceV1 {
                    created_by: format!("{NERUNE_COMPILER_VERSION}/{strat_name}"),
                    parent_model_digest_sha256: Some(model_art.content_digest_sha256.clone()),
                    neir_digest_sha256: Some(edited_neir.content_digest_sha256.clone()),
                },
            )
            .map_err(|d| d.to_string())?;
            fs::write(&out_model, patched_art.to_json_text().map_err(|d| d.to_string())?)
                .map_err(|e| format!("Write `{out_model}`: {e}"))?;

            let contract = EditContractArtifactV1::new(
                strat_name,
                orig_neir.content_digest_sha256.clone(),
                edited_neir.content_digest_sha256.clone(),
                diff_art.content_digest_sha256.clone(),
                orig_neir.domain.radius,
                Some(orig_neir.domain.radius * 2.0),
                0.04,
                1.0e-6,
                1.0e-6,
            )
            .map_err(|d| d.to_string())?;
            if let Some(cp) = flag_val(rest, "--out-contract") {
                fs::write(&cp, to_canonical_json_string(&contract).map_err(|d| d.to_string())?)
                    .map_err(|e| format!("Write `{cp}`: {e}"))?;
            }
            if let Some(vp) = flag_val(rest, "--out-verify") {
                let pts_id = make_eval_grid_2d(21, orig_neir.domain.radius);
                let eib_id = evaluate_prefrozen_eib(
                    "ID",
                    &orig_mlp,
                    &patched_mlp,
                    &orig_ir,
                    &edited_ir,
                    &raw_diff,
                    &pts_id,
                    0.04,
                    1.0e-6,
                );
                let ver = VerificationArtifactV1 {
                    schema: VERIFICATION_SCHEMA_V1.to_string(),
                    target_bindings: VerificationTargetBindingsV1 {
                        orig_neir_digest_sha256: orig_neir.content_digest_sha256,
                        edited_neir_digest_sha256: Some(edited_neir.content_digest_sha256),
                        orig_model_digest_sha256: Some(model_art.content_digest_sha256),
                        patched_model_digest_sha256: Some(patched_art.content_digest_sha256.clone()),
                        edit_contract_digest_sha256: Some(contract.content_digest_sha256),
                    },
                    verification_regime: "empirical_finite_grid_plus_structural_verifier".to_string(),
                    passed: eib_id.passed,
                    three_way_id: None,
                    three_way_ood: None,
                    eib_id: Some(eib_id),
                    eib_ood: None,
                    reconstructed_source_check: None,
                    neir_verifier_report: orig_rep,
                    notes: vec!["Patched via nerune-neir CLI".to_string()],
                    content_digest_sha256: String::new(),
                }
                .finalize()
                .map_err(|d| d.to_string())?;
                fs::write(&vp, to_canonical_json_string(&ver).map_err(|d| d.to_string())?)
                    .map_err(|e| format!("Write `{vp}`: {e}"))?;
            }
            println!(
                "Patched model `{out_model}` ({})",
                patched_art.content_digest_sha256
            );
            Ok(())
        }
        "bundle" => {
            let src_path = require_flag(rest, "--source")?;
            let ed_path = require_flag(rest, "--edited")?;
            let fn_name = require_flag(rest, "--fn")?;
            let out_dir = PathBuf::from(require_flag(rest, "--out-dir")?);
            let strategy = match flag_val(rest, "--strategy") {
                Some(s) => parse_strategy(&s)?,
                None => PartialStrategy::DirectBundlePatch,
            };
            let radius: f64 = flag_val(rest, "--radius")
                .map(|s| s.parse().map_err(|_| format!("Invalid --radius `{s}`")))
                .transpose()?
                .unwrap_or(1.0);
            let bundle_id =
                flag_val(rest, "--bundle-id").unwrap_or_else(|| "neir_cli_bundle".to_string());
            let src = fs::read_to_string(&src_path).map_err(|e| format!("Read `{src_path}`: {e}"))?;
            let ed = fs::read_to_string(&ed_path).map_err(|e| format!("Read `{ed_path}`: {e}"))?;
            let cfg = BundleGenerationConfig {
                bundle_id,
                function_name: fn_name,
                domain_radius: radius,
                strategy,
                ..Default::default()
            };
            let manifest = generate_full_observation_bundle(&src, &ed, &cfg, &out_dir)
                .map_err(|d| d.to_string())?;
            println!(
                "Generated bundle `{}` (outcome={}, {} artifacts)",
                out_dir.display(),
                manifest.outcome,
                manifest.artifacts.len()
            );
            Ok(())
        }
        "replay" => {
            let dir = PathBuf::from(rest.first().ok_or("Missing <bundle_dir>")?);
            let rep = replay_observation_bundle(&dir).map_err(|d| d.to_string())?;
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
            Ok(())
        }
        "migrate" => {
            let out = require_flag(rest, "--out")?;
            if let Some(leg_ir) = flag_val(rest, "--legacy-ir") {
                let text =
                    fs::read_to_string(&leg_ir).map_err(|e| format!("Read `{leg_ir}`: {e}"))?;
                let neir = migrate_legacy_semantic_ir_json(&text).map_err(|d| d.to_string())?;
                fs::write(&out, neir.to_neir_text().map_err(|d| d.to_string())?)
                    .map_err(|e| format!("Write `{out}`: {e}"))?;
                println!(
                    "Migrated legacy IR `{leg_ir}` -> `{out}` ({})",
                    neir.content_digest_sha256
                );
                Ok(())
            } else if let Some(leg_fx) = flag_val(rest, "--legacy-fixture") {
                let text =
                    fs::read_to_string(&leg_fx).map_err(|e| format!("Read `{leg_fx}`: {e}"))?;
                let fx: ExportedPythonModelFixture =
                    serde_json::from_str(&text).map_err(|e| format!("Parse `{leg_fx}`: {e}"))?;
                let art = ModelArtifactV1::from_legacy_python_fixture(&fx)
                    .map_err(|d| d.to_string())?;
                fs::write(&out, art.to_json_text().map_err(|d| d.to_string())?)
                    .map_err(|e| format!("Write `{out}`: {e}"))?;
                println!(
                    "Migrated legacy fixture `{leg_fx}` -> `{out}` ({})",
                    art.content_digest_sha256
                );
                Ok(())
            } else {
                Err("Specify either `--legacy-ir <file>` or `--legacy-fixture <file>`".to_string())
            }
        }
        "upgrade-v2" => {
            let input = require_flag(rest, "--input")?;
            let out = require_flag(rest, "--out")?;
            let text = fs::read_to_string(&input).map_err(|e| format!("Read `{input}`: {e}"))?;
            let (v1, _) = NeirDocument::from_neir_text(&text).map_err(|d| d.to_string())?;
            let v2 = NeirV2Document::from_v1(&v1).map_err(|d| d.to_string())?;
            fs::write(&out, v2.to_neir_text().map_err(|d| d.to_string())?)
                .map_err(|e| format!("Write `{out}`: {e}"))?;
            println!(
                "Upgraded NEIR v1 `{input}` -> NEIR v2 `{out}` ({})",
                v2.content_digest_sha256
            );
            Ok(())
        }
        "explain" => {
            let path = rest.first().ok_or("Missing <file.neir>")?;
            let text = fs::read_to_string(path).map_err(|e| format!("Read `{path}`: {e}"))?;
            let v2 = if text.contains(NEIR_SCHEMA_V2) {
                let (doc, _) = NeirV2Document::from_neir_text(&text).map_err(|d| d.to_string())?;
                doc
            } else {
                let (v1, _) = NeirDocument::from_neir_text(&text).map_err(|d| d.to_string())?;
                NeirV2Document::from_v1(&v1).map_err(|d| d.to_string())?
            };
            print!("{}", v2.explain_human_readable());
            Ok(())
        }
        "emit-arir" => {
            let input = require_flag(rest, "--input")?;
            let fn_name = require_flag(rest, "--fn")?;
            let out = require_flag(rest, "--out")?;
            let name = flag_val(rest, "--name").unwrap_or_else(|| fn_name.clone());
            let radius: f64 = flag_val(rest, "--radius")
                .map(|s| s.parse().map_err(|_| format!("Invalid --radius `{s}`")))
                .transpose()?
                .unwrap_or(1.0);
            let src = fs::read_to_string(&input).map_err(|e| format!("Read `{input}`: {e}"))?;
            let doc = ArirDocument::from_cerune_source(&name, &src, &fn_name, radius)
                .map_err(|d| d.to_string())?;
            let text = print_arir(&doc);
            fs::write(&out, &text).map_err(|e| format!("Write `{out}`: {e}"))?;
            println!(
                "Wrote `.arir` (S2) `{out}` (algorithm={}, rules={})",
                doc.name,
                doc.rules.len()
            );
            Ok(())
        }
        "emit-ciir" => {
            let input = require_flag(rest, "--input")?;
            let out = require_flag(rest, "--out")?;
            let raw = fs::read_to_string(&input).map_err(|e| format!("Read `{input}`: {e}"))?;
            let obj = if input.ends_with(".arir") || raw.contains("arir v1 algorithm ") {
                let arir = parse_arir(&raw)?;
                let mut o = arir.lower_to_ciir();
                if let Some(sym) = flag_val(rest, "--symbol") {
                    o.symbol = sym;
                }
                o
            } else {
                let fn_name = require_flag(rest, "--fn")?;
                let symbol = require_flag(rest, "--symbol")?;
                let radius: f64 = flag_val(rest, "--radius")
                    .map(|s| s.parse().map_err(|_| format!("Invalid --radius `{s}`")))
                    .transpose()?
                    .unwrap_or(1.0);
                NeuralObject::from_cerune_source(&symbol, &raw, &fn_name, radius)
                    .map_err(|d| d.to_string())?
            };
            let text = print_ciir(&obj);
            fs::write(&out, &text).map_err(|e| format!("Write `{out}`: {e}"))?;
            println!(
                "Wrote `.ciir` (S1) `{out}` (symbol={}, planes={}, required_slots={})",
                obj.symbol,
                obj.planes.len(),
                obj.required_slots()
            );
            Ok(())
        }
        "emit-opir" => {
            let input = require_flag(rest, "--input")?;
            let out = require_flag(rest, "--out")?;
            let reserved_dead: usize = flag_val(rest, "--reserved-dead")
                .map(|s| s.parse().map_err(|_| format!("Invalid --reserved-dead `{s}`")))
                .transpose()?
                .unwrap_or(0);
            let memory_budget: usize = flag_val(rest, "--memory-budget")
                .map(|s| s.parse().map_err(|_| format!("Invalid --memory-budget `{s}`")))
                .transpose()?
                .unwrap_or(65536);
            let raw = fs::read_to_string(&input).map_err(|e| format!("Read `{input}`: {e}"))?;
            let opir = if input.ends_with(".ciir") || raw.contains("ciir v1 object ") {
                let obj = parse_ciir(&raw)?;
                OpirDocument::lower_from_ciir(&obj, reserved_dead, memory_budget)?
            } else {
                let art = ModelArtifactV1::from_json_text(&raw).map_err(|d| d.to_string())?;
                let mlp = art.to_relu_mlp().map_err(|d| d.to_string())?;
                OpirDocument::from_relu_mlp(&input, &mlp, memory_budget)?
            };
            let text = print_opir(&opir);
            fs::write(&out, &text).map_err(|e| format!("Write `{out}`: {e}"))?;
            println!(
                "Wrote `.opir` (S0) `{out}` (nodes={}, mem={}B/{}B)",
                opir.nodes.len(),
                opir.estimated_memory_bytes(),
                opir.memory_budget_bytes
            );
            Ok(())
        }
        "inspect-ir" => {
            let path = rest.first().ok_or("Missing <file.arir|file.ciir|file.opir>")?;
            let raw = fs::read_to_string(path).map_err(|e| format!("Read `{path}`: {e}"))?;
            let summary = if path.ends_with(".arir") || raw.contains("arir v1 algorithm ") {
                let doc = parse_arir(&raw)?;
                serde_json::json!({
                    "tier": "S2",
                    "format": "nerune-arir-v1",
                    "name": doc.name,
                    "origin_kind": doc.origin_kind,
                    "origin_ref": doc.origin_ref,
                    "inputs": doc.param_names,
                    "domain_radius": doc.domain_radius,
                    "guarantee": doc.guarantee,
                    "rules_count": doc.rules.len(),
                })
            } else if path.ends_with(".ciir") || raw.contains("ciir v1 object ") {
                let obj = parse_ciir(&raw)?;
                serde_json::json!({
                    "tier": "S1",
                    "format": "nerune-ciir-v1",
                    "symbol": obj.symbol,
                    "origin": obj.origin,
                    "input_dim": obj.input_dim,
                    "domain_radius": obj.domain_radius,
                    "planes_count": obj.planes.len(),
                    "required_slots": obj.required_slots(),
                })
            } else if path.ends_with(".opir") || raw.contains("opir v1 graph ") {
                let opir = parse_opir(&raw)?;
                serde_json::json!({
                    "tier": "S0",
                    "format": "nerune-opir-v1",
                    "name": opir.name,
                    "reduction_order": opir.reduction_order,
                    "nodes_count": opir.nodes.len(),
                    "estimated_memory_bytes": opir.estimated_memory_bytes(),
                    "memory_budget_bytes": opir.memory_budget_bytes,
                    "output_id": opir.output_id,
                })
            } else {
                return Err(format!("Unrecognized Nerune text IR format in `{path}`"));
            };
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            Ok(())
        }
        "inspect-ciir" => {
            let path = rest.first().ok_or("Missing <file.ciir>")?;
            let text = fs::read_to_string(path).map_err(|e| format!("Read `{path}`: {e}"))?;
            let obj = parse_ciir(&text)?;
            let summary = serde_json::json!({
                "format": "nerune-ciir-v1",
                "symbol": obj.symbol,
                "origin": obj.origin,
                "input_dim": obj.input_dim,
                "domain_radius": obj.domain_radius,
                "delta_global_b": obj.delta_global_b,
                "planes_count": obj.planes.len(),
                "required_slots": obj.required_slots(),
            });
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            Ok(())
        }
        "verify-tiers" => {
            let arir_path = require_flag(rest, "--arir")?;
            let ciir_path = require_flag(rest, "--ciir")?;
            let opir_path = require_flag(rest, "--opir")?;
            let arir = parse_arir(
                &fs::read_to_string(&arir_path).map_err(|e| format!("Read `{arir_path}`: {e}"))?,
            )?;
            let ciir = parse_ciir(
                &fs::read_to_string(&ciir_path).map_err(|e| format!("Read `{ciir_path}`: {e}"))?,
            )?;
            let opir = parse_opir(
                &fs::read_to_string(&opir_path).map_err(|e| format!("Read `{opir_path}`: {e}"))?,
            )?;
            let rep = verify_three_tier_equivalence(&arir, &ciir, &opir, 1.0e-12)?;
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
            if !rep.all_tiers_equivalent {
                return Err("3-tier equivalence check FAILED".to_string());
            }
            Ok(())
        }
        "link" => {
            let base_path = require_flag(rest, "--base")?;
            let obj_paths = flag_vals(rest, "--obj");
            if obj_paths.is_empty() {
                return Err("Specify at least one `--obj <file.ciir>`".to_string());
            }
            let out_model = require_flag(rest, "--out-model")?;
            let out_report = flag_val(rest, "--out-report");
            let radius: f64 = flag_val(rest, "--radius")
                .map(|s| s.parse().map_err(|_| format!("Invalid --radius `{s}`")))
                .transpose()?
                .unwrap_or(1.0);
            let reserve: usize = flag_val(rest, "--reserve")
                .map(|s| s.parse().map_err(|_| format!("Invalid --reserve `{s}`")))
                .transpose()?
                .unwrap_or(0);
            let policy = match flag_val(rest, "--policy").as_deref().unwrap_or("analytic_disjoint")
            {
                "reject_overlap" => ConflictPolicy::RejectOverlap,
                "analytic_disjoint" => ConflictPolicy::RequireAnalyticDisjoint,
                "additive" => ConflictPolicy::AllowAdditive,
                other => {
                    return Err(format!(
                        "Unsupported --policy `{other}` (expected reject_overlap|analytic_disjoint|additive)"
                    ));
                }
            };

            let base_text =
                fs::read_to_string(&base_path).map_err(|e| format!("Read `{base_path}`: {e}"))?;
            let base_art =
                ModelArtifactV1::from_json_text(&base_text).map_err(|d| d.to_string())?;
            let base_mlp = base_art.to_relu_mlp().map_err(|d| d.to_string())?;

            let mut objs = Vec::with_capacity(obj_paths.len());
            for p in &obj_paths {
                let raw = fs::read_to_string(p).map_err(|e| format!("Read `{p}`: {e}"))?;
                objs.push(parse_ciir(&raw)?);
            }
            let inputs: Vec<LinkInput<'_>> = objs
                .iter()
                .map(|o| LinkInput {
                    object: o,
                    relocation: None,
                })
                .collect();

            let linked = link_static(&base_mlp, &inputs, policy, radius, reserve)
                .map_err(|e| format!("Link failed: {e:?}"))?;
            let snap = linked.allocator.inspect();
            let linked_art = ModelArtifactV1::from_relu_mlp(
                &linked.allocator.model,
                None,
                Some(ReservedMetadataV1 {
                    reserved_dead_lanes: linked
                        .allocator
                        .slots
                        .iter()
                        .enumerate()
                        .filter_map(|(i, s)| {
                            matches!(s, nerune_bidir_exp::neural_linker::SlotState::Reserved)
                                .then_some(i)
                        })
                        .collect(),
                    deep_dead_chains: Vec::new(),
                    dead_lane_bias: Some(-50.0),
                }),
                ModelProvenanceV1 {
                    created_by: format!("{NERUNE_COMPILER_VERSION}/neural_linker"),
                    parent_model_digest_sha256: Some(base_art.content_digest_sha256),
                    neir_digest_sha256: None,
                },
            )
            .map_err(|d| d.to_string())?;
            fs::write(
                &out_model,
                linked_art.to_json_text().map_err(|d| d.to_string())?,
            )
            .map_err(|e| format!("Write `{out_model}`: {e}"))?;

            let report_json = serde_json::json!({
                "linked_model_digest_sha256": linked_art.content_digest_sha256,
                "allocator_snapshot": snap,
                "verification_report": linked.report,
            });
            if let Some(rp) = out_report {
                fs::write(&rp, serde_json::to_string_pretty(&report_json).unwrap() + "\n")
                    .map_err(|e| format!("Write `{rp}`: {e}"))?;
            }
            println!(
                "Linked {} `.ciir` object(s) -> `{out_model}` (max_err={:.3e}, joint_inv_leak={:.3e})",
                objs.len(),
                linked.report.max_abs_err_all,
                linked.report.max_abs_leakage_on_joint_invariant
            );
            Ok(())
        }
        "inspect-chat-bundle" => {
            let dir_str = rest
                .first()
                .ok_or_else(|| "Usage: nerune-neir inspect-chat-bundle <bundle_dir>".to_string())?;
            let report = verify_tiny_chat_bundle_dir(&PathBuf::from(dir_str))?;
            println!(
                "{}",
                serde_json::to_string_pretty(&report)
                    .map_err(|e| format!("Serialize report: {e}"))?
            );
            Ok(())
        }
        "verify-s2" => {
            let path_str = rest
                .first()
                .ok_or_else(|| "Usage: nerune-neir verify-s2 <contract.json>".to_string())?;
            let raw = fs::read_to_string(path_str)
                .map_err(|e| format!("Read `{path_str}`: {e}"))?;
            let report = verify_common_ir_json_str(&raw);
            println!(
                "{}",
                serde_json::to_string_pretty(&report)
                    .map_err(|e| format!("Serialize report: {e}"))?
            );
            if report.valid && report.content_digest_verified {
                Ok(())
            } else {
                Err(format!(
                    "Common Semantic IR verification failed ({} error(s))",
                    report.errors.len()
                ))
            }
        }
        "verify-overlay" => {
            let dir_str = rest.first().ok_or_else(|| {
                "Usage: nerune-neir verify-overlay <overlay_bundle_dir> [--check-base-weights] [--base-model <dir>]".to_string()
            })?;
            let flags = &rest[1..];
            let check_base_weights = flags.iter().any(|a| a == "--check-base-weights");
            let base_override = flag_val(flags, "--base-model").map(PathBuf::from);
            let report = verify_overlay_bundle_dir(
                &PathBuf::from(dir_str),
                check_base_weights,
                base_override.as_deref(),
            );
            println!(
                "{}",
                serde_json::to_string_pretty(&report)
                    .map_err(|e| format!("Serialize report: {e}"))?
            );
            if report.valid {
                Ok(())
            } else {
                Err(format!(
                    "Overlay bundle verification failed ({} error(s))",
                    report.errors.len()
                ))
            }
        }
        "compile-deep" => {
            let input = require_flag(rest, "--input")?;
            let fn_list_str = require_flag(rest, "--fn")?;
            let out_neir = require_flag(rest, "--out-neir")?;
            let out_source = flag_val(rest, "--out-source");
            let max_depth: usize = flag_val(rest, "--max-depth")
                .map(|s| s.parse().map_err(|_| format!("Invalid --max-depth `{s}`")))
                .transpose()?
                .unwrap_or(8);
            let radius: f64 = flag_val(rest, "--radius")
                .map(|s| s.parse().map_err(|_| format!("Invalid --radius `{s}`")))
                .transpose()?
                .unwrap_or(1.0);
            let fn_names: Vec<&str> = fn_list_str
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            if fn_names.is_empty() {
                return Err("Empty --fn list".to_string());
            }
            let src = fs::read_to_string(&input).map_err(|e| format!("Read `{input}`: {e}"))?;
            let src_digest = sha256_prefixed(src.as_bytes());
            let hir = cerune_lang::compile_to_ir(&src)
                .map_err(|d| format!("Cerune compile_to_ir failed: {d:?}"))?;
            let mlp = compile_multi_output_hir_to_deep_mlp(&hir, &fn_names, max_depth)
                .map_err(|d| d.to_string())?;
            let primary_name = fn_names[0];
            let neir_v2 = NeirV2Document::from_deep_relu_mlp(
                &mlp,
                primary_name,
                radius,
                Some(src_digest),
            )
            .map_err(|d| d.to_string())?;
            fs::write(&out_neir, neir_v2.to_neir_text().map_err(|d| d.to_string())?)
                .map_err(|e| format!("Write `{out_neir}`: {e}"))?;
            if let Some(src_path) = out_source {
                let recon = reconstruct_deep_cerune_source(&mlp, primary_name, radius, true);
                fs::write(&src_path, &recon.cerune_source)
                    .map_err(|e| format!("Write `{src_path}`: {e}"))?;
                println!(
                    "Compiled deep MLP (depth={}, d_in={}, d_out={}) -> `{out_neir}` ({}) & `{src_path}` (t8_dead_pruned={}, t8_always_on={})",
                    mlp.hidden_depth(),
                    mlp.d_in,
                    mlp.output_dim(),
                    neir_v2.content_digest_sha256,
                    recon.t8_dead_pruned_count,
                    recon.t8_always_on_folded_count
                );
            } else {
                println!(
                    "Compiled deep MLP (depth={}, d_in={}, d_out={}) -> `{out_neir}` ({})",
                    mlp.hidden_depth(),
                    mlp.d_in,
                    mlp.output_dim(),
                    neir_v2.content_digest_sha256
                );
            }
            Ok(())
        }
        "diff-verify" => {
            let lhs_path = require_flag(rest, "--lhs")?;
            let rhs_path = require_flag(rest, "--rhs")?;
            let radius: f64 = flag_val(rest, "--radius")
                .map(|s| s.parse().map_err(|_| format!("Invalid --radius `{s}`")))
                .transpose()?
                .unwrap_or(1.0);
            let eps: f64 = flag_val(rest, "--eps")
                .map(|s| s.parse().map_err(|_| format!("Invalid --eps `{s}`")))
                .transpose()?
                .unwrap_or(1.0e-9);
            let max_boxes: usize = flag_val(rest, "--max-boxes")
                .map(|s| s.parse().map_err(|_| format!("Invalid --max-boxes `{s}`")))
                .transpose()?
                .unwrap_or(256);
            let mode = match flag_val(rest, "--mode").as_deref().unwrap_or("zonotope") {
                "ibp" | "naive_ibp" => DiffVerifyMode::NaiveIndependentIbp,
                "diff_ibp" | "coupled_ibp" => DiffVerifyMode::CoupledDiffIbp,
                "zonotope" | "diff_zonotope" => DiffVerifyMode::DifferentialZonotope,
                other => {
                    return Err(format!(
                        "Unsupported --mode `{other}` (expected ibp|diff_ibp|zonotope)"
                    ));
                }
            };
            let load_deep = |p: &str| -> Result<nerune_bidir_exp::deep_model::DeepReLUMLP, String> {
                let txt = fs::read_to_string(p).map_err(|e| format!("Read `{p}`: {e}"))?;
                let (doc, _) =
                    NeirV2Document::from_neir_text(&txt).map_err(|d| d.to_string())?;
                doc.to_deep_relu_mlp().map_err(|d| d.to_string())
            };
            let ma = load_deep(&lhs_path)?;
            let mb = load_deep(&rhs_path)?;
            let rep = verify_differential_equivalence_hypercube(&ma, &mb, radius, eps, mode, max_boxes)
                .map_err(|d| d.to_string())?;
            println!(
                "{}",
                serde_json::to_string_pretty(&rep)
                    .map_err(|e| format!("Serialize report: {e}"))?
            );
            if rep.status == DiffVerifyStatus::VerifiedEquivalent {
                Ok(())
            } else {
                Err(format!(
                    "Differential verification did not certify equivalence: {:?} (ub={:.3e})",
                    rep.status, rep.max_diff_upper_bound
                ))
            }
        }
        "identifiability" => {
            let path_str = rest.first().ok_or_else(|| {
                "Usage: nerune-neir identifiability <file.neir> [--radius R] [--probes N]"
                    .to_string()
            })?;
            let flags = &rest[1..];
            let radius: f64 = flag_val(flags, "--radius")
                .map(|s| s.parse().map_err(|_| format!("Invalid --radius `{s}`")))
                .transpose()?
                .unwrap_or(1.0);
            let probes: usize = flag_val(flags, "--probes")
                .map(|s| s.parse().map_err(|_| format!("Invalid --probes `{s}`")))
                .transpose()?
                .unwrap_or(128);
            let txt = fs::read_to_string(path_str).map_err(|e| format!("Read `{path_str}`: {e}"))?;
            let (doc, _) = NeirV2Document::from_neir_text(&txt).map_err(|d| d.to_string())?;
            let mlp = doc.to_deep_relu_mlp().map_err(|d| d.to_string())?;
            let rep = audit_local_identifiability(&mlp, radius, probes, 1.0e-9);
            println!(
                "{}",
                serde_json::to_string_pretty(&rep)
                    .map_err(|e| format!("Serialize report: {e}"))?
            );
            Ok(())
        }
        "verified-iwsp" => {
            let mode = require_flag(rest, "--mode")?;
            let spec_path = require_flag(rest, "--spec")?;
            let spec_fn = require_flag(rest, "--spec-fn")?;
            let cand_path = require_flag(rest, "--candidate")?;
            let cand_fn = require_flag(rest, "--cand-fn")?;
            let lo_str = require_flag(rest, "--lo")?;
            let hi_str = require_flag(rest, "--hi")?;
            let parse_vec = |raw: &str, name: &str| -> Result<Vec<f64>, String> {
                raw.split(',')
                    .map(|s| {
                        s.trim()
                            .parse::<f64>()
                            .map_err(|_| format!("Invalid {name} coordinate `{s}`"))
                    })
                    .collect()
            };
            let lo = parse_vec(&lo_str, "--lo")?;
            let hi = parse_vec(&hi_str, "--hi")?;
            let eps: f64 = flag_val(rest, "--eps")
                .map(|s| s.parse().map_err(|_| format!("Invalid --eps `{s}`")))
                .transpose()?
                .unwrap_or(1.0e-6);
            let max_boxes: usize = flag_val(rest, "--max-boxes")
                .map(|s| s.parse().map_err(|_| format!("Invalid --max-boxes `{s}`")))
                .transpose()?
                .unwrap_or(256);
            let max_depth: usize = flag_val(rest, "--max-depth")
                .map(|s| s.parse().map_err(|_| format!("Invalid --max-depth `{s}`")))
                .transpose()?
                .unwrap_or(4);
            let grid_n: usize = flag_val(rest, "--grid-n")
                .map(|s| s.parse().map_err(|_| format!("Invalid --grid-n `{s}`")))
                .transpose()?
                .unwrap_or(3);

            let spec_src =
                fs::read_to_string(&spec_path).map_err(|e| format!("Read `{spec_path}`: {e}"))?;
            let cand_src =
                fs::read_to_string(&cand_path).map_err(|e| format!("Read `{cand_path}`: {e}"))?;
            let spec_hir = cerune_lang::compile_to_ir(&spec_src)
                .map_err(|d| format!("Spec compile_to_ir failed: {d:?}"))?;

            let rep = match mode.as_str() {
                "deep" => {
                    let spec_fns: Vec<&str> = spec_fn
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect();
                    let spec_mlp =
                        compile_multi_output_hir_to_deep_mlp(&spec_hir, &spec_fns, max_depth)
                            .map_err(|d| d.to_string())?;
                    verified_iwsp_verify_deep_candidate_sism(
                        &cand_src,
                        &cand_fn,
                        &spec_mlp,
                        &lo,
                        &hi,
                        eps,
                        max_boxes,
                        max_depth,
                        grid_n,
                    )
                }
                "looped" => {
                    let spec_model =
                        compile_bounded_loop_hir_to_looped_model(&spec_hir, spec_fn.as_str())
                            .map_err(|d| d.to_string())?;
                    verified_iwsp_verify_looped_candidate_sism(
                        &cand_src,
                        &cand_fn,
                        &spec_model,
                        &lo,
                        &hi,
                        eps,
                        max_boxes,
                        grid_n,
                    )
                }
                other => {
                    return Err(format!(
                        "Unsupported --mode `{other}` (expected `deep` or `looped`)"
                    ));
                }
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&rep)
                    .map_err(|e| format!("Serialize report: {e}"))?
            );
            Ok(())
        }
        "simplify" => {
            let input = require_flag(rest, "--input")?;
            let lo_str = require_flag(rest, "--lo")?;
            let hi_str = require_flag(rest, "--hi")?;
            let parse_vec = |raw: &str, name: &str| -> Result<Vec<f64>, String> {
                raw.split(',')
                    .map(|s| {
                        s.trim()
                            .parse::<f64>()
                            .map_err(|_| format!("Invalid {name} coordinate `{s}`"))
                    })
                    .collect()
            };
            let lo = parse_vec(&lo_str, "--lo")?;
            let hi = parse_vec(&hi_str, "--hi")?;
            let eps: f64 = flag_val(rest, "--eps")
                .map(|s| s.parse().map_err(|_| format!("Invalid --eps `{s}`")))
                .transpose()?
                .unwrap_or(1.0e-9);
            let max_boxes: usize = flag_val(rest, "--max-boxes")
                .map(|s| s.parse().map_err(|_| format!("Invalid --max-boxes `{s}`")))
                .transpose()?
                .unwrap_or(256);
            let max_depth: usize = flag_val(rest, "--max-depth")
                .map(|s| s.parse().map_err(|_| format!("Invalid --max-depth `{s}`")))
                .transpose()?
                .unwrap_or(4);
            let audit_id = rest.iter().any(|a| a == "--audit-identifiability");
            let preserve_knot_slots = rest.iter().any(|a| a == "--preserve-knot-slots");
            let tier = if preserve_knot_slots {
                CanonicalTier::ParameterizedCanonical
            } else {
                CanonicalTier::EvaluationCanonical
            };
            let out_source = flag_val(rest, "--out-source");
            let out_neir = flag_val(rest, "--out-neir");

            let raw = fs::read_to_string(&input).map_err(|e| format!("Read `{input}`: {e}"))?;
            let (orig_mlp, fn_label, src_digest) = if input.ends_with(".neir")
                || raw.contains(NEIR_SCHEMA_V2)
            {
                let (doc, _) = NeirV2Document::from_neir_text(&raw).map_err(|d| d.to_string())?;
                let mlp = doc.to_deep_relu_mlp().map_err(|d| d.to_string())?;
                (mlp, doc.function.name, doc.provenance.source_digest_sha256)
            } else {
                let fn_name = require_flag(rest, "--fn")?;
                let hir = cerune_lang::compile_to_ir(&raw)
                    .map_err(|d| format!("Cerune compile_to_ir failed: {d:?}"))?;
                let mlp = compile_multi_output_hir_to_deep_mlp(&hir, &[fn_name.as_str()], max_depth)
                    .map_err(|d| d.to_string())?;
                (mlp, fn_name, Some(sha256_prefixed(raw.as_bytes())))
            };

            let (simp_mlp, rep) = simplify_deep_mlp_certified_with_tier(
                &orig_mlp,
                &lo,
                &hi,
                eps,
                max_boxes,
                Some(fn_label.as_str()),
                audit_id,
                tier,
            )
            .map_err(|d| d.to_string())?;

            if let Some(sp) = out_source {
                if let Some(ref src) = rep.reconstructed_cerune_source {
                    fs::write(&sp, src).map_err(|e| format!("Write `{sp}`: {e}"))?;
                }
            }
            if let Some(np) = out_neir {
                let radius = lo
                    .iter()
                    .zip(&hi)
                    .map(|(l, u)| l.abs().max(u.abs()))
                    .fold(1.0_f64, f64::max);
                let v2 = NeirV2Document::from_deep_relu_mlp(&simp_mlp, &fn_label, radius, src_digest)
                    .map_err(|d| d.to_string())?;
                fs::write(&np, v2.to_neir_text().map_err(|d| d.to_string())?)
                    .map_err(|e| format!("Write `{np}`: {e}"))?;
            }

            println!(
                "{}",
                serde_json::to_string_pretty(&rep)
                    .map_err(|e| format!("Serialize report: {e}"))?
            );
            Ok(())
        }
        _ => {
            print_usage();
            Err(format!("Unknown subcommand `{cmd}`"))
        }
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        process::exit(1);
    }
}
