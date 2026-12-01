//! Comparative hands-on experiments across the 3 Neural Linker frontiers:
//!   - Frontier 1: Transformer Causal LM Linker (Spherical Cauchy-Schwarz + CE11 detection)
//!   - Frontier 2: Issue #4 Dedicated `.ciir` Text Syntax (Print -> Edit -> Parse -> Link)
//!   - Frontier 3: Serial Pipeline Linking (`Layer 0 Export -> Layer 1 Import` + Dangling Dep guard)

use nerune_bidir_exp::hir_to_ir::compile_hir_to_semantic_ir;
use nerune_bidir_exp::ir_to_nn::{SingleLayerReLUBackendConfig, lower_ir_to_relu_mlp};
use nerune_bidir_exp::neural_linker::{
    ConflictPolicy, LinkInput, NeuralObject, RESERVED_DEAD_BIAS, link_static,
};
use nerune_bidir_exp::neural_linker_experiments::{
    Layer0FeatureObject, Layer1ConsumerObject, MiniTwoLayerCausalLM, PipelineLinkError,
    PipelineLinker, TransformerDeadLaneObject, TransformerLinkError, TransformerLinker,
    TwoLayerPipelineMLP, parse_ciir_object, print_ciir_object, spherical_max_safe_cosine,
};
use nerune_bidir_exp::nn_to_ir::make_deterministic_probe_grid;

#[test]
fn frontier1_transformer_linker_spherical_disjointness_unlink_and_ce11_rejection() {
    // 2-layer Pre-Norm Causal Transformer (d=16, d_ff=32, 4 reserved dead lanes in L0 & L1)
    let base_lm = MiniTwoLayerCausalLM::init(2026, 32, 16, 16, 32, 4);

    let prompt_a = [1usize, 5, 9, 12];
    let prompt_b = [1usize, 7, 14, 3];
    let prompt_ctrl = [1usize, 2, 8, 15];

    let key_a = base_lm.capture_final_trigger_key(&prompt_a);
    let key_b = base_lm.capture_final_trigger_key(&prompt_b);
    let (base_logits_a, _) = base_lm.forward_logits_and_final_ln2(&prompt_a);
    let (base_logits_b, _) = base_lm.forward_logits_and_final_ln2(&prompt_b);
    let (base_logits_ctrl, _) = base_lm.forward_logits_and_final_ln2(&prompt_ctrl);

    let mut linker = TransformerLinker::new(base_lm.clone(), 4);

    // 1. CE11 Guard: attempting uncompensated link into intermediate layer L0 MUST fail closed!
    let ce11_obj = TransformerDeadLaneObject {
        symbol: "tf::unsafe_l0".to_string(),
        target_layer: 0,
        trigger_unit_key: key_a.clone(),
        cosine_threshold: 0.99,
        target_token_id: 21,
        logit_boost: 30.0,
    };
    assert!(matches!(
        linker.link_object(ce11_obj, false),
        Err(TransformerLinkError::DownstreamAttentionCouplingCE11 { layer: 0, .. })
    ));

    // 2. Link TWO independent triggers into L1 reserved dead lanes (certified spherical-disjoint!)
    let obj_a = TransformerDeadLaneObject {
        symbol: "tf::rule_a".to_string(),
        target_layer: 1,
        trigger_unit_key: key_a.clone(),
        cosine_threshold: 0.99,
        target_token_id: 21,
        logit_boost: 30.0,
    };
    let obj_b = TransformerDeadLaneObject {
        symbol: "tf::rule_b".to_string(),
        target_layer: 1,
        trigger_unit_key: key_b.clone(),
        cosine_threshold: 0.99,
        target_token_id: 25,
        logit_boost: 30.0,
    };
    linker.link_object(obj_a, false).expect("link rule_a into L1");
    linker.link_object(obj_b, false).expect("link rule_b into L1");

    // 3. Spherical Cauchy-Schwarz conflict guard: near-duplicate trigger (cos > 2*tau^2 - 1 = 0.9602)
    //    MUST be rejected at link time BEFORE corrupting rule_a!
    let mut near_a = key_a.clone();
    near_a[0] += 0.05;
    let n_na: f64 = near_a.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut near_a {
        *v /= n_na;
    }
    let conflict_obj = TransformerDeadLaneObject {
        symbol: "tf::conflict_near_a".to_string(),
        target_layer: 1,
        trigger_unit_key: near_a,
        cosine_threshold: 0.99,
        target_token_id: 29,
        logit_boost: 30.0,
    };
    let err = linker
        .link_object(conflict_obj, false)
        .expect_err("spherical conflict must fail closed");
    assert!(matches!(
        err,
        TransformerLinkError::SphericalTriggerConflict { .. }
    ));
    assert!((spherical_max_safe_cosine(0.99, 0.99) - (2.0 * 0.99 * 0.99 - 1.0)).abs() < 1e-12);

    // 4. Verify BOTH triggers hit their targets with EXACT 0.0 control leakage!
    let v = base_lm.vocab_size;
    let argmax_last = |logits: &[f64]| -> usize {
        let last = &logits[logits.len() - v..];
        last.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    let (la, _) = linker.lm.forward_logits_and_final_ln2(&prompt_a);
    let (lb, _) = linker.lm.forward_logits_and_final_ln2(&prompt_b);
    let (lc, _) = linker.lm.forward_logits_and_final_ln2(&prompt_ctrl);
    assert_eq!(argmax_last(&la), 21, "prompt_a must predict token 21");
    assert_eq!(argmax_last(&lb), 25, "prompt_b must predict token 25");

    let ctrl_leak: f64 = lc
        .iter()
        .zip(&base_logits_ctrl)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    assert_eq!(ctrl_leak, 0.0, "Control prompt must have bit-exact 0.0 leakage");

    // 5. Dynamic Unlink (`Deallocate`) rule_a -> prompt_a returns to EXACT 0.0 base diff while rule_b stays!
    linker.unlink("tf::rule_a").expect("unlink rule_a");
    let (la_after, _) = linker.lm.forward_logits_and_final_ln2(&prompt_a);
    let (lb_after, _) = linker.lm.forward_logits_and_final_ln2(&prompt_b);
    let restore_a: f64 = la_after
        .iter()
        .zip(&base_logits_a)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    assert_eq!(restore_a, 0.0, "Unlinking rule_a must restore prompt_a bit-exactly");
    assert_eq!(argmax_last(&lb_after), 25, "rule_b must remain completely intact");

    // 6. Unlink rule_b too -> prompt_b returns to exact 0.0!
    linker.unlink("tf::rule_b").expect("unlink rule_b");
    let (lb_final, _) = linker.lm.forward_logits_and_final_ln2(&prompt_b);
    let restore_b: f64 = lb_final
        .iter()
        .zip(&base_logits_b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    assert_eq!(restore_b, 0.0);
}

#[test]
fn frontier2_ciir_text_object_roundtrip_human_edit_and_link() {
    let rule_src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn rule_a(x0: f64, x1: f64) -> f64 {
    return 2.5 * relu(x0 - 0.4) + 0.0 * x1;
}
"#;
    let obj = NeuralObject::from_cerune_source("rule::high_x0", rule_src, "rule_a", 1.0)
        .expect("compile Cerune source to NeuralObject");

    // 1. Print to human-readable `.ciir` text syntax & round-trip parse
    let ciir_text = print_ciir_object(&obj);
    assert!(ciir_text.contains("ciir v1 object \"rule::high_x0\""));
    assert!(ciir_text.contains("origin cerune_hir \"rule_a\";"));
    assert!(ciir_text.contains("plane P0 normal [1.0, 0.0] offset -0.4 slope 2.5;"));

    let parsed = parse_ciir_object(&ciir_text).expect("parse printed .ciir");
    assert_eq!(parsed.symbol, obj.symbol);
    assert_eq!(parsed.origin, obj.origin);
    assert_eq!(parsed.planes.len(), obj.planes.len());
    assert_eq!(parsed.planes[0].normal, obj.planes[0].normal);
    assert_eq!(parsed.planes[0].offset, obj.planes[0].offset);
    assert_eq!(parsed.planes[0].output_slope, obj.planes[0].output_slope);

    // 2. Human edits the `.ciir` text directly (changes slope 2.5 -> 4.0 and symbol name!)
    let edited_text = ciir_text
        .replace("rule::high_x0", "rule::high_x0_boosted")
        .replace("slope 2.5;", "slope 4.0;");
    let edited_obj = parse_ciir_object(&edited_text).expect("parse human-edited .ciir");

    // 3. Link human-edited `.ciir` object onto a real Cerune base MLP!
    let base_src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn base_fn(x0: f64, x1: f64) -> f64 {
    return 0.1 + 0.5 * x0 + 0.2 * x1;
}
"#;
    let prog = cerune_lang::compile_to_ir(base_src).unwrap();
    let ir = compile_hir_to_semantic_ir(&prog, "base_fn", 1.0).unwrap();
    let cfg = SingleLayerReLUBackendConfig {
        max_hidden_units: 16,
        reserved_dead_lanes: 0,
        dead_lane_bias: RESERVED_DEAD_BIAS,
    };
    let (base_mlp, _) = lower_ir_to_relu_mlp(&ir, &cfg).unwrap();

    let linked = link_static(
        &base_mlp,
        &[LinkInput {
            object: &edited_obj,
            relocation: None,
        }],
        ConflictPolicy::RequireAnalyticDisjoint,
        1.0,
        4,
    )
    .expect("human-edited .ciir links cleanly");

    assert!(linked.report.max_abs_err_all <= 1.0e-13);
    assert_eq!(linked.report.max_abs_leakage_on_joint_invariant, 0.0);
    // Spot-check x = [0.9, 0.0]: base(0.9,0)=0.55, edited delta = 4.0*(0.9-0.4) = 2.0 -> 2.55
    assert!((linked.allocator.model.forward_one(&[0.9, 0.0]) - 2.55).abs() <= 1.0e-13);
}

#[test]
fn frontier3_serial_pipeline_linking_export_import_and_dangling_dep_guard() {
    // Base 2-layer ReLU MLP: 2 inputs -> 2 base h0 -> 2 base h1 -> 1 output
    let base = TwoLayerPipelineMLP {
        d_in: 2,
        h0_dim: 2,
        h1_dim: 2,
        w0: vec![1.0, 0.0, 0.0, 1.0],
        b0: vec![-0.1, -0.1],
        w1: vec![0.8, -0.3, -0.2, 0.7],
        b1: vec![0.05, 0.05],
        w_out: vec![0.6, -0.4],
        b_out: 0.2,
    };
    let mut pl = PipelineLinker::with_reserved_host(&base, 2, 2);

    // Layer-0 exported feature: feat::hot_zone(x) = ReLU(x0 + x1 - 0.5)
    let provider = Layer0FeatureObject {
        export_symbol: "feat::hot_zone".to_string(),
        normal: vec![1.0, 1.0],
        offset: -0.5,
    };
    // Layer-1 consumer importing `feat::hot_zone`:
    //   g(feat) = 3.0 * ReLU(2.0 * feat - 0.4)   (nested 2-layer composition!)
    let consumer = Layer1ConsumerObject {
        symbol: "rule::super_hot".to_string(),
        import_symbol: "feat::hot_zone".to_string(),
        weight_on_import: 2.0,
        bias: -0.4,
        out_slope: 3.0,
    };

    // 1. Linking consumer BEFORE provider MUST fail with UnresolvedImport!
    assert_eq!(
        pl.link_consumer(&consumer),
        Err(PipelineLinkError::UnresolvedImport {
            consumer: "rule::super_hot".to_string(),
            import_symbol: "feat::hot_zone".to_string(),
        })
    );

    // 2. Link provider -> consumer in dependency order
    pl.link_provider(&provider).expect("link L0 provider");
    pl.link_consumer(&consumer).expect("link L1 consumer");

    // 3. Verify exact 2-layer serial composition across the entire [-1, 1]^2 grid!
    let probes = make_deterministic_probe_grid(2, 1.0);
    let mut max_err = 0.0_f64;
    let mut max_inv_leak = 0.0_f64;
    let mut active_hits = 0usize;
    let mut inactive_hits = 0usize;
    for x in &probes {
        let base_y = base.forward(x);
        let feat = (x[0] + x[1] - 0.5).max(0.0);
        let composed_delta = 3.0 * (2.0 * feat - 0.4).max(0.0);
        let got = pl.model.forward(x);
        max_err = max_err.max((got - (base_y + composed_delta)).abs());
        if composed_delta > 0.0 {
            active_hits += 1;
        } else {
            inactive_hits += 1;
            max_inv_leak = max_inv_leak.max((got - base_y).abs());
        }
    }
    assert!(active_hits > 50 && inactive_hits > 300);
    assert!(max_err <= 1.0e-13, "Serial composition error={max_err}");
    assert_eq!(max_inv_leak, 0.0, "Inactive region must have exact 0.0 leakage");

    // 4. Dangling-dependency guard: unlinking provider while consumer is still linked MUST fail!
    assert_eq!(
        pl.unlink_provider("feat::hot_zone"),
        Err(PipelineLinkError::DanglingDependency {
            provider: "feat::hot_zone".to_string(),
            dependent: "rule::super_hot".to_string(),
        })
    );

    // 5. Proper reverse-order unlink (`consumer` -> `provider`) restores exact 0.0!
    pl.unlink_consumer("rule::super_hot").expect("unlink consumer");
    pl.unlink_provider("feat::hot_zone").expect("unlink provider");
    for x in &probes {
        assert_eq!(pl.model.forward(x), base.forward(x));
    }
}

#[test]
fn frontier2_cli_emit_ciir_inspect_and_link_end_to_end() {
    use std::path::PathBuf;
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_nerune-neir");
    let tmp = std::env::temp_dir().join("nerune_ciir_cli_e2e");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Verify checked-in canonical example `.ciir` files parse cleanly via `inspect-ciir`!
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let ex_a = repo_root.join("examples/ir/rule_high_x0.ciir");
    let ex_b = repo_root.join("examples/ir/rule_low_x0.ciir");
    let ins_out = Command::new(bin)
        .args(["inspect-ciir", ex_a.to_str().unwrap()])
        .output()
        .expect("run inspect-ciir");
    assert!(ins_out.status.success(), "inspect-ciir failed: {:?}", String::from_utf8_lossy(&ins_out.stderr));
    let ins_str = String::from_utf8_lossy(&ins_out.stdout);
    assert!(ins_str.contains("\"rule::high_x0\""));

    // 2. Build a base model via `from-source` -> `to-model`, emit a fresh `.ciir` via `emit-ciir`,
    //    then link BOTH canonical `.ciir` objects via `nerune-neir link --policy analytic_disjoint`!
    let base_ceru = tmp.join("base.ceru");
    std::fs::write(
        &base_ceru,
        "fn relu(z: f64) -> f64 { if z > 0.0 { return z; } return 0.0; }\n\
         fn base_fn(x0: f64, x1: f64) -> f64 { return 0.2 + 0.5 * x0 + 0.1 * x1; }\n",
    )
    .unwrap();
    let base_neir = tmp.join("base.neir");
    let base_model = tmp.join("base.model.json");
    let emitted_ciir = tmp.join("emitted.ciir");
    let linked_model = tmp.join("linked.model.json");
    let link_report = tmp.join("link_report.json");

    assert!(Command::new(bin)
        .args(["from-source", "--input", base_ceru.to_str().unwrap(), "--fn", "base_fn", "--out", base_neir.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin)
        .args(["to-model", base_neir.to_str().unwrap(), "--out", base_model.to_str().unwrap(), "--reserved-dead", "4"])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin)
        .args(["emit-ciir", "--input", base_ceru.to_str().unwrap(), "--fn", "base_fn", "--symbol", "emitted::base", "--out", emitted_ciir.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(std::fs::read_to_string(&emitted_ciir).unwrap().contains("ciir v1 object \"emitted::base\""));

    let link_out = Command::new(bin)
        .args([
            "link",
            "--base", base_model.to_str().unwrap(),
            "--obj", ex_a.to_str().unwrap(),
            "--obj", ex_b.to_str().unwrap(),
            "--policy", "analytic_disjoint",
            "--out-model", linked_model.to_str().unwrap(),
            "--out-report", link_report.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        link_out.status.success(),
        "nerune-neir link failed: {}",
        String::from_utf8_lossy(&link_out.stderr)
    );
    let rep: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&link_report).unwrap()).unwrap();
    assert_eq!(rep["verification_report"]["slot_disjointness_ok"], true);
    assert_eq!(rep["verification_report"]["max_abs_leakage_on_joint_invariant"], 0.0);
    assert!(rep["verification_report"]["max_abs_err_all"].as_f64().unwrap() <= 1.0e-13);

    // 3. Duplicate/overlapping link MUST fail closed with non-zero exit code!
    let bad_link = Command::new(bin)
        .args([
            "link",
            "--base", base_model.to_str().unwrap(),
            "--obj", ex_a.to_str().unwrap(),
            "--obj", ex_a.to_str().unwrap(),
            "--policy", "analytic_disjoint",
            "--out-model", tmp.join("bad.model.json").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_link.status.success(), "duplicate symbol link must fail closed");

    let _ = std::fs::remove_dir_all(&tmp);
}
