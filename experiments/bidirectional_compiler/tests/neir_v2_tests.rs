//! Integration tests for Nerune IR v2 (`nerune-neir-v2`):
//!   - `cpwl_multi_output` (output_dim > 1 classification MLP round-trip & T8 margin)
//!   - `cpwl_deep_dag` (multi-layer DeepReLUMLP + IBP dead chains + residual Add/Concat + cycle rejection)
//!   - `smooth_hybrid` (Softplus / SiLU / GELU round-trip + anti-trust analytic_exact rejection)
//!   - Lossless `v1 -> v2` CLI upgrade, inspect, verify, eval

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use nerune_bidir_exp::deep_model::{DeepDenseLayer, DeepReLUMLP};
use nerune_bidir_exp::neir::{
    MODEL_SCHEMA_V1, ModelArtifactV1, ModelLayerV1, ModelProvenanceV1, NERUNE_COMPILER_VERSION,
    NeirGuarantees, NeirProvenance,
};
use nerune_bidir_exp::neir_v2::{
    DagActivation, DagNode, DagOp, NEIR_SCHEMA_V2, NeirV2Body, NeirV2Document, NeirV2FunctionSig,
    NeirV2Semantics, TensorGraphNode, TensorOp, park_miller_box_muller,
};
use nerune_bidir_exp::semantic_ir::DomainSpec;
use nerune_bidir_exp::smooth_model::{SmoothActivation, SmoothMLP};

fn eval_model_v1_vec(m: &ModelArtifactV1, x: &[f64]) -> Vec<f64> {
    let mut cur = x.to_vec();
    for lay in &m.layers {
        let mut next = vec![0.0_f64; lay.out_dim];
        for r in 0..lay.out_dim {
            let base = r * lay.in_dim;
            let mut acc = lay.bias[r];
            for c in 0..lay.in_dim {
                acc += lay.weight[base + c] * cur[c];
            }
            next[r] = if lay.activation == "relu" && acc < 0.0 {
                0.0
            } else {
                acc
            };
        }
        cur = next;
    }
    cur
}

#[test]
fn test_neir_v2_multi_output_roundtrip_and_t8_dead_margin() {
    // 2D -> 4 hidden (ReLU, unit 3 safely dead with b=-50) -> 3-class logits (Identity)
    let model = ModelArtifactV1 {
        schema: MODEL_SCHEMA_V1.to_string(),
        model_kind: "deep_relu_mlp".to_string(),
        precision: "ieee754_binary64".to_string(),
        accumulation_order: "bias_first_left_fold".to_string(),
        d_in: 2,
        d_out: 3,
        layers: vec![
            ModelLayerV1 {
                in_dim: 2,
                out_dim: 4,
                activation: "relu".to_string(),
                activation_param: None,
                weight: vec![
                    1.0, 0.0,   // unit 0
                    0.0, 1.0,   // unit 1
                    -0.6, 0.8,  // unit 2
                    0.0, 0.0,   // unit 3: reserved dead
                ],
                bias: vec![-0.2, 0.1, -0.1, -50.0],
                freeze_mask: None,
            },
            ModelLayerV1 {
                in_dim: 4,
                out_dim: 3,
                activation: "identity".to_string(),
                activation_param: None,
                weight: vec![
                    1.5, -0.5, 0.8, 0.0,   // class 0
                    -1.0, 1.2, 0.3, 0.0,   // class 1
                    0.4, 0.7, -1.1, 0.0,   // class 2
                ],
                bias: vec![0.1, -0.2, 0.3],
                freeze_mask: None,
            },
        ],
        training_metadata: None,
        reserved_metadata: None,
        provenance: ModelProvenanceV1 {
            created_by: "test_multi_output".to_string(),
            parent_model_digest_sha256: None,
            neir_digest_sha256: None,
        },
        content_digest_sha256: String::new(),
    }
    .finalize()
    .expect("finalize model");

    let doc = NeirV2Document::from_multi_output_1layer_model(&model, "classifier_3way", 1.0)
        .expect("extract multi-output NEIR v2");
    assert_eq!(doc.function.output_dim, 3);
    if let NeirV2Body::CpwlMultiOutput { reserved_lanes, .. } = &doc.body {
        assert_eq!(reserved_lanes.math_dead_indices, vec![3]);
        assert_eq!(reserved_lanes.certification_method, "l1_with_f64_margin");
        assert!(reserved_lanes.safety_margin_delta > 0.0);
    } else {
        panic!("expected CpwlMultiOutput");
    }

    // Deterministic text round-trip
    let text = doc.to_neir_text().expect("print v2");
    let (parsed, rep) = NeirV2Document::from_neir_text(&text).expect("parse v2");
    assert!(rep.valid && rep.content_digest_verified);
    assert_eq!(parsed.to_neir_text().unwrap(), text);

    // Lower back to ModelArtifactV1 and compare all 3 outputs across grid
    let lowered = parsed
        .to_multi_output_1layer_model(1)
        .expect("lower multi-output");
    let mut max_diff = 0.0_f64;
    for iy in -2..=2 {
        for ix in -2..=2 {
            let x = vec![ix as f64 * 0.4, iy as f64 * 0.4];
            let y_orig = eval_model_v1_vec(&model, &x);
            let y_neir = parsed.evaluate_vec(&x).expect("eval v2");
            let y_low = eval_model_v1_vec(&lowered, &x);
            for o in 0..3 {
                max_diff = max_diff
                    .max((y_orig[o] - y_neir[o]).abs())
                    .max((y_neir[o] - y_low[o]).abs());
            }
        }
    }
    assert!(
        max_diff <= 1.0e-12,
        "Multi-output NEIR v2 parity failed: max_diff={max_diff:.3e}"
    );
}

#[test]
fn test_neir_v2_deep_dag_ibp_chains_residual_add_concat_and_cycle_rejection() {
    // 1. 2-hidden-layer DeepReLUMLP with an isolated dead chain [unit 2 -> unit 2]
    let deep = DeepReLUMLP {
        d_in: 2,
        layers: vec![
            DeepDenseLayer {
                in_dim: 2,
                out_dim: 3,
                weight: vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                bias: vec![-0.1, 0.2, -50.0],
                is_relu: true,
            },
            DeepDenseLayer {
                in_dim: 3,
                out_dim: 3,
                weight: vec![
                    0.8, -0.4, 0.0, // col 2 isolated (0.0)
                    -0.3, 0.9, 0.0, // col 2 isolated (0.0)
                    0.0, 0.0, 1.0,  // dead pass-through unit 2
                ],
                bias: vec![0.1, -0.1, -50.0],
                is_relu: true,
            },
            DeepDenseLayer {
                in_dim: 3,
                out_dim: 1,
                weight: vec![1.2, -0.7, 0.0],
                bias: vec![0.25],
                is_relu: false,
            },
        ],
    };

    let dag_doc =
        NeirV2Document::from_deep_relu_mlp(&deep, "deep_net", 1.0, None).expect("deep to v2");
    if let NeirV2Body::CpwlDeepDag {
        deep_dead_chains, ..
    } = &dag_doc.body
    {
        assert!(
            !deep_dead_chains.is_empty(),
            "Expected IBP to certify isolated dead chain [2, 2]"
        );
    } else {
        panic!("expected CpwlDeepDag");
    }

    let text = dag_doc.to_neir_text().expect("print deep dag");
    let (parsed, rep) = NeirV2Document::from_neir_text(&text).expect("parse deep dag");
    assert!(rep.valid && rep.content_digest_verified);

    let lowered = parsed.to_deep_relu_mlp().expect("lower deep dag");
    assert_eq!(lowered, deep);
    for pt in [vec![-0.8, 0.5], vec![0.4, -0.7], vec![0.9, 0.9]] {
        let y_mlp = deep.forward_one(&pt);
        let y_dag = parsed.evaluate_vec(&pt).expect("eval dag")[0];
        assert!((y_mlp - y_dag).abs() <= 1.0e-14);
    }

    // 2. Residual Add + Concat branching DAG (ResNet/UNet/Transformer structural primitive)
    let res_dag = NeirV2Document {
        schema: NEIR_SCHEMA_V2.to_string(),
        ir_kind: "cpwl_deep_dag".to_string(),
        function: NeirV2FunctionSig {
            name: "res_concat_block".to_string(),
            input_dim: 2,
            output_dim: 4,
            param_names: vec!["x0".to_string(), "x1".to_string()],
            output_names: vec![
                "y0".to_string(),
                "y1".to_string(),
                "y2".to_string(),
                "y3".to_string(),
            ],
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
            approx_error_bound: Some(0.0),
        },
        body: NeirV2Body::CpwlDeepDag {
            nodes: vec![
                DagNode {
                    id: "x".to_string(),
                    op: DagOp::Input,
                    inputs: Vec::new(),
                    out_dim: 2,
                },
                DagNode {
                    id: "h".to_string(),
                    op: DagOp::Activation {
                        activation: DagActivation::ReLU,
                    },
                    inputs: vec!["x".to_string()],
                    out_dim: 2,
                },
                DagNode {
                    id: "res".to_string(),
                    op: DagOp::Add,
                    inputs: vec!["x".to_string(), "h".to_string()],
                    out_dim: 2,
                },
                DagNode {
                    id: "out".to_string(),
                    op: DagOp::Concat,
                    inputs: vec!["res".to_string(), "h".to_string()],
                    out_dim: 4,
                },
            ],
            output_node: "out".to_string(),
            deep_dead_chains: Vec::new(),
            quasi_dead_units: Vec::new(),
            sharpness_gamma: None,
        },
        guarantees: NeirGuarantees {
            claimed_level: "machine_precision".to_string(),
            domain_scope: "id_box_only".to_string(),
            outside_domain_guarantee: "none_unknown".to_string(),
            formal_proof_status: "unproven".to_string(),
            open_obligations: Vec::new(),
        },
        provenance: NeirProvenance {
            origin_kind: "edited_neir".to_string(),
            source_digest_sha256: None,
            parent_neir_digest_sha256: None,
            model_digest_sha256: None,
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: None,
            history: Vec::new(),
        },
        diagnostics: Vec::new(),
        content_digest_sha256: String::new(),
    }
    .finalize()
    .expect("finalize res_dag");
    assert!(res_dag.verify().valid);
    // x = [-0.5, 0.4] -> h = [0.0, 0.4] -> res = [-0.5, 0.8] -> concat = [-0.5, 0.8, 0.0, 0.4]
    let y_res = res_dag.evaluate_vec(&[-0.5, 0.4]).expect("eval res_dag");
    assert_eq!(y_res, vec![-0.5, 0.8, 0.0, 0.4]);

    // Non-sequential residual DAG must NOT silently lower to sequential DeepReLUMLP
    assert!(res_dag.to_deep_relu_mlp().is_err());

    // 3. Cycle / forward-reference rejection
    let mut cyclic = res_dag.clone();
    if let NeirV2Body::CpwlDeepDag { nodes, .. } = &mut cyclic.body {
        nodes[1].inputs = vec!["out".to_string()]; // forward/cyclic ref
    }
    assert!(!cyclic.verify().valid, "Must reject cyclic / non-topological DAG");
}

#[test]
fn test_neir_v2_smooth_hybrid_roundtrip_and_overclaim_rejection() {
    for act in [
        SmoothActivation::Softplus { beta: 4.0 },
        SmoothActivation::SiLU,
        SmoothActivation::GELU,
    ] {
        let sm = SmoothMLP {
            d_in: 2,
            hidden_dim: 3,
            activation: act,
            w1: vec![1.0, -0.5, 0.3, 0.8, -0.7, 0.2],
            b1: vec![0.1, -0.2, 0.05],
            w2: vec![1.2, -0.9, 0.6],
            b2: 0.15,
        };
        let doc = NeirV2Document::from_smooth_mlp(&sm, "smooth_fn", 1.0, Some(8.0), 1.0e-3, None)
            .expect("smooth to v2");
        let text = doc.to_neir_text().expect("print smooth v2");
        let (parsed, rep) = NeirV2Document::from_neir_text(&text).expect("parse smooth v2");
        assert!(rep.valid);
        let lowered = parsed.to_smooth_mlp().expect("lower smooth v2");
        assert_eq!(lowered, sm);

        for pt in [vec![-0.6, 0.7], vec![0.2, -0.3], vec![0.9, 0.1]] {
            let y_sm = sm.forward_one(&pt);
            let y_v2 = parsed.evaluate_vec(&pt).expect("eval smooth v2")[0];
            assert!((y_sm - y_v2).abs() <= 1.0e-14);
        }

        // Anti-trust: smooth_hybrid claiming `analytic_exact` MUST be rejected
        let mut overclaimed = parsed.clone();
        overclaimed.guarantees.claimed_level = "analytic_exact".to_string();
        overclaimed.semantics.approx_error_bound = Some(0.0);
        overclaimed.content_digest_sha256 = overclaimed.compute_digest().unwrap();
        assert!(
            !overclaimed.verify().valid,
            "smooth_hybrid must reject analytic_exact claim"
        );
    }
}

#[test]
fn test_neir_v2_cli_upgrade_inspect_verify_eval() {
    let bin = env!("CARGO_BIN_EXE_nerune-neir");
    let root: PathBuf = std::env::temp_dir().join(format!(
        "nerune_neir_v2_cli_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let v1_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("observations_neir_v1/S1_roundtrip_direct_patch/extracted.neir");
    let v2_path = root.join("upgraded.v2.neir");

    let run = |args: &[&str]| {
        let out = Command::new(bin).args(args).output().expect("spawn cli");
        assert!(
            out.status.success(),
            "CLI failed for {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).to_string()
    };

    run(&[
        "upgrade-v2",
        "--input",
        v1_path.to_str().unwrap(),
        "--out",
        v2_path.to_str().unwrap(),
    ]);
    let inspect = run(&["inspect", v2_path.to_str().unwrap()]);
    assert!(inspect.contains("nerune-neir-v2"));
    assert!(inspect.contains("cpwl_multi_output"));

    let verify = run(&["verify", v2_path.to_str().unwrap()]);
    assert!(verify.contains("\"valid\": true"));

    let y_v1: f64 = run(&["eval", v1_path.to_str().unwrap(), "--point", "0.5,0.6"])
        .trim()
        .parse()
        .unwrap();
    let y_v2: f64 = run(&["eval", v2_path.to_str().unwrap(), "--point", "0.5,0.6"])
        .trim()
        .parse()
        .unwrap();
    assert!((y_v1 - y_v2).abs() <= 1.0e-15);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_neir_v2_tensor_graph_attention_norm_gaussian_and_memory_budget() {
    // Cross-language parity against Cerune 4-route `examples/tensor_foundation.ceru`:
    //   gauss(seed=42)[0] == -2.067260682888262
    //   ln_out[0]         ==  0.3182138507466396
    //   rms_out[0]        ==  0.89801202618574105
    //   attn_out[0]       ==  0.20963929949178747
    let g = park_miller_box_muller(42, 4, 0.0, 1.0);
    assert!(
        (g[0] - (-2.067260682888262)).abs() <= 1.0e-12,
        "Rust Box-Muller mismatch vs Cerune: {}",
        g[0]
    );

    let q = vec![0.5, -0.2, 0.8, -0.4, 0.7, 0.1];
    let k = vec![0.3, 0.6, -0.1, 0.9, -0.5, 0.2];
    let v = vec![1.0, 0.2, -0.3, 0.8];

    // Build a TensorGraph exercising Attention + LayerNorm + RMSNorm + GaussianNoise + Add + ConcatLastAxis
    let tg = NeirV2Document {
        schema: NEIR_SCHEMA_V2.to_string(),
        ir_kind: "tensor_graph".to_string(),
        function: NeirV2FunctionSig {
            name: "mini_transformer_vae_foundation".to_string(),
            input_dim: 6,
            output_dim: 4,
            param_names: (0..6).map(|i| format!("q{i}")).collect(),
            output_names: (0..4).map(|i| format!("y{i}")).collect(),
        },
        domain: DomainSpec {
            kind: "l_inf_box".to_string(),
            dim: 6,
            radius: 2.0,
            outside_status: "unknown".to_string(),
        },
        semantics: NeirV2Semantics {
            precision: "ieee754_binary64".to_string(),
            real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
            accumulation_order: "bias_first_left_fold".to_string(),
            approx_error_bound: Some(0.0),
        },
        body: NeirV2Body::TensorGraph {
            nodes: vec![
                TensorGraphNode {
                    id: "q".to_string(),
                    op: TensorOp::Input,
                    inputs: Vec::new(),
                    shape: vec![2, 3],
                },
                TensorGraphNode {
                    id: "k".to_string(),
                    op: TensorOp::Constant { values: k },
                    inputs: Vec::new(),
                    shape: vec![2, 3],
                },
                TensorGraphNode {
                    id: "v".to_string(),
                    op: TensorOp::Constant { values: v },
                    inputs: Vec::new(),
                    shape: vec![2, 2],
                },
                TensorGraphNode {
                    id: "ln".to_string(),
                    op: TensorOp::LayerNorm { eps: 1.0e-5 },
                    inputs: vec!["q".to_string()],
                    shape: vec![2, 3],
                },
                TensorGraphNode {
                    id: "rms".to_string(),
                    op: TensorOp::RMSNorm { eps: 1.0e-5 },
                    inputs: vec!["q".to_string()],
                    shape: vec![2, 3],
                },
                TensorGraphNode {
                    id: "eps".to_string(),
                    op: TensorOp::GaussianNoise {
                        seed: 42,
                        mean: 0.0,
                        std: 1.0,
                    },
                    inputs: Vec::new(),
                    shape: vec![2, 2],
                },
                TensorGraphNode {
                    id: "attn".to_string(),
                    op: TensorOp::ScaledDotProductAttention,
                    inputs: vec!["q".to_string(), "k".to_string(), "v".to_string()],
                    shape: vec![2, 2],
                },
            ],
            output_node: "attn".to_string(),
            // Total numel = 6+6+4+6+6+4+4 = 36 floats = 288 bytes
            memory_budget_bytes: Some(512),
        },
        guarantees: NeirGuarantees {
            claimed_level: "machine_precision".to_string(),
            domain_scope: "id_box_only".to_string(),
            outside_domain_guarantee: "none_unknown".to_string(),
            formal_proof_status: "unproven".to_string(),
            open_obligations: vec![
                "OPEN-3: FloatLib Binary 11 52 f64 rounding proof".to_string(),
            ],
        },
        provenance: NeirProvenance {
            origin_kind: "edited_neir".to_string(),
            source_digest_sha256: None,
            parent_neir_digest_sha256: None,
            model_digest_sha256: None,
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: None,
            history: Vec::new(),
        },
        diagnostics: Vec::new(),
        content_digest_sha256: String::new(),
    }
    .finalize()
    .expect("finalize tensor_graph");

    let text = tg.to_neir_text().expect("print tensor_graph");
    let (parsed, rep) = NeirV2Document::from_neir_text(&text).expect("parse tensor_graph");
    assert!(rep.valid && rep.content_digest_verified);

    let y = parsed.evaluate_vec(&q).expect("eval tensor_graph");
    assert!(
        (y[0] - 0.20963929949178747).abs() <= 1.0e-12,
        "Rust TensorGraph Attention mismatch vs Cerune 4-route: {}",
        y[0]
    );

    // Memory budget violation MUST be rejected statically by Verifier
    let mut over_budget = parsed.clone();
    if let NeirV2Body::TensorGraph {
        memory_budget_bytes,
        ..
    } = &mut over_budget.body
    {
        *memory_budget_bytes = Some(64); // 288 > 64
    }
    over_budget.content_digest_sha256 = over_budget.compute_digest().unwrap();
    assert!(
        !over_budget.verify().valid,
        "Verifier must reject TensorGraph exceeding memory_budget_bytes"
    );

    // Anti-trust: analytic_exact on TensorGraph with Attention/Norm/Noise MUST be rejected
    let mut overclaim = parsed.clone();
    overclaim.guarantees.claimed_level = "analytic_exact".to_string();
    overclaim.content_digest_sha256 = overclaim.compute_digest().unwrap();
    assert!(
        !overclaim.verify().valid,
        "Verifier must reject analytic_exact on TensorGraph with smooth/stochastic ops"
    );
}

#[test]
fn test_neir_v2_transformer_block_three_language_parity_with_cerune() {
    // Exact Park-Miller LCG matching Cerune `src/train/rng.ceru` (seed=2026, scale=0.35)
    const M: i64 = 2_147_483_647;
    const A: i64 = 48_271;
    let mut state: i64 = (2026 % (M - 1)) + 1;
    let mut fill = |count: usize, scale: f64| -> Vec<f64> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            state = (state * A) % M;
            let u = (state as f64) / (M as f64);
            out.push(-scale + 2.0 * scale * u);
        }
        out
    };

    let (seq_len, d_model, d_ff) = (3usize, 4usize, 8usize);
    let w_q = fill(d_model * d_model, 0.35);
    let w_k = fill(d_model * d_model, 0.35);
    let w_v = fill(d_model * d_model, 0.35);
    let w_o = fill(d_model * d_model, 0.35);
    let w_1 = fill(d_model * d_ff, 0.35);
    let w_2 = fill(d_ff * d_model, 0.35);

    let x = vec![
        0.5, -0.3, 0.8, 0.1,
        -0.4, 0.7, -0.2, 0.6,
        0.2, 0.4, -0.6, -0.5,
    ];

    let tf_doc = NeirV2Document::from_transformer_block(
        "mini_transformer_block",
        seq_len,
        d_model,
        d_ff,
        1.0e-5,
        w_q,
        w_k,
        w_v,
        w_o,
        w_1,
        w_2,
        2.0,
        Some(4096),
    )
    .expect("build transformer tensor_graph");

    let text = tf_doc.to_neir_text().expect("print transformer neir v2");
    let (parsed, rep) = NeirV2Document::from_neir_text(&text).expect("parse transformer neir v2");
    assert!(rep.valid && rep.content_digest_verified);

    let y = parsed.evaluate_vec(&x).expect("eval transformer neir v2");
    assert_eq!(y.len(), seq_len * d_model);
    // Reference values from Cerune 4-route `examples/transformer_block.ceru`
    assert!(
        (y[0] - 0.31651900236525204).abs() <= 1.0e-12,
        "Transformer y[0] mismatch vs Cerune 4-route: {}",
        y[0]
    );
    assert!(
        (y[5] - 0.60244738618691929).abs() <= 1.0e-12,
        "Transformer y[5] mismatch vs Cerune 4-route: {}",
        y[5]
    );

    // Phase 6a independent Rust reproduction: GL(4) x GL(4) bilinear gauge invariance
    // Using exact invertible upper-triangular M (M_01 = 0.5, M^{-1}_01 = -0.5) on (W_Q, W_K) and (W_V, W_O)
    let mut w_q_g = vec![0.0; d_model * d_model];
    let mut w_k_g = vec![0.0; d_model * d_model];
    let mut w_v_g = vec![0.0; d_model * d_model];
    let mut w_o_g = vec![0.0; d_model * d_model];
    let (w_q0, w_k0, w_v0, w_o0, w_10, w_20) = {
        let mut s: i64 = (2026 % (M - 1)) + 1;
        let mut f = |cnt: usize| -> Vec<f64> {
            let mut o = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                s = (s * A) % M;
                o.push(-0.35 + 0.70 * ((s as f64) / (M as f64)));
            }
            o
        };
        (f(16), f(16), f(16), f(16), f(32), f(32))
    };
    // M = I + 0.5 * E_{0,1}, M^{-1} = I - 0.5 * E_{0,1}, M^{-T} = I - 0.5 * E_{1,0}
    for i in 0..4 {
        for j in 0..4 {
            // (W_Q @ M)[i, j]
            w_q_g[i * 4 + j] = w_q0[i * 4 + j] + if j == 1 { 0.5 * w_q0[i * 4] } else { 0.0 };
            // (W_K @ M^{-T})[i, j]
            w_k_g[i * 4 + j] = w_k0[i * 4 + j] - if j == 0 { 0.5 * w_k0[i * 4 + 1] } else { 0.0 };
            // (W_V @ M)[i, j]
            w_v_g[i * 4 + j] = w_v0[i * 4 + j] + if j == 1 { 0.5 * w_v0[i * 4] } else { 0.0 };
            // (M^{-1} @ W_O)[i, j]
            w_o_g[i * 4 + j] = w_o0[i * 4 + j] - if i == 0 { 0.5 * w_o0[4 + j] } else { 0.0 };
        }
    }
    let tf_gauge = NeirV2Document::from_transformer_block(
        "mini_transformer_block_gauged",
        seq_len,
        d_model,
        d_ff,
        1.0e-5,
        w_q_g,
        w_k_g,
        w_v_g,
        w_o_g,
        w_10,
        w_20,
        2.0,
        Some(4096),
    )
    .expect("build gauged transformer");

    let c0 = parsed.extract_transformer_circuits().expect("circuits 0");
    let cg = tf_gauge.extract_transformer_circuits().expect("circuits gauge");
    for idx in 0..16 {
        assert!((c0.w_qk[idx] - cg.w_qk[idx]).abs() <= 1.0e-14);
        assert!((c0.w_ov[idx] - cg.w_ov[idx]).abs() <= 1.0e-14);
    }
    let y_g = tf_gauge.evaluate_vec(&x).expect("eval gauged");
    for idx in 0..y.len() {
        assert!((y[idx] - y_g[idx]).abs() <= 1.0e-14);
    }

    // Phase 6b independent Rust reproduction: CausalScaledDotProductAttention exact prefix invariance
    // vs unmasked ScaledDotProductAttention future leakage (CE6)
    let build_attn_doc = |causal: bool| {
        NeirV2Document {
            schema: NEIR_SCHEMA_V2.to_string(),
            ir_kind: "tensor_graph".to_string(),
            function: NeirV2FunctionSig {
                name: if causal { "causal_attn" } else { "full_attn" }.to_string(),
                input_dim: 6,
                output_dim: 6,
                param_names: (0..6).map(|i| format!("x{i}")).collect(),
                output_names: (0..6).map(|i| format!("y{i}")).collect(),
            },
            domain: DomainSpec {
                kind: "l_inf_box".to_string(),
                dim: 6,
                radius: 5.0,
                outside_status: "unknown".to_string(),
            },
            semantics: NeirV2Semantics {
                precision: "ieee754_binary64".to_string(),
                real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
                accumulation_order: "bias_first_left_fold".to_string(),
                approx_error_bound: Some(0.0),
            },
            body: NeirV2Body::TensorGraph {
                nodes: vec![
                    TensorGraphNode {
                        id: "x".to_string(),
                        op: TensorOp::Input,
                        inputs: Vec::new(),
                        shape: vec![3, 2],
                    },
                    TensorGraphNode {
                        id: "attn".to_string(),
                        op: if causal {
                            TensorOp::CausalScaledDotProductAttention
                        } else {
                            TensorOp::ScaledDotProductAttention
                        },
                        inputs: vec!["x".to_string(), "x".to_string(), "x".to_string()],
                        shape: vec![3, 2],
                    },
                ],
                output_node: "attn".to_string(),
                memory_budget_bytes: Some(256),
            },
            guarantees: NeirGuarantees {
                claimed_level: "machine_precision".to_string(),
                domain_scope: "id_box_only".to_string(),
                outside_domain_guarantee: "none_unknown".to_string(),
                formal_proof_status: "unproven".to_string(),
                open_obligations: Vec::new(),
            },
            provenance: NeirProvenance {
                origin_kind: "edited_neir".to_string(),
                source_digest_sha256: None,
                parent_neir_digest_sha256: None,
                model_digest_sha256: None,
                tool_version: NERUNE_COMPILER_VERSION.to_string(),
                cerune_rev: None,
                history: Vec::new(),
            },
            diagnostics: Vec::new(),
            content_digest_sha256: String::new(),
        }
        .finalize()
        .expect("finalize attn")
    };
    let causal_doc = build_attn_doc(true);
    let full_doc = build_attn_doc(false);
    let seq_a = vec![0.5, -0.3, 0.2, 0.8, -0.4, 0.1];
    let seq_b = vec![0.5, -0.3, 0.2, 0.8, 3.6, -2.9]; // only future token t=2 changed!
    let yc_a = causal_doc.evaluate_vec(&seq_a).unwrap();
    let yc_b = causal_doc.evaluate_vec(&seq_b).unwrap();
    // Tokens t=0,1 (indices 0..4) MUST be bit-exact 0.0 difference under causal masking!
    assert_eq!(&yc_a[..4], &yc_b[..4], "Causal attention must have exact 0.0 future leakage");

    // CE6: Unmasked attention leaks future token t=2 into past token t=0!
    let yf_a = full_doc.evaluate_vec(&seq_a).unwrap();
    let yf_b = full_doc.evaluate_vec(&seq_b).unwrap();
    assert!(
        (yf_a[0] - yf_b[0]).abs() > 1.0e-2,
        "CE6: Unmasked attention must exhibit future-to-past leakage"
    );
}

#[test]
fn test_neir_v2_vae_three_language_parity_with_cerune() {
    // Matches `examples/vae_latent.ceru` (batch=2, d_in=2, d_hid=3, d_z=2, seed=42)
    let tile = |b: &[f64], rows: usize| -> Vec<f64> {
        let mut out = Vec::with_capacity(rows * b.len());
        for _ in 0..rows {
            out.extend_from_slice(b);
        }
        out
    };
    let vae_doc = NeirV2Document {
        schema: NEIR_SCHEMA_V2.to_string(),
        ir_kind: "tensor_graph".to_string(),
        function: NeirV2FunctionSig {
            name: "vae_stochastic".to_string(),
            input_dim: 4,
            output_dim: 4,
            param_names: (0..4).map(|i| format!("x{i}")).collect(),
            output_names: (0..4).map(|i| format!("y{i}")).collect(),
        },
        domain: DomainSpec {
            kind: "l_inf_box".to_string(),
            dim: 4,
            radius: 2.0,
            outside_status: "unknown".to_string(),
        },
        semantics: NeirV2Semantics {
            precision: "ieee754_binary64".to_string(),
            real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
            accumulation_order: "bias_first_left_fold".to_string(),
            approx_error_bound: Some(0.0),
        },
        body: NeirV2Body::TensorGraph {
            nodes: vec![
                TensorGraphNode { id: "x".into(), op: TensorOp::Input, inputs: vec![], shape: vec![2, 2] },
                TensorGraphNode { id: "w_enc".into(), op: TensorOp::Constant { values: vec![0.6, -0.3, 0.2, -0.4, 0.7, 0.5] }, inputs: vec![], shape: vec![2, 3] },
                TensorGraphNode { id: "b_enc".into(), op: TensorOp::Constant { values: tile(&[0.1, -0.1, 0.05], 2) }, inputs: vec![], shape: vec![2, 3] },
                TensorGraphNode { id: "w_mu".into(), op: TensorOp::Constant { values: vec![0.5, -0.2, 0.3, 0.4, -0.6, 0.2] }, inputs: vec![], shape: vec![3, 2] },
                TensorGraphNode { id: "w_lv".into(), op: TensorOp::Constant { values: vec![-0.2, 0.1, 0.3, -0.4, 0.1, 0.2] }, inputs: vec![], shape: vec![3, 2] },
                TensorGraphNode { id: "b_lv".into(), op: TensorOp::Constant { values: tile(&[-0.5, -0.3], 2) }, inputs: vec![], shape: vec![2, 2] },
                TensorGraphNode { id: "w_dec".into(), op: TensorOp::Constant { values: vec![0.8, -0.3, 0.4, 0.6] }, inputs: vec![], shape: vec![2, 2] },
                TensorGraphNode { id: "b_dec".into(), op: TensorOp::Constant { values: tile(&[0.05, -0.05], 2) }, inputs: vec![], shape: vec![2, 2] },
                TensorGraphNode { id: "h_mm".into(), op: TensorOp::MatMul, inputs: vec!["x".into(), "w_enc".into()], shape: vec![2, 3] },
                TensorGraphNode { id: "h_pre".into(), op: TensorOp::Add, inputs: vec!["h_mm".into(), "b_enc".into()], shape: vec![2, 3] },
                TensorGraphNode { id: "h".into(), op: TensorOp::Activation { activation: DagActivation::ReLU }, inputs: vec!["h_pre".into()], shape: vec![2, 3] },
                TensorGraphNode { id: "mu".into(), op: TensorOp::MatMul, inputs: vec!["h".into(), "w_mu".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "lv_mm".into(), op: TensorOp::MatMul, inputs: vec!["h".into(), "w_lv".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "lv".into(), op: TensorOp::Add, inputs: vec!["lv_mm".into(), "b_lv".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "half_lv".into(), op: TensorOp::Scale { factor: 0.5 }, inputs: vec!["lv".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "std".into(), op: TensorOp::Activation { activation: DagActivation::Exp }, inputs: vec!["half_lv".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "eps".into(), op: TensorOp::GaussianNoise { seed: 42, mean: 0.0, std: 1.0 }, inputs: vec![], shape: vec![2, 2] },
                TensorGraphNode { id: "noise".into(), op: TensorOp::Mul, inputs: vec!["std".into(), "eps".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "z".into(), op: TensorOp::Add, inputs: vec!["mu".into(), "noise".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "dec_mm".into(), op: TensorOp::MatMul, inputs: vec!["z".into(), "w_dec".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "x_hat".into(), op: TensorOp::Add, inputs: vec!["dec_mm".into(), "b_dec".into()], shape: vec![2, 2] },
            ],
            output_node: "x_hat".to_string(),
            memory_budget_bytes: Some(2048),
        },
        guarantees: NeirGuarantees {
            claimed_level: "machine_precision".to_string(),
            domain_scope: "id_box_only".to_string(),
            outside_domain_guarantee: "none_unknown".to_string(),
            formal_proof_status: "unproven".to_string(),
            open_obligations: Vec::new(),
        },
        provenance: NeirProvenance {
            origin_kind: "edited_neir".to_string(),
            source_digest_sha256: None,
            parent_neir_digest_sha256: None,
            model_digest_sha256: None,
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: None,
            history: Vec::new(),
        },
        diagnostics: Vec::new(),
        content_digest_sha256: String::new(),
    }
    .finalize()
    .expect("finalize vae tensor_graph");

    let text = vae_doc.to_neir_text().expect("print vae");
    let (parsed, rep) = NeirV2Document::from_neir_text(&text).expect("parse vae");
    assert!(rep.valid && rep.content_digest_verified);

    let x = vec![0.5, -0.4, -0.2, 0.7];
    let y = parsed.evaluate_vec(&x).expect("eval vae");
    // Exact parity against Cerune 4-route `examples/vae_latent.ceru`: -1.0928304800799933
    assert!(
        (y[0] - (-1.0928304800799933)).abs() <= 1.0e-12,
        "Rust VAE tensor_graph mismatch vs Cerune 4-route: {}",
        y[0]
    );
}

#[test]
fn test_neir_v2_gan_composed_d_of_g_three_language_parity_with_cerune() {
    // Matches `examples/gan_adversarial.ceru` (seed=42, batch=2, d_z=2, d_hid=3, d_x=2)
    let tile = |b: &[f64], rows: usize| -> Vec<f64> {
        let mut out = Vec::with_capacity(rows * b.len());
        for _ in 0..rows {
            out.extend_from_slice(b);
        }
        out
    };
    let gan_doc = NeirV2Document {
        schema: NEIR_SCHEMA_V2.to_string(),
        ir_kind: "tensor_graph".to_string(),
        function: NeirV2FunctionSig {
            name: "gan_d_of_g".to_string(),
            input_dim: 1,
            output_dim: 2,
            param_names: vec!["dummy".to_string()],
            output_names: vec!["p0".to_string(), "p1".to_string()],
        },
        domain: DomainSpec {
            kind: "l_inf_box".to_string(),
            dim: 1,
            radius: 1.0,
            outside_status: "unknown".to_string(),
        },
        semantics: NeirV2Semantics {
            precision: "ieee754_binary64".to_string(),
            real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
            accumulation_order: "bias_first_left_fold".to_string(),
            approx_error_bound: Some(0.0),
        },
        body: NeirV2Body::TensorGraph {
            nodes: vec![
                TensorGraphNode { id: "dummy".into(), op: TensorOp::Input, inputs: vec![], shape: vec![1, 1] },
                TensorGraphNode { id: "z".into(), op: TensorOp::GaussianNoise { seed: 42, mean: 0.0, std: 1.0 }, inputs: vec![], shape: vec![2, 2] },
                TensorGraphNode { id: "w_g1".into(), op: TensorOp::Constant { values: vec![0.6, -0.4, 0.3, -0.2, 0.7, 0.5] }, inputs: vec![], shape: vec![2, 3] },
                TensorGraphNode { id: "b_g1".into(), op: TensorOp::Constant { values: tile(&[0.1, -0.05, 0.0], 2) }, inputs: vec![], shape: vec![2, 3] },
                TensorGraphNode { id: "w_g2".into(), op: TensorOp::Constant { values: vec![0.8, -0.3, 0.4, 0.5, -0.6, 0.2] }, inputs: vec![], shape: vec![3, 2] },
                TensorGraphNode { id: "b_g2".into(), op: TensorOp::Constant { values: tile(&[0.05, -0.05], 2) }, inputs: vec![], shape: vec![2, 2] },
                TensorGraphNode { id: "w_d1".into(), op: TensorOp::Constant { values: vec![0.5, -0.3, 0.4, -0.6, 0.7, 0.2] }, inputs: vec![], shape: vec![2, 3] },
                TensorGraphNode { id: "b_d1".into(), op: TensorOp::Constant { values: tile(&[0.1, 0.0, -0.1], 2) }, inputs: vec![], shape: vec![2, 3] },
                TensorGraphNode { id: "w_d2".into(), op: TensorOp::Constant { values: vec![0.9, -0.5, 0.6] }, inputs: vec![], shape: vec![3, 1] },
                TensorGraphNode { id: "b_d2".into(), op: TensorOp::Constant { values: tile(&[-0.1], 2) }, inputs: vec![], shape: vec![2, 1] },
                TensorGraphNode { id: "hg_mm".into(), op: TensorOp::MatMul, inputs: vec!["z".into(), "w_g1".into()], shape: vec![2, 3] },
                TensorGraphNode { id: "hg_pre".into(), op: TensorOp::Add, inputs: vec!["hg_mm".into(), "b_g1".into()], shape: vec![2, 3] },
                TensorGraphNode { id: "hg".into(), op: TensorOp::Activation { activation: DagActivation::ReLU }, inputs: vec!["hg_pre".into()], shape: vec![2, 3] },
                TensorGraphNode { id: "fx_mm".into(), op: TensorOp::MatMul, inputs: vec!["hg".into(), "w_g2".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "fake_x".into(), op: TensorOp::Add, inputs: vec!["fx_mm".into(), "b_g2".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "hd_mm".into(), op: TensorOp::MatMul, inputs: vec!["fake_x".into(), "w_d1".into()], shape: vec![2, 3] },
                TensorGraphNode { id: "hd_pre".into(), op: TensorOp::Add, inputs: vec!["hd_mm".into(), "b_d1".into()], shape: vec![2, 3] },
                TensorGraphNode { id: "hd".into(), op: TensorOp::Activation { activation: DagActivation::ReLU }, inputs: vec!["hd_pre".into()], shape: vec![2, 3] },
                TensorGraphNode { id: "lg_mm".into(), op: TensorOp::MatMul, inputs: vec!["hd".into(), "w_d2".into()], shape: vec![2, 1] },
                TensorGraphNode { id: "logits".into(), op: TensorOp::Add, inputs: vec!["lg_mm".into(), "b_d2".into()], shape: vec![2, 1] },
                TensorGraphNode { id: "probs".into(), op: TensorOp::Activation { activation: DagActivation::Sigmoid }, inputs: vec!["logits".into()], shape: vec![2, 1] },
            ],
            output_node: "probs".to_string(),
            memory_budget_bytes: Some(2048),
        },
        guarantees: NeirGuarantees {
            claimed_level: "machine_precision".to_string(),
            domain_scope: "id_box_only".to_string(),
            outside_domain_guarantee: "none_unknown".to_string(),
            formal_proof_status: "unproven".to_string(),
            open_obligations: Vec::new(),
        },
        provenance: NeirProvenance {
            origin_kind: "edited_neir".to_string(),
            source_digest_sha256: None,
            parent_neir_digest_sha256: None,
            model_digest_sha256: None,
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: None,
            history: Vec::new(),
        },
        diagnostics: Vec::new(),
        content_digest_sha256: String::new(),
    }
    .finalize()
    .expect("finalize gan tensor_graph");

    let text = gan_doc.to_neir_text().expect("print gan");
    let (parsed, rep) = NeirV2Document::from_neir_text(&text).expect("parse gan");
    assert!(rep.valid && rep.content_digest_verified);

    let probs = parsed.evaluate_vec(&[0.0]).expect("eval gan");
    // Exact parity against Cerune 4-route `examples/gan_adversarial.ceru`: 0.4956313736761323
    assert!(
        (probs[0] - 0.4956313736761323).abs() <= 1.0e-12,
        "Rust GAN D(G(z)) mismatch vs Cerune 4-route: {}",
        probs[0]
    );
}

#[test]
fn test_neir_v2_diffusion_ddim_three_language_parity_with_cerune() {
    // Matches `examples/diffusion_ddim.ceru` (seed=42, batch=2, d_x=2, d_hid=3,
    // alpha_bar_t=0.64 -> alpha_bar_prev=0.81, t_norm=0.5).
    let tile = |b: &[f64], rows: usize| -> Vec<f64> {
        let mut out = Vec::with_capacity(rows * b.len());
        for _ in 0..rows {
            out.extend_from_slice(b);
        }
        out
    };
    let s_t = 0.64_f64.sqrt();
    let sig_t = (1.0 - 0.64_f64).sqrt();
    let s_prev = 0.81_f64.sqrt();
    let sig_prev = (1.0 - 0.81_f64).sqrt();

    let ddim_doc = NeirV2Document {
        schema: NEIR_SCHEMA_V2.to_string(),
        ir_kind: "tensor_graph".to_string(),
        function: NeirV2FunctionSig {
            name: "ddim_reverse_step".to_string(),
            input_dim: 4,
            output_dim: 4,
            param_names: (0..4).map(|i| format!("x{i}")).collect(),
            output_names: (0..4).map(|i| format!("y{i}")).collect(),
        },
        domain: DomainSpec {
            kind: "l_inf_box".to_string(),
            dim: 4,
            radius: 2.0,
            outside_status: "unknown".to_string(),
        },
        semantics: NeirV2Semantics {
            precision: "ieee754_binary64".to_string(),
            real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
            accumulation_order: "bias_first_left_fold".to_string(),
            approx_error_bound: Some(0.0),
        },
        body: NeirV2Body::TensorGraph {
            nodes: vec![
                TensorGraphNode { id: "x0".into(), op: TensorOp::Input, inputs: vec![], shape: vec![2, 2] },
                TensorGraphNode { id: "eps".into(), op: TensorOp::GaussianNoise { seed: 42, mean: 0.0, std: 1.0 }, inputs: vec![], shape: vec![2, 2] },
                TensorGraphNode { id: "sx0".into(), op: TensorOp::Scale { factor: s_t }, inputs: vec!["x0".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "seps".into(), op: TensorOp::Scale { factor: sig_t }, inputs: vec!["eps".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "x_t".into(), op: TensorOp::Add, inputs: vec!["sx0".into(), "seps".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "w1_x".into(), op: TensorOp::Constant { values: vec![0.6, -0.3, 0.4, -0.5, 0.7, 0.2] }, inputs: vec![], shape: vec![2, 3] },
                TensorGraphNode { id: "b1_eff".into(), op: TensorOp::Constant { values: tile(&[0.25, -0.15, 0.25], 2) }, inputs: vec![], shape: vec![2, 3] },
                TensorGraphNode { id: "w2".into(), op: TensorOp::Constant { values: vec![0.8, -0.4, 0.3, 0.6, -0.5, 0.2] }, inputs: vec![], shape: vec![3, 2] },
                TensorGraphNode { id: "b2".into(), op: TensorOp::Constant { values: tile(&[0.05, -0.05], 2) }, inputs: vec![], shape: vec![2, 2] },
                TensorGraphNode { id: "h_mm".into(), op: TensorOp::MatMul, inputs: vec!["x_t".into(), "w1_x".into()], shape: vec![2, 3] },
                TensorGraphNode { id: "h_pre".into(), op: TensorOp::Add, inputs: vec!["h_mm".into(), "b1_eff".into()], shape: vec![2, 3] },
                TensorGraphNode { id: "h".into(), op: TensorOp::Activation { activation: DagActivation::ReLU }, inputs: vec!["h_pre".into()], shape: vec![2, 3] },
                TensorGraphNode { id: "e_mm".into(), op: TensorOp::MatMul, inputs: vec!["h".into(), "w2".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "eps_hat".into(), op: TensorOp::Add, inputs: vec!["e_mm".into(), "b2".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "neg_sig_eh".into(), op: TensorOp::Scale { factor: -sig_t }, inputs: vec!["eps_hat".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "num".into(), op: TensorOp::Add, inputs: vec!["x_t".into(), "neg_sig_eh".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "x0_hat".into(), op: TensorOp::Scale { factor: 1.0 / s_t }, inputs: vec!["num".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "p_x0".into(), op: TensorOp::Scale { factor: s_prev }, inputs: vec!["x0_hat".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "p_eps".into(), op: TensorOp::Scale { factor: sig_prev }, inputs: vec!["eps_hat".into()], shape: vec![2, 2] },
                TensorGraphNode { id: "x_prev".into(), op: TensorOp::Add, inputs: vec!["p_x0".into(), "p_eps".into()], shape: vec![2, 2] },
            ],
            output_node: "x_prev".to_string(),
            memory_budget_bytes: Some(2048),
        },
        guarantees: NeirGuarantees {
            claimed_level: "machine_precision".to_string(),
            domain_scope: "id_box_only".to_string(),
            outside_domain_guarantee: "none_unknown".to_string(),
            formal_proof_status: "unproven".to_string(),
            open_obligations: Vec::new(),
        },
        provenance: NeirProvenance {
            origin_kind: "edited_neir".to_string(),
            source_digest_sha256: None,
            parent_neir_digest_sha256: None,
            model_digest_sha256: None,
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: None,
            history: Vec::new(),
        },
        diagnostics: Vec::new(),
        content_digest_sha256: String::new(),
    }
    .finalize()
    .expect("finalize ddim tensor_graph");

    let text = ddim_doc.to_neir_text().expect("print ddim");
    let (parsed, rep) = NeirV2Document::from_neir_text(&text).expect("parse ddim");
    assert!(rep.valid && rep.content_digest_verified);

    let x0 = vec![0.5, -0.4, -0.2, 0.7];
    let y = parsed.evaluate_vec(&x0).expect("eval ddim");
    // Exact parity against Cerune 4-route `examples/diffusion_ddim.ceru`
    assert!(
        (y[0] - (-0.95735646623187354)).abs() <= 1.0e-12,
        "Rust DDIM x_prev[0] mismatch vs Cerune 4-route: {}",
        y[0]
    );
    assert!(
        (y[1] - (-0.54667474536540783)).abs() <= 1.0e-12,
        "Rust DDIM x_prev[1] mismatch vs Cerune 4-route: {}",
        y[1]
    );
}

#[test]
fn test_neir_v2_causal_transformer_lm_three_language_parity_with_cerune() {
    // Matches `examples/causal_transformer_lm.ceru` (seed=2026, seq_len=4, d_model=8, d_ff=16, vocab=8)
    const M: i64 = 2_147_483_647;
    const A: i64 = 48_271;
    let mut state: i64 = (2026 % (M - 1)) + 1;
    let mut fill = |count: usize, scale: f64| -> Vec<f64> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            state = (state * A) % M;
            let u = (state as f64) / (M as f64);
            out.push(-scale + 2.0 * scale * u);
        }
        out
    };

    let (seq_len, d, ff, vocab) = (4usize, 8usize, 16usize, 8usize);
    let w_q = fill(d * d, 0.25);
    let w_k = fill(d * d, 0.25);
    let w_v = fill(d * d, 0.25);
    let w_o = fill(d * d, 0.25);
    let w_1 = fill(d * ff, 0.25);
    let w_2 = fill(ff * d, 0.25);
    let w_lm = fill(d * vocab, 0.25);
    let x = fill(seq_len * d, 0.5);

    let lm_doc = NeirV2Document {
        schema: NEIR_SCHEMA_V2.to_string(),
        ir_kind: "tensor_graph".to_string(),
        function: NeirV2FunctionSig {
            name: "causal_transformer_lm".to_string(),
            input_dim: seq_len * d,
            output_dim: seq_len * vocab,
            param_names: (0..seq_len * d).map(|i| format!("x{i}")).collect(),
            output_names: (0..seq_len * vocab).map(|i| format!("y{i}")).collect(),
        },
        domain: DomainSpec {
            kind: "l_inf_box".to_string(),
            dim: seq_len * d,
            radius: 2.0,
            outside_status: "unknown".to_string(),
        },
        semantics: NeirV2Semantics {
            precision: "ieee754_binary64".to_string(),
            real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
            accumulation_order: "bias_first_left_fold".to_string(),
            approx_error_bound: Some(0.0),
        },
        body: NeirV2Body::TensorGraph {
            nodes: vec![
                TensorGraphNode { id: "x".into(), op: TensorOp::Input, inputs: vec![], shape: vec![seq_len, d] },
                TensorGraphNode { id: "w_q".into(), op: TensorOp::Constant { values: w_q }, inputs: vec![], shape: vec![d, d] },
                TensorGraphNode { id: "w_k".into(), op: TensorOp::Constant { values: w_k }, inputs: vec![], shape: vec![d, d] },
                TensorGraphNode { id: "w_v".into(), op: TensorOp::Constant { values: w_v }, inputs: vec![], shape: vec![d, d] },
                TensorGraphNode { id: "w_o".into(), op: TensorOp::Constant { values: w_o }, inputs: vec![], shape: vec![d, d] },
                TensorGraphNode { id: "w_1".into(), op: TensorOp::Constant { values: w_1 }, inputs: vec![], shape: vec![d, ff] },
                TensorGraphNode { id: "w_2".into(), op: TensorOp::Constant { values: w_2 }, inputs: vec![], shape: vec![ff, d] },
                TensorGraphNode { id: "w_lm".into(), op: TensorOp::Constant { values: w_lm }, inputs: vec![], shape: vec![d, vocab] },
                TensorGraphNode { id: "ln1".into(), op: TensorOp::LayerNorm { eps: 1.0e-5 }, inputs: vec!["x".into()], shape: vec![seq_len, d] },
                TensorGraphNode { id: "q".into(), op: TensorOp::MatMul, inputs: vec!["ln1".into(), "w_q".into()], shape: vec![seq_len, d] },
                TensorGraphNode { id: "k".into(), op: TensorOp::MatMul, inputs: vec!["ln1".into(), "w_k".into()], shape: vec![seq_len, d] },
                TensorGraphNode { id: "v".into(), op: TensorOp::MatMul, inputs: vec!["ln1".into(), "w_v".into()], shape: vec![seq_len, d] },
                TensorGraphNode { id: "ctx".into(), op: TensorOp::CausalScaledDotProductAttention, inputs: vec!["q".into(), "k".into(), "v".into()], shape: vec![seq_len, d] },
                TensorGraphNode { id: "attn".into(), op: TensorOp::MatMul, inputs: vec!["ctx".into(), "w_o".into()], shape: vec![seq_len, d] },
                TensorGraphNode { id: "h1".into(), op: TensorOp::Add, inputs: vec!["x".into(), "attn".into()], shape: vec![seq_len, d] },
                TensorGraphNode { id: "ln2".into(), op: TensorOp::LayerNorm { eps: 1.0e-5 }, inputs: vec!["h1".into()], shape: vec![seq_len, d] },
                TensorGraphNode { id: "ff1".into(), op: TensorOp::MatMul, inputs: vec!["ln2".into(), "w_1".into()], shape: vec![seq_len, ff] },
                TensorGraphNode { id: "ff_act".into(), op: TensorOp::Activation { activation: DagActivation::ReLU }, inputs: vec!["ff1".into()], shape: vec![seq_len, ff] },
                TensorGraphNode { id: "ff2".into(), op: TensorOp::MatMul, inputs: vec!["ff_act".into(), "w_2".into()], shape: vec![seq_len, d] },
                TensorGraphNode { id: "h2".into(), op: TensorOp::Add, inputs: vec!["h1".into(), "ff2".into()], shape: vec![seq_len, d] },
                TensorGraphNode { id: "logits".into(), op: TensorOp::MatMul, inputs: vec!["h2".into(), "w_lm".into()], shape: vec![seq_len, vocab] },
            ],
            output_node: "logits".to_string(),
            memory_budget_bytes: Some(16384),
        },
        guarantees: NeirGuarantees {
            claimed_level: "machine_precision".to_string(),
            domain_scope: "id_box_only".to_string(),
            outside_domain_guarantee: "none_unknown".to_string(),
            formal_proof_status: "unproven".to_string(),
            open_obligations: Vec::new(),
        },
        provenance: NeirProvenance {
            origin_kind: "edited_neir".to_string(),
            source_digest_sha256: None,
            parent_neir_digest_sha256: None,
            model_digest_sha256: None,
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: None,
            history: Vec::new(),
        },
        diagnostics: Vec::new(),
        content_digest_sha256: String::new(),
    }
    .finalize()
    .expect("finalize causal lm tensor_graph");

    let text = lm_doc.to_neir_text().expect("print causal lm");
    let (parsed, rep) = NeirV2Document::from_neir_text(&text).expect("parse causal lm");
    assert!(rep.valid && rep.content_digest_verified);

    let y = parsed.evaluate_vec(&x).expect("eval causal lm");
    assert!(
        (y[0] - 0.079666095604637291).abs() <= 1.0e-12,
        "Rust Causal LM logits[0] mismatch vs Cerune 4-route: {}",
        y[0]
    );
    assert!(
        (y[24] - 0.23446323622833579).abs() <= 1.0e-12,
        "Rust Causal LM logits[24] mismatch vs Cerune 4-route: {}",
        y[24]
    );
}

#[test]
fn test_neir_v2_multilayer_causal_lm_three_language_parity_with_cerune() {
    // Matches `examples/multilayer_causal_lm.ceru` (L=2, seed=2026, seq_len=4, d_model=8, d_ff=16, vocab=8)
    const M: i64 = 2_147_483_647;
    const A: i64 = 48_271;
    let mut state: i64 = (2026 % (M - 1)) + 1;
    let mut fill = |count: usize, scale: f64| -> Vec<f64> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            state = (state * A) % M;
            let u = (state as f64) / (M as f64);
            out.push(-scale + 2.0 * scale * u);
        }
        out
    };

    let (seq_len, d, ff, vocab) = (4usize, 8usize, 16usize, 8usize);
    let mut nodes: Vec<TensorGraphNode> = vec![TensorGraphNode {
        id: "x".into(),
        op: TensorOp::Input,
        inputs: vec![],
        shape: vec![seq_len, d],
    }];

    let mut cur = "x".to_string();
    for li in 0..2 {
        let p = format!("l{li}");
        let w_q = fill(d * d, 0.22);
        let w_k = fill(d * d, 0.22);
        let w_v = fill(d * d, 0.22);
        let w_o = fill(d * d, 0.22);
        let w_1 = fill(d * ff, 0.22);
        let w_2 = fill(ff * d, 0.22);
        nodes.extend(vec![
            TensorGraphNode { id: format!("{p}_wq"), op: TensorOp::Constant { values: w_q }, inputs: vec![], shape: vec![d, d] },
            TensorGraphNode { id: format!("{p}_wk"), op: TensorOp::Constant { values: w_k }, inputs: vec![], shape: vec![d, d] },
            TensorGraphNode { id: format!("{p}_wv"), op: TensorOp::Constant { values: w_v }, inputs: vec![], shape: vec![d, d] },
            TensorGraphNode { id: format!("{p}_wo"), op: TensorOp::Constant { values: w_o }, inputs: vec![], shape: vec![d, d] },
            TensorGraphNode { id: format!("{p}_w1"), op: TensorOp::Constant { values: w_1 }, inputs: vec![], shape: vec![d, ff] },
            TensorGraphNode { id: format!("{p}_w2"), op: TensorOp::Constant { values: w_2 }, inputs: vec![], shape: vec![ff, d] },
            TensorGraphNode { id: format!("{p}_ln1"), op: TensorOp::LayerNorm { eps: 1.0e-5 }, inputs: vec![cur.clone()], shape: vec![seq_len, d] },
            TensorGraphNode { id: format!("{p}_q"), op: TensorOp::MatMul, inputs: vec![format!("{p}_ln1"), format!("{p}_wq")], shape: vec![seq_len, d] },
            TensorGraphNode { id: format!("{p}_k"), op: TensorOp::MatMul, inputs: vec![format!("{p}_ln1"), format!("{p}_wk")], shape: vec![seq_len, d] },
            TensorGraphNode { id: format!("{p}_v"), op: TensorOp::MatMul, inputs: vec![format!("{p}_ln1"), format!("{p}_wv")], shape: vec![seq_len, d] },
            TensorGraphNode { id: format!("{p}_ctx"), op: TensorOp::CausalScaledDotProductAttention, inputs: vec![format!("{p}_q"), format!("{p}_k"), format!("{p}_v")], shape: vec![seq_len, d] },
            TensorGraphNode { id: format!("{p}_attn"), op: TensorOp::MatMul, inputs: vec![format!("{p}_ctx"), format!("{p}_wo")], shape: vec![seq_len, d] },
            TensorGraphNode { id: format!("{p}_h1"), op: TensorOp::Add, inputs: vec![cur.clone(), format!("{p}_attn")], shape: vec![seq_len, d] },
            TensorGraphNode { id: format!("{p}_ln2"), op: TensorOp::LayerNorm { eps: 1.0e-5 }, inputs: vec![format!("{p}_h1")], shape: vec![seq_len, d] },
            TensorGraphNode { id: format!("{p}_ff1"), op: TensorOp::MatMul, inputs: vec![format!("{p}_ln2"), format!("{p}_w1")], shape: vec![seq_len, ff] },
            TensorGraphNode { id: format!("{p}_act"), op: TensorOp::Activation { activation: DagActivation::ReLU }, inputs: vec![format!("{p}_ff1")], shape: vec![seq_len, ff] },
            TensorGraphNode { id: format!("{p}_ff2"), op: TensorOp::MatMul, inputs: vec![format!("{p}_act"), format!("{p}_w2")], shape: vec![seq_len, d] },
            TensorGraphNode { id: format!("{p}_h2"), op: TensorOp::Add, inputs: vec![format!("{p}_h1"), format!("{p}_ff2")], shape: vec![seq_len, d] },
        ]);
        cur = format!("{p}_h2");
    }
    let w_lm = fill(d * vocab, 0.22);
    let x = fill(seq_len * d, 0.5);
    nodes.push(TensorGraphNode { id: "w_lm".into(), op: TensorOp::Constant { values: w_lm }, inputs: vec![], shape: vec![d, vocab] });
    nodes.push(TensorGraphNode { id: "logits".into(), op: TensorOp::MatMul, inputs: vec![cur, "w_lm".into()], shape: vec![seq_len, vocab] });

    let doc = NeirV2Document {
        schema: NEIR_SCHEMA_V2.to_string(),
        ir_kind: "tensor_graph".to_string(),
        function: NeirV2FunctionSig {
            name: "multilayer_causal_lm".to_string(),
            input_dim: seq_len * d,
            output_dim: seq_len * vocab,
            param_names: (0..seq_len * d).map(|i| format!("x{i}")).collect(),
            output_names: (0..seq_len * vocab).map(|i| format!("y{i}")).collect(),
        },
        domain: DomainSpec { kind: "l_inf_box".to_string(), dim: seq_len * d, radius: 2.0, outside_status: "unknown".to_string() },
        semantics: NeirV2Semantics {
            precision: "ieee754_binary64".to_string(),
            real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
            accumulation_order: "bias_first_left_fold".to_string(),
            approx_error_bound: Some(0.0),
        },
        body: NeirV2Body::TensorGraph { nodes, output_node: "logits".to_string(), memory_budget_bytes: Some(32768) },
        guarantees: NeirGuarantees {
            claimed_level: "machine_precision".to_string(),
            domain_scope: "id_box_only".to_string(),
            outside_domain_guarantee: "none_unknown".to_string(),
            formal_proof_status: "unproven".to_string(),
            open_obligations: Vec::new(),
        },
        provenance: NeirProvenance {
            origin_kind: "edited_neir".to_string(),
            source_digest_sha256: None,
            parent_neir_digest_sha256: None,
            model_digest_sha256: None,
            tool_version: NERUNE_COMPILER_VERSION.to_string(),
            cerune_rev: None,
            history: Vec::new(),
        },
        diagnostics: Vec::new(),
        content_digest_sha256: String::new(),
    }
    .finalize()
    .expect("finalize 2-layer causal lm");

    let text = doc.to_neir_text().expect("print 2-layer");
    let (parsed, rep) = NeirV2Document::from_neir_text(&text).expect("parse 2-layer");
    assert!(rep.valid && rep.content_digest_verified);

    let y = parsed.evaluate_vec(&x).expect("eval 2-layer");
    assert!(
        (y[0] - 0.033083930802865605).abs() <= 1.0e-12,
        "Rust 2-layer Causal LM logits[0] mismatch vs Cerune 4-route: {}",
        y[0]
    );
    assert!(
        (y[24] - 0.088262600146987044).abs() <= 1.0e-12,
        "Rust 2-layer Causal LM logits[24] mismatch vs Cerune 4-route: {}",
        y[24]
    );

    // Human-readable explain view must emit LayerNorm (CE4/CE5/CE10) and Multi-Layer Causal (CE11) diagnostics
    let explained = parsed.explain_human_readable();
    assert!(explained.contains("=== NEIR v2 Explain: multilayer_causal_lm ==="));
    assert!(explained.contains("[CE1]"));
    assert!(explained.contains("[CE4/CE5/CE10]"));
    assert!(explained.contains("[CE11]"));

    // Phase 10c: exact static resource cost accounting must match static memory & FLOPs
    let cost = parsed.estimate_resource_cost();
    assert_eq!(cost.param_count, 2 * (4 * 64 + 2 * 128) + 64);
    assert!(cost.static_memory_bytes <= 32768);
    assert!(cost.estimated_flops > 0);
}
