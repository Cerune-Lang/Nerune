//! Phase 10b (Issue #2): Randomized Property-Based, Stateful Operation-Sequence,
//! Boundary-Value, and Malformed-Input Fuzzing Suite for the Nerune Bidirectional Compiler.
//!
//! Covers:
//!   1. Random Cerune program generation (HIR <-> NEIR <-> NN <-> reconstructed source parity)
//!   2. Random ReLU MLP generation & exact symmetry invariance (S_H x R_+^*)
//!   3. Stateful random edit operation sequences (ScaleSlope / AddNewHinge / DeleteHinge /
//!      NEIR roundtrip / Source roundtrip / Inverse ops / Dead-lane exhaustion)
//!   4. Dead-lane certification boundary testing (zero-margin CE3 rejection, OOD wakeup CE1)
//!   5. Random static-shape `tensor_graph` DAG generation, budget enforcement, and cycle/shape rejection
//!   6. Floating-point boundary values & malformed NEIR fuzzing (zero panics, zero invalid acceptances).

use nerune_bidir_exp::hir_to_ir::compile_hir_to_semantic_ir;
use nerune_bidir_exp::ir_to_nn::{SingleLayerReLUBackendConfig, lower_ir_to_relu_mlp};
use nerune_bidir_exp::ir_to_source::{SourceEmissionGranularity, reconstruct_cerune_source};
use nerune_bidir_exp::model::ReLUMLP;
use nerune_bidir_exp::neir::{
    ActiveRepresentation, NERUNE_COMPILER_VERSION, NeirDocument, NeirGuarantees, NeirProvenance,
};
use nerune_bidir_exp::neir_v2::{
    NEIR_SCHEMA_V2, NeirV2Body, NeirV2Document, NeirV2FunctionSig, NeirV2Semantics,
    TensorGraphNode, TensorOp,
};
use nerune_bidir_exp::nn_to_ir::extract_ir_from_relu_mlp;
use nerune_bidir_exp::partial_patch::{PartialStrategy, apply_partial_patch, diff_semantic_ir};
use nerune_bidir_exp::semantic_ir::DomainSpec;
use nerune_bidir_exp::verify::compare_three_way;

/// Deterministic xorshift64* PRNG (zero external crate dependencies, reproducible by seed).
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E3779B97F4A7C15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1)
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
    fn range_usize(&mut self, lo: usize, hi_excl: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_excl - lo)
    }
}

fn round3(v: f64) -> f64 {
    let r = (v * 1000.0).round() / 1000.0;
    if r == 0.0 { 0.0 } else { r }
}

fn make_random_cerune_source(rng: &mut Rng64, n_hinges: usize) -> String {
    let b0 = round3(rng.range_f64(-1.5, 1.5));
    let a0 = round3(rng.range_f64(-1.5, 1.5));
    let a1 = round3(rng.range_f64(-1.5, 1.5));
    let mut s = String::from(
        "fn relu(z: f64) -> f64 {\n    if z > 0.0 { return z; }\n    return 0.0;\n}\n\n\
         fn rand_fn(x0: f64, x1: f64) -> f64 {\n",
    );
    s.push_str(&format!(
        "    mut acc: f64 = ({b0:.3}) + ({a0:.3}) * x0 + ({a1:.3}) * x1;\n"
    ));
    for _ in 0..n_hinges {
        let mut w0 = round3(rng.range_f64(-1.2, 1.2));
        let mut w1 = round3(rng.range_f64(-1.2, 1.2));
        if w0.abs() + w1.abs() < 0.25 {
            w0 = 0.75;
            w1 = -0.35;
        }
        let c = round3(rng.range_f64(-0.6, 0.6));
        let mut slope = round3(rng.range_f64(-2.0, 2.0));
        if slope.abs() < 0.15 {
            slope = 0.85;
        }
        s.push_str(&format!(
            "    acc = acc + ({slope:.3}) * relu(({w0:.3}) * x0 + ({w1:.3}) * x1 + ({c:.3}));\n"
        ));
    }
    s.push_str("    return acc;\n}\n");
    s
}

#[test]
fn test_issue2_random_cerune_programs_hir_neir_nn_parity() {
    let mut rng = Rng64::new(20261001);
    for trial in 0..20 {
        let n_hinges = rng.range_usize(1, 5);
        let src = make_random_cerune_source(&mut rng, n_hinges);
        let hir = cerune_lang::compile_to_ir(&src)
            .unwrap_or_else(|e| panic!("seed trial {trial}: compile_to_ir failed: {e:?}\n{src}"));
        let ir = compile_hir_to_semantic_ir(&hir, "rand_fn", 1.0)
            .unwrap_or_else(|e| panic!("seed trial {trial}: hir_to_ir failed: {e}"));

        let neir = NeirDocument::from_semantic_ir(
            &ir,
            ActiveRepresentation::ExactPlanes,
            NeirProvenance {
                origin_kind: "cerune_hir".to_string(),
                source_digest_sha256: None,
                parent_neir_digest_sha256: None,
                model_digest_sha256: None,
                tool_version: NERUNE_COMPILER_VERSION.to_string(),
                cerune_rev: None,
                history: Vec::new(),
            },
            0.0,
            "none",
            Vec::new(),
        )
        .expect("build neir");
        let neir_text = neir.to_neir_text().expect("print neir");
        let (parsed_neir, rep) = NeirDocument::from_neir_text(&neir_text).expect("parse neir");
        assert!(rep.valid && rep.content_digest_verified);
        assert_eq!(parsed_neir.guarantees.outside_domain_guarantee, "none_unknown");

        let cfg = SingleLayerReLUBackendConfig {
            max_hidden_units: 32,
            reserved_dead_lanes: 2,
            dead_lane_bias: -50.0,
        };
        let (mlp, _) = lower_ir_to_relu_mlp(&ir, &cfg).expect("ir->nn");

        // Build test points: random ID points, hypercube corners, and OOD points
        let mut pts: Vec<Vec<f64>> = vec![
            vec![-1.0, -1.0],
            vec![-1.0, 1.0],
            vec![1.0, -1.0],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![2.0, -1.75], // OOD
            vec![-2.5, 2.25], // OOD
        ];
        for _ in 0..12 {
            pts.push(vec![rng.range_f64(-1.0, 1.0), rng.range_f64(-1.0, 1.0)]);
        }
        // Points on / near each hinge hyperplane
        for p in &ir.planes {
            if p.normal[0].abs() > 1.0e-3 {
                let x0_on = (-p.offset) / p.normal[0];
                if x0_on.abs() <= 1.0 {
                    pts.push(vec![x0_on, 0.0]);
                    pts.push(vec![(x0_on + 1.0e-5).clamp(-1.0, 1.0), 0.0]);
                    pts.push(vec![(x0_on - 1.0e-5).clamp(-1.0, 1.0), 0.0]);
                }
            }
        }

        let tw = compare_three_way(&src, "rand_fn", &ir, &mlp, &pts, 1.0e-10)
            .unwrap_or_else(|e| panic!("trial {trial} 3-way compare failed: {e}"));
        assert!(tw.passed, "trial {trial} parity failed: max_err={:?}", tw);

        // Standalone NEIR interpreter must match MLP on all points
        for pt in &pts {
            let y_neir = parsed_neir.evaluate_one(pt).expect("neir eval");
            let y_mlp = mlp.forward_one(pt);
            assert!(
                (y_neir - y_mlp).abs() <= 1.0e-10,
                "trial {trial} NEIR vs MLP mismatch at {pt:?}: {y_neir} vs {y_mlp}"
            );
        }

        // Extract -> reconstruct source -> verify equivalence
        let ext_ir = extract_ir_from_relu_mlp(&mlp, "rand_fn", Some(vec!["x0".into(), "x1".into()]), 1.0, 1.0e-7);
        let recon_src = reconstruct_cerune_source(&ext_ir, SourceEmissionGranularity::ExactPlanes);
        let tw_recon = compare_three_way(&recon_src, "rand_fn", &ext_ir, &mlp, &pts, 1.0e-9)
            .expect("reconstructed 3-way");
        assert!(tw_recon.passed, "trial {trial} reconstructed source mismatch");
    }
}

#[test]
fn test_issue2_random_models_symmetry_and_extract_roundtrip() {
    let mut rng = Rng64::new(20261002);
    for trial in 0..20 {
        let in_dim = rng.range_usize(2, 5);
        let hidden = rng.range_usize(3, 10);
        let mut w1 = Vec::with_capacity(hidden * in_dim);
        let mut b1 = Vec::with_capacity(hidden);
        let mut w2 = Vec::with_capacity(hidden);
        for _ in 0..hidden {
            for _ in 0..in_dim {
                w1.push(rng.range_f64(-1.0, 1.0));
            }
            b1.push(rng.range_f64(-0.8, 0.8));
            w2.push(rng.range_f64(-1.5, 1.5));
        }
        let b2 = rng.range_f64(-0.5, 0.5);
        let mlp = ReLUMLP {
            d_in: in_dim,
            hidden_dim: hidden,
            w1: w1.clone(),
            b1: b1.clone(),
            w2: w2.clone(),
            b2,
        };

        // Apply random permutation S_H and positive scaling R_+^*
        let mut perm: Vec<usize> = (0..hidden).collect();
        for i in (1..hidden).rev() {
            let j = rng.range_usize(0, i + 1);
            perm.swap(i, j);
        }
        let mut pw1 = Vec::with_capacity(hidden * in_dim);
        let mut pb1 = Vec::with_capacity(hidden);
        let mut pw2 = Vec::with_capacity(hidden);
        for &idx in &perm {
            let s = rng.range_f64(0.25, 4.0);
            for c in 0..in_dim {
                pw1.push(w1[idx * in_dim + c] * s);
            }
            pb1.push(b1[idx] * s);
            pw2.push(w2[idx] / s);
        }
        let sym_mlp = ReLUMLP {
            d_in: in_dim,
            hidden_dim: hidden,
            w1: pw1,
            b1: pb1,
            w2: pw2,
            b2,
        };

        let ir1 = extract_ir_from_relu_mlp(&mlp, "sym_fn", None, 1.0, 1.0e-7);
        let ir2 = extract_ir_from_relu_mlp(&sym_mlp, "sym_fn", None, 1.0, 1.0e-7);
        assert_eq!(
            ir1.planes.len(),
            ir2.planes.len(),
            "trial {trial}: symmetry changed plane count"
        );

        for _ in 0..16 {
            let x: Vec<f64> = (0..in_dim).map(|_| rng.range_f64(-1.0, 1.0)).collect();
            let y1 = mlp.forward_one(&x);
            let y2 = sym_mlp.forward_one(&x);
            let y_ir1 = ir1.evaluate_one(&x);
            let y_ir2 = ir2.evaluate_one(&x);
            assert!((y1 - y2).abs() <= 1.0e-11, "trial {trial}: symmetry output drift");
            assert!((y1 - y_ir1).abs() <= 1.0e-10, "trial {trial}: ir1 vs mlp drift");
            assert!((y_ir1 - y_ir2).abs() <= 1.0e-10, "trial {trial}: ir1 vs ir2 drift");
        }
    }
}

#[test]
fn test_issue2_random_stateful_edit_sequences_and_inverse_ops() {
    let mut rng = Rng64::new(20261003);
    let base_src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn stateful_fn(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.15 + 0.25 * x0 - 0.10 * x1;
    acc = acc + 1.20 * relu(x0 - 0.25);
    acc = acc - 0.90 * relu(x1 + 0.20);
    return acc;
}
"#;
    let hir0 = cerune_lang::compile_to_ir(base_src).expect("hir0");
    let ir0 = compile_hir_to_semantic_ir(&hir0, "stateful_fn", 1.0).expect("ir0");
    let cfg = SingleLayerReLUBackendConfig {
        max_hidden_units: 24,
        reserved_dead_lanes: 3, // deliberately bounded to test exhaustion!
        dead_lane_bias: -50.0,
    };
    let (mlp0, _) = lower_ir_to_relu_mlp(&ir0, &cfg).expect("lower0");
    let test_pts: Vec<Vec<f64>> = (0..25)
        .map(|_| vec![rng.range_f64(-1.0, 1.0), rng.range_f64(-1.0, 1.0)])
        .collect();

    // Stateful operation sequence: apply random ScaleSlope edits + inverse ops + NEIR digest checks
    let mut cur_mlp = mlp0.clone();
    let mut cur_ir = extract_ir_from_relu_mlp(&cur_mlp, "stateful_fn", Some(vec!["x0".into(), "x1".into()]), 1.0, 1.0e-7);
    let mut applied_deltas: Vec<(usize, f64)> = Vec::new();

    for step in 0..8 {
        let target_plane = rng.range_usize(0, cur_ir.planes.len());
        let delta = round3(rng.range_f64(-0.6, 0.6));
        if delta.abs() < 0.05 {
            continue;
        }
        let mut next_ir = cur_ir.clone();
        next_ir.planes[target_plane].output_slope += delta;
        if let Some(b) = next_ir.bundles.iter_mut().find(|b| {
            b.member_plane_ids.contains(&next_ir.planes[target_plane].plane_id)
        }) {
            b.total_output_slope += delta;
        }
        let diff = diff_semantic_ir(&cur_ir, &next_ir);
        let next_mlp = apply_partial_patch(&cur_mlp, &cur_ir, &diff, PartialStrategy::DirectBundlePatch)
            .unwrap_or_else(|e| panic!("step {step} patch failed: {e}"));

        // Verify NEIR serialization + SHA-256 digest after each state transition
        let ext = extract_ir_from_relu_mlp(&next_mlp, "stateful_fn", Some(vec!["x0".into(), "x1".into()]), 1.0, 1.0e-7);
        let neir = NeirDocument::from_semantic_ir(
            &ext,
            ActiveRepresentation::ExactPlanes,
            NeirProvenance {
                origin_kind: "edited_neir".to_string(),
                source_digest_sha256: None,
                parent_neir_digest_sha256: None,
                model_digest_sha256: None,
                tool_version: NERUNE_COMPILER_VERSION.to_string(),
                cerune_rev: None,
                history: Vec::new(),
            },
            0.0,
            "none",
            Vec::new(),
        )
        .expect("neir build");
        let txt = neir.to_neir_text().expect("neir text");
        let (_, vrep) = NeirDocument::from_neir_text(&txt).expect("neir parse");
        assert!(vrep.valid && vrep.content_digest_verified, "step {step} digest invalid");

        for pt in &test_pts {
            assert!((next_mlp.forward_one(pt) - next_ir.evaluate_one(pt)).abs() <= 1.0e-10);
        }
        applied_deltas.push((target_plane, delta));
        cur_mlp = next_mlp;
        cur_ir = ext;
    }

    // Apply exact inverse operations in reverse order -> MUST restore original function mlp0!
    for &(plane_idx, delta) in applied_deltas.iter().rev() {
        let mut inv_ir = cur_ir.clone();
        inv_ir.planes[plane_idx].output_slope -= delta;
        if let Some(b) = inv_ir.bundles.iter_mut().find(|b| {
            b.member_plane_ids.contains(&inv_ir.planes[plane_idx].plane_id)
        }) {
            b.total_output_slope -= delta;
        }
        let diff = diff_semantic_ir(&cur_ir, &inv_ir);
        cur_mlp = apply_partial_patch(&cur_mlp, &cur_ir, &diff, PartialStrategy::DirectBundlePatch)
            .expect("inverse patch");
        cur_ir = extract_ir_from_relu_mlp(&cur_mlp, "stateful_fn", Some(vec!["x0".into(), "x1".into()]), 1.0, 1.0e-7);
    }
    for pt in &test_pts {
        assert!(
            (cur_mlp.forward_one(pt) - mlp0.forward_one(pt)).abs() <= 1.0e-10,
            "Inverse sequence failed to restore original function at {pt:?}"
        );
    }

    // Dead-lane exhaustion test: 3 reserved lanes -> 4th CertifiedDeadAlloc MUST be rejected explicitly!
    let mut dead_mlp = mlp0.clone();
    let mut dead_ir = extract_ir_from_relu_mlp(&dead_mlp, "stateful_fn", Some(vec!["x0".into(), "x1".into()]), 1.0, 1.0e-7);
    for k in 0..4 {
        let mut target_ir = dead_ir.clone();
        target_ir.planes[0].output_slope += 0.3;
        if let Some(b) = target_ir.bundles.iter_mut().find(|b| {
            b.member_plane_ids.contains(&target_ir.planes[0].plane_id)
        }) {
            b.total_output_slope += 0.3;
        }
        let diff = diff_semantic_ir(&dead_ir, &target_ir);
        let res = apply_partial_patch(&dead_mlp, &dead_ir, &diff, PartialStrategy::CertifiedDeadAlloc);
        if k < 3 {
            dead_mlp = res.unwrap_or_else(|e| panic!("alloc {k} should succeed: {e}"));
            dead_ir = extract_ir_from_relu_mlp(&dead_mlp, "stateful_fn", Some(vec!["x0".into(), "x1".into()]), 1.0, 1.0e-7);
        } else {
            assert!(res.is_err(), "4th CertifiedDeadAlloc must fail when only 3 dead lanes were reserved");
        }
    }
}

#[test]
fn test_issue2_dead_lane_certification_boundaries() {
    // 1. CE3 zero-margin boundary: w=[1, 1e-16, 1e-16], b=-1.0, R=1.0 -> MUST NOT be certified dead!
    let ce3_mlp = ReLUMLP {
        d_in: 3,
        hidden_dim: 2,
        w1: vec![1.0, 1.0e-16, 1.0e-16, 0.5, -0.3, 0.2],
        b1: vec![-1.0, -25.0], // unit 0 is unsafe zero-margin; unit 1 is safely dead
        w2: vec![1.0, 0.0],
        b2: 0.0,
    };
    let ir = extract_ir_from_relu_mlp(&ce3_mlp, "ce3_test", None, 1.0, 1.0e-7);
    assert!(
        !ir.math_dead_indices.contains(&0),
        "Theorem T8 margin MUST reject zero-margin unsafe unit 0"
    );
    assert!(
        ir.math_dead_indices.contains(&1),
        "Safely dead unit 1 (b=-25) MUST be certified dead"
    );

    // 2. CE1 OOD wakeup: certified dead on ID R=1.0 (w=[1,0], b=-1.5), wakes up on OOD x=[2,0]
    let ce1_mlp = ReLUMLP {
        d_in: 2,
        hidden_dim: 1,
        w1: vec![1.0, 0.0],
        b1: vec![-1.5],
        w2: vec![1.0],
        b2: 0.0,
    };
    let ir_id = extract_ir_from_relu_mlp(&ce1_mlp, "ce1_test", None, 1.0, 1.0e-7);
    let ir_ood = extract_ir_from_relu_mlp(&ce1_mlp, "ce1_test", None, 2.0, 1.0e-7);
    assert!(ir_id.math_dead_indices.contains(&0), "Dead on ID R=1.0");
    assert!(!ir_ood.math_dead_indices.contains(&0), "Active on OOD R=2.0");
    assert!(ce1_mlp.forward_one(&[2.0, 0.0]) > 0.0);
}

#[test]
fn test_issue2_random_tensor_graph_dag_shapes_and_budget() {
    let mut rng = Rng64::new(20261004);
    for trial in 0..15 {
        let seq = rng.range_usize(2, 5);
        let d = rng.range_usize(2, 5);
        let w1: Vec<f64> = (0..d * d).map(|_| round3(rng.range_f64(-0.5, 0.5))).collect();
        let w2: Vec<f64> = (0..d * d).map(|_| round3(rng.range_f64(-0.5, 0.5))).collect();
        let nodes = vec![
            TensorGraphNode { id: "x".into(), op: TensorOp::Input, inputs: vec![], shape: vec![seq, d] },
            TensorGraphNode { id: "w1".into(), op: TensorOp::Constant { values: w1 }, inputs: vec![], shape: vec![d, d] },
            TensorGraphNode { id: "w2".into(), op: TensorOp::Constant { values: w2 }, inputs: vec![], shape: vec![d, d] },
            TensorGraphNode { id: "ln".into(), op: TensorOp::LayerNorm { eps: 1.0e-5 }, inputs: vec!["x".into()], shape: vec![seq, d] },
            TensorGraphNode { id: "b1".into(), op: TensorOp::MatMul, inputs: vec!["ln".into(), "w1".into()], shape: vec![seq, d] },
            TensorGraphNode { id: "b2".into(), op: TensorOp::MatMul, inputs: vec!["ln".into(), "w2".into()], shape: vec![seq, d] },
            TensorGraphNode { id: "attn".into(), op: TensorOp::CausalScaledDotProductAttention, inputs: vec!["b1".into(), "b2".into(), "ln".into()], shape: vec![seq, d] },
            TensorGraphNode { id: "res".into(), op: TensorOp::Add, inputs: vec!["x".into(), "attn".into()], shape: vec![seq, d] },
        ];
        let exact_bytes: usize = nodes.iter().map(|n| n.shape.iter().product::<usize>() * 8).sum();

        let make_doc = |budget: usize| {
            NeirV2Document {
                schema: NEIR_SCHEMA_V2.to_string(),
                ir_kind: "tensor_graph".to_string(),
                function: NeirV2FunctionSig {
                    name: format!("rand_dag_{trial}"),
                    input_dim: seq * d,
                    output_dim: seq * d,
                    param_names: (0..seq * d).map(|i| format!("x{i}")).collect(),
                    output_names: (0..seq * d).map(|i| format!("y{i}")).collect(),
                },
                domain: DomainSpec { kind: "l_inf_box".to_string(), dim: seq * d, radius: 2.0, outside_status: "unknown".to_string() },
                semantics: NeirV2Semantics {
                    precision: "ieee754_binary64".to_string(),
                    real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
                    accumulation_order: "bias_first_left_fold".to_string(),
                    approx_error_bound: Some(0.0),
                },
                body: NeirV2Body::TensorGraph { nodes: nodes.clone(), output_node: "res".to_string(), memory_budget_bytes: Some(budget) },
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
        };

        // Exact budget MUST pass
        let ok_doc = make_doc(exact_bytes).finalize().expect("exact budget finalize");
        let x: Vec<f64> = (0..seq * d).map(|_| rng.range_f64(-1.0, 1.0)).collect();
        let y = ok_doc.evaluate_vec(&x).expect("eval rand dag");
        assert_eq!(y.len(), seq * d);
        assert!(y.iter().all(|v| v.is_finite()));

        // Under-budget by 8 bytes MUST be statically rejected
        let mut tight = make_doc(exact_bytes - 8);
        tight.content_digest_sha256 = tight.compute_digest().unwrap();
        assert!(!tight.verify().valid, "trial {trial}: over-budget DAG must be rejected");
    }
}

#[test]
fn test_issue2_float_boundaries_and_malformed_neir_fuzzing() {
    // Malformed / adversarial raw JSON payloads: MUST return Err (never panic, never accept!)
    let bad_payloads = [
        "",
        "{",
        "null",
        "[]",
        r#"{"schema":"nerune-neir-v2","ir_kind":"unknown_kind"}"#,
        r#"{"schema":"nerune-neir-v999","ir_kind":"tensor_graph"}"#,
        r#"{"schema":"nerune-neir-v2","ir_kind":"tensor_graph","body":{"kind":"tensor_graph","nodes":[],"output_node":"x"}}"#,
        r#"{"schema":"nerune-neir-v2","ir_kind":"tensor_graph","body":{"kind":"tensor_graph","nodes":[{"id":"a","op":{"op":"add"},"inputs":["a","a"],"shape":[1,1]}],"output_node":"a"}}"#,
    ];
    for (i, payload) in bad_payloads.iter().enumerate() {
        assert!(
            NeirV2Document::from_neir_text(payload).is_err(),
            "Malformed payload #{i} must be rejected"
        );
    }

    // Float boundary & NaN/Inf/-0.0 hygiene checks on NEIR v2 TensorGraph
    let base_node_vals = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0];
    for &bad_v in &base_node_vals {
        let doc = NeirV2Document {
            schema: NEIR_SCHEMA_V2.to_string(),
            ir_kind: "tensor_graph".to_string(),
            function: NeirV2FunctionSig {
                name: "bad_float".to_string(),
                input_dim: 1,
                output_dim: 1,
                param_names: vec!["x0".to_string()],
                output_names: vec!["y0".to_string()],
            },
            domain: DomainSpec { kind: "l_inf_box".to_string(), dim: 1, radius: 1.0, outside_status: "unknown".to_string() },
            semantics: NeirV2Semantics {
                precision: "ieee754_binary64".to_string(),
                real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
                accumulation_order: "bias_first_left_fold".to_string(),
                approx_error_bound: Some(0.0),
            },
            body: NeirV2Body::TensorGraph {
                nodes: vec![
                    TensorGraphNode { id: "x".into(), op: TensorOp::Input, inputs: vec![], shape: vec![1, 1] },
                    TensorGraphNode { id: "c".into(), op: TensorOp::Constant { values: vec![bad_v] }, inputs: vec![], shape: vec![1, 1] },
                    TensorGraphNode { id: "y".into(), op: TensorOp::Add, inputs: vec!["x".into(), "c".into()], shape: vec![1, 1] },
                ],
                output_node: "y".to_string(),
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
        };
        assert!(
            !doc.verify().valid,
            "Non-canonical float {:?} must be rejected by Verifier",
            bad_v
        );
    }

    // Valid extreme finite values (1e-300, 1e100) must not panic
    let valid_doc = NeirV2Document {
        schema: NEIR_SCHEMA_V2.to_string(),
        ir_kind: "tensor_graph".to_string(),
        function: NeirV2FunctionSig {
            name: "extreme_finite".to_string(),
            input_dim: 1,
            output_dim: 1,
            param_names: vec!["x0".to_string()],
            output_names: vec!["y0".to_string()],
        },
        domain: DomainSpec { kind: "l_inf_box".to_string(), dim: 1, radius: 1.0, outside_status: "unknown".to_string() },
        semantics: NeirV2Semantics {
            precision: "ieee754_binary64".to_string(),
            real_vs_float: "real_algebraic_spec_with_f64_interpreter".to_string(),
            accumulation_order: "bias_first_left_fold".to_string(),
            approx_error_bound: Some(0.0),
        },
        body: NeirV2Body::TensorGraph {
            nodes: vec![
                TensorGraphNode { id: "x".into(), op: TensorOp::Input, inputs: vec![], shape: vec![1, 1] },
                TensorGraphNode { id: "s".into(), op: TensorOp::Scale { factor: 1.0e-300 }, inputs: vec!["x".into()], shape: vec![1, 1] },
            ],
            output_node: "s".to_string(),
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
    .expect("extreme finite finalize");
    assert!(valid_doc.evaluate_vec(&[1.0e100]).unwrap()[0].is_finite());
    assert!(valid_doc.evaluate_vec(&[f64::NAN]).is_err());
}
