//! Experimental & Stateful Property-Based Tests for Neural Linker + Semantic Allocator
//! (Nerune Issues #2, #3, #4).

use nerune_bidir_exp::hir_to_ir::compile_hir_to_semantic_ir;
use nerune_bidir_exp::ir_to_nn::{SingleLayerReLUBackendConfig, lower_ir_to_relu_mlp};
use nerune_bidir_exp::model::ReLUMLP;
use nerune_bidir_exp::neural_linker::{
    ConflictPolicy, LinkError, LinkInput, NeuralObject, ObjectOrigin, RESERVED_DEAD_BIAS,
    SemanticAllocator, SlotState, link_static, mat_vec_mul,
};
use nerune_bidir_exp::nn_to_ir::make_deterministic_probe_grid;
use nerune_bidir_exp::semantic_ir::BoundaryPlane;

const BASE_CERU: &str = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn base_model(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.25 + 0.5 * x0 - 0.3 * x1;
    acc = acc + 1.2 * relu(x0 + x1 - 0.5);
    return acc;
}
"#;

const RULE_A_CERU: &str = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn rule_a(x0: f64, x1: f64) -> f64 {
    // Active only in E_A = { x0 > 0.4 }
    return 2.5 * relu(x0 - 0.4) + 0.0 * x1;
}
"#;

const RULE_B_CERU: &str = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn rule_b(x0: f64, x1: f64) -> f64 {
    // Active only in E_B = { x1 < -0.4 } (Wait: disjoint from E_A? Let's make it strictly disjoint!)
    // Actually x0 > 0.4 and x1 < -0.4 intersect at (0.8, -0.8)!
    // Make E_B = { x0 < -0.4 } so E_A and E_B are strictly disjoint!
    return -1.75 * relu(-x0 - 0.4) + 0.0 * x1;
}
"#;

const RULE_OVERLAP_CERU: &str = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}

fn rule_overlap(x0: f64, x1: f64) -> f64 {
    // Active in { x0 > 0.2 } -> overlaps with RULE_A ({ x0 > 0.4 })!
    return 1.5 * relu(x0 - 0.2) + 0.0 * x1;
}
"#;

fn make_plane(id: &str, normal: Vec<f64>, offset: f64, output_slope: f64) -> BoundaryPlane {
    BoundaryPlane {
        plane_id: id.to_string(),
        normal,
        offset,
        output_slope,
        raw_unit_index: None,
        raw_weight_norm: None,
        source_hir_node_id: None,
        source_span: None,
    }
}

fn build_base_mlp(domain_radius: f64) -> ReLUMLP {
    let program = cerune_lang::compile_to_ir(BASE_CERU).expect("base Cerune compiles");
    let ir = compile_hir_to_semantic_ir(&program, "base_model", domain_radius)
        .expect("base Cerune source should compile to IR");
    let cfg = SingleLayerReLUBackendConfig {
        max_hidden_units: 16,
        reserved_dead_lanes: 0,
        dead_lane_bias: RESERVED_DEAD_BIAS,
    };
    lower_ir_to_relu_mlp(&ir, &cfg)
        .expect("base IR should lower to ReLUMLP")
        .0
}

#[test]
fn exp1_static_link_two_independent_cerune_modules_zero_interference() {
    let r = 1.0;
    let base = build_base_mlp(r);
    let obj_a = NeuralObject::from_cerune_source("rule::high_x0", RULE_A_CERU, "rule_a", r)
        .expect("compile rule_a");
    let obj_b = NeuralObject::from_cerune_source("rule::low_x0", RULE_B_CERU, "rule_b", r)
        .expect("compile rule_b");

    let linked = link_static(
        &base,
        &[
            LinkInput { object: &obj_a, relocation: None },
            LinkInput { object: &obj_b, relocation: None },
        ],
        ConflictPolicy::RejectOverlap,
        r,
        4,
    )
    .expect("disjoint Cerune modules must link cleanly");

    assert!(linked.report.slot_disjointness_ok);
    assert!(
        linked.report.max_abs_err_all <= 1.0e-13,
        "max_abs_err_all={}",
        linked.report.max_abs_err_all
    );
    assert!(linked.report.joint_invariant_probe_count > 100);
    assert_eq!(
        linked.report.max_abs_leakage_on_joint_invariant, 0.0,
        "Joint invariant region I_A ∩ I_B must have bit-exact 0.0 leakage"
    );
    assert_eq!(linked.report.per_symbol.len(), 2);
    for ps in &linked.report.per_symbol {
        assert!(ps.n_active_probes > 50);
        assert!(ps.max_abs_err_on_active <= 1.0e-13);
    }
}

#[test]
fn exp2_link_time_conflict_detection_fail_closed_and_additive_override() {
    let r = 1.0;
    let base = build_base_mlp(r);
    let obj_a = NeuralObject::from_cerune_source("rule::high_x0", RULE_A_CERU, "rule_a", r)
        .expect("compile rule_a");
    let obj_ov = NeuralObject::from_cerune_source(
        "rule::overlap_x0",
        RULE_OVERLAP_CERU,
        "rule_overlap",
        r,
    )
    .expect("compile rule_overlap");

    let mut alloc = SemanticAllocator::from_host_model(&base, r);
    alloc.reserve(4);
    alloc
        .allocate(&obj_a, ConflictPolicy::RejectOverlap, None)
        .expect("first module links");

    let snap_before = alloc.inspect();
    let model_before = alloc.model.clone();

    let err = alloc
        .allocate(&obj_ov, ConflictPolicy::RejectOverlap, None)
        .expect_err("overlapping module must fail closed under RejectOverlap");

    match err {
        LinkError::RegionConflict {
            new_symbol,
            existing_symbol,
            conflicting_probe_count,
            witness_point,
        } => {
            assert_eq!(new_symbol, "rule::overlap_x0");
            assert_eq!(existing_symbol, "rule::high_x0");
            assert!(conflicting_probe_count > 50);
            assert!(witness_point[0] > 0.4, "witness must lie in E_A ∩ E_C");
        }
        other => panic!("Expected RegionConflict, got {other:?}"),
    }

    // Transactional atomicity: failed link leaves allocator and model completely untouched!
    assert_eq!(alloc.inspect(), snap_before);
    assert_eq!(alloc.model, model_before);

    // Explicit opt-in additive policy links cleanly and satisfies exact linear superposition.
    alloc
        .allocate(&obj_ov, ConflictPolicy::AllowAdditive, None)
        .expect("AllowAdditive should succeed");
    let probes = make_deterministic_probe_grid(2, r);
    let rep = alloc.verify(&base, &probes);
    assert!(rep.slot_disjointness_ok);
    assert!(rep.max_abs_err_all <= 1.0e-13);
}

#[test]
fn exp3_cross_model_extraction_and_orthogonal_basis_relocation() {
    let r = 1.0;
    // Source Model X has a distinct hinge we want to extract and transplant into Host Model Y.
    let model_x = build_base_mlp(r);
    let extracted = NeuralObject::extract_bundles_from_model(
        "extracted::x_hinge",
        "model_x",
        &model_x,
        &["B0"],
        r,
    )
    .expect("extract B0 from model_x");
    assert!(!extracted.planes.is_empty());

    // Host Model Y has a completely different base function.
    let host_y = ReLUMLP {
        d_in: 2,
        hidden_dim: 1,
        w1: vec![0.0, 1.0],
        b1: vec![-0.3],
        w2: vec![0.8],
        b2: -0.2,
    };

    // Orthogonal 2D rotation matrix R(theta = 37 degrees)
    let theta = 37.0_f64.to_radians();
    let (s, c) = theta.sin_cos();
    let r_rot = vec![vec![c, -s], vec![s, c]];

    // 1. Non-orthogonal matrix must fail closed!
    let bad_mat = vec![vec![1.0, 0.4], vec![0.0, 1.0]];
    let bad_res = link_static(
        &host_y,
        &[LinkInput {
            object: &extracted,
            relocation: Some(&bad_mat),
        }],
        ConflictPolicy::RejectOverlap,
        r,
        4,
    );
    assert!(matches!(
        bad_res,
        Err(LinkError::NonOrthogonalRelocation { .. })
    ));

    // 2. Valid orthogonal relocation links extracted Model-X feature into rotated Host-Y!
    let linked = link_static(
        &host_y,
        &[LinkInput {
            object: &extracted,
            relocation: Some(&r_rot),
        }],
        ConflictPolicy::RejectOverlap,
        r,
        4,
    )
    .expect("orthogonal basis relocation should link cleanly");

    // Verify semantic preservation under rotation: linked_Y(R x) == host_Y(R x) + extracted(x)
    let probes = make_deterministic_probe_grid(2, r);
    let mut max_rot_err = 0.0_f64;
    for x in &probes {
        let rx = mat_vec_mul(&r_rot, x);
        let got = linked.allocator.model.forward_one(&rx);
        let expected = host_y.forward_one(&rx) + extracted.eval_delta(x);
        max_rot_err = max_rot_err.max((got - expected).abs());
    }
    assert!(
        max_rot_err <= 1.0e-13,
        "Rotated cross-model relocation error too high: {max_rot_err}"
    );
}

#[test]
fn exp4_dynamic_linking_lifecycle_reclamation_compaction_and_exact_restoration() {
    let r = 1.0;
    let base = build_base_mlp(r);
    let mut alloc = SemanticAllocator::from_host_model(&base, r);
    // Reserve tight capacity: exactly 3 slots!
    alloc.reserve(3);

    let obj_a = NeuralObject {
        symbol: "dyn::a_two_slots".to_string(),
        origin: ObjectOrigin::Constructed,
        input_dim: 2,
        domain_radius: r,
        delta_global_b: 0.125,
        delta_global_a: vec![0.0, 0.0],
        planes: vec![
            make_plane("P0", vec![1.0, 0.0], -0.5, 1.5),
            make_plane("P1", vec![0.0, 1.0], -0.6, -0.75),
        ],
    };
    let obj_b = NeuralObject::from_cerune_source("dyn::b_one_slot", RULE_B_CERU, "rule_b", r)
        .expect("compile rule_b");
    let obj_c = NeuralObject::from_cerune_source("dyn::c_one_slot", RULE_A_CERU, "rule_a", r)
        .expect("compile rule_a");

    // 1. Allocate A (2 slots) + B (1 slot) -> 3/3 used
    alloc.allocate(&obj_a, ConflictPolicy::AllowAdditive, None).expect("alloc A");
    alloc.allocate(&obj_b, ConflictPolicy::AllowAdditive, None).expect("alloc B");
    assert_eq!(alloc.inspect().reserved_free_slots, 0);

    // 2. Capacity exhaustion fails closed atomically
    let cap_err = alloc
        .allocate(&obj_c, ConflictPolicy::AllowAdditive, None)
        .expect_err("must exhaust 3-slot capacity");
    assert!(matches!(
        cap_err,
        LinkError::CapacityExhausted {
            needed_slots: 1,
            available_slots: 0,
            ..
        }
    ));

    // 3. Deallocate A -> frees first 2 slots, leaving B at the end (fragmented layout!)
    alloc.deallocate("dyn::a_two_slots").expect("dealloc A");
    assert_eq!(alloc.inspect().reserved_free_slots, 2);

    // 4. Re-allocate C into reclaimed slot without expanding the network!
    alloc.allocate(&obj_c, ConflictPolicy::RejectOverlap, None).expect("alloc C in reclaimed slot");
    assert_eq!(alloc.inspect().allocated_slots, 2);
    assert_eq!(alloc.inspect().reserved_free_slots, 1);

    // 5. Compact (Reallocate) and verify bit-exact 0.0 semantic preservation
    let probes = make_deterministic_probe_grid(2, r);
    let before_compact: Vec<f64> = probes.iter().map(|x| alloc.model.forward_one(x)).collect();
    let _moved = alloc.compact();
    let after_compact: Vec<f64> = probes.iter().map(|x| alloc.model.forward_one(x)).collect();
    let compact_diff = before_compact
        .iter()
        .zip(&after_compact)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        compact_diff <= 1.0e-15,
        "Compaction must preserve outputs: diff={compact_diff}"
    );
    assert_eq!(alloc.inspect().free_fragment_runs, 1);

    // 6. Deallocate everything -> BIT-EXACT 0.0 restoration to base model!
    alloc.deallocate("dyn::b_one_slot").expect("dealloc B");
    alloc.deallocate("dyn::c_one_slot").expect("dealloc C");
    let mut max_restore_err = 0.0_f64;
    for x in &probes {
        max_restore_err =
            max_restore_err.max((alloc.model.forward_one(x) - base.forward_one(x)).abs());
    }
    assert_eq!(
        max_restore_err, 0.0,
        "Full deallocation must restore base model bit-exactly (0.0 drift)"
    );
}

#[test]
fn exp5_stateful_pbt_300_random_allocate_deallocate_compact_operations() {
    // Issue #2 Stateful Property-Based Testing against SemanticAllocator + NeuralLinker!
    let r = 1.0;
    let base = build_base_mlp(r);
    let probes = make_deterministic_probe_grid(2, r);
    let mut alloc = SemanticAllocator::from_host_model(&base, r);
    alloc.reserve(10);

    let mut seed: u64 = 0xDEAD_BEEF_2026_1202;
    let mut next_u64 = || -> u64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed
    };

    let mut sym_counter = 0u64;
    let mut succeeded_allocs = 0usize;
    let mut succeeded_deallocs = 0usize;
    let mut succeeded_compacts = 0usize;
    let mut rejected_ops = 0usize;

    for step in 0..300 {
        let action = next_u64() % 10;
        let snap_before = alloc.inspect();
        let model_before = alloc.model.clone();

        if action < 5 {
            // Allocate random 1- or 2-plane NeuralObject (with occasional duplicate / overlap / capacity stress)
            sym_counter += 1;
            let force_dup = (next_u64() % 25 == 0) && !alloc.records.is_empty();
            let symbol = if force_dup {
                alloc.records[0].symbol.clone()
            } else {
                format!("pbt::sym_{sym_counter}")
            };
            let n_planes = 1 + (next_u64() % 2) as usize;
            let mut planes = Vec::with_capacity(n_planes);
            for p_idx in 0..n_planes {
                let angle = ((next_u64() % 360) as f64).to_radians();
                let (sn, cs) = angle.sin_cos();
                let off = -0.2 - ((next_u64() % 60) as f64) / 100.0; // [-0.79, -0.20]
                let slope = (((next_u64() % 40) as f64) - 20.0) / 10.0;
                planes.push(make_plane(
                    &format!("P{p_idx}"),
                    vec![cs, sn],
                    off,
                    if slope == 0.0 { 0.5 } else { slope },
                ));
            }
            let obj = NeuralObject {
                symbol,
                origin: ObjectOrigin::Constructed,
                input_dim: 2,
                domain_radius: r,
                delta_global_b: if step % 3 == 0 { 0.0 } else { 0.125 },
                delta_global_a: vec![0.0, 0.0],
                planes,
            };
            let policy = if next_u64() % 3 == 0 {
                ConflictPolicy::RejectOverlap
            } else {
                ConflictPolicy::AllowAdditive
            };

            match alloc.allocate(&obj, policy, None) {
                Ok(_) => succeeded_allocs += 1,
                Err(_) => {
                    rejected_ops += 1;
                    // Transactional guarantee: rejected op must NOT mutate state!
                    assert_eq!(alloc.inspect(), snap_before, "step {step} mutated snapshot on Err");
                    assert_eq!(alloc.model, model_before, "step {step} mutated model on Err");
                }
            }
        } else if action < 8 {
            // Deallocate a random active symbol (or nonexistent symbol to test fail-closed)
            if alloc.records.is_empty() || next_u64() % 10 == 0 {
                let err = alloc.deallocate("pbt::nonexistent");
                assert!(matches!(err, Err(LinkError::UnresolvedSymbol { .. })));
                rejected_ops += 1;
            } else {
                let idx = (next_u64() as usize) % alloc.records.len();
                let sym = alloc.records[idx].symbol.clone();
                alloc.deallocate(&sym).expect("existing symbol must deallocate");
                succeeded_deallocs += 1;
            }
        } else {
            // Compact (Reallocate)
            alloc.compact();
            succeeded_compacts += 1;
        }

        // Verify ALL invariants every 10 steps (and on the final step)
        if step % 10 == 0 || step == 299 {
            let rep = alloc.verify(&base, &probes);
            assert!(rep.slot_disjointness_ok, "step {step}: slot disjointness violated");
            assert!(
                rep.max_abs_err_all <= 1.0e-11,
                "step {step}: semantic err {}",
                rep.max_abs_err_all
            );
            let all_zero_b = alloc.records.iter().all(|rec| rec.applied_delta_b2 == 0.0);
            if all_zero_b && rep.joint_invariant_probe_count > 0 {
                assert_eq!(
                    rep.max_abs_leakage_on_joint_invariant, 0.0,
                    "step {step}: nonzero leakage on joint invariant"
                );
            }
        }
    }

    assert!(succeeded_allocs >= 30);
    assert!(succeeded_deallocs >= 20);
    assert!(succeeded_compacts >= 10);
    assert!(rejected_ops >= 5);

    // Drain every remaining symbol and verify bit-exact 0.0 restoration to base!
    let remaining: Vec<String> = alloc.records.iter().map(|r| r.symbol.clone()).collect();
    for sym in remaining {
        alloc.deallocate(&sym).expect("drain dealloc");
    }
    for x in &probes {
        assert_eq!(alloc.model.forward_one(x), base.forward_one(x));
    }
}

#[test]
fn exp6_empirical_contrast_reserved_vs_certified_dead_ood_wakeup_and_scrubbing() {
    let r_id = 1.0;
    let r_ood = 2.0;

    // Host model has:
    //   slot 0: BaseOccupied active hinge
    //   slot 1: CertifiedDead on [-1, 1]^2 (max_pre = 0.4*1 - 0.5 = -0.1 < -margin),
    //           BUT wakes up on OOD [-2, 2]^2 (0.4*2 - 0.5 = +0.3 > 0)!
    //   slot 2: Reserved canonical dead (w=0, b=-50, w2=0) -> dead on ALL R^2!
    let host = ReLUMLP {
        d_in: 2,
        hidden_dim: 3,
        w1: vec![
            1.0, 0.0, // slot 0: base
            0.4, 0.0, // slot 1: CertifiedDead on ID, wakes up on OOD!
            0.0, 0.0, // slot 2: Reserved
        ],
        b1: vec![-0.2, -0.5, RESERVED_DEAD_BIAS],
        w2: vec![1.0, 3.0, 0.0],
        b2: 0.1,
    };

    let mut alloc = SemanticAllocator::from_host_model(&host, r_id);
    assert!(matches!(alloc.slots[0], SlotState::BaseOccupied));
    assert!(matches!(alloc.slots[1], SlotState::CertifiedDead { .. }));
    assert!(matches!(alloc.slots[2], SlotState::Reserved));

    // OOD probe x = [2.0, 0.0]: slot 1 fires in `host` (+3.0 * 0.3 = +0.9)!
    let ood_pt = vec![r_ood, 0.0];
    let base_without_slot1 = 0.1 + 1.0 * (2.0 - 0.2);
    assert!((host.forward_one(&ood_pt) - (base_without_slot1 + 0.9)).abs() < 1.0e-12);

    // 1. Allocator MUST prefer Reserved (slot 2) over CertifiedDead (slot 1)!
    let obj_a = NeuralObject::from_cerune_source("pref::a", RULE_A_CERU, "rule_a", r_id).unwrap();
    let rec_a = alloc.allocate(&obj_a, ConflictPolicy::RejectOverlap, None).unwrap();
    assert_eq!(rec_a.slots, vec![2], "Must allocate Reserved slot before CertifiedDead");

    // 2. Second allocation uses CertifiedDead (slot 1); subsequent Deallocate scrubs it to Reserved!
    let obj_b = NeuralObject::from_cerune_source("pref::b", RULE_B_CERU, "rule_b", r_id).unwrap();
    let rec_b = alloc.allocate(&obj_b, ConflictPolicy::RejectOverlap, None).unwrap();
    assert_eq!(rec_b.slots, vec![1]);

    alloc.deallocate("pref::b").unwrap();
    assert!(matches!(alloc.slots[1], SlotState::Reserved));

    // Scrubbing slot 1 to Reserved eliminated its OOD wake-up permanently while staying bit-exact on ID!
    alloc.deallocate("pref::a").unwrap();
    let id_probes = make_deterministic_probe_grid(2, r_id);
    for x in &id_probes {
        assert_eq!(alloc.model.forward_one(x), host.forward_one(x));
    }
    assert!((alloc.model.forward_one(&ood_pt) - base_without_slot1).abs() < 1.0e-12);
}

#[test]
fn exp7_analytic_farkas_disjointness_certifies_nonparallel_and_blocks_rare_corner_overlap() {
    let r = 1.0;
    let base = build_base_mlp(r);

    // 1. Two non-parallel half-spaces analytically disjoint on [-1, 1]^2:
    //    n1 = (cos 10°, sin 10°), c1 = -0.8
    //    n2 = (-cos 10°, sin 10°), c2 = -0.8
    //    R * ||n1 + n2||_1 + c1 + c2 = 2 * sin(10°) - 1.6 ≈ -1.253 <= 0 -> CERTIFIED DISJOINT!
    let a10 = 10.0_f64.to_radians();
    let obj_left = NeuralObject {
        symbol: "farkas::nonparallel_a".to_string(),
        origin: ObjectOrigin::Constructed,
        input_dim: 2,
        domain_radius: r,
        delta_global_b: 0.0,
        delta_global_a: vec![0.0, 0.0],
        planes: vec![make_plane("P0", vec![a10.cos(), a10.sin()], -0.8, 1.0)],
    };
    let obj_right = NeuralObject {
        symbol: "farkas::nonparallel_b".to_string(),
        origin: ObjectOrigin::Constructed,
        input_dim: 2,
        domain_radius: r,
        delta_global_b: 0.0,
        delta_global_a: vec![0.0, 0.0],
        planes: vec![make_plane("P0", vec![-a10.cos(), a10.sin()], -0.8, 1.0)],
    };

    let ok_res = link_static(
        &base,
        &[
            LinkInput { object: &obj_left, relocation: None },
            LinkInput { object: &obj_right, relocation: None },
        ],
        ConflictPolicy::RequireAnalyticDisjoint,
        r,
        4,
    )
    .expect("analytically certified non-parallel disjoint objects must link");
    assert_eq!(ok_res.report.max_abs_leakage_on_joint_invariant, 0.0);

    // 2. Rare-corner overlap trap:
    //    Both fire ONLY in the tiny corner near (+1, +1):
    //      0.707*x0 + 0.707*x1 - 1.39 > 0  (fires iff x0 + x1 > 1.966)
    //    Even if a coarse grid could miss tiny corners, RequireAnalyticDisjoint MUST reject it!
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let corner_a = NeuralObject {
        symbol: "farkas::corner_a".to_string(),
        origin: ObjectOrigin::Constructed,
        input_dim: 2,
        domain_radius: r,
        delta_global_b: 0.0,
        delta_global_a: vec![0.0, 0.0],
        planes: vec![make_plane("P0", vec![inv_s2, inv_s2], -1.39, 2.0)],
    };
    let corner_b = NeuralObject {
        symbol: "farkas::corner_b".to_string(),
        origin: ObjectOrigin::Constructed,
        input_dim: 2,
        domain_radius: r,
        delta_global_b: 0.0,
        delta_global_a: vec![0.0, 0.0],
        planes: vec![make_plane("P0", vec![inv_s2, inv_s2], -1.395, -2.0)],
    };
    let blocked = link_static(
        &base,
        &[
            LinkInput { object: &corner_a, relocation: None },
            LinkInput { object: &corner_b, relocation: None },
        ],
        ConflictPolicy::RequireAnalyticDisjoint,
        r,
        4,
    );
    assert!(matches!(blocked, Err(LinkError::RegionConflict { .. })));
}
