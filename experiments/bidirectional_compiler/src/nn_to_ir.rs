//! Reverse direction (Model -> Model Semantic IR):
//! Extracts canonicalized IR v2 from ReLUMLP weights with exact l1 hypercube domain bounds,
//! strict 7-state classification (including ConstantActive fix), S_H x R_+^* canonicalization,
//! and parallel plane bundle merging.

use crate::model::ReLUMLP;
use crate::neir::recommended_f64_dead_margin;
use crate::semantic_ir::{
    BoundaryPlane, DomainSpec, ModelSemanticIR, UnitState, UnitStateCounts, build_bundles,
};

pub fn make_deterministic_probe_grid(d: usize, domain_radius: f64) -> Vec<Vec<f64>> {
    if d == 1 {
        let steps = 41;
        return (0..steps)
            .map(|i| vec![-domain_radius + 2.0 * domain_radius * (i as f64) / ((steps - 1) as f64)])
            .collect();
    }
    if d == 2 {
        let steps = 25;
        let mut pts = Vec::with_capacity(steps * steps);
        for iy in 0..steps {
            let y = -domain_radius + 2.0 * domain_radius * (iy as f64) / ((steps - 1) as f64);
            for ix in 0..steps {
                let x = -domain_radius + 2.0 * domain_radius * (ix as f64) / ((steps - 1) as f64);
                pts.push(vec![x, y]);
            }
        }
        return pts;
    }
    // Deterministic LCG quasi-random probes in [-R, R]^d for d >= 3
    let n_pts = 2048;
    let mut state: u64 = 0x5EED_2026_1129_u64 ^ (d as u64);
    let mut pts = Vec::with_capacity(n_pts);
    for _ in 0..n_pts {
        let mut p = Vec::with_capacity(d);
        for _ in 0..d {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            p.push(-domain_radius + 2.0 * domain_radius * u);
        }
        pts.push(p);
    }
    pts
}

pub fn classify_unit_on_domain(
    m: &ReLUMLP,
    unit_idx: usize,
    domain_radius: f64,
    probes: &[Vec<f64>],
    contrib_tol: f64,
) -> UnitState {
    let l1 = m.row_l1_norm(unit_idx);
    let l2 = m.row_l2_norm(unit_idx);
    let b_i = m.b1[unit_idx];
    let v_abs = m.w2[unit_idx].abs();

    let max_pre = domain_radius * l1 + b_i;
    let min_pre = -domain_radius * l1 + b_i;
    // Lean Theorem T8 (`rounded_dead_cert_margin_sound` / AUDIT-1):
    // Require explicit f64 rounding safety margin before certifying MathematicallyDead.
    let dead_margin = recommended_f64_dead_margin(m.d_in, domain_radius, l1, b_i);

    if max_pre <= -dead_margin {
        return UnitState::MathematicallyDead;
    }
    if l2 == 0.0 {
        if v_abs == 0.0 {
            return UnitState::ExactZeroOutput;
        }
        return UnitState::ConstantActive;
    }
    if v_abs == 0.0 {
        return UnitState::ExactZeroOutput;
    }
    if min_pre >= 0.0 {
        return UnitState::MathematicallyAlwaysOn;
    }
    if v_abs * max_pre < contrib_tol {
        return UnitState::NegligibleContrib;
    }

    let base = unit_idx * m.d_in;
    let active_hits = probes
        .iter()
        .filter(|x| {
            let mut pre = b_i;
            for j in 0..m.d_in {
                pre += m.w1[base + j] * x[j];
            }
            pre > 0.0
        })
        .count();

    if active_hits == 0 {
        UnitState::EmpiricallyUnobservedRareCorner
    } else {
        UnitState::ObservedBoundary
    }
}

pub fn extract_ir_from_relu_mlp(
    model: &ReLUMLP,
    function_name: impl Into<String>,
    param_names: Option<Vec<String>>,
    domain_radius: f64,
    contrib_tol: f64,
) -> ModelSemanticIR {
    let d = model.d_in;
    let pnames = param_names.unwrap_or_else(|| (0..d).map(|i| format!("x{i}")).collect());
    let probes = make_deterministic_probe_grid(d, domain_radius);

    let mut global_a = vec![0.0; d];
    let mut global_b = model.b2;
    let mut planes: Vec<BoundaryPlane> = Vec::new();
    let mut math_dead_indices: Vec<usize> = Vec::new();
    let mut counts = UnitStateCounts {
        mathematically_dead: 0,
        constant_active: 0,
        mathematically_always_on: 0,
        exact_zero_output: 0,
        negligible_contrib: 0,
        empirically_unobserved_rare_corner: 0,
        observed_boundary: 0,
    };
    let mut negligible_bound = 0.0;

    for i in 0..model.hidden_dim {
        let st = classify_unit_on_domain(model, i, domain_radius, &probes, contrib_tol);
        let base = i * d;
        match st {
            UnitState::MathematicallyDead => {
                counts.mathematically_dead += 1;
                math_dead_indices.push(i);
            }
            UnitState::ConstantActive => {
                counts.constant_active += 1;
                global_b += model.w2[i] * model.b1[i];
            }
            UnitState::MathematicallyAlwaysOn => {
                counts.mathematically_always_on += 1;
                for j in 0..d {
                    global_a[j] += model.w2[i] * model.w1[base + j];
                }
                global_b += model.w2[i] * model.b1[i];
            }
            UnitState::ExactZeroOutput => {
                counts.exact_zero_output += 1;
            }
            UnitState::NegligibleContrib => {
                counts.negligible_contrib += 1;
                let max_pre = (domain_radius * model.row_l1_norm(i) + model.b1[i]).max(0.0);
                negligible_bound += model.w2[i].abs() * max_pre;
            }
            UnitState::EmpiricallyUnobservedRareCorner | UnitState::ObservedBoundary => {
                if st == UnitState::EmpiricallyUnobservedRareCorner {
                    counts.empirically_unobserved_rare_corner += 1;
                } else {
                    counts.observed_boundary += 1;
                }
                let n2 = model.row_l2_norm(i);
                let normal: Vec<f64> = (0..d).map(|j| model.w1[base + j] / n2).collect();
                planes.push(BoundaryPlane {
                    plane_id: String::new(),
                    normal,
                    offset: model.b1[i] / n2,
                    output_slope: model.w2[i] * n2,
                    raw_unit_index: Some(i),
                    raw_weight_norm: Some(n2),
                    source_hir_node_id: None,
                    source_span: None,
                });
            }
        }
    }

    // Detect exact opposite-normal affine pairs (+v ReLU(n.x) - v ReLU(-n.x) == v * (n.x))
    // and fold them cleanly back into global_a when both offsets == 0 (within 1e-12)!
    let mut consumed = vec![false; planes.len()];
    for i in 0..planes.len() {
        if consumed[i] || planes[i].offset.abs() > 1.0e-12 {
            continue;
        }
        for j in (i + 1)..planes.len() {
            if consumed[j] || planes[j].offset.abs() > 1.0e-12 {
                continue;
            }
            let dot_ij: f64 = planes[i]
                .normal
                .iter()
                .zip(&planes[j].normal)
                .map(|(a, b)| a * b)
                .sum();
            if (dot_ij + 1.0).abs() <= 1.0e-10
                && (planes[i].output_slope + planes[j].output_slope).abs() <= 1.0e-10
            {
                for k in 0..d {
                    global_a[k] += planes[i].output_slope * planes[i].normal[k];
                }
                consumed[i] = true;
                consumed[j] = true;
                break;
            }
        }
    }
    let mut planes: Vec<BoundaryPlane> = planes
        .into_iter()
        .enumerate()
        .filter_map(|(idx, p)| if consumed[idx] { None } else { Some(p) })
        .collect();

    // Canonical sort removing S_H permutation symmetry (quantized primary key + exact total_cmp tie-breaker)
    fn cmp_canonical_f64(a: f64, b: f64) -> std::cmp::Ordering {
        if a.abs() < 1.0e11 && b.abs() < 1.0e11 {
            let qa = (a * 1.0e7).round() as i64;
            let qb = (b * 1.0e7).round() as i64;
            if qa != qb {
                return qa.cmp(&qb);
            }
        }
        a.total_cmp(&b)
    }
    planes.sort_by(|a, b| {
        for k in 0..d {
            let ord = cmp_canonical_f64(a.normal[k], b.normal[k]);
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
        }
        let ord_off = cmp_canonical_f64(a.offset, b.offset);
        if ord_off != std::cmp::Ordering::Equal {
            return ord_off;
        }
        let ord_abs = cmp_canonical_f64(a.output_slope.abs(), b.output_slope.abs());
        if ord_abs != std::cmp::Ordering::Equal {
            return ord_abs;
        }
        a.output_slope.total_cmp(&b.output_slope)
    });
    for (idx, p) in planes.iter_mut().enumerate() {
        p.plane_id = format!("P{idx}");
    }

    let bundles = build_bundles(&planes, 0.98, 0.10);
    let guarantee_level = if negligible_bound == 0.0 {
        "machine_precision".to_string()
    } else {
        "within_tolerance".to_string()
    };

    ModelSemanticIR {
        ir_version: "model-semantic-ir-v2".to_string(),
        function_name: function_name.into(),
        input_dim: d,
        param_names: pnames,
        domain: DomainSpec {
            kind: "hypercube".to_string(),
            dim: d,
            radius: domain_radius,
            outside_status: "unknown".to_string(),
        },
        global_a,
        global_b,
        planes,
        bundles,
        math_dead_indices,
        unit_state_counts: Some(counts),
        negligible_error_upper_bound: negligible_bound,
        origin_kind: "relu_mlp_weights".to_string(),
        guarantee_level,
    }
}
