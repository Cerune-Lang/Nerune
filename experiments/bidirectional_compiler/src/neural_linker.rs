//! Neural Linker & Semantic Allocator prototype (Issues #3 & #4 research track).
//!
//! Treats independently compiled Cerune HIR modules and extracted neural sub-circuits as
//! **Relocatable Neural Objects** (`NeuralObject`), manages host network capacity via an
//! explicit **Semantic Allocator** (`Reserve` / `Allocate` / `Inspect` / `Reallocate` /
//! `Deallocate` / `Verify`), and links multiple objects with:
//!   - Transactional (all-or-nothing) fail-closed link-time checking
//!   - Orthogonal basis relocation ($R \in O(d)$)
//!   - Link-time edit-region conflict detection ($E_A \cap E_B$)
//!   - Bit-exact slot reclamation and `b2` restoration upon deallocation

use serde::{Deserialize, Serialize};

use crate::diagnostics::{CompilerDiagnostic, FailureCategory};
use crate::hir_to_ir::compile_hir_to_semantic_ir;
use crate::model::ReLUMLP;
use crate::neir::recommended_f64_dead_margin;
use crate::nn_to_ir::{
    classify_unit_on_domain, extract_ir_from_relu_mlp, make_deterministic_probe_grid,
};
use crate::semantic_ir::{BoundaryPlane, UnitState, dot, l2_norm};

/// Canonical dead bias used for `Reserved` slots (`w1 = 0, b1 = -50.0, w2 = 0`),
/// guaranteeing exact zero activation across all finite inputs in R^d.
pub const RESERVED_DEAD_BIAS: f64 = -50.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectOrigin {
    CompiledFromCeruneHir { function_name: String },
    ExtractedFromModel { source_label: String, bundle_ids: Vec<String> },
    Constructed,
}

/// A relocatable semantic circuit module (analogous to a `.o` / `.ciir` object file).
/// Contains NO hardcoded physical hidden unit indices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuralObject {
    pub symbol: String,
    pub origin: ObjectOrigin,
    pub input_dim: usize,
    pub domain_radius: f64,
    pub delta_global_b: f64,
    pub delta_global_a: Vec<f64>,
    pub planes: Vec<BoundaryPlane>,
}

impl NeuralObject {
    /// Compiles a real Cerune `.ceru` source function via `cerune_lang::compile_to_ir`
    /// directly into a relocatable `NeuralObject`.
    pub fn from_cerune_source(
        symbol: impl Into<String>,
        cerune_src: &str,
        function_name: &str,
        domain_radius: f64,
    ) -> Result<Self, CompilerDiagnostic> {
        let program = cerune_lang::compile_to_ir(cerune_src).map_err(|e| {
            CompilerDiagnostic::new(
                FailureCategory::SourceSyntaxOrTypeError,
                "neural_linker",
                format!("Cerune frontend rejected source: {e:?}"),
                None,
                None,
            )
        })?;
        let ir = compile_hir_to_semantic_ir(&program, function_name, domain_radius)?;
        Ok(Self {
            symbol: symbol.into(),
            origin: ObjectOrigin::CompiledFromCeruneHir {
                function_name: function_name.to_string(),
            },
            input_dim: ir.input_dim,
            domain_radius,
            delta_global_b: ir.global_b,
            delta_global_a: ir.global_a,
            planes: ir.planes,
        })
    }

    /// Extracts selected semantic bundles from an existing (e.g. trained) `ReLUMLP`
    /// into a standalone relocatable `NeuralObject` for cross-model linking.
    pub fn extract_bundles_from_model(
        symbol: impl Into<String>,
        source_label: impl Into<String>,
        model: &ReLUMLP,
        bundle_ids: &[&str],
        domain_radius: f64,
    ) -> Result<Self, LinkError> {
        let ir = extract_ir_from_relu_mlp(model, "linker_extract", None, domain_radius, 1.0e-9);
        let mut selected_planes = Vec::new();
        let mut matched_ids = Vec::new();
        for want in bundle_ids {
            let Some(bundle) = ir.bundles.iter().find(|b| b.bundle_id == *want) else {
                return Err(LinkError::UnresolvedSymbol {
                    symbol: (*want).to_string(),
                });
            };
            matched_ids.push(bundle.bundle_id.clone());
            for pid in &bundle.member_plane_ids {
                if let Some(p) = ir.planes.iter().find(|p| p.plane_id == *pid) {
                    selected_planes.push(p.clone());
                }
            }
        }
        Ok(Self {
            symbol: symbol.into(),
            origin: ObjectOrigin::ExtractedFromModel {
                source_label: source_label.into(),
                bundle_ids: matched_ids,
            },
            input_dim: model.d_in,
            domain_radius,
            delta_global_b: 0.0,
            delta_global_a: vec![0.0; model.d_in],
            planes: selected_planes,
        })
    }

    pub fn has_global_affine(&self) -> bool {
        l2_norm(&self.delta_global_a) > 1.0e-12
    }

    /// Exact hidden-unit slot requirement in a 1-hidden-layer ReLU MLP host.
    pub fn required_slots(&self) -> usize {
        self.planes.len() + if self.has_global_affine() { 2 } else { 0 }
    }

    /// Evaluates the semantic delta function of this object independently of any host weights.
    pub fn eval_delta(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.input_dim);
        let mut y = self.delta_global_b + dot(&self.delta_global_a, x);
        for p in &self.planes {
            let pre = dot(&p.normal, x) + p.offset;
            if pre > 0.0 {
                y += p.output_slope * pre;
            }
        }
        y
    }

    /// Relocates this object into a rotated host coordinate system $x_{\text{host}} = R x_{\text{obj}}$
    /// where $R \in O(d)$ is an orthogonal matrix ($R^\top R = I$).
    /// Satisfies `relocated.eval_delta(R x) == self.eval_delta(x)` for all $x \in \mathbb{R}^d$.
    pub fn relocate_orthogonal(&self, r_mat: &[Vec<f64>], tol: f64) -> Result<Self, LinkError> {
        verify_orthogonal_matrix(r_mat, self.input_dim, tol)?;
        let new_a = mat_vec_mul(r_mat, &self.delta_global_a);
        let mut new_planes = Vec::with_capacity(self.planes.len());
        for p in &self.planes {
            let new_n = mat_vec_mul(r_mat, &p.normal);
            let norm = l2_norm(&new_n);
            let unit_n: Vec<f64> = if norm > 0.0 {
                new_n.into_iter().map(|v| v / norm).collect()
            } else {
                new_n
            };
            new_planes.push(BoundaryPlane {
                plane_id: p.plane_id.clone(),
                normal: unit_n,
                offset: p.offset,
                output_slope: p.output_slope,
                raw_unit_index: None,
                raw_weight_norm: p.raw_weight_norm,
                source_hir_node_id: p.source_hir_node_id,
                source_span: p.source_span.clone(),
            });
        }
        Ok(Self {
            symbol: self.symbol.clone(),
            origin: self.origin.clone(),
            input_dim: self.input_dim,
            domain_radius: self.domain_radius,
            delta_global_b: self.delta_global_b,
            delta_global_a: new_a,
            planes: new_planes,
        })
    }
}

pub fn mat_vec_mul(mat: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    mat.iter().map(|row| dot(row, v)).collect()
}

pub fn verify_orthogonal_matrix(mat: &[Vec<f64>], d: usize, tol: f64) -> Result<(), LinkError> {
    if mat.len() != d || mat.iter().any(|row| row.len() != d) {
        return Err(LinkError::NonOrthogonalRelocation {
            max_orthogonality_err: f64::INFINITY,
        });
    }
    let mut max_err = 0.0_f64;
    for i in 0..d {
        for j in 0..d {
            // (R^T R)_{i,j} = sum_k R_{k,i} R_{k,j}
            let mut acc = 0.0;
            for row in mat {
                if !row[i].is_finite() || !row[j].is_finite() {
                    return Err(LinkError::NonOrthogonalRelocation {
                        max_orthogonality_err: f64::INFINITY,
                    });
                }
                acc += row[i] * row[j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((acc - target).abs());
        }
    }
    if max_err > tol {
        return Err(LinkError::NonOrthogonalRelocation {
            max_orthogonality_err: max_err,
        });
    }
    Ok(())
}

/// Explicit link-time conflict policy when two objects have overlapping edit regions ($E_A \cap E_B \neq \emptyset$).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictPolicy {
    /// Reject linking if `new_obj` and any already-linked object both fire on any probe in $D$.
    RejectOverlap,
    /// Strictest Fail-Closed policy: requires an analytic l1-Farkas disjointness certificate
    /// (`R * ||n_a + n_b||_1 + c_a + c_b <= 0` for every plane pair, and zero global affine/bias)
    /// proving E_A ∩ E_B = ∅ across ALL of [-R, R]^d (cannot be fooled by rare-corner misses!).
    RequireAnalyticDisjoint,
    /// Permit linear additive superposition ($f_{\text{base}} + \Delta_A + \Delta_B$) on overlapping inputs.
    AllowAdditive,
}

/// Checks the analytic l1-Farkas disjointness certificate for two half-spaces on [-R, R]^d:
/// If `R * ||n_a + n_b||_1 + c_a + c_b <= -margin`, then for EVERY x in [-R, R]^d,
/// `(n_a.x + c_a) + (n_b.x + c_b) <= -margin <= 0`, so both half-spaces CANNOT fire simultaneously.
pub fn planes_analytically_disjoint_on_hypercube(
    a: &BoundaryPlane,
    b: &BoundaryPlane,
    domain_radius: f64,
    margin: f64,
) -> bool {
    if a.normal.len() != b.normal.len() {
        return false;
    }
    let sum_l1: f64 = a
        .normal
        .iter()
        .zip(&b.normal)
        .map(|(u, v)| (u + v).abs())
        .sum();
    domain_radius * sum_l1 + a.offset + b.offset <= -margin
}

/// Returns `true` iff two `NeuralObject`s are analytically certified to have disjoint active
/// support across the ENTIRE hypercube [-R, R]^d (no probe grid sampling blind spots).
pub fn objects_analytically_disjoint(
    a: &NeuralObject,
    b: &NeuralObject,
    domain_radius: f64,
) -> bool {
    if a.delta_global_b != 0.0
        || b.delta_global_b != 0.0
        || a.has_global_affine()
        || b.has_global_affine()
    {
        return false;
    }
    for pa in &a.planes {
        for pb in &b.planes {
            if !planes_analytically_disjoint_on_hypercube(pa, pb, domain_radius, 0.0) {
                return false;
            }
        }
    }
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkError {
    DuplicateSymbol {
        symbol: String,
    },
    UnresolvedSymbol {
        symbol: String,
    },
    DimensionMismatch {
        symbol: String,
        expected: usize,
        got: usize,
    },
    DomainMismatch {
        symbol: String,
        host_radius: f64,
        object_radius: f64,
    },
    NonOrthogonalRelocation {
        max_orthogonality_err: f64,
    },
    RegionConflict {
        new_symbol: String,
        existing_symbol: String,
        conflicting_probe_count: usize,
        witness_point: Vec<f64>,
    },
    CapacityExhausted {
        symbol: String,
        needed_slots: usize,
        available_slots: usize,
    },
    InvalidObjectNumeric {
        symbol: String,
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotState {
    BaseOccupied,
    Reserved,
    CertifiedDead { margin: f64 },
    Allocated { symbol: String, generation: u64 },
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AllocationRecord {
    pub symbol: String,
    pub generation: u64,
    pub slots: Vec<usize>,
    pub applied_delta_b2: f64,
    pub relocated_object: NeuralObject,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AllocatorSnapshot {
    pub total_slots: usize,
    pub base_occupied_slots: usize,
    pub reserved_free_slots: usize,
    pub certified_dead_free_slots: usize,
    pub allocated_slots: usize,
    pub unknown_slots: usize,
    pub active_symbols: Vec<String>,
    /// Number of contiguous free-slot islands (measures fragmentation).
    pub free_fragment_runs: usize,
    pub total_allocations: u64,
    pub total_deallocations: u64,
    pub total_reallocations: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerSymbolVerification {
    pub symbol: String,
    pub n_active_probes: usize,
    pub n_inactive_probes: usize,
    pub max_abs_err_on_active: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinkVerificationReport {
    pub total_probes: usize,
    pub max_abs_err_all: f64,
    pub joint_invariant_probe_count: usize,
    pub max_abs_leakage_on_joint_invariant: f64,
    pub per_symbol: Vec<PerSymbolVerification>,
    pub slot_disjointness_ok: bool,
}

/// Manages representational capacity of a host `ReLUMLP` across dynamic/static linking lifecycles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticAllocator {
    pub domain_radius: f64,
    pub base_b2: f64,
    pub model: ReLUMLP,
    pub slots: Vec<SlotState>,
    pub records: Vec<AllocationRecord>,
    next_generation: u64,
    total_allocations: u64,
    total_deallocations: u64,
    total_reallocations: u64,
}

impl SemanticAllocator {
    /// Inspects an existing host `ReLUMLP` and classifies every hidden slot into
    /// `Reserved`, `CertifiedDead` (with Theorem T8 f64 safety margin), `BaseOccupied`, or `Unknown`.
    pub fn from_host_model(model: &ReLUMLP, domain_radius: f64) -> Self {
        let probes = make_deterministic_probe_grid(model.d_in, domain_radius);
        let mut slots = Vec::with_capacity(model.hidden_dim);
        for i in 0..model.hidden_dim {
            let l1 = model.row_l1_norm(i);
            let b = model.b1[i];
            let w2 = model.w2[i];
            if l1 == 0.0 && w2 == 0.0 && b <= -1.0 {
                slots.push(SlotState::Reserved);
            } else {
                let margin = recommended_f64_dead_margin(model.d_in, domain_radius, l1, b);
                let max_pre = domain_radius * l1 + b;
                let state = classify_unit_on_domain(model, i, domain_radius, &probes, 1.0e-9);
                if state == UnitState::MathematicallyDead && max_pre <= -margin {
                    slots.push(SlotState::CertifiedDead { margin: -max_pre });
                } else if matches!(
                    state,
                    UnitState::ObservedBoundary
                        | UnitState::ConstantActive
                        | UnitState::MathematicallyAlwaysOn
                ) {
                    slots.push(SlotState::BaseOccupied);
                } else {
                    slots.push(SlotState::Unknown);
                }
            }
        }
        Self {
            domain_radius,
            base_b2: model.b2,
            model: model.clone(),
            slots,
            records: Vec::new(),
            next_generation: 1,
            total_allocations: 0,
            total_deallocations: 0,
            total_reallocations: 0,
        }
    }

    /// Operation 1 (`Reserve`): Appends `extra_slots` canonical dead slots (`w1=0, b1=-50, w2=0`)
    /// to the host model for future zero-interference feature linking.
    pub fn reserve(&mut self, extra_slots: usize) -> Vec<usize> {
        let start = self.model.hidden_dim;
        for _ in 0..extra_slots {
            self.model.w1.extend(std::iter::repeat_n(0.0, self.model.d_in));
            self.model.b1.push(RESERVED_DEAD_BIAS);
            self.model.w2.push(0.0);
            self.slots.push(SlotState::Reserved);
        }
        self.model.hidden_dim += extra_slots;
        (start..start + extra_slots).collect()
    }

    fn free_slot_indices(&self) -> Vec<usize> {
        // Prefer `Reserved` slots (globally dead on R^d) before `CertifiedDead` (dead on [-R, R]^d).
        let mut free = Vec::new();
        for (i, s) in self.slots.iter().enumerate() {
            if matches!(s, SlotState::Reserved) {
                free.push(i);
            }
        }
        for (i, s) in self.slots.iter().enumerate() {
            if matches!(s, SlotState::CertifiedDead { .. }) {
                free.push(i);
            }
        }
        free
    }

    fn write_object_into_slots(model: &mut ReLUMLP, obj: &NeuralObject, chosen: &[usize]) {
        let d = model.d_in;
        let mut k = 0;
        for p in &obj.planes {
            let slot = chosen[k];
            let base = slot * d;
            for j in 0..d {
                model.w1[base + j] = p.normal[j];
            }
            model.b1[slot] = p.offset;
            model.w2[slot] = p.output_slope;
            k += 1;
        }
        if obj.has_global_affine() {
            let norm = l2_norm(&obj.delta_global_a);
            let s_pos = chosen[k];
            let s_neg = chosen[k + 1];
            let base_p = s_pos * d;
            let base_n = s_neg * d;
            for j in 0..d {
                let u = obj.delta_global_a[j] / norm;
                model.w1[base_p + j] = u;
                model.w1[base_n + j] = -u;
            }
            model.b1[s_pos] = 0.0;
            model.w2[s_pos] = norm;
            model.b1[s_neg] = 0.0;
            model.w2[s_neg] = -norm;
        }
    }

    fn clear_slot_to_reserved(model: &mut ReLUMLP, slot: usize) {
        let d = model.d_in;
        let base = slot * d;
        for j in 0..d {
            model.w1[base + j] = 0.0;
        }
        model.b1[slot] = RESERVED_DEAD_BIAS;
        model.w2[slot] = 0.0;
    }

    fn recompute_b2(&mut self) {
        // Recompute from `base_b2` + active records so deallocation avoids floating-point drift!
        let mut b = self.base_b2;
        for rec in &self.records {
            b += rec.applied_delta_b2;
        }
        self.model.b2 = b;
    }

    fn validate_object_numerics(obj: &NeuralObject) -> Result<(), LinkError> {
        if !obj.delta_global_b.is_finite() || !obj.domain_radius.is_finite() || obj.domain_radius <= 0.0 {
            return Err(LinkError::InvalidObjectNumeric {
                symbol: obj.symbol.clone(),
                reason: "non-finite bias or invalid domain radius".to_string(),
            });
        }
        if obj.delta_global_a.len() != obj.input_dim || obj.delta_global_a.iter().any(|v| !v.is_finite()) {
            return Err(LinkError::InvalidObjectNumeric {
                symbol: obj.symbol.clone(),
                reason: "invalid delta_global_a".to_string(),
            });
        }
        for p in &obj.planes {
            if p.normal.len() != obj.input_dim
                || p.normal.iter().any(|v| !v.is_finite())
                || !p.offset.is_finite()
                || !p.output_slope.is_finite()
            {
                return Err(LinkError::InvalidObjectNumeric {
                    symbol: obj.symbol.clone(),
                    reason: "non-finite plane parameters".to_string(),
                });
            }
        }
        Ok(())
    }

    /// Operation 2 (`Allocate`): Transactionally validates, relocates (if `relocation` is given),
    /// checks region conflicts, and places a `NeuralObject` into free capacity.
    /// On ANY error, `self` is left completely untouched (atomic fail-closed).
    pub fn allocate(
        &mut self,
        obj: &NeuralObject,
        policy: ConflictPolicy,
        relocation: Option<&[Vec<f64>]>,
    ) -> Result<AllocationRecord, LinkError> {
        Self::validate_object_numerics(obj)?;
        if self.records.iter().any(|r| r.symbol == obj.symbol) {
            return Err(LinkError::DuplicateSymbol {
                symbol: obj.symbol.clone(),
            });
        }
        if obj.input_dim != self.model.d_in {
            return Err(LinkError::DimensionMismatch {
                symbol: obj.symbol.clone(),
                expected: self.model.d_in,
                got: obj.input_dim,
            });
        }
        if obj.domain_radius + 1.0e-12 < self.domain_radius {
            return Err(LinkError::DomainMismatch {
                symbol: obj.symbol.clone(),
                host_radius: self.domain_radius,
                object_radius: obj.domain_radius,
            });
        }

        let placed_obj = match relocation {
            Some(r) => obj.relocate_orthogonal(r, 1.0e-9)?,
            None => obj.clone(),
        };

        // Link-time edit-region conflict check.
        if policy == ConflictPolicy::RequireAnalyticDisjoint && !self.records.is_empty() {
            for existing in &self.records {
                if !objects_analytically_disjoint(
                    &existing.relocated_object,
                    &placed_obj,
                    self.domain_radius,
                ) {
                    return Err(LinkError::RegionConflict {
                        new_symbol: placed_obj.symbol.clone(),
                        existing_symbol: existing.symbol.clone(),
                        conflicting_probe_count: 0,
                        witness_point: Vec::new(),
                    });
                }
            }
        } else if policy == ConflictPolicy::RejectOverlap && !self.records.is_empty() {
            let probes = make_deterministic_probe_grid(self.model.d_in, self.domain_radius);
            for existing in &self.records {
                let mut conflicts = 0usize;
                let mut witness: Option<Vec<f64>> = None;
                for x in &probes {
                    let a_active = existing.relocated_object.eval_delta(x).abs() > 1.0e-12;
                    let b_active = placed_obj.eval_delta(x).abs() > 1.0e-12;
                    if a_active && b_active {
                        conflicts += 1;
                        if witness.is_none() {
                            witness = Some(x.clone());
                        }
                    }
                }
                if conflicts > 0 {
                    return Err(LinkError::RegionConflict {
                        new_symbol: placed_obj.symbol.clone(),
                        existing_symbol: existing.symbol.clone(),
                        conflicting_probe_count: conflicts,
                        witness_point: witness.unwrap_or_default(),
                    });
                }
            }
        }

        let needed = placed_obj.required_slots();
        let free = self.free_slot_indices();
        if free.len() < needed {
            return Err(LinkError::CapacityExhausted {
                symbol: placed_obj.symbol.clone(),
                needed_slots: needed,
                available_slots: free.len(),
            });
        }

        let chosen: Vec<usize> = free.into_iter().take(needed).collect();
        let gen_id = self.next_generation;
        self.next_generation += 1;

        Self::write_object_into_slots(&mut self.model, &placed_obj, &chosen);
        for &slot in &chosen {
            self.slots[slot] = SlotState::Allocated {
                symbol: placed_obj.symbol.clone(),
                generation: gen_id,
            };
        }

        let record = AllocationRecord {
            symbol: placed_obj.symbol.clone(),
            generation: gen_id,
            slots: chosen,
            applied_delta_b2: placed_obj.delta_global_b,
            relocated_object: placed_obj,
        };
        self.records.push(record.clone());
        self.recompute_b2();
        self.total_allocations += 1;
        Ok(record)
    }

    /// Operation 3 (`Inspect`): Reports live slot states, active symbols, and fragmentation metrics.
    pub fn inspect(&self) -> AllocatorSnapshot {
        let mut base_occupied_slots = 0;
        let mut reserved_free_slots = 0;
        let mut certified_dead_free_slots = 0;
        let mut allocated_slots = 0;
        let mut unknown_slots = 0;
        let mut free_fragment_runs = 0;
        let mut in_free_run = false;

        for s in &self.slots {
            let is_free = matches!(s, SlotState::Reserved | SlotState::CertifiedDead { .. });
            if is_free && !in_free_run {
                free_fragment_runs += 1;
                in_free_run = true;
            } else if !is_free {
                in_free_run = false;
            }
            match s {
                SlotState::BaseOccupied => base_occupied_slots += 1,
                SlotState::Reserved => reserved_free_slots += 1,
                SlotState::CertifiedDead { .. } => certified_dead_free_slots += 1,
                SlotState::Allocated { .. } => allocated_slots += 1,
                SlotState::Unknown => unknown_slots += 1,
            }
        }

        AllocatorSnapshot {
            total_slots: self.slots.len(),
            base_occupied_slots,
            reserved_free_slots,
            certified_dead_free_slots,
            allocated_slots,
            unknown_slots,
            active_symbols: self.records.iter().map(|r| r.symbol.clone()).collect(),
            free_fragment_runs,
            total_allocations: self.total_allocations,
            total_deallocations: self.total_deallocations,
            total_reallocations: self.total_reallocations,
        }
    }

    /// Operation 4 (`Reallocate` / Compaction): Relocates all currently allocated symbols
    /// into contiguous lowest-index allocatable slots, eliminating free-list fragmentation
    /// while preserving network semantics bit-for-bit.
    pub fn compact(&mut self) -> usize {
        // Collect all non-base, non-unknown indices (Reserved + CertifiedDead + currently Allocated).
        let allocatable: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s {
                SlotState::Reserved
                | SlotState::CertifiedDead { .. }
                | SlotState::Allocated { .. } => Some(i),
                SlotState::BaseOccupied | SlotState::Unknown => None,
            })
            .collect();

        // First clear all currently allocated slots to Reserved dead.
        for rec in &self.records {
            for &s in &rec.slots {
                Self::clear_slot_to_reserved(&mut self.model, s);
                self.slots[s] = SlotState::Reserved;
            }
        }

        // Pack all active records contiguously into the front of `allocatable`.
        let mut cursor = 0usize;
        let mut moved_symbols = 0usize;
        for rec in &mut self.records {
            let needed = rec.relocated_object.required_slots();
            let new_slots: Vec<usize> = allocatable[cursor..cursor + needed].to_vec();
            cursor += needed;
            if new_slots != rec.slots {
                moved_symbols += 1;
            }
            Self::write_object_into_slots(&mut self.model, &rec.relocated_object, &new_slots);
            for &s in &new_slots {
                self.slots[s] = SlotState::Allocated {
                    symbol: rec.symbol.clone(),
                    generation: rec.generation,
                };
            }
            rec.slots = new_slots;
        }
        self.recompute_b2();
        if moved_symbols > 0 {
            self.total_reallocations += moved_symbols as u64;
        }
        moved_symbols
    }

    /// Operation 5 (`Deallocate` / Unlink): Removes an allocated symbol cleanly, resets its
    /// owned slots to canonical `Reserved` dead (`w1=0, b1=-50, w2=0`), and recomputes `b2`.
    pub fn deallocate(&mut self, symbol: &str) -> Result<AllocationRecord, LinkError> {
        let Some(pos) = self.records.iter().position(|r| r.symbol == symbol) else {
            return Err(LinkError::UnresolvedSymbol {
                symbol: symbol.to_string(),
            });
        };
        let removed = self.records.remove(pos);
        for &slot in &removed.slots {
            Self::clear_slot_to_reserved(&mut self.model, slot);
            self.slots[slot] = SlotState::Reserved;
        }
        self.recompute_b2();
        self.total_deallocations += 1;
        Ok(removed)
    }

    /// Operation 6 (`Verify`): Independently checks `linked(x) == base(x) + sum(active_objs(x))`,
    /// joint-invariant zero leakage, per-symbol active errors, and slot disjointness.
    pub fn verify(&self, base_model: &ReLUMLP, probes: &[Vec<f64>]) -> LinkVerificationReport {
        // 1. Verify slot disjointness across all active records
        let mut seen = vec![false; self.model.hidden_dim];
        let mut slot_disjointness_ok = true;
        for rec in &self.records {
            for &s in &rec.slots {
                if s >= seen.len() || seen[s] {
                    slot_disjointness_ok = false;
                } else {
                    seen[s] = true;
                }
            }
        }

        let mut max_abs_err_all = 0.0_f64;
        let mut joint_invariant_probe_count = 0usize;
        let mut max_abs_leakage_on_joint_invariant = 0.0_f64;
        let mut per_sym: Vec<PerSymbolVerification> = self
            .records
            .iter()
            .map(|r| PerSymbolVerification {
                symbol: r.symbol.clone(),
                n_active_probes: 0,
                n_inactive_probes: 0,
                max_abs_err_on_active: 0.0,
            })
            .collect();

        for x in probes {
            let base_y = base_model.forward_one(x);
            let linked_y = self.model.forward_one(x);
            let mut expected_delta = 0.0;
            let mut any_active = false;
            for (idx, rec) in self.records.iter().enumerate() {
                let d = rec.relocated_object.eval_delta(x);
                expected_delta += d;
                if d.abs() > 1.0e-12 {
                    any_active = true;
                    per_sym[idx].n_active_probes += 1;
                } else {
                    per_sym[idx].n_inactive_probes += 1;
                }
            }
            let err = (linked_y - (base_y + expected_delta)).abs();
            max_abs_err_all = max_abs_err_all.max(err);
            for (idx, rec) in self.records.iter().enumerate() {
                if rec.relocated_object.eval_delta(x).abs() > 1.0e-12 {
                    per_sym[idx].max_abs_err_on_active =
                        per_sym[idx].max_abs_err_on_active.max(err);
                }
            }
            if !any_active {
                joint_invariant_probe_count += 1;
                max_abs_leakage_on_joint_invariant =
                    max_abs_leakage_on_joint_invariant.max((linked_y - base_y).abs());
            }
        }

        LinkVerificationReport {
            total_probes: probes.len(),
            max_abs_err_all,
            joint_invariant_probe_count,
            max_abs_leakage_on_joint_invariant,
            per_symbol: per_sym,
            slot_disjointness_ok,
        }
    }
}

/// Static Neural Linker: links a base model with a batch of relocatable `NeuralObject`s
/// (each with an optional orthogonal basis relocation matrix) transactionally.
#[derive(Debug, Clone)]
pub struct LinkInput<'a> {
    pub object: &'a NeuralObject,
    pub relocation: Option<&'a [Vec<f64>]>,
}

#[derive(Debug, Clone)]
pub struct StaticLinkResult {
    pub allocator: SemanticAllocator,
    pub report: LinkVerificationReport,
}

pub fn link_static(
    base_model: &ReLUMLP,
    inputs: &[LinkInput<'_>],
    policy: ConflictPolicy,
    domain_radius: f64,
    auto_reserve_extra: usize,
) -> Result<StaticLinkResult, LinkError> {
    let mut alloc = SemanticAllocator::from_host_model(base_model, domain_radius);
    if auto_reserve_extra > 0 {
        alloc.reserve(auto_reserve_extra);
    }
    for inp in inputs {
        alloc.allocate(inp.object, policy, inp.relocation)?;
    }
    let probes = make_deterministic_probe_grid(base_model.d_in, domain_radius);
    let report = alloc.verify(base_model, &probes);
    Ok(StaticLinkResult { allocator: alloc, report })
}
