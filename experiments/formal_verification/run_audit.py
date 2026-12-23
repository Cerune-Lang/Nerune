#!/usr/bin/env python3
"""
Nerune Formal Verification & Critical Audit Runner
==================================================

Runs the standalone Lean 4.36.0 verification suite (`NeruneVerify`), verifies
zero `sorryAx` / zero custom axioms via `#print axioms`, executes concrete
IEEE-754 `f64` numerical counterexamples from our critical audit of existing
Nerune code, and writes the machine-readable observation bundle:
  `experiments/formal_verification/observations_formal_v0.json`

This script strictly distinguishes:
  - `universal_mathematical_proof`: Lean 4 kernel-checked theorems quantified
    over all x in F^d or all x in [-R, R]^d.
  - `finite_grid_differential_testing`: Rust/Cerune integration tests checked
    at finite sample points.
  - `unproven_open_obligation`: Explicitly recorded gaps that remain unproven
    (NEVER claimed as proven).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
BUNDLE_PATH = ROOT / "observations_formal_v0.json"

ALLOWED_STANDARD_AXIOMS = {"propext", "Quot.sound", "Classical.choice"}


def find_lake() -> str | None:
    found = shutil.which("lake")
    if found:
        return found
    candidate = Path.home() / ".elan" / "bin" / ("lake.exe" if os.name == "nt" else "lake")
    if candidate.exists():
        return str(candidate)
    return None


def run_lean_checks() -> dict:
    lake = find_lake()
    if not lake:
        return {
            "executed": False,
            "error": "lake executable not found on PATH or ~/.elan/bin",
            "build_ok": False,
            "axiom_audit_clean": False,
            "axioms_by_declaration": {},
        }

    toolchain = (ROOT / "lean-toolchain").read_text(encoding="utf-8").strip()

    # NOTE: cwd=ROOT is required. elan resolves the toolchain from the *current
    # directory's* `lean-toolchain` file, not from `lake --dir`. Without it, CI
    # (elan installed with `--default-toolchain none`) fails before building.
    build_proc = subprocess.run(
        [lake, "build"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    build_ok = build_proc.returncode == 0
    if not build_ok:
        print("lake build failed:", file=sys.stderr)
        print(build_proc.stdout[-4000:], file=sys.stderr)
        print(build_proc.stderr[-4000:], file=sys.stderr)

    audit_proc = subprocess.run(
        [lake, "env", "lean", "AuditAxioms.lean"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    audit_ok = audit_proc.returncode == 0
    if not audit_ok:
        print("Axiom audit failed:", file=sys.stderr)
        print(audit_proc.stdout[-4000:], file=sys.stderr)
        print(audit_proc.stderr[-4000:], file=sys.stderr)

    audit_src = (ROOT / "AuditAxioms.lean").read_text(encoding="utf-8")
    expected_decls = re.findall(r"^#print axioms\s+(\S+)\s*$", audit_src, flags=re.MULTILINE)
    expected_set = set(expected_decls)

    axioms_map: dict[str, list[str]] = {}
    disallowed: dict[str, list[str]] = {}
    for line in audit_proc.stdout.splitlines():
        line = line.strip()
        m_none = re.match(r"^'([^']+)' does not depend on any axioms$", line)
        if m_none:
            axioms_map[m_none.group(1)] = []
            continue
        m_list = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$", line)
        if m_list:
            decl = m_list.group(1)
            axs = [a.strip() for a in m_list.group(2).split(",") if a.strip()]
            axioms_map[decl] = axs
            bad = [a for a in axs if a not in ALLOWED_STANDARD_AXIOMS]
            if bad:
                disallowed[decl] = bad

    missing_decls = sorted(expected_set - set(axioms_map.keys()))
    return {
        "executed": True,
        "lake_executable": Path(lake).name,
        "lean_toolchain": toolchain,
        "build_ok": build_ok,
        "build_stderr": build_proc.stderr.strip(),
        "audit_exit_zero": audit_ok,
        "declarations_audited": len(axioms_map),
        "expected_declarations": len(expected_set),
        "missing_declarations": missing_decls,
        "axiom_audit_clean": (
            build_ok
            and audit_ok
            and len(expected_set) >= 88
            and set(axioms_map.keys()) == expected_set
            and not disallowed
        ),
        "disallowed_axioms": disallowed,
        "axioms_by_declaration": axioms_map,
    }


def tanh_gelu(z: float) -> float:
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * z * (1.0 + math.tanh(c * (z + 0.044715 * z * z * z)))


def erf_gelu(z: float) -> float:
    return 0.5 * z * (1.0 + math.erf(z / math.sqrt(2.0)))


def run_numerical_counterexamples() -> dict:
    # Counterexample A (Audit Finding #1):
    # Naive IEEE-754 f64 round-to-nearest dead-unit check vs Quantelia bias-first forward.
    w = [1.0, 1e-16, 1e-16]
    b = -1.0
    r = 1.0
    x = [1.0, 1.0, 1.0]

    l1_naive = 0.0
    for wi in w:
        l1_naive += abs(wi)
    naive_cert_upper = r * l1_naive + b  # 0.0 in IEEE-754 f64!
    naive_claims_dead = naive_cert_upper <= 0.0

    # Quantelia matvec_affine_f64 starts from bias[r] and folds left:
    acc_bias_first = b
    for wi, xi in zip(w, x):
        acc_bias_first += wi * xi
    relu_bias_first = max(0.0, acc_bias_first)

    # Conservative rounding margin delta (per Theorem 8):
    eps_f64 = math.ldexp(1.0, -52)  # ~2.22e-16
    safety_margin = (len(w) + 2) * eps_f64 * (r * l1_naive + abs(b))
    safe_cert_accepts = naive_cert_upper <= -safety_margin

    # Counterexample B (Audit Finding #2):
    # erf-GELU z* vs tanh-GELU z* stationary point discrepancy.
    z_star_erf = -0.7517915241485562
    z_star_tanh = -0.75246142121225545
    val_at_erf_z = tanh_gelu(z_star_erf)
    val_at_tanh_z = tanh_gelu(z_star_tanh)
    # Note: val_at_tanh_z < val_at_erf_z < 0, so |val_at_tanh_z| > |val_at_erf_z|!
    old_bound_underestimates = abs(val_at_erf_z) < abs(val_at_tanh_z)

    # Counterexample C (Audit Finding #4):
    # ID-certified dead unit wakes up on OOD.
    w_ood = [1.0, 0.0]
    b_ood = -1.5
    r_id = 1.0
    r_ood = 2.0
    id_upper = r_id * sum(abs(wi) for wi in w_ood) + b_ood
    ood_eval = max(0.0, w_ood[0] * r_ood + w_ood[1] * 0.0 + b_ood)

    # Counterexample D (Audit Finding #5):
    # Quantelia exp_f64 clamps input to [-708, 709]; finite IEEE-754 vs exact R identity.
    clamped_exp_neg750 = math.exp(-708.0)  # Quantelia clamp behavior (~3.31e-308)
    exact_underflow_neg750 = math.exp(-750.0)  # 0.0 in IEEE-754 f64

    return {
        "fp64_naive_dead_cert_counterexample": {
            "audit_finding": "Audit Finding #1",
            "weights": w,
            "bias": b,
            "box_radius_R": r,
            "witness_x": x,
            "naive_f64_l1_norm": l1_naive,
            "naive_f64_upper_bound": naive_cert_upper,
            "naive_check_claims_dead": naive_claims_dead,
            "bias_first_forward_pre": acc_bias_first,
            "bias_first_forward_relu": relu_bias_first,
            "counterexample_triggered": naive_claims_dead and relu_bias_first > 0.0,
            "theorem8_safety_margin_delta": safety_margin,
            "safe_margin_cert_rejects_unsafe_unit": not safe_cert_accepts,
        },
        "tanh_gelu_stationary_point_discrepancy": {
            "audit_finding": "Audit Finding #2 (FIXED in smooth_model.rs)",
            "z_star_erf_old_bug": z_star_erf,
            "z_star_tanh_exact_fix": z_star_tanh,
            "tanh_gelu_at_old_z_star": val_at_erf_z,
            "tanh_gelu_at_exact_z_star": val_at_tanh_z,
            "old_bound_underestimated_true_peak": old_bound_underestimates,
            "abs_underestimation_gap": abs(val_at_tanh_z) - abs(val_at_erf_z),
        },
        "ood_dead_unit_wakeup": {
            "audit_finding": "Audit Finding #4",
            "weights": w_ood,
            "bias": b_ood,
            "R_ID": r_id,
            "R_OOD": r_ood,
            "id_l1_upper_bound": id_upper,
            "id_certified_dead": id_upper <= 0.0,
            "ood_witness_x": [r_ood, 0.0],
            "ood_relu_output": ood_eval,
            "counterexample_triggered": (id_upper <= 0.0) and (ood_eval > 0.0),
        },
        "quantelia_exp_clamp_domain_boundary": {
            "audit_finding": "Audit Finding #5",
            "input_z": -750.0,
            "quantelia_clamped_exp_at_minus_708": clamped_exp_neg750,
            "ieee754_exact_exp_at_minus_750": exact_underflow_neg750,
            "note": "Pure-Cerune exp_f64 clamps input to [-708, 709]; algebraic exp identities hold only on bounded inputs without clamp saturation.",
        },
    }


def build_bundle(lean_res: dict, num_ce: dict) -> dict:
    axioms = lean_res.get("axioms_by_declaration", {})

    proved_theorems = [
        {
            "id": "T1",
            "priority_area": 1,
            "module": "NeruneVerify.SemanticPreservation",
            "declaration": "NeruneVerify.lower_ir_to_mlp_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ F^d (entire continuous vector space over any LinearOrderedField F)",
            "statement_summary": "evalMLP (lowerIR ir deadBiases) x = evalIR ir x (affine ReLU pair + boundary planes + arbitrary reserved dead lanes)",
            "axioms": axioms.get("NeruneVerify.lower_ir_to_mlp_exact"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/ir_to_nn.rs::compile_ir_to_mlp",
        },
        {
            "id": "T2",
            "priority_area": 2,
            "module": "NeruneVerify.SemanticPreservation",
            "declaration": "NeruneVerify.unit_positive_scale_invariant",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ F^d, ∀ s > 0",
            "statement_summary": "Positive scaling canonicalization (w, b, v) ↦ (w/s, b/s, v*s) preserves exact unit semantics",
            "axioms": axioms.get("NeruneVerify.unit_positive_scale_invariant"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/nn_to_ir.rs::extract_semantic_ir",
        },
        {
            "id": "T3a",
            "priority_area": 2,
            "module": "NeruneVerify.SemanticPreservation",
            "declaration": "NeruneVerify.dead_unit_eval_zero",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ [-R, R]^d (R ≥ 0)",
            "statement_summary": "R * ‖w‖_1 + b ≤ 0 implies evalUnit u x = 0 everywhere on [-R, R]^d",
            "axioms": axioms.get("NeruneVerify.dead_unit_eval_zero"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/nn_to_ir.rs (MathematicallyDead)",
        },
        {
            "id": "T3b",
            "priority_area": 2,
            "module": "NeruneVerify.SemanticPreservation",
            "declaration": "NeruneVerify.constant_active_unit_eval",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ F^d",
            "statement_summary": "w = 0 ∧ b ≥ 0 implies evalUnit u x = w2 * b (ConstantActive exactness)",
            "axioms": axioms.get("NeruneVerify.constant_active_unit_eval"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/nn_to_ir.rs (ConstantActive)",
        },
        {
            "id": "T3c",
            "priority_area": 2,
            "module": "NeruneVerify.SemanticPreservation",
            "declaration": "NeruneVerify.always_on_unit_eval",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ [-R, R]^d (R ≥ 0)",
            "statement_summary": "-(R * ‖w‖_1) + b ≥ 0 implies evalUnit u x = (w2*w)·x + w2*b everywhere on [-R, R]^d",
            "axioms": axioms.get("NeruneVerify.always_on_unit_eval"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/nn_to_ir.rs (MathematicallyAlwaysOn)",
        },
        {
            "id": "T3d",
            "priority_area": 2,
            "module": "NeruneVerify.SemanticPreservation",
            "declaration": "NeruneVerify.zero_output_unit_eval",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ F^d",
            "statement_summary": "w2 = 0 implies evalUnit u x = 0 everywhere",
            "axioms": axioms.get("NeruneVerify.zero_output_unit_eval"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/nn_to_ir.rs (ExactZeroOutput)",
        },
        {
            "id": "T4",
            "priority_area": 1,
            "module": "NeruneVerify.SemanticPreservation",
            "declaration": "NeruneVerify.nested_2layer_skip_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ a, x ∈ F^d, ∀ z ∈ F",
            "statement_summary": "Stage-3 2-layer nested-ReLU skip-pair affine reconstruction and ReLU idempotence",
            "axioms": axioms.get("NeruneVerify.nested_2layer_skip_exact"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/deep_model.rs::compile_nested_2layer_hir_to_deep_mlp",
        },
        {
            "id": "T5",
            "priority_area": 5,
            "module": "NeruneVerify.DeadAndIBP",
            "declaration": "NeruneVerify.ibp_dense_relu_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ [lo, hi] ⊆ F^inD",
            "statement_summary": "Affine + ReLU IBP box propagation encloses both pre-activation and post-ReLU outputs",
            "axioms": axioms.get("NeruneVerify.ibp_dense_relu_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/deep_model.rs::ibp_forward_bounds",
        },
        {
            "id": "T6",
            "priority_area": 3,
            "module": "NeruneVerify.DeadAndIBP",
            "declaration": "NeruneVerify.ibp_dead_unit_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ [lo, hi] ⊆ F^inD",
            "statement_summary": "IBP pre-activation upper bound ≤ 0 certifies ReLU unit identically 0 on [lo, hi]",
            "axioms": axioms.get("NeruneVerify.ibp_dead_unit_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/deep_model.rs::certify_deep_reserved_chains",
        },
        {
            "id": "T7a",
            "priority_area": 3,
            "module": "NeruneVerify.DeadAndIBP",
            "declaration": "NeruneVerify.deep_chain_step_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x, x' ∈ F^inD (arbitrary depth L inductive step)",
            "statement_summary": "Column-isolated identity pass-through carries ReLU(z) with zero cross-talk on all rows r ≠ dNext",
            "axioms": axioms.get("NeruneVerify.deep_chain_step_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/deep_model.rs::patch_deep_mlp_via_reserved_chain",
        },
        {
            "id": "T7b",
            "priority_area": 3,
            "module": "NeruneVerify.DeadAndIBP",
            "declaration": "NeruneVerify.deep_chain_readout_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ a, a' ∈ F^h (readout exactness)",
            "statement_summary": "Deep chain readout patch adds exactly slope * ReLU(z) with zero leakage on other channels",
            "axioms": axioms.get("NeruneVerify.deep_chain_readout_exact"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/deep_model.rs::patch_deep_mlp_via_reserved_chain",
        },
        {
            "id": "T8",
            "priority_area": 5,
            "module": "NeruneVerify.DeadAndIBP",
            "declaration": "NeruneVerify.rounded_dead_cert_margin_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ [-R, R]^d, ∀ preHat with |preHat - (w·x + b)| ≤ δ",
            "statement_summary": "Safety margin R * ‖w‖_1 + b ≤ -δ guarantees finite-precision ReLU(preHat) = 0",
            "axioms": axioms.get("NeruneVerify.rounded_dead_cert_margin_sound"),
            "mapped_nerune_code": "Mitigation specification for Audit Finding #1 (f64 dead-cert margin)",
        },
        {
            "id": "T9",
            "priority_area": 4,
            "module": "NeruneVerify.EditContract",
            "declaration": "NeruneVerify.direct_bundle_patch_eib_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ F^d (partitioned into E: n·x+c ≥ 0 and I: n·x+c ≤ 0)",
            "statement_summary": "DirectBundlePatch satisfies exact E delta and strictly zero I leakage universally",
            "axioms": axioms.get("NeruneVerify.direct_bundle_patch_eib_exact"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/partial_patch.rs (DirectBundlePatch)",
        },
        {
            "id": "T10",
            "priority_area": 4,
            "module": "NeruneVerify.EditContract",
            "declaration": "NeruneVerify.certified_dead_alloc_eib_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ [-R, R]^d (partitioned into D∩E and D∩I)",
            "statement_summary": "CertifiedDeadAlloc satisfies exact E delta and strictly zero I leakage across all of D = [-R, R]^d",
            "axioms": axioms.get("NeruneVerify.certified_dead_alloc_eib_exact"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/partial_patch.rs (CertifiedDeadAlloc)",
        },
        {
            "id": "T11",
            "priority_area": 4,
            "module": "NeruneVerify.EditContract",
            "declaration": "NeruneVerify.deleted_hinge_cancel_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ F^d",
            "statement_summary": "Cancelling a deleted hinge via w2' = w2 + (-w2) yields identically 0 (proves Audit Fix #2)",
            "axioms": axioms.get("NeruneVerify.deleted_hinge_cancel_exact"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/partial_patch.rs::diff_semantic_ir (deleted hinge fix)",
        },
        {
            "id": "T12",
            "priority_area": 6,
            "module": "NeruneVerify.SmoothBounds",
            "declaration": "NeruneVerify.odd_gate_linear_gap_symmetry",
            "regime": "universal_mathematical_proof",
            "domain": "∀ z ∈ F for any gated activation φ(z) = z * g(z) with g(z) + g(-z) = 1",
            "statement_summary": "Proves φ(z) - z = φ(-z) identically for SiLU and tanh-GELU, proving positive linear-gap interior extremum lies at +|z*|",
            "axioms": axioms.get("NeruneVerify.odd_gate_linear_gap_symmetry"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/smooth_model.rs::max_linear_gap_on_pos_interval",
        },
        {
            "id": "T13",
            "priority_area": 6,
            "module": "NeruneVerify.SmoothBounds",
            "declaration": "NeruneVerify.smooth_quasi_dead_patch_i_bound_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ [-R, R]^d ∩ I_ε (n·x + c ≤ -ε), conditional on SmoothActCert F",
            "statement_summary": "Universal ID invariant-region error upper bound for sharpness-dial γ smooth quasi-dead patching",
            "axioms": axioms.get("NeruneVerify.smooth_quasi_dead_patch_i_bound_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/smooth_model.rs::patch_smooth_mlp_quasi_dead_with_bound",
        },
        {
            "id": "T14",
            "priority_area": 6,
            "module": "NeruneVerify.SmoothBounds",
            "declaration": "NeruneVerify.smooth_quasi_dead_patch_e_bound_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x ∈ [-R, R]^d ∩ E_ε (ε ≤ n·x + c ≤ zMax), conditional on SmoothActCert F",
            "statement_summary": "Universal ID edit-region error upper bound for sharpness-dial γ smooth quasi-dead patching",
            "axioms": axioms.get("NeruneVerify.smooth_quasi_dead_patch_e_bound_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/smooth_model.rs::patch_smooth_mlp_quasi_dead_with_bound",
        },
        {
            "id": "T15",
            "priority_area": 7,
            "module": "NeruneVerify.TransformerCircuits",
            "declaration": "NeruneVerify.ov_bilinear_gauge_invariant",
            "regime": "universal_mathematical_proof",
            "domain": "∀ V, O, invertible N, N⁻¹ over [LinearOrderedField F]",
            "statement_summary": "Continuous GL(d) bilinear gauge invariance of Attention OV circuit: (V*N)*(N⁻¹*O) = V*O",
            "axioms": axioms.get("NeruneVerify.ov_bilinear_gauge_invariant"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/neir_v2.rs::extract_transformer_circuits",
        },
        {
            "id": "T16",
            "priority_area": 7,
            "module": "NeruneVerify.TransformerCircuits",
            "declaration": "NeruneVerify.qk_bilinear_gauge_invariant",
            "regime": "universal_mathematical_proof",
            "domain": "∀ Q, K, invertible M, M⁻¹ over [LinearOrderedField F]",
            "statement_summary": "Continuous GL(d) bilinear gauge invariance of Attention QK circuit: (Q*M)*(K*M⁻¹ᵀ)ᵀ = Q*Kᵀ",
            "axioms": axioms.get("NeruneVerify.qk_bilinear_gauge_invariant"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/neir_v2.rs::extract_transformer_circuits",
        },
        {
            "id": "T17",
            "priority_area": 7,
            "module": "NeruneVerify.TransformerCircuits",
            "declaration": "NeruneVerify.residual_ffn_dead_lane_eib_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ h1, otherFfn, dead uOld, hinge (n, c, slope) over [LinearOrderedField F]",
            "statement_summary": "Exact (E, I) edit contract for patching a dead FFN lane in a Pre-Norm Transformer residual block",
            "axioms": axioms.get("NeruneVerify.residual_ffn_dead_lane_eib_exact"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase6a_transformer_circuits.py::patch_ffn_reserved_dead_lane",
        },
        {
            "id": "T18",
            "priority_area": 7,
            "module": "NeruneVerify.TransformerCircuits",
            "declaration": "NeruneVerify.mha_head_swap_invariant",
            "regime": "universal_mathematical_proof",
            "domain": "∀ H1, H2 over [LinearOrderedField F]",
            "statement_summary": "Multi-Head Attention additive head-swap invariance: H1 + H2 = H2 + H1",
            "axioms": axioms.get("NeruneVerify.mha_head_swap_invariant"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase6b_mha_causal.py::apply_mha_symmetry",
        },
        {
            "id": "T19",
            "priority_area": 7,
            "module": "NeruneVerify.TransformerCircuits",
            "declaration": "NeruneVerify.causal_prefix_invariant",
            "regime": "universal_mathematical_proof",
            "domain": "∀ T, d, causal W, prefix-agreeing V, V' over [LinearOrderedField F]",
            "statement_summary": "Exact autoregressive prefix invariance under lower-triangular causal attention masking",
            "axioms": axioms.get("NeruneVerify.causal_prefix_invariant"),
            "mapped_nerune_code": "src/nn/norm_and_attn.ceru::causal_scaled_dot_product_attention",
        },
        {
            "id": "T20",
            "priority_area": 7,
            "module": "NeruneVerify.TransformerCircuits",
            "declaration": "NeruneVerify.reserved_dead_head_additive_isolation",
            "regime": "universal_mathematical_proof",
            "domain": "∀ Hactive, zero Hdead over [LinearOrderedField F]",
            "statement_summary": "Zero-output reserved attention head leaves Multi-Head Attention identically unchanged",
            "axioms": axioms.get("NeruneVerify.reserved_dead_head_additive_isolation"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase6b_mha_causal.py::MultiHeadAttention",
        },
        {
            "id": "T21",
            "priority_area": 8,
            "module": "NeruneVerify.VAELatent",
            "declaration": "NeruneVerify.vae_orthogonal_latent_gauge_invariant",
            "regime": "universal_mathematical_proof",
            "domain": "∀ M, D, orthogonal Q (Q*Qᵀ = I) over [LinearOrderedField F]",
            "statement_summary": "Orthogonal latent-space rotation invariance of mean-mode / isotropic VAE: (M*Q)*(Qᵀ*D) = M*D",
            "axioms": axioms.get("NeruneVerify.vae_orthogonal_latent_gauge_invariant"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase7a_vae_latent.py::apply_orthogonal_latent_rotation",
        },
        {
            "id": "T22",
            "priority_area": 8,
            "module": "NeruneVerify.VAELatent",
            "declaration": "NeruneVerify.vae_collapsed_latent_channel_zero_contrib",
            "regime": "universal_mathematical_proof",
            "domain": "∀ Z, Z', D with zero decoder row k over [LinearOrderedField F]",
            "statement_summary": "Collapsed latent channel with zero decoder row contributes identically 0 to decoded output",
            "axioms": axioms.get("NeruneVerify.vae_collapsed_latent_channel_zero_contrib"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase7a_vae_latent.py::certify_collapsed_latent_channels",
        },
        {
            "id": "T23",
            "priority_area": 8,
            "module": "NeruneVerify.VAELatent",
            "declaration": "NeruneVerify.vae_reparam_deterministic_zero_noise",
            "regime": "universal_mathematical_proof",
            "domain": "∀ mu, std, eps with std = 0 ∨ eps = 0 over [LinearOrderedField F]",
            "statement_summary": "Zero-noise / zero-std reparameterization reduces identically to deterministic mean-mode",
            "axioms": axioms.get("NeruneVerify.vae_reparam_deterministic_zero_noise"),
            "mapped_nerune_code": "src/nn/vae.ceru::vae_forward",
        },
        {
            "id": "T24",
            "priority_area": 8,
            "module": "NeruneVerify.VAELatent",
            "declaration": "NeruneVerify.vae_kl_quadratic_nonneg_core",
            "regime": "universal_mathematical_proof",
            "domain": "∀ x over [LinearOrderedField F]",
            "statement_summary": "Universal non-negativity of Gaussian mean-shift KL term x*x >= 0",
            "axioms": axioms.get("NeruneVerify.vae_kl_quadratic_nonneg_core"),
            "mapped_nerune_code": "src/nn/vae.ceru::vae_forward",
        },
        {
            "id": "T25",
            "priority_area": 9,
            "module": "NeruneVerify.GANGame",
            "declaration": "NeruneVerify.gan_equilibrium_discriminator_half",
            "regime": "universal_mathematical_proof",
            "domain": "∀ p ≠ 0 over [LinearOrderedField F]",
            "statement_summary": "Goodfellow et al. (2014) GAN equilibrium discriminator D* = p / (p + p) = 1 / 2",
            "axioms": axioms.get("NeruneVerify.gan_equilibrium_discriminator_half"),
            "mapped_nerune_code": "src/nn/gan.ceru::gan_eval_batch",
        },
        {
            "id": "T26",
            "priority_area": 9,
            "module": "NeruneVerify.GANGame",
            "declaration": "NeruneVerify.gan_generator_dead_lane_preserves_discriminator",
            "regime": "universal_mathematical_proof",
            "domain": "∀ D, g, g' with g' = g",
            "statement_summary": "Zero-leakage Generator edit preserves composed Discriminator D(G(z)) identically on I",
            "axioms": axioms.get("NeruneVerify.gan_generator_dead_lane_preserves_discriminator"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase7b_gan_game.py::SimpleGAN",
        },
        {
            "id": "T27",
            "priority_area": 9,
            "module": "NeruneVerify.GANGame",
            "declaration": "NeruneVerify.dirac_gan_simultaneous_gda_radius_expansion",
            "regime": "universal_mathematical_proof",
            "domain": "∀ θ, ψ, η over [LinearOrderedField F]",
            "statement_summary": "Dirac-GAN simultaneous GDA expands squared radius exactly by (1 + η²)",
            "axioms": axioms.get("NeruneVerify.dirac_gan_simultaneous_gda_radius_expansion"),
            "mapped_nerune_code": "src/nn/gan.ceru::dirac_gan_step",
        },
        {
            "id": "T28",
            "priority_area": 10,
            "module": "NeruneVerify.DiffusionDDIM",
            "declaration": "NeruneVerify.ddim_exact_x0_recovery",
            "regime": "universal_mathematical_proof",
            "domain": "∀ s_t ≠ 0, σ_t, x₀, ε over [LinearOrderedField F]",
            "statement_summary": "DDIM x0-prediction recovers x0 identically under oracle noise prediction",
            "axioms": axioms.get("NeruneVerify.ddim_exact_x0_recovery"),
            "mapped_nerune_code": "src/nn/diffusion.ceru::ddim_predict_x0",
        },
        {
            "id": "T29",
            "priority_area": 10,
            "module": "NeruneVerify.DiffusionDDIM",
            "declaration": "NeruneVerify.ddim_exact_step_invariant",
            "regime": "universal_mathematical_proof",
            "domain": "∀ s_t ≠ 0, σ_t, s_prev, σ_prev, x₀, ε over [LinearOrderedField F]",
            "statement_summary": "Deterministic DDIM (eta=0) reverse step preserves forward noising trajectory invariant",
            "axioms": axioms.get("NeruneVerify.ddim_exact_step_invariant"),
            "mapped_nerune_code": "src/nn/diffusion.ceru::ddim_reverse_step",
        },
        {
            "id": "T30",
            "priority_area": 10,
            "module": "NeruneVerify.DiffusionDDIM",
            "declaration": "NeruneVerify.ddim_x0_error_amplification_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ s_t ≠ 0, σ_t, x₀, ε, ε̂ over [LinearOrderedField F]",
            "statement_summary": "Exact DDIM x0-prediction error amplification law: x0_hat - x0 = (sigma_t / s_t) * (eps - eps_hat)",
            "axioms": axioms.get("NeruneVerify.ddim_x0_error_amplification_exact"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase7c_diffusion_ddim.py::ddim_predict_x0",
        },
        {
            "id": "T31",
            "priority_area": 11,
            "module": "NeruneVerify.CausalLMContract",
            "declaration": "NeruneVerify.lm_head_logit_shift_invariance",
            "regime": "universal_mathematical_proof",
            "domain": "∀ z_i, z_j, c over [LinearOrderedField F]",
            "statement_summary": "Constant vocabulary logit shift preserves all pairwise logit differences identically",
            "axioms": axioms.get("NeruneVerify.lm_head_logit_shift_invariance"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase8a_trained_causal_transformer.py::cross_entropy_logits_loss_and_grad",
        },
        {
            "id": "T32",
            "priority_area": 11,
            "module": "NeruneVerify.CausalLMContract",
            "declaration": "NeruneVerify.trained_residual_dead_lane_lm_head_isolation",
            "regime": "universal_mathematical_proof",
            "domain": "∀ W_lm, h, h' with h' = h",
            "statement_summary": "Zero-leakage residual edit preserves trained LM head logits identically on I",
            "axioms": axioms.get("NeruneVerify.trained_residual_dead_lane_lm_head_isolation"),
            "mapped_nerune_code": "experiments/model_semantic_ir/run_phase8a.py::run_phase8a",
        },
        {
            "id": "T33",
            "priority_area": 12,
            "module": "NeruneVerify.MultiLayerCausal",
            "declaration": "NeruneVerify.multilayer_causal_prefix_invariant",
            "regime": "universal_mathematical_proof",
            "domain": "∀ T, α, prefix-causal layers f1, f2",
            "statement_summary": "Composition of prefix-causal Transformer layers preserves exact causal prefix invariance at arbitrary depth L",
            "axioms": axioms.get("NeruneVerify.multilayer_causal_prefix_invariant"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase8b_multilayer_causal_lm.py::MultiLayerCausalTransformerLM",
        },
        {
            "id": "T34",
            "priority_area": 12,
            "module": "NeruneVerify.MultiLayerCausal",
            "declaration": "NeruneVerify.final_layer_dead_lane_isolated_from_earlier_layers",
            "regime": "universal_mathematical_proof",
            "domain": "∀ f_prev, g, g', W_lm, x with g'(f_prev x) = g(f_prev x)",
            "statement_summary": "Final-layer dead-lane edit preserves output logits identically on I regardless of earlier layers",
            "axioms": axioms.get("NeruneVerify.final_layer_dead_lane_isolated_from_earlier_layers"),
            "mapped_nerune_code": "experiments/model_semantic_ir/run_phase8b.py::run_phase8b",
        },
        {
            "id": "T35",
            "priority_area": 13,
            "module": "NeruneVerify.CausalAbstraction",
            "declaration": "NeruneVerify.causal_abstraction_interchange_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ low, high, tau, doL, doH with behavioral agreement and alignment commutation",
            "statement_summary": "Geiger et al. (2025) Causal Abstraction commuting diagram: low-level interchange matches high-level algorithm intervention",
            "axioms": axioms.get("NeruneVerify.causal_abstraction_interchange_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase9a_causal_abstraction.py::evaluate_causal_abstraction",
        },
        {
            "id": "T36",
            "priority_area": 13,
            "module": "NeruneVerify.CausalAbstraction",
            "declaration": "NeruneVerify.orthogonal_subspace_interchange_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ linear idempotent P, orthogonal complement Q (Q∘P = 0), b, s over [LinearOrderedField F]",
            "statement_summary": "DAS subspace interchange b + P(s-b) replaces P-subspace with P(s) while preserving Q-complement Q(b) identically",
            "axioms": axioms.get("NeruneVerify.orthogonal_subspace_interchange_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase9b_das_subspace_abstraction.py::fit_das_orthogonal_subspace",
        },
        {
            "id": "T37",
            "priority_area": 14,
            "module": "NeruneVerify.ResourceBudget",
            "declaration": "NeruneVerify.resource_budget_monotonicity",
            "regime": "universal_mathematical_proof",
            "domain": "∀ base, delta, budget : Nat",
            "statement_summary": "Additive Neural HLS resource budget monotonicity: base + delta <= budget -> base <= budget",
            "axioms": axioms.get("NeruneVerify.resource_budget_monotonicity"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10c_resource_cost_model.py::check_budget_feasibility",
        },
        {
            "id": "T38",
            "priority_area": 14,
            "module": "NeruneVerify.ResourceBudget",
            "declaration": "NeruneVerify.dead_lane_allocation_conservation_and_exhaustion",
            "regime": "universal_mathematical_proof",
            "domain": "∀ cap, used : Nat",
            "statement_summary": "Exact dead-lane conservation (used + (cap - used) = cap) and exhaustion rejection (cap < used -> not used <= cap)",
            "axioms": axioms.get("NeruneVerify.dead_lane_allocation_conservation_and_exhaustion"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10c_resource_cost_model.py::plan_sequential_dead_lane_allocations",
        },
        {
            "id": "T39",
            "priority_area": 15,
            "module": "NeruneVerify.SynthesisSoundness",
            "declaration": "NeruneVerify.synthesized_associative_recall_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ K, V, DecidableEq K, k, q, v, rest",
            "statement_summary": "Exact S2 associative-recall lookup head-hit and distinct-key skip semantics",
            "axioms": axioms.get("NeruneVerify.synthesized_associative_recall_exact"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10d_algo_to_transformer_synth.py::AlgorithmicSpec",
        },
        {
            "id": "T40",
            "priority_area": 15,
            "module": "NeruneVerify.SynthesisSoundness",
            "declaration": "NeruneVerify.budget_guarded_synthesis_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ M, cost, specSound, candidate, m, budget",
            "statement_summary": "Budget-guarded Neural HLS synthesis guarantees both cost m <= budget and specSound m whenever synthesis succeeds",
            "axioms": axioms.get("NeruneVerify.budget_guarded_synthesis_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10d_algo_to_transformer_synth.py::synthesize_algorithm_to_transformer",
        },
        {
            "id": "T41",
            "priority_area": 16,
            "module": "NeruneVerify.ReverseSynthesisEquiv",
            "declaration": "NeruneVerify.reverse_synthesis_sec_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ X, Y, evalA, evalB, evalRT, spec, causalOkA, causalOkB",
            "statement_summary": "Shared S2 causal certification implies cross-architecture functional equivalence, causal soundness, and closed-loop B4 round-trip exactness",
            "axioms": axioms.get("NeruneVerify.reverse_synthesis_sec_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10e_reverse_synthesis_and_sec.py::check_semantic_equivalence",
        },
        {
            "id": "T42",
            "priority_area": 16,
            "module": "NeruneVerify.ReverseSynthesisEquiv",
            "declaration": "NeruneVerify.sec_rejects_non_causal_memorizer",
            "regime": "universal_mathematical_proof",
            "domain": "∀ S, spec, funcOk, causalOk",
            "statement_summary": "Violating the causal interchange obligation forces reverse synthesis to return none even when functional accuracy is 100%",
            "axioms": axioms.get("NeruneVerify.sec_rejects_non_causal_memorizer"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10e_reverse_synthesis_and_sec.py::reverse_synthesize_transformer_to_spec",
        },
        {
            "id": "T43",
            "priority_area": 17,
            "module": "NeruneVerify.PartialResynthesis",
            "declaration": "NeruneVerify.key_remap_partial_resynth_eib_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ K, V, DecidableEq K, pairs, ka, kb, q",
            "statement_summary": "S2 query-key swap partial re-synthesis has zero leakage on invariant keys I, exact swap on E, and is an exact involution",
            "axioms": axioms.get("NeruneVerify.key_remap_partial_resynth_eib_exact"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10f_partial_resynthesis.py::partial_resynth_key_remap",
        },
        {
            "id": "T44",
            "priority_area": 17,
            "module": "NeruneVerify.PartialResynthesis",
            "declaration": "NeruneVerify.final_layer_dead_lane_override_eib_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], orig, preAct, deltaOut : F",
            "statement_summary": "Final-layer reserved dead FFN lane override yields exact zero leakage when preAct <= 0 and exact additive override when 0 <= preAct",
            "axioms": axioms.get("NeruneVerify.final_layer_dead_lane_override_eib_exact"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10f_partial_resynthesis.py::partial_resynth_conditional_value_override",
        },
        {
            "id": "T45",
            "priority_area": 18,
            "module": "NeruneVerify.SemanticTransfer",
            "declaration": "NeruneVerify.layernorm_mean_preserving_orthogonal_equivariance",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], d, Q, meanOf, x",
            "statement_summary": "Mean-preserving orthogonal basis change (Q^T Q = I, Q 1 = 1) commutes with centering and preserves centered variance numerator",
            "axioms": axioms.get("NeruneVerify.layernorm_mean_preserving_orthogonal_equivariance"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10g_semantic_transfer.py::rotate_lm_residual_basis",
        },
        {
            "id": "T46",
            "priority_area": 18,
            "module": "NeruneVerify.SemanticTransfer",
            "declaration": "NeruneVerify.cross_model_semantic_transfer_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ X, Y, evalS, spec, causalOkS, causalOkT, synthTarget",
            "statement_summary": "Cross-model semantic transfer preserves pointwise I/O equivalence and causal soundness across architectures, and refuses uncertified sources",
            "axioms": axioms.get("NeruneVerify.cross_model_semantic_transfer_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10g_semantic_transfer.py::transfer_s2_to_target_architecture",
        },
        {
            "id": "T47",
            "priority_area": 19,
            "module": "NeruneVerify.NeuralHLSIntegrated",
            "declaration": "NeruneVerify.neural_hls_end_to_end_pipeline_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ X, [LinearOrderedField F], evalS, evalT, spec, synthTarget, costT, budget, cap",
            "statement_summary": "End-to-end Neural HLS pipeline composes reverse synthesis, budget-guarded transfer, dead-lane conservation, and post-transfer (E,I,B) exactness",
            "axioms": axioms.get("NeruneVerify.neural_hls_end_to_end_pipeline_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10h_integrated_hls_pipeline.py::run_integrated_neural_hls_pipeline",
        },
        {
            "id": "T48",
            "priority_area": 19,
            "module": "NeruneVerify.NeuralHLSIntegrated",
            "declaration": "NeruneVerify.neural_hls_pipeline_fail_closed",
            "regime": "universal_mathematical_proof",
            "domain": "∀ X, Y, spec, funcOkS, causalOkS, synthTarget, costT, budget, cap, needed",
            "statement_summary": "Integrated Neural HLS pipeline fails closed on non-causal sources (CE12), budget overflow, and dead-lane exhaustion",
            "axioms": axioms.get("NeruneVerify.neural_hls_pipeline_fail_closed"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10h_integrated_hls_pipeline.py::run_integrated_neural_hls_pipeline",
        },
        {
            "id": "T49",
            "priority_area": 19,
            "module": "NeruneVerify.NeuralHLSIntegrated",
            "declaration": "NeruneVerify.f64_rounding_margin_preserves_partial_resynth_invariant",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], orig, preExact, preFloat, delta, deltaOut : F",
            "statement_summary": "Bridges OPEN-3 rounding bound delta to partial re-synthesis: preExact + delta <= 0 and preFloat <= preExact + delta imply zero floating-point leakage",
            "axioms": axioms.get("NeruneVerify.f64_rounding_margin_preserves_partial_resynth_invariant"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase10f_partial_resynthesis.py::partial_resynth_conditional_value_override",
        },
        {
            "id": "T50",
            "priority_area": 20,
            "module": "NeruneVerify.TokenizerSemantics",
            "declaration": "NeruneVerify.byte_tokenizer_roundtrip_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ bs : List Nat, (∀ b ∈ bs, b < 256)",
            "statement_summary": "Base UTF-8 byte tokenizer satisfies exact decode(encode(bs)) = some bs and strict ID range [4, 260) disjoint from special tokens 0..3",
            "axioms": axioms.get("NeruneVerify.byte_tokenizer_roundtrip_exact"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11a_tokenizer.py::NeruneTokenizer",
        },
        {
            "id": "T51",
            "priority_area": 20,
            "module": "NeruneVerify.TokenizerSemantics",
            "declaration": "NeruneVerify.bpe_merge_step_preserves_decode_and_terminates",
            "regime": "universal_mathematical_proof",
            "domain": "∀ expand, l, r, m, seq : List Nat",
            "statement_summary": "Every valid BPE merge pass preserves decoded byte sequence identically and strictly decreases length on any match (guaranteed termination)",
            "axioms": axioms.get("NeruneVerify.bpe_merge_step_preserves_decode_and_terminates"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11a_tokenizer.py::_apply_merge_left_to_right",
        },
        {
            "id": "T52",
            "priority_area": 20,
            "module": "NeruneVerify.TokenizerSemantics",
            "declaration": "NeruneVerify.bpe_multi_pass_decode_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ expand, rules, bs : List Nat",
            "statement_summary": "Multi-pass BPE encoding over any finite list of valid merge rules recovers the exact original byte list bs",
            "axioms": axioms.get("NeruneVerify.bpe_multi_pass_decode_exact"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11a_tokenizer.py::NeruneTokenizer.encode_bytes",
        },
        {
            "id": "T53",
            "priority_area": 20,
            "module": "NeruneVerify.TokenizerSemantics",
            "declaration": "NeruneVerify.tokenizer_rejects_invalid_token_id",
            "regime": "universal_mathematical_proof",
            "domain": "∀ vocabSize, seq : List Nat",
            "statement_summary": "Any token sequence containing an out-of-range ID (>= vocabSize) or reserved <UNK> (3) is strictly rejected (none)",
            "axioms": axioms.get("NeruneVerify.tokenizer_rejects_invalid_token_id"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11a_tokenizer.py::NeruneTokenizer.decode_to_bytes",
        },
        {
            "id": "T54",
            "priority_area": 21,
            "module": "NeruneVerify.GenerationContract",
            "declaration": "NeruneVerify.kv_cache_incremental_prefix_and_memory_bound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ T, KV, proj, xs, x, len, maxCtx, bytesPerTok",
            "statement_summary": "Incremental KV-Cache append equals uncached prefix recomputation and KV memory usage is monotone in sequence length",
            "axioms": axioms.get("NeruneVerify.kv_cache_incremental_prefix_and_memory_bound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11d_tiny_chat.py::kv_decode_step",
        },
        {
            "id": "T55",
            "priority_area": 21,
            "module": "NeruneVerify.GenerationContract",
            "declaration": "NeruneVerify.autoregressive_stop_contract_bounded_and_eos_halts",
            "regime": "universal_mathematical_proof",
            "domain": "∀ stepFn, eosId, maxNew, ctx",
            "statement_summary": "Bounded autoregressive generation always terminates in <= maxNew tokens and halts immediately upon emitting eosId",
            "axioms": axioms.get("NeruneVerify.autoregressive_stop_contract_bounded_and_eos_halts"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11d_tiny_chat.py::generate_with_kv_cache",
        },
        {
            "id": "T56",
            "priority_area": 22,
            "module": "NeruneVerify.TextCausalExtraction",
            "declaration": "NeruneVerify.correlation_probe_does_not_imply_causal_iia",
            "regime": "universal_mathematical_proof",
            "domain": "∃ h, probe, readout : Bool -> ...",
            "statement_summary": "Machine-checked separation proving 100% correlational probe + 100% behavioral accuracy do NOT imply causal interchange soundness",
            "axioms": axioms.get("NeruneVerify.correlation_probe_does_not_imply_causal_iia"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11e_text_semantic_extraction.py::extract_text_s2_semantics",
        },
        {
            "id": "T57",
            "priority_area": 22,
            "module": "NeruneVerify.TextCausalExtraction",
            "declaration": "NeruneVerify.text_level_causal_abstraction_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ Str, TokSeq, encode, decode, model, spec",
            "statement_summary": "Reversible tokenization composed with token-level causal abstraction guarantees exact string-level semantic equivalence",
            "axioms": axioms.get("NeruneVerify.text_level_causal_abstraction_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11e_text_semantic_extraction.py::evaluate_text_recall_accuracy",
        },
        {
            "id": "T58",
            "priority_area": 23,
            "module": "NeruneVerify.TextPartialResynthesis",
            "declaration": "NeruneVerify.four_layer_preservation_hierarchy",
            "regime": "universal_mathematical_proof",
            "domain": "∀ Logits, Tok, Str, argmax, decode, l1, l2, step1, step2",
            "statement_summary": "Proves 4-layer preservation hierarchy: logit equality => token equality => decoded string equality, and step equality => sequence equality",
            "axioms": axioms.get("NeruneVerify.four_layer_preservation_hierarchy"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11f_text_partial_resynthesis.py::evaluate_4layer_preservation_contract",
        },
        {
            "id": "T59",
            "priority_area": 23,
            "module": "NeruneVerify.TextPartialResynthesis",
            "declaration": "NeruneVerify.string_override_eib_boundary_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ X, Str, DecidableEq Str, spec, trig, tgt, x",
            "statement_summary": "String-level override rule hits exact target on E and incurs strictly zero boundary leakage on I union B",
            "axioms": axioms.get("NeruneVerify.string_override_eib_boundary_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11f_text_partial_resynthesis.py::method1_resynth_dead_lane_patch",
        },
        {
            "id": "T60",
            "priority_area": 24,
            "module": "NeruneVerify.CrossTokenizerEquiv",
            "declaration": "NeruneVerify.cross_tokenizer_string_sec_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ Str, Tok1, Tok2, enc1, dec1, enc2, dec2, m1, m2, specStr",
            "statement_summary": "Two models over distinct tokenizers satisfying the same string spec produce identical decoded strings on all inputs",
            "axioms": axioms.get("NeruneVerify.cross_tokenizer_string_sec_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11g_cross_tokenizer_sec.py::evaluate_string_level_sec",
        },
        {
            "id": "T61",
            "priority_area": 24,
            "module": "NeruneVerify.CrossTokenizerEquiv",
            "declaration": "NeruneVerify.boundary_fusion_breaks_fixed_slot_length",
            "regime": "universal_mathematical_proof",
            "domain": "∀ k, v, m : Nat",
            "statement_summary": "Fusing a 2-token key-value pair into 1 BPE token strictly reduces sequence length (2 -> 1), breaking fixed-slot assumptions",
            "axioms": axioms.get("NeruneVerify.boundary_fusion_breaks_fixed_slot_length"),
            "mapped_nerune_code": "experiments/model_semantic_ir/run_phase11g.py::boundary_fusion_counterexample",
        },
        {
            "id": "T62",
            "priority_area": 25,
            "module": "NeruneVerify.NaturalLanguageHLSIntegrated",
            "declaration": "NeruneVerify.natural_language_hls_end_to_end_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ Str, Tok1, Tok2, enc1, dec1, enc2, dec2, mOrig, mPatched, specStr, trig, tgt",
            "statement_summary": "End-to-end NL Neural HLS composition guarantees exact string override on E and exact cross-tokenizer string preservation on I union B",
            "axioms": axioms.get("NeruneVerify.natural_language_hls_end_to_end_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11h_nl_hls_integrated.py::run_end_to_end_nl_hls_pipeline",
        },
        {
            "id": "T63",
            "priority_area": 25,
            "module": "NeruneVerify.NaturalLanguageHLSIntegrated",
            "declaration": "NeruneVerify.natural_language_hls_fail_closed",
            "regime": "universal_mathematical_proof",
            "domain": "∀ S, spec, funcOk, causalOk, vocabSize, seq",
            "statement_summary": "NL Neural HLS pipeline fails closed on both non-causal source models (CE12) and invalid token IDs (>= vocabSize or <UNK>)",
            "axioms": axioms.get("NeruneVerify.natural_language_hls_fail_closed"),
            "mapped_nerune_code": "experiments/model_semantic_ir/phase11h_nl_hls_integrated.py::run_end_to_end_nl_hls_pipeline",
        },
        {
            "id": "T64",
            "priority_area": 26,
            "module": "NeruneVerify.NeuralLinker",
            "declaration": "NeruneVerify.neural_linker_disjoint_composition_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], d, base, objA, objB, x ∈ F^d",
            "statement_summary": "Linking two relocatable objects onto a base ReLU MLP satisfies exact additive composition, mutual non-interference, and exact zero leakage on I_A ∩ I_B",
            "axioms": axioms.get("NeruneVerify.neural_linker_disjoint_composition_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/neural_linker.rs::link_static",
        },
        {
            "id": "T65",
            "priority_area": 26,
            "module": "NeruneVerify.NeuralLinker",
            "declaration": "NeruneVerify.semantic_deallocate_exact_restoration",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], d, base, scrubbedBiases, x ∈ F^d",
            "statement_summary": "Deallocating an object by scrubbing owned slots to canonical Reserved dead lanes (w1=0, w2=0) and restoring b2 recovers evalMLP base x identically for ALL x ∈ F^d (zero OOD wake-up)",
            "axioms": axioms.get("NeruneVerify.semantic_deallocate_exact_restoration"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/neural_linker.rs::SemanticAllocator::deallocate",
        },
        {
            "id": "T66",
            "priority_area": 26,
            "module": "NeruneVerify.NeuralLinker",
            "declaration": "NeruneVerify.orthogonal_basis_relocation_preserves_plane",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], d, R (inner-product preserving), p, x ∈ F^d",
            "statement_summary": "Orthogonal basis relocation R preserves boundary-plane semantics identically (evalPlane (relocate R p) (R x) = evalPlane p x) for ALL x ∈ F^d",
            "axioms": axioms.get("NeruneVerify.orthogonal_basis_relocation_preserves_plane"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/neural_linker.rs::NeuralObject::relocate_orthogonal",
        },
        {
            "id": "T67",
            "priority_area": 26,
            "module": "NeruneVerify.NeuralLinker",
            "declaration": "NeruneVerify.analytic_farkas_l1_disjoint_planes_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], d, p1, p2, R ≥ 0, x ∈ [-R, R]^d",
            "statement_summary": "O(d) analytic l1-Farkas certificate R*‖n1+n2‖_1 + (c1+c2) ≤ 0 guarantees two half-spaces never simultaneously fire at ANY x ∈ [-R, R]^d (eliminating rare-corner sampling blind spots)",
            "axioms": axioms.get("NeruneVerify.analytic_farkas_l1_disjoint_planes_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/neural_linker.rs::planes_analytically_disjoint_on_hypercube",
        },
        {
            "id": "T68",
            "priority_area": 26,
            "module": "NeruneVerify.NeuralLinker",
            "declaration": "NeruneVerify.spherical_triggers_disjoint_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], d, u1, u2, z in unit ball, τ ≥ 0",
            "statement_summary": "O(d) spherical Cauchy-Schwarz certificate 2 + 2*(u1·u2) ≤ (2τ)^2 guarantees two Transformer dead-lane triggers never simultaneously fire for ANY unit-ball vector z (including all Pre-Norm LN(h)/√d even with ε > 0)",
            "axioms": axioms.get("NeruneVerify.spherical_triggers_disjoint_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/neural_linker_experiments.rs::spherical_max_safe_cosine",
        },
        {
            "id": "T69",
            "priority_area": 26,
            "module": "NeruneVerify.NeuralLinker",
            "declaration": "NeruneVerify.serial_pipeline_layer_composition_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], inD, outD, lay, lay', x, x', dPrev, dNext",
            "statement_summary": "Column-isolated cross-layer Export/Import serial linking preserves every base downstream neuron identically (zero cross-talk) while injecting exact nested composition s*ReLU(w*ReLU(pPre)+b)",
            "axioms": axioms.get("NeruneVerify.serial_pipeline_layer_composition_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/neural_linker_experiments.rs::PipelineLinker",
        },
        {
            "id": "T70",
            "priority_area": 27,
            "module": "NeruneVerify.NeuralLinker",
            "declaration": "NeruneVerify.bos_sink_latch_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], n, d, m, simplex w, V (V 0 = 0), Wo, eps ≥ 0, M ≥ 0",
            "statement_summary": "BOS-Sink Persistent Bus Latch head (V[0]=0) yields exact zero residual write at w[0]=1, exact (eps*M)*‖Wo[r]‖_1 perturbation bound at w[0] ≥ 1-eps, and exact persistent V[p]@Wo^T broadcast at w[p]=1",
            "axioms": axioms.get("NeruneVerify.bos_sink_latch_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/nerune_bundle_cli.py::_install_nabi_bus_latch_head",
        },
        {
            "id": "T71",
            "priority_area": 27,
            "module": "NeruneVerify.NeuralLinker",
            "declaration": "NeruneVerify.sr_latch_turn_reset_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], t, d, m, sNoise < sBos < sSet < sReset, V[0]=0, V[u]=0",
            "statement_summary": "Multi-Turn NABI SR-Latch strict logit hierarchy (sReset > sSet > sBos > sNoise) proves unique maximizer dominance and exact semantics across Idle (0), Turn-1 Latched (V[p]@Wo^T), and Turn-2 Reset (0)",
            "axioms": axioms.get("NeruneVerify.sr_latch_turn_reset_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/nerune_bundle_cli.py::_install_nabi_sr_latch_pair",
        },
        {
            "id": "T72",
            "priority_area": 27,
            "module": "NeruneVerify.NeuralLinker",
            "declaration": "NeruneVerify.recency_clock_sr_latch_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], 0 < 1, p1 > 0, 0 < a_p1 < a_u2 < a_p2 < a_u3, V[0]=V[u2]=V[u3]=0",
            "statement_summary": "Uniform Causal BOS-Clock 1-p1/(i+1) is universally strictly monotone and yields exact 5-phase Recency-Aware Multi-Turn SR-Latch semantics: Idle (0) -> Turn-1 Skill A -> Turn-2 Reset (0) -> Turn-2 Skill B Re-Latch -> Turn-3 Reset (0)",
            "axioms": axioms.get("NeruneVerify.recency_clock_sr_latch_sound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/nerune_bundle_cli.py::_install_nabi_recency_sr_latch",
        },
        {
            "id": "T73",
            "priority_area": 28,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.two_stage_diagonal_disturbance_bound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], 0 <= sigma_i <= eps_sigma, 0 <= g_i <= eps_g",
            "statement_summary": "Two-stage constrained truncation upper-bounds diagonal disturbance sum(sigma_i * g_i) <= sum(eps_sigma * eps_g)",
            "axioms": axioms.get("NeruneVerify.two_stage_diagonal_disturbance_bound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/theory_pillar1_2_audit.py",
        },
        {
            "id": "T74",
            "priority_area": 28,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.homogeneous_gate_nonpos_scale_invariant",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], w·x <= 0, kappa >= 0",
            "statement_summary": "Bias-free homogeneous gate preserves non-positivity under arbitrary positive norm scaling kappa >= 0",
            "axioms": axioms.get("NeruneVerify.homogeneous_gate_nonpos_scale_invariant"),
            "mapped_nerune_code": "experiments/model_semantic_ir/theory_pillar1_2_audit.py",
        },
        {
            "id": "T75",
            "priority_area": 28,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.rmsnorm_jacobian_radial_null",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], eps=0 RMSNorm radial tangent",
            "statement_summary": "Zero-epsilon RMSNorm Jacobian annihilates radial perturbations Delta h = h identically",
            "axioms": axioms.get("NeruneVerify.rmsnorm_jacobian_radial_null"),
            "mapped_nerune_code": "experiments/model_semantic_ir/theory_pillar1_2_audit.py",
        },
        {
            "id": "T76",
            "priority_area": 28,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.bus_latch_zero_rail_sink_bound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], zero-rail sink mass p_sink in [0, 1]",
            "statement_summary": "Zero-rail BOS attention sink suppresses off-trigger bus leakage by factor (1 - p_sink)",
            "axioms": axioms.get("NeruneVerify.bus_latch_zero_rail_sink_bound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/theory_pillar3c_zero_rail_sink.py",
        },
        {
            "id": "T77",
            "priority_area": 29,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.self_cancelling_decoy_zero_residual_delta",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], symmetric (+w_out, -w_out) decoy pair",
            "statement_summary": "Self-cancelling decoy pair produces identically zero residual delta for any activation magnitude (H2)",
            "axioms": axioms.get("NeruneVerify.self_cancelling_decoy_zero_residual_delta"),
            "mapped_nerune_code": "experiments/model_semantic_ir/semantics_h2_h3_blind_invariance.py",
        },
        {
            "id": "T78",
            "priority_area": 29,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.logit_shift_gauge_preserves_margin",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], constant common-mode shift c",
            "statement_summary": "Common-mode logit shift preserves all pairwise logit margins identically (H3)",
            "axioms": axioms.get("NeruneVerify.logit_shift_gauge_preserves_margin"),
            "mapped_nerune_code": "experiments/model_semantic_ir/semantics_h2_h3_blind_invariance.py",
        },
        {
            "id": "T79",
            "priority_area": 29,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.approx_s2_residual_monotonicity",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], iia_strict <= iia_weak",
            "statement_summary": "Stricter IIA metric entails monotonically larger unexplained residual rho (H6)",
            "axioms": axioms.get("NeruneVerify.approx_s2_residual_monotonicity"),
            "mapped_nerune_code": "experiments/model_semantic_ir/common_semantic_ir.py",
        },
        {
            "id": "T80",
            "priority_area": 29,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.approx_s2_residual_additive_bound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], compositional residual rho1, rho2",
            "statement_summary": "Additive residual bound for composed approximate S2 abstractions (H6/H7)",
            "axioms": axioms.get("NeruneVerify.approx_s2_residual_additive_bound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/semantics_stepB_wall3_compositionality.py",
        },
        {
            "id": "T81",
            "priority_area": 30,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.orthogonal_rank1_interventions_commute",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], u1·u2 = 0",
            "statement_summary": "Orthogonal rank-1 interchange interventions commute identically on every coordinate (H7)",
            "axioms": axioms.get("NeruneVerify.orthogonal_rank1_interventions_commute"),
            "mapped_nerune_code": "experiments/model_semantic_ir/semantics_stepB_wall3_compositionality.py",
        },
        {
            "id": "T82",
            "priority_area": 31,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.two_hop_bridge_substitution_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ X Z Y, f : X -> Z, g : Z -> Y, z_b = f x_b",
            "statement_summary": "Exact intermediate bridge substitution soundness for serial 2-hop composition g(f(x)) (H8)",
            "axioms": axioms.get("NeruneVerify.two_hop_bridge_substitution_exact"),
            "mapped_nerune_code": "experiments/model_semantic_ir/semantics_h8_multihop_composition.py",
        },
        {
            "id": "T83",
            "priority_area": 31,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.unseen_entity_orthogonal_subspace_zero_patch",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], U orthogonal to delta",
            "statement_summary": "Unseen entity orthogonal to training bridge span yields identically zero low-rank projection patch (H8 1C)",
            "axioms": axioms.get("NeruneVerify.unseen_entity_orthogonal_subspace_zero_patch"),
            "mapped_nerune_code": "experiments/model_semantic_ir/semantics_h8_multihop_composition.py",
        },
        {
            "id": "T84",
            "priority_area": 32,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.rayleigh_causal_vs_nuisance_cross_bound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], 0 <= c2, 0 <= eps <= c1",
            "statement_summary": "Regularized causal-vs-nuisance Rayleigh separation elevates primary switch above higher-variance co-variates (H9)",
            "axioms": axioms.get("NeruneVerify.rayleigh_causal_vs_nuisance_cross_bound"),
            "mapped_nerune_code": "experiments/model_semantic_ir/semantics_h9_blind_discovery.py",
        },
        {
            "id": "T85",
            "priority_area": 33,
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.novel_compositional_flip_witness",
            "regime": "universal_mathematical_proof",
            "domain": "∀ Z Y, g1 g2 : Z -> Y, z1 z2 : Z",
            "statement_summary": "Novel compositional flip g1(z2) != g1(z1) and g1(z2) != g2(z2) proves both z1 != z2 and g1 != g2 (H10)",
            "axioms": axioms.get("NeruneVerify.novel_compositional_flip_witness"),
            "mapped_nerune_code": "experiments/model_semantic_ir/semantics_h10_blind_multihop_bridge.py",
        },
        {
            "id": "T86",
            "priority_area": 34,
            "module": "NeruneVerify.BidirectionalDiffVerify",
            "declaration": "NeruneVerify.arbitrary_depth_skip_passthrough_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], k : Nat, z u : F",
            "statement_summary": "Inductive k-layer ReLU pass-through ReLU^k(ReLU(z)) = ReLU(z) and arbitrary-depth skip-pair identity ReLU^k(ReLU(u)) - ReLU^k(ReLU(-u)) = u",
            "axioms": axioms.get("NeruneVerify.arbitrary_depth_skip_passthrough_exact"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/deep_model.rs::compile_arbitrary_depth_hir_to_deep_mlp",
        },
        {
            "id": "T87",
            "priority_area": 34,
            "module": "NeruneVerify.BidirectionalDiffVerify",
            "declaration": "NeruneVerify.diff_ibp_relu_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], za zb dl du : F with dl <= za - zb <= du",
            "statement_summary": "Universal soundness of coupled Differential IBP for ReLU (ReluDiff, ICSE 2020): general 4-case bound, exact dead-pair zero, and exact active-pair linearity",
            "axioms": axioms.get("NeruneVerify.diff_ibp_relu_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/diff_verify.rs::diff_relu_interval",
        },
        {
            "id": "T88",
            "priority_area": 34,
            "module": "NeruneVerify.BidirectionalDiffVerify",
            "declaration": "NeruneVerify.sism_scaled_relu_residual_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], s >= 0, z_ref r : F",
            "statement_summary": "Universal soundness of Scale-Invariant Symbol Matching (SISM): |ReLU(s*z_ref + r) - s*ReLU(z_ref)| <= |r| for all s >= 0",
            "axioms": axioms.get("NeruneVerify.sism_scaled_relu_residual_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/diff_verify.rs::verify_diff_zonotope_box",
        },
        {
            "id": "T89",
            "priority_area": 34,
            "module": "NeruneVerify.BidirectionalDiffVerify",
            "declaration": "NeruneVerify.margin_certified_top1_equivalence",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], m, fA fB : Fin m -> F, cStar, eps, gap > 0",
            "statement_summary": "VeryDiff (TACAS 2025) Margin-Certified Top-1 Equivalence: |fA - fB| <= eps and margin >= 2*eps + gap imply strict argmax preservation",
            "axioms": axioms.get("NeruneVerify.margin_certified_top1_equivalence"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/diff_verify.rs::verify_top1_equivalence_margin",
        },
        {
            "id": "T90",
            "priority_area": 34,
            "module": "NeruneVerify.BidirectionalDiffVerify",
            "declaration": "NeruneVerify.tropical_max_affine_relu_decomp",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], a b : F",
            "statement_summary": "Exact Tropical/CPWL identities max(a,b) = b + ReLU(a-b) and min(a,b) = a - ReLU(a-b) (Zhang et al. 2018; Brandenburg et al. 2024)",
            "axioms": axioms.get("NeruneVerify.tropical_max_affine_relu_decomp"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/deep_model.rs",
        },
        {
            "id": "T91",
            "priority_area": 34,
            "module": "NeruneVerify.BidirectionalDiffVerify",
            "declaration": "NeruneVerify.alphaedit_nullspace_exact_preservation",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], d T, w, dW with dW_t · k = 0",
            "statement_summary": "AlphaEdit (ICLR 2025) sequential null-space preservation: any finite sequence of null-space updates preserves (w + sum dW_t) · k = w · k identically",
            "axioms": axioms.get("NeruneVerify.alphaedit_nullspace_exact_preservation"),
            "mapped_nerune_code": "experiments/model_semantic_ir/run_research_bidir_audit.py::run_r3_alphaedit_vs_nerune",
        },
        {
            "id": "T92",
            "priority_area": 35,
            "module": "NeruneVerify.SmoothDiffVerify",
            "declaration": "NeruneVerify.mvt_coupled_smooth_diff_ibp_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], phi, za zb s s_l s_u d_l d_u with MVT witness",
            "statement_summary": "Universal soundness of MVT-based Coupled Smooth Differential IBP via 4-corner closed-interval multiplication [s_l, s_u] * [d_l, d_u] for non-monotone smooth activations",
            "axioms": axioms.get("NeruneVerify.mvt_coupled_smooth_diff_ibp_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/smooth_diff_verify.rs::coupled_smooth_act_diff_interval",
        },
        {
            "id": "T93",
            "priority_area": 35,
            "module": "NeruneVerify.SmoothDiffVerify",
            "declaration": "NeruneVerify.mvt_centered_linear_diff_zonotope_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], phi, za zb s lam_mid half_w >= 0, d_max",
            "statement_summary": "Universal soundness of Centered-Slope Second-Order Smooth Differential Zonotope: |(phi(zb)-phi(za)) - lam_mid*(zb-za)| <= half_w * d_max",
            "axioms": axioms.get("NeruneVerify.mvt_centered_linear_diff_zonotope_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/smooth_diff_verify.rs::eval_centered_smooth_diff_zonotope_box",
        },
        {
            "id": "T94",
            "priority_area": 35,
            "module": "NeruneVerify.SmoothDiffVerify",
            "declaration": "NeruneVerify.readonly_swiglu_overlay_exact_cancellation_and_bound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], y_base w_d a u in [a_l,a_u] x [u_l,u_u]",
            "statement_summary": "Read-Only SwiGLU Residual Overlay exact base FFN cancellation (y_overlay - y_base = w_d*(a*u)) and sound bilinear product interval enclosure",
            "axioms": axioms.get("NeruneVerify.readonly_swiglu_overlay_exact_cancellation_and_bound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/smooth_diff_verify.rs::verify_readonly_swiglu_overlay_box",
        },
        {
            "id": "T95",
            "priority_area": 35,
            "module": "NeruneVerify.SmoothDiffVerify",
            "declaration": "NeruneVerify.homogeneous_swiglu_norm_spike_tail_contraction",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], d, w x, tau >= 0, kappa >= 1",
            "statement_summary": "Bias-free homogeneous SwiGLU gate satisfies w·(kappa*x) <= -(kappa*tau) <= -tau <= 0 under arbitrary norm spikes kappa >= 1",
            "axioms": axioms.get("NeruneVerify.homogeneous_swiglu_norm_spike_tail_contraction"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/smooth_diff_verify.rs::audit_swiglu_norm_spike_invariance",
        },
        {
            "id": "T96",
            "priority_area": 36,
            "module": "NeruneVerify.LoopedTransformer",
            "declaration": "NeruneVerify.looped_perturbation_geometric_bound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], d : Nat -> F, L >= 0, delta, r : Nat",
            "statement_summary": "Arbitrary-depth looped perturbation geometric bound: d r <= L^r * d 0 + delta * geomSum L r",
            "axioms": axioms.get("NeruneVerify.looped_perturbation_geometric_bound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/looped_transformer.rs::verify_looped_differential_box",
        },
        {
            "id": "T97",
            "priority_area": 36,
            "module": "NeruneVerify.LoopedTransformer",
            "declaration": "NeruneVerify.looped_contraction_uniform_bound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], 0 <= L <= 1, delta >= 0, d 0 = 0, r : Nat",
            "statement_summary": "Banach contraction uniform all-depth stability bound: (1 - L) * d r <= delta simultaneously for ALL r : Nat",
            "axioms": axioms.get("NeruneVerify.looped_contraction_uniform_bound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/looped_transformer.rs::verify_looped_differential_box",
        },
        {
            "id": "T98",
            "priority_area": 36,
            "module": "NeruneVerify.LoopedTransformer",
            "declaration": "NeruneVerify.looped_residual_step_lipschitz_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], f, alpha >= 0, K, h1 h2",
            "statement_summary": "Residual looped block T(h) = h + alpha * f(h) satisfies |T(h1) - T(h2)| <= (1 + alpha*K) * |h1 - h2|",
            "axioms": axioms.get("NeruneVerify.looped_residual_step_lipschitz_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/looped_transformer.rs::verify_looped_differential_box",
        },
        {
            "id": "T99",
            "priority_area": 36,
            "module": "NeruneVerify.LoopedTransformer",
            "declaration": "NeruneVerify.looped_exit_gate_error_bound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], h, T (L-contractive), eta >= 0, t k : Nat",
            "statement_summary": "Ouro / LoopFormer dynamic exit-gate certificate: |h(t+1) - h(t)| <= eta implies (1 - L) * |h(t+k) - h(t)| <= eta for ALL future loops k",
            "axioms": axioms.get("NeruneVerify.looped_exit_gate_error_bound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/looped_transformer.rs::LoopedModel::forward_with_exit_gate",
        },
        {
            "id": "T100",
            "priority_area": 36,
            "module": "NeruneVerify.LoopedTransformer",
            "declaration": "NeruneVerify.looped_input_injection_exact_preservation",
            "regime": "universal_mathematical_proof",
            "domain": "∀ S X, stepA stepB, x_inj, hA hB, r : Nat",
            "statement_summary": "Huginn-style prelude-recur-coda weight-tied induction: step agreement along trajectory implies hA r = hB r for ALL r : Nat",
            "axioms": axioms.get("NeruneVerify.looped_input_injection_exact_preservation"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/looped_transformer.rs::LoopedModel::forward_vec",
        },
        {
            "id": "T101",
            "priority_area": 37,
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.clipped_relu_exact_depth_collapse",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], a >= 0, z : F",
            "statement_summary": "Exact clipped-ReLU depth collapse: ReLU(a - ReLU(z)) = (a - ReLU(z)) + ReLU(z - a) for all a >= 0",
            "axioms": axioms.get("NeruneVerify.clipped_relu_exact_depth_collapse"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/ir_simplify.rs::try_collapse_depth2_to_depth1",
        },
        {
            "id": "T102",
            "priority_area": 37,
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.shifted_relu_exact_depth_collapse",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], b <= 0, z : F",
            "statement_summary": "Exact shifted-ReLU depth collapse: ReLU(b + ReLU(z)) = ReLU(z + b) for all b <= 0",
            "axioms": axioms.get("NeruneVerify.shifted_relu_exact_depth_collapse"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/ir_simplify.rs::try_collapse_depth2_to_depth1",
        },
        {
            "id": "T103",
            "priority_area": 37,
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.hat_ridge_exact_depth_collapse",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], a >= 0, z : F",
            "statement_summary": "Exact symmetric ridge/hat depth collapse: ReLU(a - ReLU(z) - ReLU(-z)) = ReLU(z + a) - 2*ReLU(z) + ReLU(z - a)",
            "axioms": axioms.get("NeruneVerify.hat_ridge_exact_depth_collapse"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/ir_simplify.rs::try_collapse_depth2_to_depth1",
        },
        {
            "id": "T104",
            "priority_area": 37,
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.hemisphere_flip_relu_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], z : F",
            "statement_summary": "Exact hemisphere orientation alignment: ReLU(z) = ReLU(-z) + z",
            "axioms": axioms.get("NeruneVerify.hemisphere_flip_relu_exact"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/ir_simplify.rs::canonicalize_depth1",
        },
        {
            "id": "T105",
            "priority_area": 37,
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.collinear_bundle_merge_and_cancel_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], s1 >= 0, s2 >= 0, w1 w2 z : F",
            "statement_summary": "Collinear ReLU bundle merge and exact zero-sum knot cancellation",
            "axioms": axioms.get("NeruneVerify.collinear_bundle_merge_and_cancel_exact"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/ir_simplify.rs::canonicalize_depth1",
        },
        {
            "id": "T106",
            "priority_area": 37,
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.rewrite_and_certify_triangle_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], fSimp fOrig fSpec eps1 eps2 : F",
            "statement_summary": "Triangle composition for Rewrite-and-Certify: |fSimp - fOrig| <= eps1 and |fOrig - fSpec| <= eps2 implies |fSimp - fSpec| <= eps1 + eps2",
            "axioms": axioms.get("NeruneVerify.rewrite_and_certify_triangle_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/ir_simplify.rs::simplify_deep_mlp_certified",
        },
        {
            "id": "T107",
            "priority_area": 38,
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.parameterized_zero_offset_slot_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], a b u : F",
            "statement_summary": "Two-tier ParameterizedCanonical form ReLU(0 + 1*u) preserves exact equivalence with EvaluationCanonical ReLU(u) and T104 hemisphere-flipped pairs",
            "axioms": axioms.get("NeruneVerify.parameterized_zero_offset_slot_exact"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/ir_simplify.rs::simplify_deep_mlp_certified_with_options",
        },
        {
            "id": "T108",
            "priority_area": 38,
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.two_tier_eval_param_roundtrip_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], fParamEdit fEval fSpec eps1 eps2 : F",
            "statement_summary": "Two-tier ParameterizedCanonical edit followed by EvaluationCanonical collapse + SISM verification preserves end-to-end triangle bound eps1 + eps2",
            "axioms": axioms.get("NeruneVerify.two_tier_eval_param_roundtrip_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/ir_simplify.rs::simplify_deep_mlp_certified_with_options",
        },
        {
            "id": "T109",
            "priority_area": 39,
            "module": "NeruneVerify.Cycle3Theory",
            "declaration": "NeruneVerify.hi_sism_antiparallel_relu_residual_sound",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], s >= 0, z_ref r : F",
            "statement_summary": "Hemisphere-Invariant SISM (HI-SISM) anti-parallel ReLU matching soundness: |ReLU(-(s*z_ref) + r) - s*(ReLU(z_ref) - z_ref)| <= |r|",
            "axioms": axioms.get("NeruneVerify.hi_sism_antiparallel_relu_residual_sound"),
            "mapped_nerune_code": "experiments/bidirectional_compiler/src/diff_verify.rs::zonotope_relu_elem_sism",
        },
        {
            "id": "T110",
            "priority_area": 39,
            "module": "NeruneVerify.Cycle3Theory",
            "declaration": "NeruneVerify.varpro_active_set_affine_elimination_exact",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], k, phi w wStar : Fin k -> F, b bStar : F",
            "statement_summary": "Variable-Projection (VarPro) active-set exact linearity of outer weights and bias for closed-form linear least-squares elimination",
            "axioms": axioms.get("NeruneVerify.varpro_active_set_affine_elimination_exact"),
            "mapped_nerune_code": "experiments/model_semantic_ir/run_cycle3_structural_cegis.py::fit_cerune_constants_varpro_structural",
        },
        {
            "id": "T111",
            "priority_area": 39,
            "module": "NeruneVerify.Cycle3Theory",
            "declaration": "NeruneVerify.multibranch_swiglu_negative_cone_margin_contraction",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], d <= -m, |dev| <= (1-eta)*m, s >= 1",
            "statement_summary": "Multi-branch SwiGLU negative-cone safety margin and radial norm-spike contraction (s*(d+dev) <= d+dev <= -eta*m <= 0), plus Two-Layer Zero-Rail multiplicative annihilation (g*0 = 0)",
            "axioms": axioms.get("NeruneVerify.multibranch_swiglu_negative_cone_margin_contraction"),
            "mapped_nerune_code": "experiments/model_semantic_ir/run_cycle3_zerorail_and_3var_s2.py",
        },
        {
            "id": "T112",
            "priority_area": 39,
            "module": "NeruneVerify.Cycle3Theory",
            "declaration": "NeruneVerify.sequential_orthogonal_deflation_preserves_remaining_factors",
            "regime": "universal_mathematical_proof",
            "domain": "∀ [LinearOrderedField F], d, orthogonal unit vectors u1 u2, r orthogonal to u1 u2",
            "statement_summary": "Sequential orthogonal deflation h_orth = h - (u1·h)*u1 strictly annihilates u1 (u1·h_orth = 0) while identically preserving remaining factor coordinates (u2·h_orth = c2)",
            "axioms": axioms.get("NeruneVerify.sequential_orthogonal_deflation_preserves_remaining_factors"),
            "mapped_nerune_code": "experiments/model_semantic_ir/run_cycle3_zerorail_and_3var_s2.py",
        },
    ]

    lean_counterexamples = [
        {
            "id": "CE1",
            "module": "NeruneVerify.Counterexamples",
            "declaration": "NeruneVerify.ood_dead_wakeup_counterexample",
            "axioms": axioms.get("NeruneVerify.ood_dead_wakeup_counterexample"),
            "summary": "Unit certified MathematicallyDead on ID [-1,1]^2 wakes up with positive output on OOD [-2,2]^2",
        },
        {
            "id": "CE2",
            "module": "NeruneVerify.Counterexamples",
            "declaration": "NeruneVerify.non_isolated_chain_leakage_counterexample",
            "axioms": axioms.get("NeruneVerify.non_isolated_chain_leakage_counterexample"),
            "summary": "Non-zero outgoing weight column from patched dead unit leaks into downstream active neuron",
        },
        {
            "id": "CE4",
            "module": "NeruneVerify.TransformerCircuits",
            "declaration": "NeruneVerify.layernorm_eps_breaks_scale_invariance_counterexample",
            "axioms": axioms.get("NeruneVerify.layernorm_eps_breaks_scale_invariance_counterexample"),
            "summary": "Positive LayerNorm eps > 0 breaks positive scale invariance (1/2 != 4/5)",
        },
        {
            "id": "CE5",
            "module": "NeruneVerify.TransformerCircuits",
            "declaration": "NeruneVerify.layernorm_cross_coordinate_coupling_counterexample",
            "axioms": axioms.get("NeruneVerify.layernorm_cross_coordinate_coupling_counterexample"),
            "summary": "Editing coordinate 0 alone shifts untouched coordinate 1 via LayerNorm mean coupling (+1 -> -1)",
        },
        {
            "id": "CE6",
            "module": "NeruneVerify.TransformerCircuits",
            "declaration": "NeruneVerify.unmasked_future_token_leakage_counterexample",
            "axioms": axioms.get("NeruneVerify.unmasked_future_token_leakage_counterexample"),
            "summary": "Unmasked upper-triangular weight W[0,1]=1 leaks future token V[1] edit into past output y[0]",
        },
        {
            "id": "CE7",
            "module": "NeruneVerify.VAELatent",
            "declaration": "NeruneVerify.anisotropic_diagonal_sigma_breaks_orthogonal_symmetry",
            "axioms": axioms.get("NeruneVerify.anisotropic_diagonal_sigma_breaks_orthogonal_symmetry"),
            "summary": "Anisotropic diagonal sigma=[1,2] breaks 45-deg orthogonal rotation symmetry (-1 != -2)",
        },
        {
            "id": "CE8",
            "module": "NeruneVerify.GANGame",
            "declaration": "NeruneVerify.dirac_gan_divergence_counterexample",
            "axioms": axioms.get("NeruneVerify.dirac_gan_divergence_counterexample"),
            "summary": "Dirac-GAN simultaneous GDA strictly expands squared radius (1 -> 2) at theta=1, psi=0, eta=1",
        },
        {
            "id": "CE9",
            "module": "NeruneVerify.DiffusionDDIM",
            "declaration": "NeruneVerify.ddim_high_noise_error_amplification_counterexample",
            "axioms": axioms.get("NeruneVerify.ddim_high_noise_error_amplification_counterexample"),
            "summary": "High-noise DDIM (sigma_t/s_t = 100) amplifies unit noise prediction error by 100x > 10",
        },
        {
            "id": "CE10",
            "module": "NeruneVerify.CausalLMContract",
            "declaration": "NeruneVerify.final_layernorm_cross_vocab_coupling_counterexample",
            "axioms": axioms.get("NeruneVerify.final_layernorm_cross_vocab_coupling_counterexample"),
            "summary": "Final LayerNorm before identity LM head leaks coordinate-0 edit into untouched vocab coordinate 1 (+1 -> -1)",
        },
        {
            "id": "CE11",
            "module": "NeruneVerify.MultiLayerCausal",
            "declaration": "NeruneVerify.intermediate_layer_edit_propagates_to_future_via_attention",
            "axioms": axioms.get("NeruneVerify.intermediate_layer_edit_propagates_to_future_via_attention"),
            "summary": "Intermediate Layer-0 edit localized to pos 0 propagates via Layer-1 causal attention to untouched pos 1 (0 != 1)",
        },
        {
            "id": "CE12",
            "module": "NeruneVerify.CausalAbstraction",
            "declaration": "NeruneVerify.unaligned_abstraction_interchange_failure_counterexample",
            "axioms": axioms.get("NeruneVerify.unaligned_abstraction_interchange_failure_counterexample"),
            "summary": "Behavioral mimicry without alignment commutation fails counterfactual interchange intervention (false != true)",
        },
        {
            "id": "CE3",
            "module": "NeruneVerify.Counterexamples",
            "declaration": "NeruneVerify.naive_zero_margin_roundoff_counterexample",
            "axioms": axioms.get("NeruneVerify.naive_zero_margin_roundoff_counterexample"),
            "summary": "Zero-margin dead cert (l1 + b = 0) fails under positive finite-precision roundoff error",
        },
        {
            "id": "CE13",
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.unconstrained_geom_mean_outlier_counterexample",
            "axioms": axioms.get("NeruneVerify.unconstrained_geom_mean_outlier_counterexample"),
            "summary": "Unconstrained Riemannian geometric mean ranks high-activation outlier below safe direction (Pillar 1)",
        },
        {
            "id": "CE14",
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.additive_bias_norm_spike_counterexample",
            "axioms": axioms.get("NeruneVerify.additive_bias_norm_spike_counterexample"),
            "summary": "3x BOS norm spike triggers additive-bias gate even when cosine < threshold (Pillar 2)",
        },
        {
            "id": "CE15",
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.bus_latch_linear_value_leak_exact",
            "axioms": axioms.get("NeruneVerify.bus_latch_linear_value_leak_exact"),
            "summary": "Linear-value Softmax bus latch leaks background noise proportionally to s_off / s_on without zero-rail sink (Pillar 3)",
        },
        {
            "id": "CE16",
            "module": "NeruneVerify.FoundationalBounds",
            "declaration": "NeruneVerify.oblique_rank1_interventions_noncommute_counterexample",
            "axioms": axioms.get("NeruneVerify.oblique_rank1_interventions_noncommute_counterexample"),
            "summary": "Oblique rank-1 interchange interventions fail to commute (H7)",
        },
        {
            "id": "CE17",
            "module": "NeruneVerify.BidirectionalDiffVerify",
            "declaration": "NeruneVerify.naive_independent_ibp_wrapping_counterexample",
            "axioms": axioms.get("NeruneVerify.naive_independent_ibp_wrapping_counterexample"),
            "summary": "Naive independent IBP over-approximates identical ReLU(x) vs ReLU(x) on [-1,1] to nonzero bound 1 != 0, whereas coupled Diff-IBP gives 0",
        },
        {
            "id": "CE18",
            "module": "NeruneVerify.BidirectionalDiffVerify",
            "declaration": "NeruneVerify.deep_relu_hidden_symmetry_counterexample",
            "axioms": axioms.get("NeruneVerify.deep_relu_hidden_symmetry_counterexample"),
            "summary": "Universal continuous witness over any nontrivial LinearOrderedField of two 2-hidden-layer ReLU networks equal everywhere (x + 1) yet not Layer-0 permutation/scale equivalent (OPEN-5, Grigsby et al. 2023)",
        },
        {
            "id": "CE19",
            "module": "NeruneVerify.BidirectionalDiffVerify",
            "declaration": "NeruneVerify.nullspace_ood_leakage_counterexample",
            "axioms": axioms.get("NeruneVerify.nullspace_ood_leakage_counterexample"),
            "summary": "AlphaEdit null-space update strictly preserving K0 = {e0} leaks strictly nonzero error (1 != 0) on unseen orthogonal OOD key e1",
        },
        {
            "id": "CE20",
            "module": "NeruneVerify.SmoothDiffVerify",
            "declaration": "NeruneVerify.relu_unit_slope_unsound_for_smooth_activations_counterexample",
            "axioms": axioms.get("NeruneVerify.relu_unit_slope_unsound_for_smooth_activations_counterexample"),
            "summary": "ReLU [0, 1] unit-slope assumption underestimates tanh-GELU (4504 > 4000) and SiLU (4397 > 4000) increments on dz = 0.4, while MVT derivative bounds soundly enclose both",
        },
        {
            "id": "CE21",
            "module": "NeruneVerify.LoopedTransformer",
            "declaration": "NeruneVerify.looped_unscaled_residual_exponential_blowup_counterexample",
            "axioms": axioms.get("NeruneVerify.looped_unscaled_residual_exponential_blowup_counterexample"),
            "summary": "Unscaled residual loop alpha=1 explodes exponentially (2^4 = 16) while DeepLoop scaling alpha=1/4 remains bounded (625/256 < 3)",
        },
        {
            "id": "CE22",
            "module": "NeruneVerify.LoopedTransformer",
            "declaration": "NeruneVerify.iwsp_finite_grid_overfit_continuous_refutation_counterexample",
            "axioms": axioms.get("NeruneVerify.iwsp_finite_grid_overfit_continuous_refutation_counterexample"),
            "summary": "iWSP candidate matching spec 100% on finite grid {-1, 0, 1} strictly violates continuous spec at interior point x = 1/2 (1 != 0)",
        },
        {
            "id": "CE23",
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.cancelled_knot_bloat_and_zonotope_overapprox_counterexample",
            "axioms": axioms.get("NeruneVerify.cancelled_knot_bloat_and_zonotope_overapprox_counterexample"),
            "summary": "Cancelled-knot depth-2 bloat equals 0 globally, breaks under 1st-order branch perturbation (2 != 0), and causes naive interval over-approximation (4 > 0)",
        },
        {
            "id": "CE24",
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.cross_norm_s1_additive_transfer_vs_s2_homogeneous_counterexample",
            "axioms": axioms.get("NeruneVerify.cross_norm_s1_additive_transfer_vs_s2_homogeneous_counterexample"),
            "summary": "Cross-normalization S1 additive-bias transfer stays quiet at LayerNorm scale k=1 yet misfires (1 != 0) under 3x RMSNorm BOS spike, whereas S2 homogeneous gate stays 0",
        },
        {
            "id": "CE25",
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.elastic_depth_loop_aliasing_divergence_counterexample",
            "axioms": axioms.get("NeruneVerify.elastic_depth_loop_aliasing_divergence_counterexample"),
            "summary": "Non-contractive weight-tied looped pair agrees identically for r=0..4 (1,2,4,8,16) yet diverges at r=5 (32 != 48) and r=6 (64 != 176, diff=112)",
        },
        {
            "id": "CE26",
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.cegis_local_patch_complexity_inflation_counterexample",
            "axioms": axioms.get("NeruneVerify.cegis_local_patch_complexity_inflation_counterexample"),
            "summary": "Local counterexample patching reduces error at x=2 (2 -> 1) while creating new peak (-1 != 0) at x=1 and inflating unit count (1 -> 2) instead of simplifying to 0",
        },
        {
            "id": "CE27",
            "module": "NeruneVerify.SemanticSimplify",
            "declaration": "NeruneVerify.zero_offset_elision_freezes_knot_counterexample",
            "axioms": axioms.get("NeruneVerify.zero_offset_elision_freezes_knot_counterexample"),
            "summary": "Universal lower bound over any LinearOrderedField: eliding explicit offset t=0 freezes knot at 0 so 1 <= 2*|g_a(1)-f*(1)| + |g_a(2)-f*(2)| (minimax error >= 1/3 > 0) against ReLU(x-1), whereas preserving offset slot recovers exact 0 error",
        },
        {
            "id": "CE28",
            "module": "NeruneVerify.Cycle3Theory",
            "declaration": "NeruneVerify.multibranch_cone_widening_ood_spillover_counterexample",
            "axioms": axioms.get("NeruneVerify.multibranch_cone_widening_ood_spillover_counterexample"),
            "summary": "Multi-branch SwiGLU cone-widening OOD spillover: narrow domain gate ReLU(-2)=0 is silent, single-layer widened ReLU(-2+3)=1 misfires, whereas Two-Layer Zero-Rail ReLU(1)*ReLU(-2)=0 stays exact zero",
        },
        {
            "id": "CE29",
            "module": "NeruneVerify.Cycle3Theory",
            "declaration": "NeruneVerify.nuisance_variance_dominates_blind_deflation_pc1_counterexample",
            "axioms": axioms.get("NeruneVerify.nuisance_variance_dominates_blind_deflation_pc1_counterexample"),
            "summary": "Template-syntax nuisance with variance 9 > 1 dominates blind deflated PC1, yielding 2/4 = 50% (chance) alignment with true V2 (explaining GPT-2 L8 END vs Qwen2.5 L13 RARE_DUP_2)",
        },
    ]

    torchlean_audit = {
        "sources_inspected": [
            "https://github.com/lean-dojo/TorchLean",
            "https://github.com/lean-dojo/FloatLib",
            "https://arxiv.org/abs/2602.22631",
            "https://lean-dojo.github.io/TorchLean/",
        ],
        "license": {
            "TorchLean": "MIT",
            "FloatLib": "MIT",
            "Nerune": "MIT OR Apache-2.0",
            "compatible": True,
        },
        "toolchain_and_dependencies": {
            "TorchLean_lean_toolchain": "leanprover/lean4:v4.36.0",
            "Nerune_formal_lean_toolchain": "leanprover/lean4:v4.36.0",
            "Cerune_existing_lean_toolchain": "leanprover/lean4:v4.34.1",
            "TorchLean_heavy_deps": [
                "mathlib4 @ v4.36.0",
                "FloatLib @ v4.1.0",
                "doc-gen4 @ v4.36.0",
                "C CPU kernels (torchlean_tensor_cpu)",
                "optional LibTorch/CUDA FFI",
            ],
            "separation_decision": (
                "Keep Nerune's fast, zero-dependency Lean 4.36.0 algebraic core in "
                "experiments/formal_verification/ completely decoupled from Cerune's "
                "experiments/lean/ (v4.34.1) and Quantelia. Bridge TorchLean/FloatLib "
                "selectively in a dedicated opt-in adapter for Mathlib transcendental "
                "and IEEE-754 binary64 (FloatLib Binary 11 52) certificates."
            ),
        },
        "conversion_boundary_risks": [
            {
                "boundary": "Floating-point precision (f64 vs f32)",
                "nerune_semantics": "IEEE-754 binary64 (f64) throughout Quantelia, Nerune Library, and bidirectional_compiler",
                "torchlean_semantics": (
                    "TorchLean.Tensor supports Float (binary64), Float32, Real, and ExecFloat.Binary; "
                    "HOWEVER, TorchLean's built-in executable certificate checkers "
                    "(CROWN.BoundOps.Binary32, NumericalCertificate, FP32) are instantiated at "
                    "ExecFloat.Binary 8 23 (f32). FloatLib itself is format-parametric and supports "
                    "ExecFloat.Binary 11 52 (binary64) via BoundOps.configured."
                ),
                "risk": "Casting Nerune f64 weights to TorchLean Binary32 introduces ~1e-7 quantization drift unless outward-rounded intervals or Binary 11 52 instantiation is used.",
            },
            {
                "boundary": "Dot-product & bias accumulation order",
                "nerune_semantics": "Quantelia matvec_affine_f64 initializes acc = bias[r] and folds left: ((b + w0*x0) + w1*x1) + ...",
                "torchlean_semantics": "TorchLean Tensor.Linear.forward adds bias LAST (sum + bias), while Arithmetic.linear uses bias-first; NumericalCertificate requires fixed .leftFold.",
                "risk": "Exact bit-level / ULP equivalence proofs MUST match bias-first left-fold schedule (not bias-last).",
            },
            {
                "boundary": "Tensor memory layout",
                "nerune_semantics": "Flat row-major 1D f64 arrays (out_dim * in_dim) in Quantelia & Nerune",
                "torchlean_semantics": "Shape-indexed Tensor α s (with row-major Array/FloatArray backing)",
                "risk": "Shape-index erasure/flattening bijection must be proven when importing/exporting weights across the boundary.",
            },
            {
                "boundary": "Activation coverage & non-monotonicity",
                "nerune_semantics": "ReLU, Softplus(beta), SiLU, tanh-GELU",
                "torchlean_semantics": (
                    "Activation.Kind.geluTanh matches Nerune's tanh-GELU formula. "
                    "CROWN.Activation.IBP (mapMinmax_sound_real) covers MONOTONE activations only "
                    "(excludes non-monotone SiLU/GELU negative lobes). "
                    "CROWN.FlatBox.Softplus proves max(x,0) <= softplus(x) <= max(x,0) + 1 for beta=1 only "
                    "(looser than exact ln(2)/beta). "
                    "TorchLean RuntimeApprox/README.md reports Op.gelu [tanh backward] fails automated roundoff check (heartbeat limit)."
                ),
                "risk": "Cannot naively reuse TorchLean monotone IBP for SiLU/GELU or Softplus(beta!=1); custom SmoothActCert bounds or CROWN non-monotone relaxations are required.",
            },
        ],
    }

    critical_code_audit = [
        {
            "id": "AUDIT-1",
            "severity": "high",
            "target": "experiments/bidirectional_compiler/src/nn_to_ir.rs & deep_model.rs",
            "issue": "Dead-unit L1/IBP certification compares naive IEEE-754 f64 round-to-nearest upper bound against <= 0.0 without directed outward rounding or safety margin delta.",
            "counterexample": "w = [1.0, 1e-16, 1e-16], b = -1.0, R = 1.0 -> naive l1 + b = 0.0 <= 0.0 (claims Dead), yet bias-first forward at x = [1,1,1] returns +2e-16 > 0.",
            "status": "mitigation_proved_in_lean_T8_and_recorded",
            "recommended_fix": "Adopt outward-rounded binary64 interval arithmetic or enforce safety margin R*l1 + b <= -delta (Theorem T8).",
        },
        {
            "id": "AUDIT-2",
            "severity": "medium",
            "target": "experiments/bidirectional_compiler/src/smooth_model.rs:52",
            "issue": "Used erf-GELU stationary point z* = -0.7517915241485562 instead of tanh-GELU stationary point z* = -0.75246142121225545, underestimating the negative lobe peak by ~9.37e-8.",
            "status": "fixed_and_tested",
            "fix_commit_location": "experiments/bidirectional_compiler/src/smooth_model.rs",
        },
        {
            "id": "AUDIT-3",
            "severity": "high",
            "target": "experiments/bidirectional_compiler/src/partial_patch.rs::diff_semantic_ir",
            "issue": "Deleted boundary planes (present in orig IR, absent in edited IR) were silently dropped instead of emitting ScaleSlope { delta_slope: -orig_slope }, breaking exact edit-contract preservation on hinge deletion.",
            "status": "fixed_and_regression_tested",
            "fix_commit_location": "experiments/bidirectional_compiler/src/partial_patch.rs + tests/bidirectional_tests.rs",
        },
        {
            "id": "AUDIT-4",
            "severity": "medium",
            "target": "experiments/bidirectional_compiler/src/partial_patch.rs & deep_model.rs",
            "issue": "ID-certified dead units (R = R_ID) are NOT guaranteed dead on OOD (R > R_ID); proved as Lean counterexample CE1 and numerical witness.",
            "status": "formally_characterized_by_domain_contract",
        },
        {
            "id": "AUDIT-5",
            "severity": "low_to_medium",
            "target": "src/autograd/tape.ceru, src/train/loss.ceru, vendor/quantelia/src/linalg.ceru",
            "issue": "Unchecked runtime domain preconditions: tape_ln on x <= 0, softmax_f64 on empty array, and Quantelia exp_f64 clamping to [-708, 709] restricts exact transcendental identities to unclamped intervals.",
            "status": "documented_domain_preconditions",
        },
    ]

    open_proof_obligations = [
        {
            "id": "OPEN-1",
            "status": "unproven_open_obligation",
            "priority_areas": [1, 2],
            "title": "Full Cerune AST/HIR operational semantics <-> SemanticIR compiler soundness",
            "what_is_proved_now": "Algebraic SemanticIR <-> 1-layer ReLU MLP (T1) and 2-layer nested-ReLU skip-pair (T4) over exact ordered fields.",
            "what_remains_unproven": "Mechanized proof linking Cerune parser/typechecker/HIR evaluator (hir_bridge.rs, cerune-lang) to SemanticIR and generated Cerune source text.",
            "required_foundation": "Formal semantics of Cerune HIR/Source expressions (extending Cerune experiments/lean/).",
        },
        {
            "id": "OPEN-2",
            "status": "unproven_open_obligation",
            "priority_areas": [6],
            "title": "Concrete Mathlib transcendental instantiation of SmoothActCert R & derivatives for Softplus, SiLU, tanh-GELU",
            "what_is_proved_now": "Algebraic gate symmetry phi(z)-z = phi(-z) (T12) and conditional universal I_eps / E_eps patch bounds (T13, T14) parameterized by SmoothActCert F.",
            "what_remains_unproven": "Instantiating SmoothActCert ℝ in Mathlib using Real.exp/Real.log/Real.tanh, proving exact stationary points z* (SiLU ~ -1.27846, tanh-GELU ~ -0.75246), exact derivatives phi'(z), and Softplus error <= ln(2)/beta.",
            "required_foundation": "Mathlib4 real analysis (Real.exp, HasDerivAt, interval arithmetic) / TorchLean CROWN Smooth extensions.",
        },
        {
            "id": "OPEN-3",
            "status": "unproven_open_obligation",
            "priority_areas": [3, 5],
            "title": "IEEE-754 binary64 (FloatLib Binary 11 52) directed-rounding IBP & Quantelia transcendental approximation error",
            "what_is_proved_now": "Exact-field IBP soundness (T5, T6) and abstract rounding safety margin theorem (T8).",
            "what_remains_unproven": "Machine-checked proof that Quantelia's bias-first left-fold matvec_affine_f64 and pure-Cerune polynomial exp_f64/ln_f64/tanh_f64 satisfy an explicit binary64 error bound delta.",
            "required_foundation": "FloatLib BoundOps.configured instantiated at ExecFloat.Binary 11 52 + TorchLean Verify.RuntimeApprox.NF.",
        },
        {
            "id": "OPEN-4",
            "status": "unproven_open_obligation",
            "priority_areas": [1, 2, 5],
            "title": "Cerune 4-route (ir/mir/ssa/vm) floating-point equivalence",
            "what_is_proved_now": "Empirically tested across 8 integration tests (finite differential testing); Cerune experiments/lean/ proves u8 semantic properties only.",
            "what_remains_unproven": "Universal proof that Cerune's 4 execution backends agree bit-for-bit on f64 tensor programs.",
            "required_foundation": "Cerune-side Lean 4 formalization of f64 IR/MIR/SSA/VM semantics.",
        },
        {
            "id": "OPEN-5",
            "status": "unproven_open_obligation",
            "priority_areas": [2],
            "title": "Multi-layer (L >= 2) NN -> SemanticIR extraction uniqueness & identifiability",
            "what_is_proved_now": "1-layer positive-scaling canonicalization (T2), 4 algebraic unit classifications (T3a-d), universal continuous L=2 hidden-symmetry non-uniqueness witness (CE18), and empirical Jacobian-rank identifiability auditing (identifiability.rs).",
            "what_remains_unproven": "General L >= 2 CPWL polytope extraction is non-unique (mechanized in CE18; Grigsby et al. ICML 2023); exact equivalence classes and decidable canonical forms for arbitrary depth remain open.",
            "required_foundation": "Tropical/CPWL polytope geometry formalization.",
        },
        {
            "id": "OPEN-6",
            "status": "unproven_open_obligation",
            "priority_areas": [20],
            "title": "Host-language RFC 3629 UTF-8 validator & BPE training equivalence with abstract Lean 4 tokenizer model",
            "what_is_proved_now": "Abstract Byte round-trip & ID range safety (T50), BPE merge byte-preservation & termination (T51), multi-pass BPE exactness (T52), and invalid ID rejection (T53) in Lean 4.",
            "what_remains_unproven": "Machine-checked refinement proof linking Python/Rust/Cerune RFC 3629 UTF-8 byte validators and BPE pair-counting trainers to the Lean 4 functional specification (currently verified via 3-language randomized differential testing).",
            "required_foundation": "Formal RFC 3629 UTF-8 automaton in Lean 4 + extraction/refinement to Rust and Cerune.",
        },
    ]

    return {
        "schema_version": "nerune-formal-obs-v0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification_regime_distinction": {
            "universal_mathematical_proof": {
                "engine": "Lean 4 kernel (v4.36.0, zero external deps, zero sorryAx, zero custom axioms)",
                "guarantee": "Holds for ALL inputs x in continuous domain F^d or [-R, R]^d (uncountably many points).",
                "theorem_count": len(proved_theorems),
                "counterexample_count": len(lean_counterexamples),
            },
            "finite_grid_differential_testing": {
                "engine": "Rust cargo test + Cerune 4-route execution (experiments/bidirectional_compiler/tests/bidirectional_tests.rs)",
                "guarantee": "Checks concrete trained/compiled weights on finite evaluation grids (e.g., 1681 or 441 points) and detects implementation bugs, NOT universal domain soundness.",
                "test_count": 8,
            },
            "unproven_open_obligation": {
                "guarantee": "Explicitly NOT proven; tracked to prevent overclaiming and guide TorchLean/FloatLib integration.",
                "obligation_count": len(open_proof_obligations),
            },
        },
        "lean_verification_run": lean_res,
        "proved_theorems": proved_theorems,
        "lean_counterexamples": lean_counterexamples,
        "numerical_counterexamples": num_ce,
        "torchlean_compatibility_audit": torchlean_audit,
        "critical_code_audit": critical_code_audit,
        "open_proof_obligations": open_proof_obligations,
    }


def main() -> int:
    lean_res = run_lean_checks()
    num_ce = run_numerical_counterexamples()
    bundle = build_bundle(lean_res, num_ce)

    BUNDLE_PATH.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote observation bundle: {BUNDLE_PATH}")
    print(f"  Lean build_ok          : {lean_res['build_ok']}")
    print(
        f"  Lean axiom_audit_clean : {lean_res['axiom_audit_clean']} "
        f"({lean_res.get('declarations_audited', 0)}/{lean_res.get('expected_declarations', 0)} declarations)"
    )
    print(f"  FP64 dead-cert CE      : triggered={num_ce['fp64_naive_dead_cert_counterexample']['counterexample_triggered']} "
          f"(safe_margin_rejects={num_ce['fp64_naive_dead_cert_counterexample']['safe_margin_cert_rejects_unsafe_unit']})")
    print(f"  tanh-GELU z* CE        : old_underestimated={num_ce['tanh_gelu_stationary_point_discrepancy']['old_bound_underestimated_true_peak']}")
    print(f"  OOD wakeup CE          : triggered={num_ce['ood_dead_unit_wakeup']['counterexample_triggered']}")
    print(f"  Proved theorems        : {len(bundle['proved_theorems'])}")
    print(f"  Open proof obligations : {len(bundle['open_proof_obligations'])}")

    if not lean_res["axiom_audit_clean"]:
        print("ERROR: Lean verification or axiom audit failed!", file=sys.stderr)
        return 1
    if not num_ce["fp64_naive_dead_cert_counterexample"]["counterexample_triggered"]:
        print("ERROR: Expected FP64 counterexample did not trigger!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
