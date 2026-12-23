"""Milestone 5: Build & Verify Read-Only Paletta + Lean 4 + SISM Evidence Ledger for Luve.

Follows Luve's `luve-evidence` security principle ("Expose fixed summaries only; raw records
and digests stay cryptographically bound and auditable") without mutating Luve or Paletta
repositories.

Verifies byte-exact SHA-256 consistency across:
  1. `examples/paletta/{plan.json, program.ceru, program.record.json}` (`nerune-diff-verify`, 6 routes)
  2. `examples/paletta/simplify_ce/{plan.json, program.ceru, program.record.json}` (`nerune-simplify-ce`, 6 routes)
  3. `experiments/formal_verification/observations_formal_v0.json` (Lean 4 136/136 clean)
  4. `experiments/formal_verification/counterexample_taxonomy.json` (5 families, 26 CEs)
  5. M3 & M4 frozen observation bundles (when present).

Writes a canonical read-only evidence summary JSON (`examples/paletta/evidence_summary.json`)
suitable for Luve-style fixed-summary MCP exposure or independent offline audit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
DEFAULT_OUT = REPO_ROOT / "examples" / "paletta" / "evidence_summary.json"


def _sha256_file_hex(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_paletta_case_dir(case_dir: Path, expected_case: str) -> dict[str, Any]:
    """Independently audits a Paletta 6-route case directory (`plan.json`, `program.ceru`, `program.record.json`)."""
    plan_path = case_dir / "plan.json"
    prog_path = case_dir / "program.ceru"
    rec_path = case_dir / "program.record.json"

    plan_sha = _sha256_file_hex(plan_path)
    prog_bytes = prog_path.read_bytes()
    prog_sha = hashlib.sha256(prog_bytes).hexdigest()
    rec_sha = _sha256_file_hex(rec_path)

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    rec = json.loads(rec_path.read_text(encoding="utf-8"))

    errors: list[str] = []
    if plan.get("schema") != "paletta-plan-v1":
        errors.append(f"Unexpected plan schema: {plan.get('schema')}")
    if rec.get("schema") != "paletta-record-v2":
        errors.append(f"Unexpected record schema: {rec.get('schema')}")
    if rec.get("case") != expected_case:
        errors.append(f"Case mismatch: {rec.get('case')} != {expected_case}")
    if rec.get("plan_sha256") != plan_sha:
        errors.append(f"plan_sha256 mismatch: {rec.get('plan_sha256')} != {plan_sha}")
    if rec.get("source_sha256") != prog_sha:
        errors.append(f"source_sha256 mismatch: {rec.get('source_sha256')} != {prog_sha}")

    case_entry = (plan.get("cases") or {}).get(expected_case) or {}
    if case_entry.get("sha256") != prog_sha:
        errors.append(f"plan case sha256 mismatch: {case_entry.get('sha256')} != {prog_sha}")
    if b"import" in prog_bytes.lower():
        errors.append("Paletta single-file rule violated: 'import' substring present")
    if len(prog_bytes) > 16384:
        errors.append(f"Source exceeds 16 KiB images=true limit ({len(prog_bytes)} bytes)")

    routes = rec.get("routes") or []
    route_names = [r.get("route") for r in routes]
    expected_routes = ["hir", "mir", "ssa", "vm", "saved-ir", "saved-vm"]
    if route_names != expected_routes:
        errors.append(f"Routes mismatch: {route_names} != {expected_routes}")
    if not all(r.get("status") == "matched" and r.get("stdout_matches") is True and r.get("exit") == 0 for r in routes):
        errors.append("Not all 6 routes matched with exit 0")
    if rec.get("agreement") is not True or rec.get("passed") is not True:
        errors.append("Record agreement/passed not both true")

    rel_dir = str(case_dir.relative_to(REPO_ROOT)).replace("\\", "/")
    fixed_summary = (
        f"Nerune/{expected_case} | HIR, MIR, SSA, VM, Saved IR, Saved VM | "
        f"{routes[0].get('stdout_bytes', 0) if routes else 0} bytes | "
        + ("Matched / 一致" if not errors else "Record rejected / 記録不一致")
    )
    return {
        "case": expected_case,
        "directory": rel_dir,
        "valid": len(errors) == 0,
        "errors": errors,
        "source_bytes": len(prog_bytes),
        "plan_sha256": plan_sha,
        "source_sha256": prog_sha,
        "record_sha256": rec_sha,
        "compiler_sha256": rec.get("compiler_sha256"),
        "routes_verified": route_names,
        "agreement": rec.get("agreement"),
        "passed": rec.get("passed"),
        "luve_mcp_uri": f"cerune://evidence/nerune/{expected_case}",
        "luve_fixed_summary": fixed_summary,
    }


def build_evidence_summary(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    paletta_cases = [
        verify_paletta_case_dir(REPO_ROOT / "examples" / "paletta", "nerune-diff-verify"),
        verify_paletta_case_dir(REPO_ROOT / "examples" / "paletta" / "simplify_ce", "nerune-simplify-ce"),
    ]

    lean_obs_path = REPO_ROOT / "experiments" / "formal_verification" / "observations_formal_v0.json"
    tax_path = REPO_ROOT / "experiments" / "formal_verification" / "counterexample_taxonomy.json"
    lean_obs = json.loads(lean_obs_path.read_text(encoding="utf-8"))
    tax = json.loads(tax_path.read_text(encoding="utf-8"))

    lrun = lean_obs.get("lean_verification_run") or {}
    lean_section = {
        "path": "experiments/formal_verification/observations_formal_v0.json",
        "sha256": _sha256_file_hex(lean_obs_path),
        "lean_toolchain": lrun.get("lean_toolchain"),
        "build_ok": lrun.get("build_ok"),
        "axiom_audit_clean": lrun.get("axiom_audit_clean"),
        "declarations_audited": lrun.get("declarations_audited"),
        "taxonomy_path": "experiments/formal_verification/counterexample_taxonomy.json",
        "taxonomy_sha256": _sha256_file_hex(tax_path),
        "taxonomy_families": len(tax.get("families") or []),
        "taxonomy_counterexamples": sum(len(f.get("counterexamples") or []) for f in (tax.get("families") or [])),
    }

    # Optional M3 & M4 frozen observation digests
    optional_obs: dict[str, Any] = {}
    for key, rel in (
        ("m3_local_80trials", "experiments/model_semantic_ir/observations_m3_iwsp_ablation_local.json"),
        ("m3_colab_14b_40trials", "experiments/model_semantic_ir/observations_m3_iwsp_ablation_colab_14b.json"),
        ("m4_cross_model_s2_transfer", "experiments/model_semantic_ir/observations_m4_cross_model_s2_transfer.json"),
        ("cycle2_two_tier_iwsp_local", "experiments/model_semantic_ir/observations_cycle2_two_tier_iwsp_local.json"),
        ("cycle2_two_tier_iwsp_colab_14b", "experiments/model_semantic_ir/observations_cycle2_two_tier_iwsp_colab_14b.json"),
        ("cycle2_s2_compositional_transfer", "experiments/model_semantic_ir/observations_cycle2_s2_compositional_transfer.json"),
        ("cycle3_structural_cegis_local", "experiments/model_semantic_ir/observations_cycle3_structural_cegis_local.json"),
        ("cycle3_zerorail_and_3var_s2", "experiments/model_semantic_ir/observations_cycle3_zerorail_and_3var_s2.json"),
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            optional_obs[key] = {
                "path": rel,
                "sha256": _sha256_file_hex(p),
                "bytes": p.stat().st_size,
            }

    all_ok = (
        all(c["valid"] for c in paletta_cases)
        and lean_section["build_ok"] is True
        and lean_section["axiom_audit_clean"] is True
        and (lean_section["declarations_audited"] or 0) >= 145
        and lean_section["taxonomy_counterexamples"] >= 29
    )

    luve_pages = [
        {
            "uri": c["luve_mcp_uri"],
            "name": f"Nerune ({c['case']})",
            "lang": "both",
            "body": c["luve_fixed_summary"],
        }
        for c in paletta_cases
    ] + [
        {
            "uri": "cerune://evidence/nerune/lean4-audit",
            "name": "Nerune Lean 4 Audit",
            "lang": "both",
            "body": (
                f"Nerune Lean 4 ({lean_section['lean_toolchain']}) | "
                f"{lean_section['declarations_audited']} declarations | "
                f"{lean_section['taxonomy_families']} CE families ({lean_section['taxonomy_counterexamples']} CEs) | "
                + ("Clean / 異常なし" if lean_section["axiom_audit_clean"] else "Audit failed / 異常あり")
            ),
        }
    ]

    summary_doc = {
        "schema": "nerune-paletta-luve-evidence-v1",
        "all_verified": all_ok,
        "paletta_6route_cases": paletta_cases,
        "lean4_formal_audit": lean_section,
        "frozen_experiment_digests": optional_obs,
        "luve_readonly_pages": luve_pages,
        "exposure_policy": (
            "Read-only fixed summaries modeled on Luve's `luve-evidence` (`src/luve-evidence.ceru`): "
            "no raw source/record mutation; SHA-256 digests remain locally auditable."
        ),
    }

    out_path.write_bytes((json.dumps(summary_doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return summary_doc


if __name__ == "__main__":
    doc = build_evidence_summary()
    print(f"all_verified={doc['all_verified']} cases={len(doc['paletta_6route_cases'])} -> {DEFAULT_OUT}")
    if not doc["all_verified"]:
        print(json.dumps(doc, indent=2, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)
