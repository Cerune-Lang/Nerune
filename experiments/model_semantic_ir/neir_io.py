"""
Independent Python Parser, Printer, Verifier, and Interpreter for Nerune IR (NEIR v1, `.neir`)
and Observation Bundles (`nerune-observation-v1`).

Guarantees cross-language interchange (Rust <-> Python <-> Cerune <-> Lean):
  - Verifies FIPS-180-4 SHA-256 content digests (`sha256:<64 hex>`)
  - Strictly rejects NaN / +/-Infinity, unknown schemas, unsupported `ir_kind`,
    non-unit normals, and tampered guarantee claims (NEVER trusts embedded flags blindly)
  - Executes bias-first left-fold NEIR semantics matching Quantelia `matvec_affine_f64`
  - Verifies certificate-to-model / NEIR SHA-256 bindings and Theorem T8 f64 dead safety margin
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

NEIR_SCHEMA_V1 = "nerune-neir-v1"
NEIR_SCHEMA_V2 = "nerune-neir-v2"
MODEL_SCHEMA_V1 = "nerune-model-v1"
CERTIFICATE_SCHEMA_V1 = "nerune-certificate-v1"
MANIFEST_SCHEMA_V1 = "nerune-observation-v1"

F64_EPS = sys.float_info.epsilon


def sha256_prefixed(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


_JSON_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|-?(?:0|[1-9]\d*)(?:\.\d+)?[eE][+-]?\d+'
)


def _normalize_float_exponent_for_rust_ryu(match: re.Match[str]) -> str:
    tok = match.group(0)
    if tok.startswith('"'):
        return tok  # Never modify string literals
    mant, exp_part = re.split(r"[eE]", tok, maxsplit=1)
    sign = ""
    if exp_part.startswith("-"):
        sign = "-"
        exp_digits = exp_part[1:]
    elif exp_part.startswith("+"):
        exp_digits = exp_part[1:]
    else:
        exp_digits = exp_part
    exp_int = int(exp_digits)
    signed_exp = -exp_int if sign == "-" else exp_int
    # Rust serde_json (ryu) formats 10^-5 <= |x| < 10^-4 in fixed decimal notation
    # (e.g. 1e-5 -> 0.00001, 1.5e-5 -> 0.000015), whereas Python switches to scientific at 10^-5.
    if signed_exp == -5:
        neg = mant.startswith("-")
        m_abs = mant[1:] if neg else mant
        digits = m_abs.replace(".", "")
        return ("-0.0000" if neg else "0.0000") + digits
    # Match Rust serde_json / ryu: strip trailing .0 before exponent (e.g. 1.0e-6 -> 1e-6),
    # omit '+' on positive exponents, and omit leading zeros in exponent.
    if mant.endswith(".0"):
        mant = mant[:-2]
    return f"{mant}e{sign}{exp_int}"


def dumps_canonical_neir_json(obj: Any) -> str:
    """Serialize NEIR JSON matching Rust `serde_json::to_string_pretty` (ryu float formatting)
    plus trailing newline, so Python and Rust produce byte-identical SHA-256 content digests
    even for scientific-notation floats like 1e-5, 1e-12, 1e20, or 1e-300."""
    raw = json.dumps(obj, indent=2, ensure_ascii=False)
    normalized = _JSON_TOKEN_RE.sub(_normalize_float_exponent_for_rust_ryu, raw)
    return normalized + "\n"


def sign_neir_v2_canonical(doc: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Compute Rust-compatible canonical SHA-256 content digest for a NEIR v2 document."""
    signed = json.loads(json.dumps(doc))
    signed["content_digest_sha256"] = ""
    blank_text = dumps_canonical_neir_json(signed)
    digest = sha256_prefixed(blank_text.encode("utf-8"))
    signed["content_digest_sha256"] = digest
    final_text = blank_text.replace(
        '"content_digest_sha256": ""',
        f'"content_digest_sha256": "{digest}"',
        1,
    )
    return signed, final_text


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def parse_strict_json(text: str) -> Any:
    """Parse JSON strictly rejecting NaN, Infinity, and -Infinity."""
    return json.loads(text, parse_constant=_reject_non_finite_constant)


def _check_finite_no_neg_zero(val: Any, path: str, errors: list[str]) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        errors.append(f"{path}: expected finite number, got {type(val).__name__}")
        return
    fv = float(val)
    if not math.isfinite(fv):
        errors.append(f"{path}: non-finite number {fv}")
    elif fv == 0.0 and math.copysign(1.0, fv) < 0.0:
        errors.append(f"{path}: non-canonical -0.0")


def recommended_f64_dead_margin(d_in: int, radius: float, l1_norm: float, bias: float) -> float:
    scale = max(radius * l1_norm + abs(bias), 1.0)
    return float(d_in + 2) * F64_EPS * scale


def verify_neir_dict(doc: dict[str, Any], raw_text: str | None = None) -> dict[str, Any]:
    """Independent NEIR v1 structural, numeric, semantic, and guarantee verifier."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(doc, dict):
        return {"valid": False, "errors": ["NEIR root must be a JSON object"], "warnings": []}

    if doc.get("schema") != NEIR_SCHEMA_V1:
        errors.append(f"Unsupported schema `{doc.get('schema')}` (expected `{NEIR_SCHEMA_V1}`)")
    if doc.get("ir_kind") != "cpwl_1layer":
        errors.append(f"Unsupported ir_kind `{doc.get('ir_kind')}`")

    fn = doc.get("function", {})
    dom = doc.get("domain", {})
    sem = doc.get("semantics", {})
    body = doc.get("body", {})
    guar = doc.get("guarantees", {})

    in_dim = fn.get("input_dim", 0)
    if not isinstance(in_dim, int) or in_dim < 1:
        errors.append(f"Invalid function.input_dim={in_dim}")
    if fn.get("output_dim") != 1:
        errors.append(f"Unsupported function.output_dim={fn.get('output_dim')}")
    pnames = fn.get("param_names", [])
    if not isinstance(pnames, list) or len(pnames) != in_dim or len(set(pnames)) != in_dim:
        errors.append("Invalid or duplicate function.param_names")

    if dom.get("kind") != "l_inf_box":
        errors.append(f"Unsupported domain.kind `{dom.get('kind')}`")
    if dom.get("dim") != in_dim:
        errors.append("domain.dim != function.input_dim")
    radius = dom.get("radius", -1.0)
    _check_finite_no_neg_zero(radius, "domain.radius", errors)
    if isinstance(radius, (int, float)) and radius <= 0.0:
        errors.append("domain.radius must be > 0")
    if dom.get("outside_status") != "unknown":
        errors.append(f"domain.outside_status must be `unknown`, got `{dom.get('outside_status')}`")

    if sem.get("precision") != "ieee754_binary64":
        errors.append(f"Unsupported precision `{sem.get('precision')}`")
    if sem.get("real_vs_float") != "real_algebraic_spec_with_f64_interpreter":
        errors.append(f"Unsupported real_vs_float `{sem.get('real_vs_float')}`")
    if sem.get("accumulation_order") != "bias_first_left_fold":
        errors.append(f"Unsupported accumulation_order `{sem.get('accumulation_order')}`")
    active_rep = sem.get("active_representation")
    if active_rep not in ("exact_planes", "bundles"):
        errors.append(f"Invalid active_representation `{active_rep}`")

    global_a = body.get("global_a", [])
    if not isinstance(global_a, list) or len(global_a) != in_dim:
        errors.append("body.global_a length mismatch")
    else:
        for j, v in enumerate(global_a):
            _check_finite_no_neg_zero(v, f"body.global_a[{j}]", errors)
    _check_finite_no_neg_zero(body.get("global_b"), "body.global_b", errors)

    plane_ids: set[str] = set()
    for i, p in enumerate(body.get("planes", [])):
        pid = p.get("plane_id", "")
        if not pid or pid in plane_ids:
            errors.append(f"Duplicate or empty plane_id `{pid}`")
        plane_ids.add(pid)
        n = p.get("normal", [])
        if len(n) != in_dim:
            errors.append(f"planes[{i}].normal length mismatch")
        else:
            for j, v in enumerate(n):
                _check_finite_no_neg_zero(v, f"planes[{i}].normal[{j}]", errors)
            nrm = math.sqrt(sum(float(v) * float(v) for v in n))
            if abs(nrm - 1.0) > 1.0e-7:
                errors.append(f"planes[{i}] normal not unit length (||n||_2={nrm})")
        _check_finite_no_neg_zero(p.get("offset"), f"planes[{i}].offset", errors)
        _check_finite_no_neg_zero(p.get("output_slope"), f"planes[{i}].output_slope", errors)

    max_cos = 0.0
    max_off = 0.0
    bundle_ids: set[str] = set()
    for i, b in enumerate(body.get("bundles", [])):
        bid = b.get("bundle_id", "")
        if not bid or bid in bundle_ids:
            errors.append(f"Duplicate or empty bundle_id `{bid}`")
        bundle_ids.add(bid)
        bn = b.get("normal", [])
        if len(bn) != in_dim:
            errors.append(f"bundles[{i}].normal length mismatch")
        else:
            for j, v in enumerate(bn):
                _check_finite_no_neg_zero(v, f"bundles[{i}].normal[{j}]", errors)
            bnrm = math.sqrt(sum(float(v) * float(v) for v in bn))
            if not math.isfinite(bnrm) or abs(bnrm - 1.0) > 1.0e-7:
                errors.append(f"bundles[{i}] normal not unit length (||n||_2={bnrm})")
        _check_finite_no_neg_zero(b.get("offset"), f"bundles[{i}].offset", errors)
        _check_finite_no_neg_zero(b.get("total_output_slope"), f"bundles[{i}].total_output_slope", errors)
        _check_finite_no_neg_zero(b.get("max_cos_spread"), f"bundles[{i}].max_cos_spread", errors)
        _check_finite_no_neg_zero(b.get("max_offset_spread"), f"bundles[{i}].max_offset_spread", errors)
        for pid in b.get("member_plane_ids", []):
            if pid not in plane_ids:
                errors.append(f"bundles[{i}] references unknown plane_id `{pid}`")
        cs = float(b.get("max_cos_spread", 0.0))
        os_ = float(b.get("max_offset_spread", 0.0))
        if cs < 0.0 or os_ < 0.0:
            errors.append(f"bundles[{i}] negative spread")
        max_cos = max(max_cos, cs)
        max_off = max(max_off, os_)

    res_lanes = body.get("reserved_lanes", {})
    cert_method = res_lanes.get("certification_method")
    if cert_method not in ("none", "exact_l1_zero_margin", "l1_with_f64_margin", "ibp_f64_margin"):
        errors.append(f"Unsupported reserved_lanes.certification_method `{cert_method}`")
    _check_finite_no_neg_zero(res_lanes.get("safety_margin_delta"), "reserved_lanes.safety_margin_delta", errors)
    if isinstance(res_lanes.get("safety_margin_delta"), (int, float)) and float(res_lanes["safety_margin_delta"]) < 0.0:
        errors.append("reserved_lanes.safety_margin_delta must be >= 0")

    _check_finite_no_neg_zero(body.get("negligible_error_upper_bound"), "body.negligible_error_upper_bound", errors)

    if guar.get("claimed_level") not in (
        "analytic_exact",
        "machine_precision",
        "within_tolerance",
        "empirical_only",
        "unverified",
    ):
        errors.append(f"Unsupported guarantees.claimed_level `{guar.get('claimed_level')}`")
    if guar.get("domain_scope") not in ("all_real_space", "id_box_only"):
        errors.append(f"Unsupported guarantees.domain_scope `{guar.get('domain_scope')}`")
    if guar.get("outside_domain_guarantee") != "none_unknown":
        errors.append("guarantees.outside_domain_guarantee must be `none_unknown`")
    if guar.get("formal_proof_status") not in ("lean_algebraic_core_only", "unproven"):
        errors.append(f"Overclaimed formal_proof_status `{guar.get('formal_proof_status')}`")

    prov = doc.get("provenance", {})
    if prov.get("origin_kind") not in (
        "cerune_hir",
        "relu_mlp_weights",
        "deep_relu_mlp_weights",
        "smooth_mlp_weights",
        "migrated_legacy_semantic_ir_v2",
        "edited_neir",
    ):
        errors.append(f"Unsupported provenance.origin_kind `{prov.get('origin_kind')}`")

    claimed = guar.get("claimed_level", "unverified")
    effective = claimed
    neg_bound = float(body.get("negligible_error_upper_bound", 0.0))
    if neg_bound < 0.0:
        errors.append("body.negligible_error_upper_bound must be >= 0")
    if claimed == "analytic_exact":
        if neg_bound > 0.0:
            errors.append("Claimed `analytic_exact` contradicts non-zero negligible_error_upper_bound")
            effective = "within_tolerance"
        elif active_rep == "bundles" and (max_cos > 1.0e-11 or max_off > 1.0e-11):
            errors.append("Claimed `analytic_exact` with non-zero bundle approximation spread")
            effective = "within_tolerance"

    # Cross-check raw_text SHA-256 strictly (never silently skip on formatting mismatch!)
    digest_val = doc.get("content_digest_sha256", "")
    digest_ok = isinstance(digest_val, str) and digest_val.startswith("sha256:") and len(digest_val) == 71
    if not digest_ok:
        errors.append(f"Malformed content_digest_sha256 `{digest_val}`")
    elif raw_text is not None:
        marker = f'"content_digest_sha256": "{digest_val}"'
        if marker not in raw_text:
            errors.append(
                "Non-canonical NEIR formatting: canonical content_digest_sha256 field not found; refusing to skip SHA-256 verification"
            )
            digest_ok = False
        else:
            blanked = raw_text.replace(marker, '"content_digest_sha256": ""', 1)
            recomputed = sha256_prefixed(blanked.encode("utf-8"))
            if recomputed != digest_val:
                errors.append(
                    f"content_digest_sha256 mismatch: file `{digest_val}`, recomputed `{recomputed}`"
                )
                digest_ok = False
    else:
        digest_ok = False

    return {
        "valid": len(errors) == 0,
        "content_digest_verified": digest_ok,
        "claimed_guarantee_level": claimed,
        "effective_guarantee_level": effective,
        "warnings": warnings,
        "errors": errors,
    }


def load_neir(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = Path(path).read_text(encoding="utf-8")
    doc = parse_strict_json(raw)
    rep = verify_neir_dict(doc, raw_text=raw)
    if not rep["valid"]:
        raise ValueError(f"Invalid NEIR `{path}`: {'; '.join(rep['errors'])}")
    return doc, rep


def evaluate_neir_one(doc: dict[str, Any], x: list[float], mode: str | None = None) -> float:
    """Standalone bias-first left-fold NEIR interpreter matching Quantelia & Rust."""
    in_dim = doc["function"]["input_dim"]
    if len(x) != in_dim:
        raise ValueError(f"Expected input dim {in_dim}, got {len(x)}")
    for j, v in enumerate(x):
        if not math.isfinite(v):
            raise ValueError(f"Non-finite input x[{j}]={v}")

    body = doc["body"]
    rep = mode or doc["semantics"]["active_representation"]
    out = float(body["global_b"])
    for j in range(in_dim):
        out += float(body["global_a"][j]) * float(x[j])

    if rep == "exact_planes":
        for p in body["planes"]:
            z = float(p["offset"])
            for j in range(in_dim):
                z += float(p["normal"][j]) * float(x[j])
            if z > 0.0:
                out += float(p["output_slope"]) * z
    elif rep == "bundles":
        for b in body["bundles"]:
            z = float(b["offset"])
            for j in range(in_dim):
                z += float(b["normal"][j]) * float(x[j])
            if z > 0.0:
                out += float(b["total_output_slope"]) * z
    else:
        raise ValueError(f"Unsupported evaluation mode `{rep}`")

    return 0.0 if out == 0.0 else out


def verify_bundle_from_python(bundle_dir: str | Path) -> dict[str, Any]:
    """Verify every file SHA-256, NEIR digest, and certificate binding in a Rust-generated bundle."""
    bdir = Path(bundle_dir)
    manifest = parse_strict_json((bdir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA_V1:
        raise ValueError(f"Unexpected manifest schema: {manifest.get('schema')}")

    verified_files = 0
    for key, entry in manifest["artifacts"].items():
        data = (bdir / entry["path"]).read_bytes()
        actual = sha256_prefixed(data)
        if actual != entry["sha256"]:
            raise ValueError(
                f"Manifest SHA-256 mismatch for `{key}`: expected {entry['sha256']}, got {actual}"
            )
        verified_files += 1

    extracted_neir, neir_rep = load_neir(bdir / "extracted.neir")
    model = parse_strict_json((bdir / "original.model.json").read_text(encoding="utf-8"))
    cert = parse_strict_json((bdir / "certificate.json").read_text(encoding="utf-8"))
    contract = parse_strict_json((bdir / "edit_contract.json").read_text(encoding="utf-8"))

    if cert["target_bindings"]["neir_digest_sha256"] != extracted_neir["content_digest_sha256"]:
        raise ValueError("Certificate neir_digest mismatch")
    if cert["target_bindings"]["model_digest_sha256"] != model["content_digest_sha256"]:
        raise ValueError("Certificate model_digest mismatch")
    if cert["target_bindings"]["edit_contract_digest_sha256"] != contract["content_digest_sha256"]:
        raise ValueError("Certificate edit_contract_digest mismatch")

    # Re-check dead-unit Theorem T8 safety margins directly on model weights
    layer0 = model["layers"][0]
    d_in = layer0["in_dim"]
    w1 = layer0["weight"]
    b1 = layer0["bias"]
    r = float(extracted_neir["domain"]["radius"])
    for dc in cert["dead_unit_certificates"]:
        idx = dc["unit_index"]
        l1 = sum(abs(float(w1[idx * d_in + j])) for j in range(d_in))
        bias = float(b1[idx])
        upper = r * l1 + bias
        delta = recommended_f64_dead_margin(d_in, r, l1, bias)
        if dc["margin_satisfied"] and upper > -delta:
            raise ValueError(f"AUDIT-1 violation on unit {idx}: upper={upper} > -delta={-delta}")

    return {
        "bundle_id": manifest["bundle_id"],
        "verified_files": verified_files,
        "neir_valid": neir_rep["valid"],
        "certificate_bindings_ok": True,
        "extracted_neir": extracted_neir,
        "model": model,
    }


# ---------------------------------------------------------------------------
# NEIR v2 (`nerune-neir-v2`) Independent Python Verifier & Vector Interpreter
# ---------------------------------------------------------------------------

def _eval_dag_activation(act: dict[str, Any], z: float) -> float:
    kind = act.get("kind")
    if kind == "identity":
        return z
    if kind == "relu":
        return z if z > 0.0 else 0.0
    if kind == "softplus":
        beta = float(act["beta"])
        bz = beta * z
        if bz > 35.0:
            lp = bz
        elif bz < -35.0:
            lp = math.exp(bz)
        elif bz >= 0.0:
            lp = bz + math.log1p(math.exp(-bz))
        else:
            lp = math.log1p(math.exp(bz))
        return lp / beta
    if kind == "silu":
        s = 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))
        return z * s
    if kind == "gelu":
        c = 0.79788456080286535587989211986876
        a = 0.044715
        u = c * (z + a * z * z * z)
        return 0.5 * z * (1.0 + math.tanh(u))
    if kind == "sigmoid":
        return 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))
    if kind == "tanh":
        return math.tanh(z)
    if kind == "exp":
        return math.exp(max(-20.0, min(20.0, z)))
    raise ValueError(f"Unsupported DAG activation kind `{kind}`")


def verify_neir_v2_dict(doc: dict[str, Any], raw_text: str | None = None) -> dict[str, Any]:
    """Independent Python verifier for `nerune-neir-v2` (multi-output, deep DAG, smooth hybrid)."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(doc, dict):
        return {"valid": False, "content_digest_verified": False, "errors": ["Root must be object"], "warnings": []}

    if doc.get("schema") != NEIR_SCHEMA_V2:
        errors.append(f"Unsupported schema `{doc.get('schema')}` (expected `{NEIR_SCHEMA_V2}`)")
    ir_kind = doc.get("ir_kind")
    if ir_kind not in ("cpwl_multi_output", "cpwl_deep_dag", "smooth_hybrid", "tensor_graph"):
        errors.append(f"Unsupported NEIR v2 ir_kind `{ir_kind}`")

    fn = doc.get("function", {})
    dom = doc.get("domain", {})
    sem = doc.get("semantics", {})
    body = doc.get("body", {})
    guar = doc.get("guarantees", {})
    prov = doc.get("provenance", {})

    in_dim = fn.get("input_dim", 0)
    out_dim = fn.get("output_dim", 0)
    if not isinstance(in_dim, int) or in_dim < 1:
        errors.append(f"Invalid input_dim={in_dim}")
    if not isinstance(out_dim, int) or out_dim < 1:
        errors.append(f"Invalid output_dim={out_dim}")
    if len(fn.get("param_names", [])) != in_dim:
        errors.append("param_names length mismatch")
    if len(fn.get("output_names", [])) != out_dim:
        errors.append("output_names length mismatch")

    if dom.get("kind") != "l_inf_box" or dom.get("dim") != in_dim or dom.get("outside_status") != "unknown":
        errors.append("Invalid domain specification")
    _check_finite_no_neg_zero(dom.get("radius"), "domain.radius", errors)
    if isinstance(dom.get("radius"), (int, float)) and float(dom["radius"]) <= 0.0:
        errors.append("domain.radius must be > 0")

    if sem.get("precision") != "ieee754_binary64":
        errors.append(f"Unsupported precision `{sem.get('precision')}`")
    if sem.get("real_vs_float") != "real_algebraic_spec_with_f64_interpreter":
        errors.append(f"Unsupported real_vs_float `{sem.get('real_vs_float')}`")
    if sem.get("accumulation_order") != "bias_first_left_fold":
        errors.append(f"Unsupported accumulation_order `{sem.get('accumulation_order')}`")

    if body.get("kind") != ir_kind:
        errors.append(f"body.kind `{body.get('kind')}` != ir_kind `{ir_kind}`")

    has_smooth = False
    neg_bound = 0.0
    if ir_kind == "cpwl_multi_output":
        ga = body.get("global_a", [])
        gb = body.get("global_b", [])
        if len(ga) != out_dim or len(gb) != out_dim:
            errors.append("global_a / global_b output_dim mismatch")
        else:
            for o, row in enumerate(ga):
                if len(row) != in_dim:
                    errors.append(f"global_a[{o}] input_dim mismatch")
                for j, v in enumerate(row):
                    _check_finite_no_neg_zero(v, f"global_a[{o}][{j}]", errors)
            for o, v in enumerate(gb):
                _check_finite_no_neg_zero(v, f"global_b[{o}]", errors)
        for i, p in enumerate(body.get("planes", [])):
            n = p.get("normal", [])
            if len(n) != in_dim:
                errors.append(f"planes[{i}].normal dim mismatch")
            else:
                for j, v in enumerate(n):
                    _check_finite_no_neg_zero(v, f"planes[{i}].normal[{j}]", errors)
                nrm = math.sqrt(sum(float(v) * float(v) for v in n))
                if abs(nrm - 1.0) > 1.0e-7:
                    errors.append(f"planes[{i}] normal not unit length")
            _check_finite_no_neg_zero(p.get("offset"), f"planes[{i}].offset", errors)
            slopes = p.get("output_slopes", [])
            if len(slopes) != out_dim:
                errors.append(f"planes[{i}].output_slopes dim mismatch")
            for o, v in enumerate(slopes):
                _check_finite_no_neg_zero(v, f"planes[{i}].output_slopes[{o}]", errors)
        neg_bound = float(body.get("negligible_error_upper_bound", 0.0))
    elif ir_kind in ("cpwl_deep_dag", "smooth_hybrid"):
        nodes = body.get("nodes", [])
        dims: dict[str, int] = {}
        input_cnt = 0
        for idx, node in enumerate(nodes):
            nid = node.get("id", "")
            if not nid or nid in dims:
                errors.append(f"Invalid or duplicate node id `{nid}`")
                continue
            in_dims: list[int] = []
            for inp in node.get("inputs", []):
                if inp not in dims:
                    errors.append(f"Node `{nid}` references unknown/non-topological input `{inp}`")
                else:
                    in_dims.append(dims[inp])
            op = node.get("op", {})
            op_kind = op.get("op")
            od = node.get("out_dim", 0)
            if op_kind == "input":
                input_cnt += 1
                if od != in_dim:
                    errors.append(f"Input node `{nid}` out_dim mismatch")
            elif op_kind == "affine":
                w = op.get("weight", [])
                b = op.get("bias", [])
                for j, v in enumerate(w):
                    _check_finite_no_neg_zero(v, f"nodes[{idx}].weight[{j}]", errors)
                for j, v in enumerate(b):
                    _check_finite_no_neg_zero(v, f"nodes[{idx}].bias[{j}]", errors)
                if len(in_dims) != 1 or in_dims[0] != op.get("in_dim") or len(w) != od * op.get("in_dim", 0) or len(b) != od:
                    errors.append(f"Affine node `{nid}` shape mismatch")
            elif op_kind == "activation":
                act = op.get("activation", {})
                ak = act.get("kind")
                if ak not in ("identity", "relu"):
                    has_smooth = True
                    if ir_kind == "cpwl_deep_dag":
                        errors.append(f"cpwl_deep_dag node `{nid}` forbids smooth activation `{ak}`")
                if len(in_dims) != 1 or in_dims[0] != od:
                    errors.append(f"Activation node `{nid}` shape mismatch")
            elif op_kind == "add":
                if len(in_dims) != 2 or in_dims[0] != in_dims[1] or in_dims[0] != od:
                    errors.append(f"Add node `{nid}` shape mismatch")
            elif op_kind == "concat":
                if not in_dims or sum(in_dims) != od:
                    errors.append(f"Concat node `{nid}` shape mismatch")
            else:
                errors.append(f"Unsupported DAG op `{op_kind}`")
            dims[nid] = od
        if input_cnt != 1:
            errors.append(f"Expected 1 Input node, found {input_cnt}")
        out_node = body.get("output_node", "")
        if dims.get(out_node) != out_dim:
            errors.append(f"output_node `{out_node}` dim mismatch")
    elif ir_kind == "tensor_graph":
        nodes = body.get("nodes", [])
        shapes: dict[str, list[int]] = {}
        input_cnt = 0
        total_bytes = 0
        for idx, node in enumerate(nodes):
            nid = node.get("id", "")
            sh = node.get("shape", [])
            if not nid or nid in shapes:
                errors.append(f"Invalid or duplicate TensorGraph node id `{nid}`")
                continue
            if not isinstance(sh, list) or not sh or any(not isinstance(d, int) or d < 1 for d in sh):
                errors.append(f"Invalid shape {sh} in node `{nid}`")
                continue
            numel = 1
            for d in sh:
                numel *= d
            total_bytes += numel * 8
            in_shapes: list[list[int]] = []
            for inp in node.get("inputs", []):
                if inp not in shapes:
                    errors.append(f"TensorGraph node `{nid}` references unknown/non-topological input `{inp}`")
                else:
                    in_shapes.append(shapes[inp])
            op = node.get("op", {})
            okind = op.get("op")
            if okind == "input":
                input_cnt += 1
                if numel != in_dim:
                    errors.append(f"Input node `{nid}` numel mismatch")
            elif okind == "constant":
                vals = op.get("values", [])
                if len(vals) != numel:
                    errors.append(f"Constant node `{nid}` values length mismatch")
                for j, v in enumerate(vals):
                    _check_finite_no_neg_zero(v, f"nodes[{idx}].values[{j}]", errors)
            elif okind == "mat_mul":
                if len(in_shapes) != 2 or len(in_shapes[0]) != 2 or len(in_shapes[1]) != 2 or len(sh) != 2:
                    errors.append(f"MatMul node `{nid}` requires 2D tensors")
                elif in_shapes[0][1] != in_shapes[1][0] or sh[0] != in_shapes[0][0] or sh[1] != in_shapes[1][1]:
                    errors.append(f"MatMul node `{nid}` shape mismatch")
            elif okind in ("add", "mul"):
                if len(in_shapes) != 2 or in_shapes[0] != in_shapes[1] or in_shapes[0] != sh:
                    errors.append(f"Binary node `{nid}` shape mismatch")
            elif okind == "scale":
                _check_finite_no_neg_zero(op.get("factor"), f"nodes[{idx}].factor", errors)
                if len(in_shapes) != 1 or in_shapes[0] != sh:
                    errors.append(f"Scale node `{nid}` shape mismatch")
            elif okind == "transpose2_d":
                if len(in_shapes) != 1 or len(in_shapes[0]) != 2 or len(sh) != 2 or sh != [in_shapes[0][1], in_shapes[0][0]]:
                    errors.append(f"Transpose2D node `{nid}` shape mismatch")
            elif okind == "concat_last_axis":
                if not in_shapes or len(sh) != 2 or any(len(s) != 2 or s[0] != sh[0] for s in in_shapes) or sum(s[1] for s in in_shapes) != sh[1]:
                    errors.append(f"ConcatLastAxis node `{nid}` shape mismatch")
            elif okind == "activation":
                if op.get("activation", {}).get("kind") not in ("identity", "relu"):
                    has_smooth = True
                if len(in_shapes) != 1 or in_shapes[0] != sh:
                    errors.append(f"Activation node `{nid}` shape mismatch")
            elif okind in ("layer_norm", "rms_norm"):
                has_smooth = True
                _check_finite_no_neg_zero(op.get("eps"), f"nodes[{idx}].eps", errors)
                if len(in_shapes) != 1 or in_shapes[0] != sh or len(sh) != 2:
                    errors.append(f"Norm node `{nid}` shape mismatch")
            elif okind == "softmax":
                has_smooth = True
                if len(in_shapes) != 1 or in_shapes[0] != sh or len(sh) != 2:
                    errors.append(f"Softmax node `{nid}` shape mismatch")
            elif okind in ("scaled_dot_product_attention", "causal_scaled_dot_product_attention"):
                has_smooth = True
                if len(in_shapes) != 3 or any(len(s) != 2 for s in in_shapes) or len(sh) != 2:
                    errors.append(f"Attention node `{nid}` requires 3 2D inputs")
                else:
                    sq, dk = in_shapes[0]
                    sk, dk2 = in_shapes[1]
                    sk2, dv = in_shapes[2]
                    if dk != dk2 or sk != sk2 or sh != [sq, dv] or (okind == "causal_scaled_dot_product_attention" and sq != sk):
                        errors.append(f"Attention node `{nid}` shape mismatch")
            elif okind == "gaussian_noise":
                has_smooth = True
                _check_finite_no_neg_zero(op.get("mean"), f"nodes[{idx}].mean", errors)
                _check_finite_no_neg_zero(op.get("std"), f"nodes[{idx}].std", errors)
            else:
                errors.append(f"Unsupported TensorGraph op `{okind}`")
            shapes[nid] = sh
        if input_cnt != 1:
            errors.append(f"Expected 1 Input node in TensorGraph, found {input_cnt}")
        budget = body.get("memory_budget_bytes")
        if budget is not None and total_bytes > budget:
            errors.append(f"TensorGraph static memory {total_bytes} > memory_budget_bytes={budget}")
        out_node = body.get("output_node", "")
        if out_node not in shapes:
            errors.append(f"output_node `{out_node}` not found")
        else:
            onum = 1
            for d in shapes[out_node]:
                onum *= d
            if onum != out_dim:
                errors.append(f"output_node `{out_node}` numel {onum} != output_dim {out_dim}")

    claimed = guar.get("claimed_level", "unverified")
    effective = claimed
    if guar.get("outside_domain_guarantee") != "none_unknown":
        errors.append("outside_domain_guarantee must be `none_unknown`")
    if guar.get("formal_proof_status") not in ("lean_algebraic_core_only", "unproven"):
        errors.append(f"Overclaimed formal_proof_status `{guar.get('formal_proof_status')}`")
    if claimed == "analytic_exact":
        if neg_bound > 0.0 or (sem.get("approx_error_bound") or 0.0) > 0.0 or has_smooth or ir_kind == "smooth_hybrid":
            errors.append("Overclaimed `analytic_exact` on smooth or bounded-error NEIR v2")
            effective = "within_tolerance"

    digest_val = doc.get("content_digest_sha256", "")
    digest_ok = isinstance(digest_val, str) and digest_val.startswith("sha256:") and len(digest_val) == 71
    if not digest_ok:
        errors.append(f"Malformed content_digest_sha256 `{digest_val}`")
    elif raw_text is not None:
        marker = f'"content_digest_sha256": "{digest_val}"'
        if marker not in raw_text:
            errors.append("Non-canonical NEIR v2 formatting: canonical content_digest_sha256 not found")
            digest_ok = False
        else:
            blanked = raw_text.replace(marker, '"content_digest_sha256": ""', 1)
            recomputed = sha256_prefixed(blanked.encode("utf-8"))
            if recomputed != digest_val:
                errors.append(f"content_digest_sha256 mismatch: file `{digest_val}`, recomputed `{recomputed}`")
                digest_ok = False
    else:
        digest_ok = False

    return {
        "valid": len(errors) == 0,
        "content_digest_verified": digest_ok,
        "ir_kind": ir_kind,
        "claimed_guarantee_level": claimed,
        "effective_guarantee_level": effective,
        "warnings": warnings,
        "errors": errors,
    }


def load_neir_v2(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = Path(path).read_text(encoding="utf-8")
    doc = parse_strict_json(raw)
    rep = verify_neir_v2_dict(doc, raw_text=raw)
    if not rep["valid"]:
        raise ValueError(f"Invalid NEIR v2 `{path}`: {'; '.join(rep['errors'])}")
    return doc, rep


def evaluate_neir_v2_vec(doc: dict[str, Any], x: list[float]) -> list[float]:
    """Standalone bias-first left-fold vector-output NEIR v2 interpreter."""
    in_dim = doc["function"]["input_dim"]
    out_dim = doc["function"]["output_dim"]
    if len(x) != in_dim:
        raise ValueError(f"Expected input dim {in_dim}, got {len(x)}")
    for j, v in enumerate(x):
        if not math.isfinite(v):
            raise ValueError(f"Non-finite input x[{j}]={v}")

    body = doc["body"]
    kind = doc["ir_kind"]
    if kind == "cpwl_multi_output":
        out = [0.0] * out_dim
        for o in range(out_dim):
            acc = float(body["global_b"][o])
            for j in range(in_dim):
                acc += float(body["global_a"][o][j]) * float(x[j])
            out[o] = acc
        for p in body["planes"]:
            z = float(p["offset"])
            for j in range(in_dim):
                z += float(p["normal"][j]) * float(x[j])
            if z > 0.0:
                for o in range(out_dim):
                    out[o] += float(p["output_slopes"][o]) * z
        return [0.0 if v == 0.0 else v for v in out]

    if kind in ("cpwl_deep_dag", "smooth_hybrid"):
        vals: dict[str, list[float]] = {}
        for node in body["nodes"]:
            op = node["op"]
            op_kind = op["op"]
            if op_kind == "input":
                vals[node["id"]] = [float(v) for v in x]
            elif op_kind == "affine":
                inp = vals[node["inputs"][0]]
                idim = op["in_dim"]
                odim = op["out_dim"]
                w = op["weight"]
                b = op["bias"]
                nxt = [0.0] * odim
                for r in range(odim):
                    base = r * idim
                    acc = float(b[r])
                    for c in range(idim):
                        acc += float(w[base + c]) * inp[c]
                    nxt[r] = 0.0 if acc == 0.0 else acc
                vals[node["id"]] = nxt
            elif op_kind == "activation":
                inp = vals[node["inputs"][0]]
                act = op["activation"]
                vals[node["id"]] = [
                    0.0 if (y := _eval_dag_activation(act, z)) == 0.0 else y for z in inp
                ]
            elif op_kind == "add":
                a = vals[node["inputs"][0]]
                b = vals[node["inputs"][1]]
                vals[node["id"]] = [0.0 if (s := va + vb) == 0.0 else s for va, vb in zip(a, b)]
            elif op_kind == "concat":
                cat: list[float] = []
                for inp_id in node["inputs"]:
                    cat.extend(vals[inp_id])
                vals[node["id"]] = cat
            else:
                raise ValueError(f"Unsupported DAG op `{op_kind}`")
        return vals[body["output_node"]]

    if kind == "tensor_graph":
        def _row_softmax(a: list[float], rows: int, cols: int) -> list[float]:
            out = [0.0] * (rows * cols)
            for r in range(rows):
                base = r * cols
                mv = max(a[base:base + cols])
                se = 0.0
                for c in range(cols):
                    e = math.exp(a[base + c] - mv)
                    out[base + c] = e
                    se += e
                for c in range(cols):
                    y = out[base + c] / se
                    out[base + c] = 0.0 if y == 0.0 else y
            return out

        tvals: dict[str, tuple[list[int], list[float]]] = {}
        for node in body["nodes"]:
            op = node["op"]
            ok = op["op"]
            sh = node["shape"]
            if ok == "input":
                data = [float(v) for v in x]
            elif ok == "constant":
                data = [float(v) for v in op["values"]]
            elif ok == "mat_mul":
                sha, a = tvals[node["inputs"][0]]
                shb, b = tvals[node["inputs"][1]]
                m, k, n = sha[0], sha[1], shb[1]
                data = [0.0] * (m * n)
                for i in range(m):
                    for j in range(n):
                        acc = 0.0
                        for p in range(k):
                            acc += a[i * k + p] * b[p * n + j]
                        data[i * n + j] = 0.0 if acc == 0.0 else acc
            elif ok == "add":
                _, a = tvals[node["inputs"][0]]
                _, b = tvals[node["inputs"][1]]
                data = [0.0 if (s := u + v) == 0.0 else s for u, v in zip(a, b)]
            elif ok == "mul":
                _, a = tvals[node["inputs"][0]]
                _, b = tvals[node["inputs"][1]]
                data = [0.0 if (p := u * v) == 0.0 else p for u, v in zip(a, b)]
            elif ok == "scale":
                _, a = tvals[node["inputs"][0]]
                fac = float(op["factor"])
                data = [0.0 if (p := u * fac) == 0.0 else p for u in a]
            elif ok == "transpose2_d":
                sha, a = tvals[node["inputs"][0]]
                r, c = sha
                data = [0.0] * (r * c)
                for i in range(r):
                    for j in range(c):
                        data[j * r + i] = a[i * c + j]
            elif ok == "concat_last_axis":
                rows, tcols = sh
                data = [0.0] * (rows * tcols)
                coff = 0
                for inp_id in node["inputs"]:
                    sha, a = tvals[inp_id]
                    c = sha[1]
                    for r in range(rows):
                        for j in range(c):
                            data[r * tcols + coff + j] = a[r * c + j]
                    coff += c
            elif ok == "activation":
                _, a = tvals[node["inputs"][0]]
                act = op["activation"]
                data = [0.0 if (y := _eval_dag_activation(act, z)) == 0.0 else y for z in a]
            elif ok == "layer_norm":
                sha, a = tvals[node["inputs"][0]]
                rows, cols = sha
                eps = float(op["eps"])
                data = [0.0] * (rows * cols)
                for r in range(rows):
                    base = r * cols
                    mean = sum(a[base:base + cols]) / cols
                    var = sum((a[base + c] - mean) ** 2 for c in range(cols)) / cols
                    inv_std = 1.0 / math.sqrt(var + eps)
                    for c in range(cols):
                        y = (a[base + c] - mean) * inv_std
                        data[base + c] = 0.0 if y == 0.0 else y
            elif ok == "rms_norm":
                sha, a = tvals[node["inputs"][0]]
                rows, cols = sha
                eps = float(op["eps"])
                data = [0.0] * (rows * cols)
                for r in range(rows):
                    base = r * cols
                    msq = sum(a[base + c] ** 2 for c in range(cols)) / cols
                    inv_rms = 1.0 / math.sqrt(msq + eps)
                    for c in range(cols):
                        y = a[base + c] * inv_rms
                        data[base + c] = 0.0 if y == 0.0 else y
            elif ok == "softmax":
                sha, a = tvals[node["inputs"][0]]
                data = _row_softmax(a, sha[0], sha[1])
            elif ok == "scaled_dot_product_attention":
                shq, q = tvals[node["inputs"][0]]
                shk, k = tvals[node["inputs"][1]]
                shv, v = tvals[node["inputs"][2]]
                sq, dk, sk, dv = shq[0], shq[1], shk[0], shv[1]
                sc = 1.0 / math.sqrt(dk)
                scores = [0.0] * (sq * sk)
                for i in range(sq):
                    for j in range(sk):
                        acc = 0.0
                        for p in range(dk):
                            acc += q[i * dk + p] * k[j * dk + p]
                        scores[i * sk + j] = acc * sc
                w = _row_softmax(scores, sq, sk)
                data = [0.0] * (sq * dv)
                for i in range(sq):
                    for j in range(dv):
                        acc = 0.0
                        for p in range(sk):
                            acc += w[i * sk + p] * v[p * dv + j]
                        data[i * dv + j] = 0.0 if acc == 0.0 else acc
            elif ok == "causal_scaled_dot_product_attention":
                shq, q = tvals[node["inputs"][0]]
                _, k = tvals[node["inputs"][1]]
                shv, v = tvals[node["inputs"][2]]
                seq, dk, dv = shq[0], shq[1], shv[1]
                sc = 1.0 / math.sqrt(dk)
                w = [0.0] * (seq * seq)
                for i in range(seq):
                    row = []
                    for j in range(i + 1):
                        acc = 0.0
                        for p in range(dk):
                            acc += q[i * dk + p] * k[j * dk + p]
                        row.append(acc * sc)
                    mv = max(row)
                    exps = [math.exp(s - mv) for s in row]
                    se = sum(exps)
                    for j in range(i + 1):
                        w[i * seq + j] = exps[j] / se
                data = [0.0] * (seq * dv)
                for i in range(seq):
                    for j in range(dv):
                        acc = 0.0
                        for p in range(i + 1):
                            acc += w[i * seq + p] * v[p * dv + j]
                        data[i * dv + j] = 0.0 if acc == 0.0 else acc
            elif ok == "gaussian_noise":
                m_lcg = 2147483647
                a_lcg = 48271
                seed = int(op["seed"])
                s = abs(seed) % (m_lcg - 1)
                state = s + 1
                mean = float(op["mean"])
                std = float(op["std"])
                numel = 1
                for d in sh:
                    numel *= d
                data = []
                for _ in range(numel):
                    state = (state * a_lcg) % m_lcg
                    u1 = max(state / m_lcg, 1.0e-12)
                    state = (state * a_lcg) % m_lcg
                    u2 = state / m_lcg
                    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(math.tau * u2)
                    y = mean + std * z
                    data.append(0.0 if y == 0.0 else y)
            else:
                raise ValueError(f"Unsupported TensorGraph op `{ok}`")
            tvals[node["id"]] = (sh, data)
        return tvals[body["output_node"]][1]

    raise ValueError(f"Unsupported NEIR v2 ir_kind `{kind}`")
