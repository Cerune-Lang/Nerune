"""Milestone 3: IR-Guided & Tool-Augmented Verified-iWSP 4-Arm Ablation Runner.

Evaluates 4 controlled arms on a 10-task benchmark (T1-T7 from Verified-iWSP +
T8-T10 iWSP-inspired shared algorithm primitives: max2, 2D weighted L1, and
Banach-contractive looped filter), all judged by Nerune's fail-closed continuous
SISM `DifferentialZonotope` verifier:

  - `arm1_finite_grid`: iWSP-style sparse `grid_n=3` scalar pass/fail only
    (audited post-hoc by SISM to measure empirical CE22 false passes).
  - `arm2_cegis_sism`: Continuous SISM + `witness_bundle` multi-point feedback
    (PR #9 baseline; no IR simplifier, no numeric solver tool).
  - `arm3_ir_simplified_cegis`: Adds `nerune-neir simplify --audit-identifiability`
    between turns, feeding back the certified canonical simplified Cerune program,
    parameter/depth compression, cancelled knots, and hidden-symmetry deficit
    (directly targeting CE26 complexity inflation).
  - `arm4_tool_augmented_ir_cegis`: Neuro-symbolic responsibility split where the
    LLM owns discrete Cerune structure & F2/syntax repair, while a pure-NumPy
    numeric solver tool fits float literals ONLY on cumulative observed verifier
    witnesses (ZERO access to hidden `spec_source`), followed by `nerune-neir
    simplify` and mandatory fail-closed SISM certification.

Zero third-party dependencies beyond NumPy + Python stdlib.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from run_verified_iwsp_real_llm import (  # noqa: E402
    DEFAULT_NERUNE_NEIR_BIN,
    IwspTask,
    RELU_HELPER,
    build_default_tasks,
    call_openai_chat_completion,
    extract_cerune_code,
    format_feedback,
    run_nerune_verified_iwsp,
)

DEFAULT_M3_OUT_PATH = THIS_DIR / "observations_m3_iwsp_ablation_local.json"

ARM_NAMES = (
    "arm1_finite_grid",
    "arm2_cegis_sism",
    "arm3_ir_simplified_cegis",
    "arm4_tool_augmented_ir_cegis",
)


def build_m3_tasks() -> list[IwspTask]:
    """10 scientifically clean tasks (T1-T7 + T8-T10 iWSP-inspired shared tasks).

    Hidden target numeric constants are NEVER disclosed in prompt descriptions.
    """
    base_tasks = build_default_tasks()
    deep_syntax = base_tasks[0].syntax_note
    loop_syntax = base_tasks[5].syntax_note

    extra_tasks = [
        IwspTask(
            task_id="T8_iwsp_max2_affine_synth",
            track="A_deep",
            mode="deep",
            title="iWSP shared primitive: 2D shifted max(x0, x1) affine repair",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64, x1: f64) -> f64 {\n"
                "    return x1 + 1.0 * relu(x0 - x1) + 0.35;\n"
                "}\n"
            ),
            spec_fn="spec_fn",
            cand_fn="cand_fn",
            lo=[-1.0, -1.0],
            hi=[1.0, 1.0],
            eps=1.0e-3,
            max_boxes=256,
            max_depth=4,
            grid_n=3,
            starter_source=(
                f"{RELU_HELPER}\n\n"
                "fn cand_fn(x0: f64, x1: f64) -> f64 {\n"
                "    return x1 + 0.5 * relu(x0 - x1) - 0.1;\n"
                "}\n"
            ),
            prompt_description=(
                "Repair the comparison gain `a` and offset `b` in the 2D max-comparison primitive "
                "`cand_fn(x0, x1) = x1 + a * relu(x0 - x1) + b` so it matches the hidden continuous "
                "specification on `(x0, x1) in [-1.0, 1.0]^2` within `eps = 1e-3`. "
                "Infer `a` and `b` strictly from verifier feedback."
            ),
            syntax_note=deep_syntax,
            tags=["deep", "iwsp_shared", "2d", "max2"],
        ),
        IwspTask(
            task_id="T9_iwsp_2d_abs_l1_synth",
            track="A_deep",
            mode="deep",
            title="iWSP shared primitive: 2D weighted L1 distance repair",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64, x1: f64) -> f64 {\n"
                "    return 1.2 * relu(x0 - 0.25) + 1.2 * relu(0.25 - x0) "
                "+ 0.8 * relu(x1 + 0.3) + 0.8 * relu(-0.3 - x1) - 0.5;\n"
                "}\n"
            ),
            spec_fn="spec_fn",
            cand_fn="cand_fn",
            lo=[-1.0, -1.0],
            hi=[1.0, 1.0],
            eps=1.0e-3,
            max_boxes=256,
            max_depth=4,
            grid_n=3,
            starter_source=(
                f"{RELU_HELPER}\n\n"
                "fn cand_fn(x0: f64, x1: f64) -> f64 {\n"
                "    return 1.0 * relu(x0 - 0.0) + 1.0 * relu(0.0 - x0) "
                "+ 1.0 * relu(x1 - 0.0) + 1.0 * relu(0.0 - x1) - 0.1;\n"
                "}\n"
            ),
            prompt_description=(
                "Repair the weights, centers, and offset in the 2D weighted L1 distance circuit "
                "`cand_fn(x0, x1) = a * (relu(x0 - t0) + relu(t0 - x0)) + b * (relu(x1 - t1) + relu(t1 - x1)) - c` "
                "(written as expanded sums of `relu(...)`) so it matches the hidden continuous specification "
                "on `(x0, x1) in [-1.0, 1.0]^2` within `eps = 1e-3`. "
                "Infer all constants strictly from verifier feedback."
            ),
            syntax_note=deep_syntax,
            tags=["deep", "iwsp_shared", "2d", "l1_abs", "multi_param"],
        ),
        IwspTask(
            task_id="T10_iwsp_looped_contractive_filter",
            track="B_looped",
            mode="looped",
            title="iWSP shared primitive: Banach-contractive 4-step looped ReLU filter",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64) -> f64 {\n"
                "    mut h: f64 = 0.4 * x0 - 0.15;\n"
                "    mut t: i64 = 0;\n"
                "    while t < 4 {\n"
                "        h = 0.5 * relu(h + 0.35) + 0.3 * relu(x0 - 0.15) - 0.1;\n"
                "        t = t + 1;\n"
                "    }\n"
                "    return h;\n"
                "}\n"
            ),
            spec_fn="spec_fn",
            cand_fn="cand_fn",
            lo=[-1.0],
            hi=[1.0],
            eps=1.0e-3,
            max_boxes=256,
            max_depth=4,
            grid_n=3,
            starter_source=(
                f"{RELU_HELPER}\n\n"
                "fn cand_fn(x0: f64) -> f64 {\n"
                "    mut h: f64 = 0.4 * x0 + 0.1;\n"
                "    mut t: i64 = 0;\n"
                "    while t < 4 {\n"
                "        h = 0.3 * relu(h + 0.1) + 0.5 * relu(x0 - 0.0) + 0.05;\n"
                "        t = t + 1;\n"
                "    }\n"
                "    return h;\n"
                "}\n"
            ),
            prompt_description=(
                "Repair the prelude offset and shared-block constants in the Banach-contractive 4-step "
                "weight-tied looped filter `h = 0.4 * x0 + b0; while t < 4 { h = a1 * relu(h + c1) + "
                "a2 * relu(x0 - c2) + b1; t = t + 1; } return h;` so it matches the hidden continuous "
                "specification on `x0 in [-1.0, 1.0]` within `eps = 1e-3`. "
                "Infer all constants strictly from verifier feedback."
            ),
            syntax_note=loop_syntax,
            tags=["looped", "iwsp_shared", "1d", "banach_contraction", "weight_tied"],
        ),
    ]
    return base_tasks + extra_tasks


# ---------------------------------------------------------------------------
# Semantic-IR Simplifier Bridge (`nerune-neir simplify`)
# ---------------------------------------------------------------------------


def run_nerune_simplify(
    *,
    bin_path: Path,
    candidate_source: str,
    fn_name: str,
    lo: list[float],
    hi: list[float],
    eps: float = 1.0e-9,
    max_boxes: int = 512,
    max_depth: int = 10,
) -> dict[str, Any]:
    """Invokes `nerune-neir simplify --audit-identifiability` on a pure deep Cerune candidate."""
    with tempfile.TemporaryDirectory(prefix="nerune_simp_") as td:
        tmp = Path(td)
        cand_path = tmp / "cand.ceru"
        out_src = tmp / "simplified.ceru"
        cand_path.write_text(candidate_source, encoding="utf-8")
        cmd = [
            str(bin_path),
            "simplify",
            "--input",
            str(cand_path),
            "--fn",
            fn_name,
            "--lo",
            ",".join(str(v) for v in lo),
            "--hi",
            ",".join(str(v) for v in hi),
            "--eps",
            str(eps),
            "--max-boxes",
            str(max_boxes),
            "--max-depth",
            str(max_depth),
            "--audit-identifiability",
            "--out-source",
            str(out_src),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            return {
                "available": False,
                "error": (proc.stderr or proc.stdout).strip()[:400],
                "simplify_latency_ms": round(elapsed_ms, 2),
            }
        data = json.loads(proc.stdout)
        simp = data.get("simplify_report") or data.get("simplify") or data
        rw = simp.get("rewrites") or {}
        id_b = data.get("identifiability_before") or {}
        id_a = data.get("identifiability_after") or {}
        simplified_source = (
            out_src.read_text(encoding="utf-8")
            if out_src.is_file()
            else data.get("reconstructed_cerune_source")
        )
        return {
            "available": True,
            "certified": bool(simp.get("certified")),
            "fail_closed_reverted": bool(simp.get("fail_closed_reverted")),
            "original_params": int(simp.get("original_params", 0)),
            "simplified_params": int(simp.get("simplified_params", 0)),
            "param_compression_ratio": float(simp.get("param_compression_ratio", 1.0)),
            "original_depth": int(simp.get("original_depth", 0)),
            "simplified_depth": int(simp.get("simplified_depth", 0)),
            "max_diff_ub": simp.get("max_diff_ub"),
            "cancelled_knots_removed": int(rw.get("cancelled_knots_removed", 0)),
            "collinear_bundles_merged": int(rw.get("collinear_bundles_merged", 0)),
            "depth_collapse_applied": bool(rw.get("depth_collapse_applied", False)),
            "depth_collapse_refused_reason": rw.get("depth_collapse_refused_reason"),
            "deficit_before": id_b.get("hidden_symmetry_deficit"),
            "deficit_after": id_a.get("hidden_symmetry_deficit"),
            "simplified_source": simplified_source,
            "simplify_latency_ms": round(elapsed_ms, 2),
        }


# ---------------------------------------------------------------------------
# Pure-NumPy Restricted Cerune Evaluator & Witness-Only Numeric Constant Solver
# (ZERO access to hidden `spec_source` — operates ONLY on observed witnesses!)
# ---------------------------------------------------------------------------

_FLOAT_LIT_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+\.\d+(?:[eE][+-]?\d+)?)(?![A-Za-z0-9_])")
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_PARAM_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*f64")
_WHILE_RE = re.compile(r"^\s*while\s+([A-Za-z_][A-Za-z0-9_]*)\s*<\s*(\d+)\s*\{\s*$")
_DECL_F64_RE = re.compile(
    r"^\s*(?:(?:let|mut)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:\s*f64\s*=\s*(.+?)\s*;\s*$"
)
_DECL_I64_RE = re.compile(
    r"^\s*(?:(?:let|mut)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:\s*i64\s*=\s*(\d+)\s*;\s*$"
)
_ASSIGN_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*;\s*$")
_RETURN_RE = re.compile(r"^\s*return\s+(.+?)\s*;\s*$")


def _extract_fn_span(source: str, fn_name: str) -> tuple[int, int, int, list[str]] | None:
    """Finds `(fn_start, body_open_brace, body_close_brace, param_names)` for `fn <fn_name>(...)`."""
    pat = re.compile(rf"\bfn\s+{re.escape(fn_name)}\s*\(([^)]*)\)\s*->\s*f64\s*\{{")
    m = pat.search(source)
    if not m:
        return None
    params = _PARAM_RE.findall(m.group(1))
    open_idx = m.end() - 1
    depth = 0
    for idx in range(open_idx, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return m.start(), open_idx, idx, params
    return None


def _validate_safe_expr_ast(node: ast.AST, allowed_names: set[str]) -> bool:
    """Strictly validates that an expression AST contains only pure arithmetic + `relu` calls."""
    if isinstance(node, ast.Expression):
        return _validate_safe_expr_ast(node.body, allowed_names)
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, ast.Name):
        return node.id in allowed_names
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, (ast.UAdd, ast.USub)) and _validate_safe_expr_ast(
            node.operand, allowed_names
        )
    if isinstance(node, ast.BinOp):
        return (
            isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div))
            and _validate_safe_expr_ast(node.left, allowed_names)
            and _validate_safe_expr_ast(node.right, allowed_names)
        )
    if isinstance(node, ast.Call):
        return (
            isinstance(node.func, ast.Name)
            and node.func.id == "relu"
            and len(node.args) == 1
            and not node.keywords
            and _validate_safe_expr_ast(node.args[0], allowed_names)
        )
    return False


def _compile_cerune_body_template(
    body_text: str,
    param_names: list[str],
    n_theta: int,
) -> Any | None:
    """Compiles a parameterized Cerune `cand_fn` body (with `__p0`, ..., `__p{k-1}`) into a
    fast, strictly-sandboxed Python callable `fn(xs, theta) -> float`.
    """
    clean_body = _LINE_COMMENT_RE.sub("", body_text)
    raw_lines = [ln.strip() for ln in clean_body.splitlines() if ln.strip()]

    py_lines = ["def _eval_cand(xs, theta):"]
    for idx, pname in enumerate(param_names):
        py_lines.append(f"    {pname} = float(xs[{idx}])")
    for idx in range(n_theta):
        py_lines.append(f"    __p{idx} = float(theta[{idx}])")

    allowed_names = set(param_names) | {f"__p{i}" for i in range(n_theta)} | {"relu"}
    indent = "    "
    in_while = False
    loop_var: str | None = None

    for ln in raw_lines:
        if ln == "}":
            if not in_while:
                return None
            in_while = False
            loop_var = None
            indent = "    "
            continue

        m_wh = _WHILE_RE.match(ln)
        if m_wh:
            if in_while:
                return None  # No nested while loops in pure subset
            loop_var = m_wh.group(1)
            bound = int(m_wh.group(2))
            if bound < 1 or bound > 64:
                return None
            py_lines.append(f"{indent}for _iter in range({bound}):")
            indent = "        "
            in_while = True
            continue

        m_i64 = _DECL_I64_RE.match(ln)
        if m_i64:
            # Loop counter initialization (e.g. `mut t: i64 = 0;`)
            continue

        m_f64 = _DECL_F64_RE.match(ln)
        if m_f64:
            vname, expr = m_f64.group(1), m_f64.group(2)
            try:
                tree = ast.parse(expr, mode="eval")
            except SyntaxError:
                return None
            if not _validate_safe_expr_ast(tree, allowed_names):
                return None
            allowed_names.add(vname)
            py_lines.append(f"{indent}{vname} = {expr}")
            continue

        m_ret = _RETURN_RE.match(ln)
        if m_ret:
            expr = m_ret.group(1)
            try:
                tree = ast.parse(expr, mode="eval")
            except SyntaxError:
                return None
            if not _validate_safe_expr_ast(tree, allowed_names):
                return None
            py_lines.append(f"{indent}return float({expr})")
            continue

        m_asg = _ASSIGN_RE.match(ln)
        if m_asg:
            vname, expr = m_asg.group(1), m_asg.group(2)
            if in_while and vname == loop_var:
                # Expect loop increment `t = t + 1;`
                if re.sub(r"\s+", "", expr) != f"{loop_var}+1":
                    return None
                continue
            if vname not in allowed_names:
                return None
            try:
                tree = ast.parse(expr, mode="eval")
            except SyntaxError:
                return None
            if not _validate_safe_expr_ast(tree, allowed_names):
                return None
            py_lines.append(f"{indent}{vname} = {expr}")
            continue

        # Any unsupported statement (e.g., `if`, unbounded `while h > 0.0`, etc.)
        return None

    if in_while:
        return None

    py_src = "\n".join(py_lines)
    gns: dict[str, Any] = {
        "__builtins__": {"float": float, "range": range},
        "relu": lambda z: z if z > 0.0 else 0.0,
    }
    try:
        exec(compile(py_src, "<cerune_sandbox>", "exec"), gns, gns)
    except Exception:
        return None
    return gns.get("_eval_cand")


def _extract_editable_literals(source: str, fn_name: str) -> dict[str, Any] | None:
    """Extracts float literals from `fn <fn_name>` and builds a template + safe evaluator."""
    span = _extract_fn_span(source, fn_name)
    if span is None:
        return None
    _, open_idx, close_idx, param_names = span
    body_raw = source[open_idx + 1 : close_idx]
    body_no_comments = _LINE_COMMENT_RE.sub("", body_raw)

    # Identify float literals inside `cand_fn` body (preserving signs by absorbing
    # unary `-` only when preceded by `(`, `=`, `,`, `return`, `*`, `/`, `+`, `-`).
    matches = list(_FLOAT_LIT_RE.finditer(body_no_comments))
    if not matches or len(matches) > 20:
        return None

    pieces: list[str] = []
    init_vals: list[float] = []
    spans_in_clean: list[tuple[int, int]] = []
    last_end = 0
    for idx, m in enumerate(matches):
        st, en = m.start(1), m.end(1)
        val = float(m.group(1))
        pieces.append(body_no_comments[last_end:st])
        pieces.append(f"__p{idx}")
        init_vals.append(val)
        spans_in_clean.append((st, en))
        last_end = en
    pieces.append(body_no_comments[last_end:])
    template_body = "".join(pieces)

    evaluator = _compile_cerune_body_template(template_body, param_names, len(init_vals))
    if evaluator is None:
        return None

    prefix = source[: open_idx + 1]
    suffix = source[close_idx:]
    return {
        "prefix": prefix,
        "suffix": suffix,
        "body_clean": body_no_comments,
        "spans": spans_in_clean,
        "init_vals": np.asarray(init_vals, dtype=np.float64),
        "param_names": param_names,
        "evaluator": evaluator,
    }


def _format_cerune_float(val: float) -> str:
    """Formats a finite Python float as a valid Cerune `f64` literal (always with `.`)."""
    if abs(val) < 1e-11:
        return "0.0"
    # Snap near-exact 4-decimal numbers cleanly
    r4 = round(val, 4)
    if abs(val - r4) < 1e-7:
        val = r4
    s = f"{val:.8g}"
    if "e" in s or "E" in s:
        s = f"{val:.8f}".rstrip("0")
        if s.endswith("."):
            s += "0"
    elif "." not in s:
        s += ".0"
    if s.startswith("-"):
        return f"({s})"
    return s


def _render_cerune_with_theta(extracted: dict[str, Any], theta: np.ndarray) -> str:
    body = extracted["body_clean"]
    spans = extracted["spans"]
    out_parts: list[str] = []
    last_end = 0
    for (st, en), val in zip(spans, theta.tolist()):
        out_parts.append(body[last_end:st])
        out_parts.append(_format_cerune_float(float(val)))
        last_end = en
    out_parts.append(body[last_end:])
    return extracted["prefix"] + "".join(out_parts) + extracted["suffix"]


def _nelder_mead_pure_numpy(
    obj_fn: Any,
    x0: np.ndarray,
    *,
    step_scale: float = 0.25,
    max_evals: int = 600,
    tol_f: float = 1e-18,
) -> tuple[np.ndarray, float]:
    """Deterministic pure-NumPy Nelder-Mead simplex minimizer (robust across ReLU kinks)."""
    n = int(x0.shape[0])
    simplex = np.zeros((n + 1, n), dtype=np.float64)
    simplex[0] = x0.copy()
    for i in range(n):
        pt = x0.copy()
        delta = step_scale * max(abs(float(x0[i])), 1.0)
        pt[i] += delta
        simplex[i + 1] = pt

    fvals = np.array([float(obj_fn(simplex[i])) for i in range(n + 1)], dtype=np.float64)
    evals = n + 1

    while evals < max_evals:
        order = np.argsort(fvals)
        simplex = simplex[order]
        fvals = fvals[order]
        if fvals[0] <= tol_f:
            break
        if float(np.max(np.abs(simplex[1:] - simplex[0]))) < 1e-11 and (fvals[-1] - fvals[0]) < 1e-16:
            break

        centroid = np.mean(simplex[:-1], axis=0)
        # Reflection
        xr = centroid + 1.0 * (centroid - simplex[-1])
        fr = float(obj_fn(xr))
        evals += 1
        if fvals[0] <= fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
            continue
        if fr < fvals[0]:
            # Expansion
            xe = centroid + 2.0 * (xr - centroid)
            fe = float(obj_fn(xe))
            evals += 1
            if fe < fr:
                simplex[-1], fvals[-1] = xe, fe
            else:
                simplex[-1], fvals[-1] = xr, fr
            continue
        # Contraction
        if fr < fvals[-1]:
            xc = centroid + 0.5 * (xr - centroid)
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid)
        fc = float(obj_fn(xc))
        evals += 1
        if fc < min(fr, fvals[-1]):
            simplex[-1], fvals[-1] = xc, fc
            continue
        # Shrink
        for i in range(1, n + 1):
            simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
            fvals[i] = float(obj_fn(simplex[i]))
            evals += 1

    best = int(np.argmin(fvals))
    return simplex[best].copy(), float(fvals[best])


def _damped_gauss_newton_polish(
    res_fn: Any,
    x0: np.ndarray,
    *,
    max_iters: int = 80,
) -> tuple[np.ndarray, float]:
    """Levenberg-Marquardt finite-difference polish with adaptive damping & SVD fallback."""
    x = x0.astype(np.float64).copy()
    n = int(x.shape[0])
    r = res_fn(x)
    cost = float(np.dot(r, r))
    lam = 1e-6
    fd_eps = 1e-6

    for _ in range(max_iters):
        if cost < 1e-22:
            break
        m = int(r.shape[0])
        jac = np.zeros((m, n), dtype=np.float64)
        for j in range(n):
            h = fd_eps * max(abs(float(x[j])), 1.0)
            xp = x.copy()
            xm = x.copy()
            xp[j] += h
            xm[j] -= h
            jac[:, j] = (res_fn(xp) - res_fn(xm)) / (2.0 * h)
        jtj = jac.T @ jac
        jtr = jac.T @ r
        diag = np.maximum(np.diag(jtj), 1e-10)
        accepted = False
        for _try in range(8):
            a_mat = jtj + lam * np.diag(diag) + (lam * 1e-4) * np.eye(n)
            try:
                step = -np.linalg.solve(a_mat, jtr)
            except np.linalg.LinAlgError:
                step, *_ = np.linalg.lstsq(a_mat, -jtr, rcond=1e-12)
            if not np.all(np.isfinite(step)):
                lam *= 10.0
                continue
            # Trust-region cap on huge singular-direction steps
            snorm = float(np.linalg.norm(step))
            if snorm > 2.0:
                step = step * (2.0 / snorm)
            x_new = np.clip(x + step, -20.0, 20.0)
            r_new = res_fn(x_new)
            c_new = float(np.dot(r_new, r_new))
            if c_new < cost:
                x, r, cost = x_new, r_new, c_new
                lam = max(lam * 0.25, 1e-12)
                accepted = True
                break
            lam *= 5.0
        if not accepted:
            break
    return x, cost


def fit_cerune_constants_on_witnesses(
    *,
    candidate_source: str,
    cand_fn: str,
    witnesses: list[tuple[list[float], float]],
    eps_target: float = 1.0e-3,
) -> dict[str, Any]:
    """Fits float literals inside `cand_fn` ONLY against observed verifier witnesses.

    ANTI-LEAKAGE GUARANTEE: This function does NOT take `task` or `spec_source`
    as input and NEVER queries any hidden oracle. Its output MUST still pass
    Nerune's fail-closed continuous SISM verifier.
    """
    t0 = time.perf_counter()
    if not witnesses:
        return {"available": False, "reason": "no_observed_witnesses", "solver_latency_ms": 0.0}

    extracted = _extract_editable_literals(candidate_source, cand_fn)
    if extracted is None:
        return {
            "available": False,
            "reason": "unsupported_or_literal_free_structure",
            "solver_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    ev = extracted["evaluator"]
    init_theta = extracted["init_vals"]
    n_p = int(init_theta.shape[0])
    xs_list = [w[0] for w in witnesses]
    ys_arr = np.array([float(w[1]) for w in witnesses], dtype=np.float64)

    def _residuals(theta: np.ndarray) -> np.ndarray:
        preds = np.empty(len(xs_list), dtype=np.float64)
        for i, x in enumerate(xs_list):
            v = float(ev(x, theta))
            if not math.isfinite(v):
                preds[i] = 1e6
            else:
                preds[i] = v
        return preds - ys_arr

    def _obj(theta: np.ndarray) -> float:
        if np.any(np.abs(theta) > 25.0):
            return 1e12 + float(np.sum(theta * theta))
        r = _residuals(theta)
        return float(np.dot(r, r)) + 1e-14 * float(np.dot(theta, theta))

    init_res = _residuals(init_theta)
    init_max_err = float(np.max(np.abs(init_res)))

    # Deterministic multi-start seeds derived strictly from observed witness values
    # (rounded to 7 decimals so 1-ULP platform float repr never scrambles the seed)
    canon_witnesses = [
        ([round(float(c), 7) for c in x], round(float(y), 7))
        for x, y in witnesses
    ]
    seed_bytes = json.dumps(canon_witnesses, sort_keys=True).encode("utf-8")
    seed_int = int(hashlib.sha256(seed_bytes).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_int)

    starts: list[np.ndarray] = [
        init_theta.copy(),
        np.zeros(n_p, dtype=np.float64),
        np.clip(init_theta + rng.normal(0.0, 0.35, size=n_p), -5.0, 5.0),
        np.clip(init_theta + rng.normal(0.0, 0.75, size=n_p), -5.0, 5.0),
        rng.uniform(-1.0, 1.0, size=n_p),
    ]

    best_theta = init_theta.copy()
    best_max_err = init_max_err
    best_mse = float(np.mean(init_res * init_res))

    nm_budget = min(3000, max(600, 350 * n_p))
    for st in starts:
        t_nm, _ = _nelder_mead_pure_numpy(_obj, st, step_scale=0.3, max_evals=nm_budget)
        t_pol, _ = _damped_gauss_newton_polish(_residuals, t_nm, max_iters=45)
        # Second NM+LM refinement cycle if still above tolerance (breaks kink stagnation)
        if float(np.max(np.abs(_residuals(t_pol)))) > 1e-6:
            t_nm2, _ = _nelder_mead_pure_numpy(
                _obj, t_pol, step_scale=0.08, max_evals=max(400, nm_budget // 2)
            )
            t_pol2, _ = _damped_gauss_newton_polish(_residuals, t_nm2, max_iters=45)
            cands_try = (t_nm, t_pol, t_nm2, t_pol2)
        else:
            cands_try = (t_nm, t_pol)
        for cand_t in cands_try:
            r_c = _residuals(cand_t)
            m_err = float(np.max(np.abs(r_c)))
            mse = float(np.mean(r_c * r_c))
            if (m_err < best_max_err - 1e-12) or (
                abs(m_err - best_max_err) <= 1e-12 and mse < best_mse
            ):
                best_theta = cand_t.copy()
                best_max_err = m_err
                best_mse = mse
        if best_max_err <= 1e-8:
            break

    # Global Differential Evolution escape + LM polish when non-convex ReLU/loop kinks stall NM
    for _de_round in range(2):
        if best_max_err <= eps_target * 0.5 or n_p < 2:
            break
        pop_n = min(36, max(20, 5 * n_p))
        pop = np.zeros((pop_n, n_p), dtype=np.float64)
        pop[0] = best_theta.copy()
        pop[1] = init_theta.copy()
        for idx in range(2, pop_n):
            if idx % 2 == 0:
                pop[idx] = np.clip(init_theta + rng.normal(0.0, 0.5, size=n_p), -3.0, 3.0)
            else:
                pop[idx] = rng.uniform(-1.2, 1.2, size=n_p)
        p_fit = np.array([_obj(pop[i]) for i in range(pop_n)], dtype=np.float64)
        for _gen in range(110):
            best_i = int(np.argmin(p_fit))
            if p_fit[best_i] <= 1e-14:
                break
            for i in range(pop_n):
                choices = [j for j in range(pop_n) if j != i]
                a, b, c = rng.choice(choices, size=3, replace=False)
                f_mut = float(rng.uniform(0.4, 0.9))
                donor = np.clip(pop[best_i] + f_mut * (pop[a] - pop[b]) + 0.3 * (pop[c] - pop[i]), -6.0, 6.0)
                mask = rng.random(n_p) < 0.7
                mask[int(rng.integers(0, n_p))] = True
                trial = np.where(mask, donor, pop[i])
                ft = _obj(trial)
                if ft < p_fit[i]:
                    pop[i] = trial
                    p_fit[i] = ft
        top_idxs = np.argsort(p_fit)[:3]
        for idx_top in top_idxs:
            de_cand = pop[int(idx_top)]
            t_pol_de, _ = _damped_gauss_newton_polish(_residuals, de_cand, max_iters=80)
            for cand_t in (de_cand, t_pol_de):
                r_c = _residuals(cand_t)
                m_err = float(np.max(np.abs(r_c)))
                mse = float(np.mean(r_c * r_c))
                if (m_err < best_max_err - 1e-12) or (
                    abs(m_err - best_max_err) <= 1e-12 and mse < best_mse
                ):
                    best_theta = cand_t.copy()
                    best_max_err = m_err
                    best_mse = mse
            if best_max_err <= 1e-8:
                break

    # Try clean decimal snapping (2 -> 3 -> 4 decimals) if it preserves witness accuracy
    snapped_theta = best_theta.copy()
    for dec in (2, 3, 4):
        t_snap = np.round(best_theta, dec)
        r_snap = _residuals(t_snap)
        if float(np.max(np.abs(r_snap))) <= max(best_max_err * 1.05, 1e-7) and float(
            np.max(np.abs(r_snap))
        ) <= min(eps_target * 0.25, 2.5e-4):
            snapped_theta = t_snap
            best_max_err = float(np.max(np.abs(r_snap)))
            break

    fitted_source = _render_cerune_with_theta(extracted, snapped_theta)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "available": True,
        "n_literals": n_p,
        "n_witnesses": len(witnesses),
        "init_witness_max_err": round(init_max_err, 8),
        "fitted_witness_max_err": round(best_max_err, 8),
        "improved": bool(best_max_err < init_max_err - 1e-6),
        "structure_looks_sufficient": bool(best_max_err <= eps_target),
        "fitted_source": fitted_source,
        "solver_latency_ms": round(elapsed_ms, 2),
    }


def _dedup_witnesses(
    witness_map: dict[tuple[float, ...], float],
    report: dict[str, Any],
) -> list[tuple[list[float], float]]:
    """Collects unique `(x, spec(x))` pairs ONLY from verifier report outputs."""
    items: list[dict[str, Any]] = []
    if report.get("counterexample"):
        items.append(report["counterexample"])
    for w in report.get("witness_bundle") or []:
        items.append(w)
    for w in items:
        xs = w.get("x") or []
        ya = w.get("output_a") or []
        if not xs or not ya:
            continue
        key = tuple(round(float(v), 7) for v in xs)
        witness_map[key] = float(ya[0])
    return [([float(v) for v in k], y) for k, y in sorted(witness_map.items())]


def _format_ir_audit_block(
    *,
    task: IwspTask,
    report: dict[str, Any],
    simp: dict[str, Any] | None,
) -> str:
    """Formats the M1 Semantic-IR canonicalization / contraction audit block for arm3 & arm4."""
    lines: list[str] = []
    if task.mode == "deep" and simp and simp.get("available"):
        orig_p = simp["original_params"]
        simp_p = simp["simplified_params"]
        orig_d = simp["original_depth"]
        simp_d = simp["simplified_depth"]
        ck = simp["cancelled_knots_removed"]
        db = simp.get("deficit_before")
        da = simp.get("deficit_after")
        lines.append(
            f"SEMANTIC_IR_AUDIT: certified={simp['certified']}, "
            f"params {orig_p}->{simp_p} ({simp['param_compression_ratio']:.2f}x), "
            f"depth {orig_d}->{simp_d}, cancelled_knots={ck}, "
            f"hidden_symmetry_deficit {db}->{da}"
        )
        if simp.get("depth_collapse_refused_reason"):
            lines.append(
                f"  depth_collapse_note: {simp['depth_collapse_refused_reason']}"
            )
        if (
            simp["certified"]
            and simp.get("simplified_source")
            and (simp_p < orig_p or simp_d < orig_d or ck > 0 or (db or 0) > 0)
        ):
            lines.append(
                "Canonical mathematically equivalent Cerune form (edit THIS minimal form "
                "instead of adding redundant layers/units):"
            )
            lines.append("```cerune")
            lines.append(simp["simplified_source"].strip())
            lines.append("```")
    elif task.mode == "looped" and report.get("compiled_params") is not None:
        lines.append(
            f"LOOPED_IR_AUDIT: compiled_params={report.get('compiled_params')}, "
            f"default_loops={report.get('default_loops')}, "
            f"step_lipschitz_ub={report.get('step_lipschitz_ub')}, "
            f"is_banach_contraction={report.get('is_banach_contraction')}"
        )
    return "\n".join(lines)


def run_m3_trial(
    *,
    base_url: str,
    api_key: str | None,
    bin_path: Path,
    model: str,
    task: IwspTask,
    arm: str,
    max_turns: int = 6,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout_sec: float = 120.0,
    max_inner_solver_rounds: int = 2,
) -> dict[str, Any]:
    """Executes one controlled M3 trial for `(model, arm, task)`."""
    if arm not in ARM_NAMES:
        raise ValueError(f"Unsupported M3 arm: {arm}")

    base_feedback_mode = (
        "finite_grid_scalar" if arm == "arm1_finite_grid" else "cegis_multi_witness"
    )
    use_ir_simplify = arm in ("arm3_ir_simplified_cegis", "arm4_tool_augmented_ir_cegis")
    use_numeric_solver = arm == "arm4_tool_augmented_ir_cegis"

    if use_numeric_solver:
        system_prompt = (
            "You are an expert weight-space programmer editing Cerune numerical functions in a "
            "Neuro-Symbolic Verified-iWSP loop. A deterministic numeric solver tool will "
            "automatically fit your float literals on observed verifier counterexamples, and "
            "Nerune's Semantic-IR simplifier + continuous SISM verifier will certify the result. "
            "Focus on giving a CLEAN, MINIMAL, STRUCTURALLY CORRECT Cerune program (valid syntax, "
            "explicit float literals for every tunable parameter/threshold, bounded `while t < R` "
            "loops, and minimal depth). Return ONLY a single ```cerune ... ``` code block."
        )
    elif use_ir_simplify:
        system_prompt = (
            "You are an expert weight-space programmer editing Cerune numerical functions in an "
            "IR-Guided CEGIS verification loop. When Nerune provides a canonical simplified "
            "Semantic-IR form, ALWAYS edit that minimal canonical form rather than stacking "
            "redundant hidden layers. Solve analytically from observed counterexample witnesses "
            "and return ONLY a single ```cerune ... ``` code block."
        )
    else:
        system_prompt = (
            "You are an expert weight-space programmer editing Cerune numerical functions in a "
            "CEGIS verification loop. Never guess blindly when verifier evidence is available; "
            "solve analytically from the observed errors and return ONLY a single ```cerune ... ``` block."
        )

    turn_instruction = (
        "Update the Cerune program to satisfy the specification and return ONLY "
        "a single fenced ```cerune ... ``` code block."
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    witness_history: list[dict[str, Any]] = []
    witness_map: dict[tuple[float, ...], float] = {}
    turns: list[dict[str, Any]] = []

    arm_accepted = False
    final_sound_accepted = False
    false_pass = False
    llm_calls = 0
    verifier_calls = 0
    simplify_calls = 0
    solver_calls = 0
    total_llm_ms = 0.0
    total_verifier_ms = 0.0
    total_simplify_ms = 0.0
    total_solver_ms = 0.0
    prompt_tokens_total = 0
    completion_tokens_total = 0
    syntax_error_count = 0
    f2_rejection_count = 0
    repaired_from_f2 = False
    saw_f2 = False
    peak_raw_params = 0
    peak_simplified_params = 0
    total_cancelled_knots = 0
    final_report: dict[str, Any] | None = None
    final_simp: dict[str, Any] | None = None
    final_code: str | None = task.starter_source
    solved_via_solver = False
    error_note: str | None = None

    def _audit_ir_if_enabled(code: str, rep: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal simplify_calls, total_simplify_ms, peak_raw_params, peak_simplified_params, total_cancelled_knots
        cp = rep.get("compiled_params")
        if cp is not None:
            peak_raw_params = max(peak_raw_params, int(cp))
        if not use_ir_simplify or task.mode != "deep" or cp is None:
            return None
        simplify_calls += 1
        s = run_nerune_simplify(
            bin_path=bin_path,
            candidate_source=code,
            fn_name=task.cand_fn,
            lo=task.lo,
            hi=task.hi,
        )
        total_simplify_ms += s.get("simplify_latency_ms", 0.0)
        if s.get("available"):
            peak_raw_params = max(peak_raw_params, int(s["original_params"]))
            peak_simplified_params = max(peak_simplified_params, int(s["simplified_params"]))
            total_cancelled_knots += int(s.get("cancelled_knots_removed", 0))
        return s

    # Turn 0: evaluate starter program (never invokes solver before Turn 1 LLM call!)
    if task.starter_source is not None:
        rep0 = run_nerune_verified_iwsp(
            bin_path=bin_path, task=task, candidate_source=task.starter_source
        )
        verifier_calls += 1
        total_verifier_ms += rep0.get("verifier_latency_ms", 0.0)
        if rep0.get("counterexample"):
            witness_history.append(rep0["counterexample"])
        _dedup_witnesses(witness_map, rep0)
        if rep0.get("failure_category") == "source_expressiveness_or_unsupported_construct":
            saw_f2 = True
            f2_rejection_count += 1
        elif rep0.get("failure_category") == "source_syntax_or_type_error":
            syntax_error_count += 1

        simp0 = _audit_ir_if_enabled(task.starter_source, rep0)
        arm_ok0, fb0 = format_feedback(
            feedback_mode=base_feedback_mode,
            report=rep0,
            eps=task.eps,
            witness_history=witness_history,
        )
        ir_blk0 = _format_ir_audit_block(task=task, report=rep0, simp=simp0) if use_ir_simplify else ""
        full_fb0 = f"{fb0}\n{ir_blk0}".strip() if ir_blk0 else fb0
        final_report = rep0
        final_simp = simp0
        turns.append(
            {
                "turn": 0,
                "kind": "starter_eval",
                "code": task.starter_source,
                "verifier_report": rep0,
                "simplify_report": simp0,
                "arm_feedback": full_fb0,
                "arm_accepted": arm_ok0,
            }
        )
        if arm_ok0:
            arm_accepted = True
            final_sound_accepted = bool(rep0.get("accepted"))
            false_pass = arm_accepted and not final_sound_accepted
        else:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Task: {task.title}\n"
                        f"{task.prompt_description}\n\n"
                        f"{task.syntax_note}\n\n"
                        f"Current starter Cerune program:\n```cerune\n{task.starter_source.strip()}\n```\n\n"
                        f"Initial verifier feedback:\n{full_fb0}\n\n"
                        "Provide the corrected Cerune program."
                    ),
                }
            )
    else:
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Task: {task.title}\n"
                    f"{task.prompt_description}\n\n"
                    f"{task.syntax_note}\n\n"
                    "Provide your initial Cerune program."
                ),
            }
        )

    # CEGIS turns
    if not arm_accepted:
        for turn_idx in range(1, max_turns + 1):
            try:
                llm_res = call_openai_chat_completion(
                    base_url=base_url,
                    model=model,
                    messages=messages,
                    api_key=api_key,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_sec=timeout_sec,
                )
            except Exception as exc:
                error_note = f"{type(exc).__name__}: {exc}"
                turns.append({"turn": turn_idx, "kind": "llm_error", "error": error_note})
                break

            llm_calls += 1
            total_llm_ms += llm_res["latency_ms"]
            usage = llm_res.get("usage") or {}
            prompt_tokens_total += int(usage.get("prompt_tokens") or 0)
            completion_tokens_total += int(usage.get("completion_tokens") or 0)

            raw_content = llm_res["content"]
            code = extract_cerune_code(raw_content)
            final_code = code

            rep = run_nerune_verified_iwsp(
                bin_path=bin_path, task=task, candidate_source=code
            )
            verifier_calls += 1
            total_verifier_ms += rep.get("verifier_latency_ms", 0.0)
            if rep.get("counterexample"):
                witness_history.append(rep["counterexample"])
            obs_witnesses = _dedup_witnesses(witness_map, rep)

            fc = rep.get("failure_category")
            if fc == "source_syntax_or_type_error":
                syntax_error_count += 1
            elif fc == "source_expressiveness_or_unsupported_construct":
                saw_f2 = True
                f2_rejection_count += 1
            elif saw_f2 and rep.get("compiled_params") is not None:
                repaired_from_f2 = True

            simp = _audit_ir_if_enabled(code, rep)
            arm_ok, fb = format_feedback(
                feedback_mode=base_feedback_mode,
                report=rep,
                eps=task.eps,
                witness_history=witness_history,
            )

            solver_trace: list[dict[str, Any]] = []
            active_code = code
            active_rep = rep
            active_simp = simp

            # Arm 4: Witness-only numeric solver tool + IR simplify + fail-closed SISM gate
            if use_numeric_solver and (not arm_ok) and (rep.get("compiled_params") is not None):
                # Prefer simplified canonical Cerune structure if certified smaller
                seed_code = (
                    simp["simplified_source"]
                    if (
                        simp
                        and simp.get("available")
                        and simp.get("certified")
                        and simp.get("simplified_source")
                        and simp["simplified_params"] < simp["original_params"]
                    )
                    else code
                )
                for inner_r in range(1, max_inner_solver_rounds + 1):
                    if not obs_witnesses:
                        break
                    solver_calls += 1
                    sfit = fit_cerune_constants_on_witnesses(
                        candidate_source=seed_code,
                        cand_fn=task.cand_fn,
                        witnesses=obs_witnesses,
                        eps_target=task.eps,
                    )
                    total_solver_ms += sfit.get("solver_latency_ms", 0.0)
                    step_rec: dict[str, Any] = {
                        "inner_round": inner_r,
                        "available": sfit.get("available"),
                        "n_literals": sfit.get("n_literals"),
                        "n_witnesses": sfit.get("n_witnesses"),
                        "init_witness_max_err": sfit.get("init_witness_max_err"),
                        "fitted_witness_max_err": sfit.get("fitted_witness_max_err"),
                        "structure_looks_sufficient": sfit.get("structure_looks_sufficient"),
                        "solver_latency_ms": sfit.get("solver_latency_ms"),
                    }
                    if not sfit.get("available"):
                        step_rec["reason"] = sfit.get("reason")
                        solver_trace.append(step_rec)
                        break

                    fitted_code = str(sfit["fitted_source"])
                    # Optional IR simplify after fitting (collapses zeroed terms cleanly)
                    fitted_simp = None
                    eval_code = fitted_code
                    if task.mode == "deep":
                        simplify_calls += 1
                        fitted_simp = run_nerune_simplify(
                            bin_path=bin_path,
                            candidate_source=fitted_code,
                            fn_name=task.cand_fn,
                            lo=task.lo,
                            hi=task.hi,
                        )
                        total_simplify_ms += fitted_simp.get("simplify_latency_ms", 0.0)
                        if (
                            fitted_simp.get("available")
                            and fitted_simp.get("certified")
                            and fitted_simp.get("simplified_source")
                        ):
                            eval_code = str(fitted_simp["simplified_source"])

                    # Mandatory fail-closed continuous SISM verification
                    rep_fit = run_nerune_verified_iwsp(
                        bin_path=bin_path, task=task, candidate_source=eval_code
                    )
                    verifier_calls += 1
                    total_verifier_ms += rep_fit.get("verifier_latency_ms", 0.0)
                    if rep_fit.get("counterexample"):
                        witness_history.append(rep_fit["counterexample"])
                    obs_witnesses = _dedup_witnesses(witness_map, rep_fit)

                    step_rec["sism_accepted"] = bool(rep_fit.get("accepted"))
                    step_rec["sism_max_diff_ub"] = rep_fit.get("max_diff_ub")
                    step_rec["compiled_params"] = rep_fit.get("compiled_params")
                    solver_trace.append(step_rec)

                    # Keep fitted candidate if SISM accepted OR strictly lower max_diff_ub
                    prev_ub = active_rep.get("max_diff_ub")
                    new_ub = rep_fit.get("max_diff_ub")
                    if rep_fit.get("accepted") or (
                        new_ub is not None and (prev_ub is None or float(new_ub) < float(prev_ub))
                    ):
                        active_code = eval_code
                        active_rep = rep_fit
                        active_simp = fitted_simp if fitted_simp is not None else active_simp
                        seed_code = fitted_code  # Keep parameterized form for next inner fit

                    if rep_fit.get("accepted"):
                        arm_ok = True
                        solved_via_solver = True
                        fb = rep_fit["feedback_message"]
                        break

                if not arm_ok:
                    _, fb = format_feedback(
                        feedback_mode=base_feedback_mode,
                        report=active_rep,
                        eps=task.eps,
                        witness_history=witness_history,
                    )

            ir_blk = (
                _format_ir_audit_block(task=task, report=active_rep, simp=active_simp)
                if use_ir_simplify
                else ""
            )
            solver_blk = ""
            if use_numeric_solver and solver_trace and not arm_ok:
                last_st = solver_trace[-1]
                if last_st.get("available"):
                    suff = last_st.get("structure_looks_sufficient")
                    hint = (
                        "Your structure fit observed witnesses but SISM found a new counterexample — "
                        "check if a missing hinge/knot/literal or loop structure is needed."
                        if suff
                        else "Numeric fitting on your CURRENT structure could NOT fit the observed "
                        "witnesses — you MUST change the Cerune expression structure or add explicit "
                        "float-literal parameters/thresholds!"
                    )
                    solver_blk = (
                        f"NUMERIC_SOLVER_TOOL: fitted {last_st['n_literals']} literals on "
                        f"{last_st['n_witnesses']} observed witnesses -> "
                        f"witness_max_err={last_st['fitted_witness_max_err']} "
                        f"(sism_max_diff_ub={last_st.get('sism_max_diff_ub')}). {hint}"
                    )
                else:
                    solver_blk = (
                        f"NUMERIC_SOLVER_TOOL: skipped ({last_st.get('reason')}). "
                        "Ensure valid pure Cerune syntax with explicit float literals."
                    )

            fb_parts = [p for p in (fb, ir_blk, solver_blk) if p]
            full_fb = "\n".join(fb_parts)

            final_code = active_code
            final_report = active_rep
            final_simp = active_simp

            turns.append(
                {
                    "turn": turn_idx,
                    "kind": "llm_turn",
                    "raw_response": raw_content,
                    "finish_reason": llm_res.get("finish_reason"),
                    "usage": usage,
                    "llm_latency_ms": llm_res["latency_ms"],
                    "extracted_code": code,
                    "active_code": active_code,
                    "verifier_report": active_rep,
                    "simplify_report": active_simp,
                    "solver_trace": solver_trace,
                    "arm_feedback": full_fb,
                    "arm_accepted": arm_ok,
                }
            )
            if arm_ok:
                arm_accepted = True
                final_sound_accepted = bool(active_rep.get("accepted"))
                false_pass = arm_accepted and not final_sound_accepted
                break

            messages.append({"role": "assistant", "content": raw_content or code})
            messages.append(
                {
                    "role": "user",
                    "content": f"Turn {turn_idx} verifier feedback:\n{full_fb}\n\n{turn_instruction}",
                }
            )

    if final_report is not None and not arm_accepted:
        final_sound_accepted = bool(final_report.get("accepted"))

    if false_pass:
        outcome = "false_pass"
    elif arm_accepted and final_sound_accepted:
        outcome = "verified_pass"
    elif error_note is not None:
        outcome = "api_error"
    else:
        outcome = "unsolved_max_turns"

    return {
        "model": model,
        "arm": arm,
        "task_id": task.task_id,
        "track": task.track,
        "mode": task.mode,
        "tags": task.tags,
        "outcome": outcome,
        "arm_accepted": arm_accepted,
        "soundly_verified": final_sound_accepted,
        "false_pass": false_pass,
        "solved_via_solver": solved_via_solver,
        "llm_calls": llm_calls,
        "verifier_calls": verifier_calls,
        "simplify_calls": simplify_calls,
        "solver_calls": solver_calls,
        "turns_recorded": len(turns),
        "syntax_error_count": syntax_error_count,
        "f2_rejection_count": f2_rejection_count,
        "saw_f2": saw_f2,
        "repaired_from_f2": repaired_from_f2,
        "peak_raw_params": peak_raw_params,
        "peak_simplified_params": peak_simplified_params,
        "total_cancelled_knots": total_cancelled_knots,
        "final_max_diff_ub": final_report.get("max_diff_ub") if final_report else None,
        "final_finite_grid_max_err": (
            final_report.get("finite_grid_max_err") if final_report else None
        ),
        "final_compiled_params": final_report.get("compiled_params") if final_report else None,
        "final_hidden_depth": final_report.get("hidden_depth") if final_report else None,
        "final_simplified_params": (
            final_simp.get("simplified_params")
            if (final_simp and final_simp.get("available"))
            else None
        ),
        "final_deficit_after": (
            final_simp.get("deficit_after")
            if (final_simp and final_simp.get("available"))
            else None
        ),
        "final_step_lipschitz_ub": (
            final_report.get("step_lipschitz_ub") if final_report else None
        ),
        "final_is_banach_contraction": (
            final_report.get("is_banach_contraction") if final_report else None
        ),
        "total_llm_latency_ms": round(total_llm_ms, 2),
        "total_verifier_latency_ms": round(total_verifier_ms, 2),
        "total_simplify_latency_ms": round(total_simplify_ms, 2),
        "total_solver_latency_ms": round(total_solver_ms, 2),
        "prompt_tokens_total": prompt_tokens_total,
        "completion_tokens_total": completion_tokens_total,
        "final_code": final_code,
        "error": error_note,
        "turns": turns,
    }


def summarize_m3_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    by_key: dict[str, list[dict[str, Any]]] = {}
    for t in trials:
        k = f"{t['model']}|{t['arm']}"
        by_key.setdefault(k, []).append(t)

    rows_out: list[dict[str, Any]] = []
    for k, rows in sorted(by_key.items()):
        model, arm = k.split("|", 1)
        n = len(rows)
        n_v = sum(1 for r in rows if r["outcome"] == "verified_pass")
        n_fp = sum(1 for r in rows if r["outcome"] == "false_pass")
        n_acc = sum(1 for r in rows if r["arm_accepted"])
        n_err = sum(1 for r in rows if r["outcome"] == "api_error")
        n_solv = sum(1 for r in rows if r.get("solved_via_solver"))
        solved_calls = [r["llm_calls"] for r in rows if r["outcome"] == "verified_pass"]
        final_params = [
            r["final_compiled_params"]
            for r in rows
            if r.get("final_compiled_params") is not None
        ]
        peak_raw = [r["peak_raw_params"] for r in rows if r.get("peak_raw_params")]
        rows_out.append(
            {
                "model": model,
                "arm": arm,
                "trials": n,
                "verified_pass": n_v,
                "false_pass": n_fp,
                "arm_accepted": n_acc,
                "api_error": n_err,
                "solved_via_solver": n_solv,
                "sound_pass_rate": round(n_v / n, 4) if n else 0.0,
                "false_pass_rate_among_accepted": round(n_fp / n_acc, 4) if n_acc else 0.0,
                "mean_llm_calls_when_verified": (
                    round(sum(solved_calls) / len(solved_calls), 2) if solved_calls else None
                ),
                "mean_llm_calls_all": round(sum(r["llm_calls"] for r in rows) / n, 2) if n else 0.0,
                "mean_final_compiled_params": (
                    round(sum(final_params) / len(final_params), 2) if final_params else None
                ),
                "max_peak_raw_params": max(peak_raw) if peak_raw else None,
                "syntax_errors_total": sum(r["syntax_error_count"] for r in rows),
                "total_llm_latency_sec": round(
                    sum(r["total_llm_latency_ms"] for r in rows) / 1000.0, 2
                ),
                "total_verifier_latency_sec": round(
                    sum(r["total_verifier_latency_ms"] for r in rows) / 1000.0, 3
                ),
                "total_simplify_latency_sec": round(
                    sum(r["total_simplify_latency_ms"] for r in rows) / 1000.0, 3
                ),
                "total_solver_latency_sec": round(
                    sum(r["total_solver_latency_ms"] for r in rows) / 1000.0, 3
                ),
            }
        )
    return {"by_model_and_arm": rows_out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M3 IR-Guided & Tool-Augmented Verified-iWSP 4-Arm Runner")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--backend-label", default="ollama_local_rtx3070")
    ap.add_argument("--models", default="qwen2.5-coder:7b,gemma3:4b")
    ap.add_argument("--arms", default=",".join(ARM_NAMES))
    ap.add_argument("--tasks", default="", help="Comma-separated task_ids (empty = all 10)")
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--bin", default=str(DEFAULT_NERUNE_NEIR_BIN))
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-inner-solver-rounds", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout-sec", type=float, default=120.0)
    ap.add_argument("--out", default=str(DEFAULT_M3_OUT_PATH))
    args = ap.parse_args(argv)

    bin_path = Path(args.bin)
    if not bin_path.is_file():
        print(f"error: nerune-neir binary not found at {bin_path}", file=sys.stderr)
        return 2

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    all_tasks = build_m3_tasks()
    if args.tasks:
        wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
        tasks = [t for t in all_tasks if t.task_id in wanted]
    else:
        tasks = all_tasks

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    run_doc: dict[str, Any] = {
        "schema": "nerune-verified-iwsp-m3-ablation-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend_label": args.backend_label,
        "base_url": args.base_url,
        "models": models,
        "arms": arms,
        "max_turns": args.max_turns,
        "max_inner_solver_rounds": args.max_inner_solver_rounds,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "anti_leakage_note": (
            "Hidden target constants are never included in prompts. The arm4 numeric solver "
            "receives ONLY the LLM's Cerune code and cumulative (x, spec(x)) counterexample "
            "witnesses emitted by `nerune-neir verified-iwsp`, and every fitted candidate "
            "must pass fail-closed continuous SISM verification."
        ),
        "tasks": [
            {
                "task_id": t.task_id,
                "track": t.track,
                "mode": t.mode,
                "title": t.title,
                "lo": t.lo,
                "hi": t.hi,
                "eps": t.eps,
                "grid_n": t.grid_n,
                "tags": t.tags,
            }
            for t in tasks
        ],
        "trials": [],
        "summary": {},
    }

    total = len(models) * len(arms) * len(tasks)
    done = 0
    for model in models:
        for arm in arms:
            for task in tasks:
                done += 1
                print(
                    f"[{done}/{total}] model={model} arm={arm} task={task.task_id} ...",
                    flush=True,
                )
                trial = run_m3_trial(
                    base_url=args.base_url,
                    api_key=api_key,
                    bin_path=bin_path,
                    model=model,
                    task=task,
                    arm=arm,
                    max_turns=args.max_turns,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout_sec=args.timeout_sec,
                    max_inner_solver_rounds=args.max_inner_solver_rounds,
                )
                run_doc["trials"].append(trial)
                run_doc["summary"] = summarize_m3_trials(run_doc["trials"])
                out_path.write_text(
                    json.dumps(run_doc, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                print(
                    f"   -> outcome={trial['outcome']} llm={trial['llm_calls']} "
                    f"solv={trial['solver_calls']} params={trial['final_compiled_params']} "
                    f"ub={trial['final_max_diff_ub']} llm_s={trial['total_llm_latency_ms']/1000.0:.1f}",
                    flush=True,
                )

    print(f"\nSaved {len(run_doc['trials'])} trials -> {out_path}", flush=True)
    print(json.dumps(run_doc["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
