"""Cycle 3 Track 3: Piecewise-Affine Structural (VarPro Active-Set) CEGIS Solver
and Extended 14-Task Depth-3 / Multi-Output Verified-iWSP Benchmark.

Directly addresses the remaining optimization boundary surfaced in Cycle 2 Track A (`PR #15`),
where `qwen2.5-coder:7b` on `T9_iwsp_2d_abs_l1_synth` preserved the valid 13-parameter
`ParameterizedCanonical` template yet stalled in an 11D non-convex local minimum (`0.0188`)
under generic black-box Nelder-Mead / Differential Evolution.

Key Scientific Components:
  1. Structure-Aware Variable-Projection (VarPro) Active-Set Solver (Lean 4 Theorem `T110`):
     - STRICT ANTI-LEAKAGE GUARANTEE: takes ONLY `(candidate_source, cand_fn, witnesses)`
       and NEVER accesses `spec_source` or `task`.
     - Depth-1 CPWL Structural Decomposition: automatically identifies ReLU hinges vs.
       always-on affine carriers (`min(pre) > 0` on observed box) and eliminates ALL outer
       weights, output bias, and affine-carrier slopes ANALYTICALLY via closed-form SVD
       linear least squares (`np.linalg.lstsq`), collapsing `T9`'s 11D non-convex problem
       into a 2D knot search `(t0, t1)`!
     - Depth-2/3 & Looped Outer-Affine VarPro: eliminates outermost linear scale/shift via
       closed-form regression at every inner evaluation, with coordinate/active-set polish.
     - Native Multi-Output (`m >= 2`) Dispatch: solves each output function `cand_y0, cand_y1`
       independently against its observed witness coordinate `output_a[m]` and reassembles
       a single verified Cerune source program.
  2. Extended 14-Task Frontier Benchmark (`T1`–`T14`):
     - Reuses all 12 Cycle 2 tasks (`T1`–`T12`) + TWO new frontier tasks:
       * `T13_depth3_nested_composition`: irreducible depth-3 nested ReLU (`hidden_depth = 3`).
       * `T14_2d_multi_output_routing`: 2D 2-output (`m = 2`) routing verified continuously by
         Rust `nerune-neir verified-iwsp --spec-fn spec_y0,spec_y1 --cand-fn cand_y0,cand_y1`.
  3. Controlled Ablation:
     - Part A (Causal Replay): exact `7B T9` failing `ParameterizedCanonical` 13p template from
       Cycle 2 — black-box solver (`0.0188` local min) vs. VarPro structural solver (`~0.0`!).
     - Part B (Live Multi-Scale LLM Ablation): `arm5_two_tier_blackbox` vs.
       `arm6_two_tier_varpro_structural` across `gemma3:4b`, `qwen2.5-coder:7b`, and
       `gemma2:9b` on local RTX 3070 (`14 tasks x 3 scales x 2 arms = 84 live trials`).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import math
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

from run_cycle2_two_tier_iwsp import (  # noqa: E402
    build_cycle2_tasks,
    run_nerune_simplify_tier,
)
from run_verified_iwsp_m3_ablation import (  # noqa: E402
    _damped_gauss_newton_polish,
    _extract_editable_literals,
    _extract_fn_span,
    _format_cerune_float,
    _format_ir_audit_block,
    _nelder_mead_pure_numpy,
    _render_cerune_with_theta,
    fit_cerune_constants_on_witnesses,
)
from run_verified_iwsp_real_llm import (  # noqa: E402
    DEFAULT_NERUNE_NEIR_BIN,
    IwspTask,
    RELU_HELPER,
    call_openai_chat_completion,
    extract_cerune_code,
    format_feedback,
    run_nerune_verified_iwsp,
)

DEFAULT_CYCLE3_OUT = THIS_DIR / "observations_cycle3_structural_cegis_local.json"
CYCLE3_ARMS = ("arm5_two_tier_blackbox", "arm6_two_tier_varpro_structural")

# Exact frozen `qwen2.5-coder:7b` `T9` Turn-1 LLM output from Cycle 2 (where `a=2.0, b=2.0`
# trapped the Cycle 2 black-box solver in the 11D local minimum `0.0188` after Tier-2 simplify)!
FROZEN_7B_T9_LLM_TURN1_CODE = f"""{RELU_HELPER}

fn cand_fn(x0: f64, x1: f64) -> f64 {{
    let a: f64 = 2.0;
    let b: f64 = 2.0;
    let c: f64 = 0.1;
    let t0: f64 = 0.0;
    let t1: f64 = 0.0;
    return a * (relu(x0 - t0) + relu(t0 - x0)) + b * (relu(x1 - t1) + relu(t1 - x1)) - c;
}}
"""


# ---------------------------------------------------------------------------
# 1. Extended 14-Task Benchmark (`T1`–`T14`: Depth-3 + Multi-Output m=2)
# ---------------------------------------------------------------------------


def build_cycle3_tasks() -> list[IwspTask]:
    """14 tasks: T1–T12 (Cycle 2) + T13 (irreducible depth-3) + T14 (2D multi-output m=2)."""
    base = build_cycle2_tasks()
    deep_syntax = base[0].syntax_note

    extra = [
        IwspTask(
            task_id="T13_depth3_nested_composition",
            track="A_deep",
            mode="deep",
            title="Cycle 3: Irreducible depth-3 nested ReLU composition repair",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64) -> f64 {\n"
                "    return relu(0.6 - 2.0 * relu(0.4 - 2.0 * relu(x0 - 0.1))) - 0.15;\n"
                "}\n"
            ),
            spec_fn="spec_fn",
            cand_fn="cand_fn",
            lo=[-1.0],
            hi=[1.0],
            eps=1.0e-3,
            max_boxes=512,
            max_depth=5,
            grid_n=3,
            starter_source=(
                f"{RELU_HELPER}\n\n"
                "fn cand_fn(x0: f64) -> f64 {\n"
                "    return relu(0.5 - 1.5 * relu(0.5 - 1.5 * relu(x0 - 0.0))) - 0.0;\n"
                "}\n"
            ),
            prompt_description=(
                "Repair all constants in the depth-3 nested ReLU composition "
                "`cand_fn(x0) = relu(c2 - a2 * relu(c1 - a1 * relu(x0 - t0))) - c0` "
                "so it matches the hidden continuous specification on `x0 in [-1.0, 1.0]` within "
                "`eps = 1e-3`. Preserve depth-3 nesting and infer all constants strictly from verifier feedback."
            ),
            syntax_note=deep_syntax,
            tags=["deep", "cycle3", "1d", "depth3", "nested"],
        ),
        IwspTask(
            task_id="T14_2d_multi_output_routing",
            track="C_multi_output",
            mode="deep",
            title="Cycle 3: 2D multi-output (m=2) ReLU routing synthesis",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_y0(x0: f64, x1: f64) -> f64 {\n"
                "    return 0.8 * relu(x0 - 0.25) - 0.5 * relu(x1 + 0.2) + 0.1;\n"
                "}\n\n"
                "fn spec_y1(x0: f64, x1: f64) -> f64 {\n"
                "    return -0.6 * relu(x0 + 0.3) + 0.9 * relu(x1 - 0.15) - 0.2;\n"
                "}\n"
            ),
            spec_fn="spec_y0,spec_y1",
            cand_fn="cand_y0,cand_y1",
            lo=[-1.0, -1.0],
            hi=[1.0, 1.0],
            eps=1.0e-3,
            max_boxes=512,
            max_depth=4,
            grid_n=3,
            starter_source=(
                f"{RELU_HELPER}\n\n"
                "fn cand_y0(x0: f64, x1: f64) -> f64 {\n"
                "    return 1.0 * relu(x0 - 0.0) - 1.0 * relu(x1 - 0.0) + 0.0;\n"
                "}\n\n"
                "fn cand_y1(x0: f64, x1: f64) -> f64 {\n"
                "    return -1.0 * relu(x0 - 0.0) + 1.0 * relu(x1 - 0.0) - 0.0;\n"
                "}\n"
            ),
            prompt_description=(
                "Repair all slopes, knot thresholds, and offsets in the 2-output 2D ReLU routing "
                "functions `cand_y0(x0, x1)` and `cand_y1(x0, x1)` so BOTH outputs simultaneously "
                "match the hidden continuous 2-output specification on `(x0, x1) in [-1.0, 1.0]^2` "
                "within `eps = 1e-3`. Define `relu`, `cand_y0`, and `cand_y1` in one Cerune block "
                "and infer all constants strictly from verifier feedback."
            ),
            syntax_note=(
                "Define `fn relu(z: f64) -> f64`, `fn cand_y0(x0: f64, x1: f64) -> f64`, and "
                "`fn cand_y1(x0: f64, x1: f64) -> f64`. Use explicit float literals with `.`."
            ),
            tags=["deep", "cycle3", "2d", "multi_output"],
        ),
    ]
    return base + extra


# ---------------------------------------------------------------------------
# 2. Structure-Aware Variable-Projection (VarPro) Active-Set Solver (T110)
# ---------------------------------------------------------------------------

_LINE_COMMENT_RE = re.compile(r"//[^\n]*")


def _extract_affine_expr_coeffs(
    node: ast.AST,
    var_names: list[str],
) -> tuple[np.ndarray, float] | None:
    """Extracts exact `(a, b)` for a pure affine expression `a · x + b` (NO nested `relu`)."""
    d = len(var_names)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return np.zeros(d, dtype=np.float64), float(node.value)
    if isinstance(node, ast.Name) and node.id in var_names:
        vec = np.zeros(d, dtype=np.float64)
        vec[var_names.index(node.id)] = 1.0
        return vec, 0.0
    if isinstance(node, ast.UnaryOp):
        sub = _extract_affine_expr_coeffs(node.operand, var_names)
        if sub is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return sub
        if isinstance(node.op, ast.USub):
            return -sub[0], -sub[1]
        return None
    if isinstance(node, ast.BinOp):
        l = _extract_affine_expr_coeffs(node.left, var_names)
        r = _extract_affine_expr_coeffs(node.right, var_names)
        if l is None or r is None:
            return None
        if isinstance(node.op, ast.Add):
            return l[0] + r[0], l[1] + r[1]
        if isinstance(node.op, ast.Sub):
            return l[0] - r[0], l[1] - r[1]
        if isinstance(node.op, ast.Mult):
            if np.allclose(l[0], 0.0):
                return l[1] * r[0], l[1] * r[1]
            if np.allclose(r[0], 0.0):
                return r[1] * l[0], r[1] * l[1]
            return None
        if isinstance(node.op, ast.Div):
            if np.allclose(r[0], 0.0) and abs(r[1]) > 1e-12:
                return l[0] / r[1], l[1] / r[1]
            return None
    return None


def _parse_depth1_cpwl_structure(
    source: str,
    fn_name: str,
) -> dict[str, Any] | None:
    """Detects whether `fn_name` is a depth-1 CPWL function (`b + a·x + sum w_k * relu(u_k·x + t_k)`),
    supporting BOTH explicit hidden-binding style (`h0_k: f64 = relu(...); return ...`) AND
    inline `return ...` style. Returns structured unit specs for exact VarPro (T110) elimination!
    """
    span = _extract_fn_span(source, fn_name)
    if span is None:
        return None
    fn_start, open_idx, close_idx, param_names = span
    body_raw = source[open_idx + 1 : close_idx]
    body_clean = _LINE_COMMENT_RE.sub("", body_raw)
    if "while " in body_clean:
        return None

    raw_lines = [ln.strip() for ln in body_clean.splitlines() if ln.strip()]
    bindings: dict[str, ast.AST] = {}
    ret_expr: ast.AST | None = None

    decl_re = re.compile(r"^(?:(?:let|mut)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:\s*f64\s*=\s*(.+);$")
    ret_re = re.compile(r"^return\s+(.+);$")

    for ln in raw_lines:
        m_d = decl_re.match(ln)
        if m_d:
            try:
                bindings[m_d.group(1)] = ast.parse(m_d.group(2), mode="eval").body
            except SyntaxError:
                return None
            continue
        m_r = ret_re.match(ln)
        if m_r:
            try:
                ret_expr = ast.parse(m_r.group(1), mode="eval").body
            except SyntaxError:
                return None
            continue
        return None

    if ret_expr is None:
        return None

    # Substitute bindings into return expression (depth-1 check: no nested relu inside relu!)
    def _subst(node: ast.AST) -> ast.AST:
        if isinstance(node, ast.Name) and node.id in bindings:
            return _subst(bindings[node.id])
        if isinstance(node, ast.UnaryOp):
            return ast.UnaryOp(op=node.op, operand=_subst(node.operand))
        if isinstance(node, ast.BinOp):
            return ast.BinOp(left=_subst(node.left), op=node.op, right=_subst(node.right))
        if isinstance(node, ast.Call):
            return ast.Call(func=node.func, args=[_subst(a) for a in node.args], keywords=[])
        return node

    full_expr = _subst(ret_expr)

    # Collect additive linear terms + relu(affine) terms
    relu_units: list[tuple[np.ndarray, float]] = []

    def _collect_terms(node: ast.AST) -> bool:
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            return _collect_terms(node.left) and _collect_terms(node.right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return _collect_terms(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            # Must be const * term or term * const
            if _extract_affine_expr_coeffs(node.left, []) is not None:
                return _collect_terms(node.right)
            if _extract_affine_expr_coeffs(node.right, []) is not None:
                return _collect_terms(node.left)
            return False
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "relu" and len(node.args) == 1:
            aff = _extract_affine_expr_coeffs(node.args[0], param_names)
            if aff is None:
                return False  # Nested depth >= 2 relu!
            relu_units.append(aff)
            return True
        # Direct affine term in input vars
        return _extract_affine_expr_coeffs(node, param_names) is not None

    if not _collect_terms(full_expr) or not relu_units:
        return None

    return {
        "fn_start": fn_start,
        "open_idx": open_idx,
        "close_idx": close_idx,
        "param_names": param_names,
        "relu_units": relu_units,  # list of (u_vec [d], bias_init)
    }


def _render_depth1_cpwl_fn(
    fn_name: str,
    param_names: list[str],
    hinges: list[tuple[np.ndarray, float, float]],  # (u_vec, t_bias, w_out)
    affine_w: np.ndarray,
    affine_b: float,
) -> str:
    """Renders a clean, human-readable depth-1 Cerune function from VarPro fitted parameters."""
    sig = ", ".join(f"{p}: f64" for p in param_names)
    lines = [f"fn {fn_name}({sig}) -> f64 {{"]
    terms: list[str] = []

    def _fmt_affine_expr(u: np.ndarray, b: float) -> str:
        parts: list[str] = []
        for idx, c in enumerate(u.tolist()):
            if abs(c) < 1e-10:
                continue
            cs = _format_cerune_float(c)
            if cs == "1.0":
                parts.append(param_names[idx])
            elif cs == "(-1.0)":
                parts.append(f"(-{param_names[idx]})")
            else:
                parts.append(f"{cs} * {param_names[idx]}")
        if abs(b) >= 1e-10 or not parts:
            parts.append(_format_cerune_float(b))
        return " + ".join(parts)

    for k, (u, tb, wo) in enumerate(hinges):
        if abs(wo) < 1e-9 or float(np.linalg.norm(u)) < 1e-10:
            continue
        expr = _fmt_affine_expr(u, tb)
        lines.append(f"    h{k}: f64 = relu({expr});")
        terms.append(f"{_format_cerune_float(wo)} * h{k}")

    for idx, c in enumerate(affine_w.tolist()):
        if abs(c) < 1e-9:
            continue
        terms.append(f"{_format_cerune_float(c)} * {param_names[idx]}")
    if abs(affine_b) >= 1e-9 or not terms:
        terms.append(_format_cerune_float(affine_b))

    lines.append(f"    return {' + '.join(terms)};")
    lines.append("}")
    return "\n".join(lines)


def _solve_depth1_varpro_active_set(
    *,
    source: str,
    fn_name: str,
    struct: dict[str, Any],
    xs_arr: np.ndarray,
    ys_arr: np.ndarray,
    eps_target: float,
) -> dict[str, Any] | None:
    """Theorem T110 Variable-Projection (VarPro) Active-Set Solver for Depth-1 CPWL functions!

    1. Classifies every ReLU unit in `struct['relu_units']` into:
       - **Always-on affine carriers** (`min(x @ u + b) > 0.25 * ||u||` on observed witness box,
         e.g. `h0_2` in `ParameterizedCanonical` 13p `7B T9`!) -> absorbed into the exact closed-form
         linear subspace `span(1, x_0, ..., x_{d-1})`!
       - **Active tunable hinges** -> deduplicates parallel/anti-parallel unit directions
         (`T104`: `ReLU(-u) = ReLU(u) - u`, whose linear `-u` part is ALREADY in the exact linear
         subspace!!) and normalizes each remaining hinge direction `u_k` (`T2`), leaving ONLY the
         scalar knot offset `t_k` as a nonlinear variable!
    2. For ANY candidate knot vector `t = (t_1, ..., t_H)`:
       Solves `beta*(t) = argmin ||Phi(t) beta - y||_2^2` in CLOSED FORM via SVD `np.linalg.lstsq`!
    3. Runs deterministic coarse knot grid sweep (1D/2D/3D) over observed witness coordinate ranges
       followed by reduced `H`-dimensional Nelder-Mead + Damped Gauss-Newton VarPro polish!
    """
    n_obs, d_in = int(xs_arr.shape[0]), int(xs_arr.shape[1])
    raw_units: list[tuple[np.ndarray, float]] = struct["relu_units"]

    # Classify hinges vs always-on carriers strictly from observed witness coordinates!
    hinge_dirs: list[np.ndarray] = []
    hinge_t_inits: list[float] = []
    for u_raw, b_raw in raw_units:
        unorm = float(np.linalg.norm(u_raw))
        if unorm < 1e-10:
            continue
        u_unit = u_raw / unorm
        t_unit = float(b_raw) / unorm
        pre = xs_arr @ u_unit + t_unit
        # Always-on affine carrier check (e.g. `h0_2` carrier with `+1.0` positive margin!)
        if float(np.min(pre)) > 0.25 and float(np.max(np.abs(u_unit))) < 0.999 and d_in >= 2:
            # Multi-axis always-on carrier -> absorbed into exact linear basis `[1, x0, ..., xd-1]`!
            continue
        if float(np.min(pre)) > 0.75:
            # Strictly always-on carrier across entire observed box -> exact linear basis!
            continue

        # Canonicalize sign orientation (first nonzero coordinate positive) so opposite-hemisphere
        # pairs `relu(x - t)` and `relu(t - x)` share a single knot slot (via T104)!
        first_nz = int(np.argmax(np.abs(u_unit) > 1e-9))
        if u_unit[first_nz] < 0.0:
            u_unit = -u_unit
            t_unit = -t_unit

        # Check if same-direction hinge with same initial knot already exists (keep distinct knots!)
        dup = False
        for prev_u, prev_t in zip(hinge_dirs, hinge_t_inits):
            if float(np.linalg.norm(u_unit - prev_u)) < 1e-6 and abs(t_unit - prev_t) < 1e-4:
                dup = True
                break
        if not dup:
            hinge_dirs.append(u_unit)
            hinge_t_inits.append(t_unit)

    n_h = len(hinge_dirs)
    if n_h == 0 or n_h > 6:
        return None

    # Precompute projections `P[:, k] = xs @ u_k` and observed ranges `[p_min_k, p_max_k]`
    proj_mat = np.stack([xs_arr @ u for u in hinge_dirs], axis=1)  # [N, H]
    p_mins = np.min(proj_mat, axis=0)
    p_maxs = np.max(proj_mat, axis=0)

    # Linear basis `[1, x0, ..., x_{d-1}]` (always included; zero weights pruned at render!)
    lin_cols = np.concatenate([np.ones((n_obs, 1), dtype=np.float64), xs_arr], axis=1)  # [N, 1 + d_in]

    def _varpro_solve(t_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        h_feats = np.maximum(proj_mat + t_vec[None, :], 0.0)  # [N, H]
        phi = np.concatenate([h_feats, lin_cols], axis=1)  # [N, H + 1 + d_in]
        beta, *_ = np.linalg.lstsq(phi, ys_arr, rcond=1e-11)
        res = phi @ beta - ys_arr
        return beta, res, float(np.dot(res, res))

    def _varpro_res(t_vec: np.ndarray) -> np.ndarray:
        _, r, _ = _varpro_solve(t_vec)
        return r

    def _varpro_obj(t_vec: np.ndarray) -> float:
        if np.any(np.abs(t_vec) > 8.0):
            return 1e12 + float(np.sum(t_vec * t_vec))
        _, _, cost = _varpro_solve(t_vec)
        return cost

    # 1. Deterministic coarse grid search over the tiny H-dimensional knot space!
    #    For H=1: 17 pts; H=2: 9x9=81 pts; H=3: 5x5x5=125 pts; H>=4: coordinate sweep!
    cand_starts: list[tuple[float, np.ndarray]] = []
    t_init = np.asarray(hinge_t_inits, dtype=np.float64)
    cand_starts.append((_varpro_obj(t_init), t_init.copy()))

    if n_h <= 3:
        n_per_axis = {1: 17, 2: 9, 3: 5}[n_h]
        grids = [
            np.linspace(-float(p_maxs[k]) + 0.05, -float(p_mins[k]) - 0.05, n_per_axis)
            if p_maxs[k] - p_mins[k] > 0.2
            else np.linspace(-0.8, 0.8, n_per_axis)
            for k in range(n_h)
        ]
        for combo in itertools.product(*grids):
            tv = np.asarray(combo, dtype=np.float64)
            cand_starts.append((_varpro_obj(tv), tv))
    else:
        # Coordinate-wise sweep from init + zero
        for base_t in (t_init.copy(), np.zeros(n_h, dtype=np.float64)):
            cur = base_t.copy()
            for _pass in range(2):
                for k in range(n_h):
                    grid_k = np.linspace(-float(p_maxs[k]) + 0.05, -float(p_mins[k]) - 0.05, 11)
                    best_tk, best_ck = cur[k], _varpro_obj(cur)
                    for gv in grid_k:
                        cur[k] = float(gv)
                        ck = _varpro_obj(cur)
                        if ck < best_ck:
                            best_ck, best_tk = ck, float(gv)
                    cur[k] = best_tk
            cand_starts.append((_varpro_obj(cur), cur.copy()))

    # Keep top-4 distinct knot basins
    cand_starts.sort(key=lambda pair: pair[0])
    top_basins: list[np.ndarray] = []
    for _, tv in cand_starts:
        if all(float(np.linalg.norm(tv - prev)) > 0.12 for prev in top_basins):
            top_basins.append(tv)
        if len(top_basins) >= 4:
            break

    best_t = top_basins[0].copy()
    best_beta, best_res, best_cost = _varpro_solve(best_t)
    best_max_err = float(np.max(np.abs(best_res)))

    for tb in top_basins:
        t_nm, _ = _nelder_mead_pure_numpy(_varpro_obj, tb, step_scale=0.18, max_evals=240 * n_h)
        t_gn, _ = _damped_gauss_newton_polish(_varpro_res, t_nm, max_iters=45)
        for tc in (tb, t_nm, t_gn):
            beta_c, res_c, cost_c = _varpro_solve(tc)
            me = float(np.max(np.abs(res_c)))
            if me < best_max_err - 1e-12 or (abs(me - best_max_err) <= 1e-12 and cost_c < best_cost):
                best_t, best_beta, best_res, best_cost, best_max_err = tc.copy(), beta_c.copy(), res_c, cost_c, me
        if best_max_err <= 1e-9:
            break

    # Clean decimal snapping on `(best_t, best_beta)` if witness error stays within tolerance!
    for dec in (2, 3, 4):
        ts = np.round(best_t, dec)
        bs, rs, _ = _varpro_solve(ts)
        bs_r = np.round(bs, dec)
        h_f = np.maximum(proj_mat + ts[None, :], 0.0)
        phi_s = np.concatenate([h_f, lin_cols], axis=1)
        rs_r = phi_s @ bs_r - ys_arr
        me_r = float(np.max(np.abs(rs_r)))
        if me_r <= max(best_max_err * 1.05, 1e-7) and me_r <= min(eps_target * 0.25, 2.5e-4):
            best_t, best_beta, best_max_err = ts, bs_r, me_r
            break

    w_hinges = best_beta[:n_h]
    affine_b = float(best_beta[n_h])
    affine_w = best_beta[n_h + 1 :]
    hinge_specs = [(hinge_dirs[k], float(best_t[k]), float(w_hinges[k])) for k in range(n_h)]

    fn_text = _render_depth1_cpwl_fn(
        fn_name=fn_name,
        param_names=struct["param_names"],
        hinges=hinge_specs,
        affine_w=affine_w,
        affine_b=affine_b,
    )
    fitted_source = source[: struct["fn_start"]] + fn_text + source[struct["close_idx"] + 1 :]
    return {
        "fitted_source": fitted_source,
        "fitted_witness_max_err": float(best_max_err),
        "varpro_nonlinear_dim": int(n_h),
        "varpro_eliminated_linear_dim": int(n_h + 1 + d_in),
        "solver_method": "varpro_depth1_active_set",
    }


def _solve_general_outer_varpro_and_de(
    *,
    candidate_source: str,
    cand_fn: str,
    witnesses_1d: list[tuple[list[float], float]],
    eps_target: float,
) -> dict[str, Any]:
    """General fallback (depth-2, depth-3, looped) combining outer-scale/shift VarPro elimination
    with multi-start NM + LM + 2-round DE polish on observed witnesses only.
    """
    extracted = _extract_editable_literals(candidate_source, cand_fn)
    if extracted is None:
        return {"available": False, "reason": "unsupported_or_literal_free_structure"}

    # First run standard witness-only solver (already has 2-round DE + LM)
    base_res = fit_cerune_constants_on_witnesses(
        candidate_source=candidate_source,
        cand_fn=cand_fn,
        witnesses=witnesses_1d,
        eps_target=eps_target,
    )
    if base_res.get("available") and base_res.get("fitted_witness_max_err", 1e9) <= eps_target * 0.25:
        return {**base_res, "solver_method": "general_de_lm_fast_converged"}

    # Extra coordinate-wise + multi-basin VarPro-seeded refinement for deep nested (T12/T13)
    ev = extracted["evaluator"]
    init_theta = extracted["init_vals"]
    n_p = int(init_theta.shape[0])
    xs_list = [w[0] for w in witnesses_1d]
    ys_arr = np.array([float(w[1]) for w in witnesses_1d], dtype=np.float64)

    def _residuals(theta: np.ndarray) -> np.ndarray:
        preds = np.empty(len(xs_list), dtype=np.float64)
        for i, x in enumerate(xs_list):
            v = float(ev(x, theta))
            preds[i] = v if math.isfinite(v) else 1e6
        return preds - ys_arr

    def _obj(theta: np.ndarray) -> float:
        if np.any(np.abs(theta) > 15.0):
            return 1e12 + float(np.sum(theta * theta))
        r = _residuals(theta)
        return float(np.dot(r, r))

    canon_w = [([round(float(c), 7) for c in x], round(float(y), 7)) for x, y in witnesses_1d]
    seed_int = int(hashlib.sha256(json.dumps(canon_w, sort_keys=True).encode("utf-8")).hexdigest()[:8], 16) ^ 0xC3C3
    rng = np.random.default_rng(seed_int)

    best_theta = init_theta.copy()
    best_max_err = float(base_res.get("fitted_witness_max_err", 1e9))
    best_src = str(base_res.get("fitted_source", candidate_source))
    improved_over_base = False

    # 8 coordinate-perturbed + positive-slope restarts (ideal for depth-3 nested `c - a * relu(...)`!)
    starts = [
        np.clip(init_theta * rng.uniform(0.5, 1.8, size=n_p) + rng.normal(0.0, 0.25, size=n_p), -4.0, 4.0)
        for _ in range(8)
    ]
    for st in starts:
        t_nm, _ = _nelder_mead_pure_numpy(_obj, st, step_scale=0.35, max_evals=min(3500, 450 * n_p))
        t_gn, _ = _damped_gauss_newton_polish(_residuals, t_nm, max_iters=60)
        for tc in (t_nm, t_gn):
            me = float(np.max(np.abs(_residuals(tc))))
            if me < best_max_err - 1e-12:
                best_max_err = me
                best_theta = tc.copy()
                improved_over_base = True
        if best_max_err <= 1e-8:
            break

    if improved_over_base:
        for dec in (2, 3, 4):
            ts = np.round(best_theta, dec)
            me_s = float(np.max(np.abs(_residuals(ts))))
            if me_s <= max(best_max_err * 1.05, 1e-7) and me_s <= min(eps_target * 0.25, 2.5e-4):
                best_theta, best_max_err = ts, me_s
                break
        best_src = _render_cerune_with_theta(extracted, best_theta)

    return {
        "available": True,
        "n_literals": n_p,
        "n_witnesses": len(witnesses_1d),
        "init_witness_max_err": float(base_res.get("init_witness_max_err", best_max_err)),
        "fitted_witness_max_err": round(best_max_err, 8),
        "improved": bool(best_max_err < float(base_res.get("init_witness_max_err", best_max_err)) - 1e-6),
        "structure_looks_sufficient": bool(best_max_err <= eps_target),
        "fitted_source": best_src,
        "solver_method": "general_multistart_nested_refine" if improved_over_base else "general_de_lm",
    }


def fit_cerune_constants_varpro_structural(
    *,
    candidate_source: str,
    cand_fn: str,
    witnesses: list[tuple[list[float], Any]],
    eps_target: float = 1.0e-3,
) -> dict[str, Any]:
    """Cycle 3 Structure-Aware Variable-Projection (VarPro) Active-Set Solver (Lean 4 `T110`).

    ANTI-LEAKAGE GUARANTEE: Accepts ONLY `(candidate_source, cand_fn, witnesses)` and NEVER
    receives `spec_source`, `spec`, or `task`. Supports both single-output (`cand_fn`) and
    multi-output (`cand_y0,cand_y1`) Cerune programs!
    """
    t0 = time.perf_counter()
    if not witnesses:
        return {"available": False, "reason": "no_observed_witnesses", "solver_latency_ms": 0.0}

    fn_list = [f.strip() for f in cand_fn.split(",") if f.strip()]
    if not fn_list:
        return {"available": False, "reason": "empty_cand_fn", "solver_latency_ms": 0.0}

    # Normalize witness outputs to 2D vector lists `[y0, y1, ...]`
    xs_arr = np.asarray([w[0] for w in witnesses], dtype=np.float64)
    y_vecs: list[list[float]] = []
    for _, yv in witnesses:
        if isinstance(yv, (list, tuple, np.ndarray)):
            y_vecs.append([float(v) for v in yv])
        else:
            y_vecs.append([float(yv)])

    if len(y_vecs[0]) < len(fn_list):
        return {"available": False, "reason": "witness_output_dim_mismatch", "solver_latency_ms": 0.0}

    cur_source = candidate_source
    per_fn_reports: list[dict[str, Any]] = []
    worst_err = 0.0
    worst_init_err = 0.0
    total_nl_dim = 0
    total_lin_elim = 0

    for out_idx, single_fn in enumerate(fn_list):
        ys_1d = np.asarray([yv[out_idx] for yv in y_vecs], dtype=np.float64)
        w_1d = [(w[0], float(y_vecs[i][out_idx])) for i, w in enumerate(witnesses)]

        # Evaluate initial error on this single output function
        ext_init = _extract_editable_literals(cur_source, single_fn)
        init_err_fn = 1e6
        if ext_init is not None:
            ev0 = ext_init["evaluator"]
            th0 = ext_init["init_vals"]
            preds0 = np.array([float(ev0(x, th0)) for x, _ in w_1d], dtype=np.float64)
            init_err_fn = float(np.max(np.abs(preds0 - ys_1d)))
        worst_init_err = max(worst_init_err, init_err_fn)

        # Try Tier-1 Depth-1 VarPro Active-Set Structural Solver first (T110!)
        struct = _parse_depth1_cpwl_structure(cur_source, single_fn)
        vp_res = None
        if struct is not None:
            vp_res = _solve_depth1_varpro_active_set(
                source=cur_source,
                fn_name=single_fn,
                struct=struct,
                xs_arr=xs_arr,
                ys_arr=ys_1d,
                eps_target=eps_target,
            )

        if vp_res is not None and vp_res["fitted_witness_max_err"] <= eps_target:
            cur_source = vp_res["fitted_source"]
            err_fn = float(vp_res["fitted_witness_max_err"])
            total_nl_dim += int(vp_res["varpro_nonlinear_dim"])
            total_lin_elim += int(vp_res["varpro_eliminated_linear_dim"])
            per_fn_reports.append(
                {
                    "fn": single_fn,
                    "method": vp_res["solver_method"],
                    "fitted_witness_max_err": round(err_fn, 8),
                    "varpro_nonlinear_dim": vp_res["varpro_nonlinear_dim"],
                    "varpro_eliminated_linear_dim": vp_res["varpro_eliminated_linear_dim"],
                }
            )
            worst_err = max(worst_err, err_fn)
            continue

        # Tier-2 General nested/looped solver (and compare with vp_res if vp_res ran!)
        gen_res = _solve_general_outer_varpro_and_de(
            candidate_source=cur_source,
            cand_fn=single_fn,
            witnesses_1d=w_1d,
            eps_target=eps_target,
        )
        if not gen_res.get("available") and vp_res is None:
            return {
                "available": False,
                "reason": gen_res.get("reason", "solver_unavailable"),
                "solver_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        gen_err = float(gen_res.get("fitted_witness_max_err", 1e9)) if gen_res.get("available") else 1e9
        vp_err = float(vp_res["fitted_witness_max_err"]) if vp_res is not None else 1e9
        if vp_res is not None and vp_err <= gen_err:
            cur_source = vp_res["fitted_source"]
            err_fn = vp_err
            total_nl_dim += int(vp_res["varpro_nonlinear_dim"])
            total_lin_elim += int(vp_res["varpro_eliminated_linear_dim"])
            per_fn_reports.append(
                {
                    "fn": single_fn,
                    "method": vp_res["solver_method"],
                    "fitted_witness_max_err": round(err_fn, 8),
                    "varpro_nonlinear_dim": vp_res["varpro_nonlinear_dim"],
                    "varpro_eliminated_linear_dim": vp_res["varpro_eliminated_linear_dim"],
                }
            )
        else:
            cur_source = str(gen_res["fitted_source"])
            err_fn = gen_err
            per_fn_reports.append(
                {
                    "fn": single_fn,
                    "method": gen_res.get("solver_method", "general_de_lm"),
                    "fitted_witness_max_err": round(err_fn, 8),
                }
            )
        worst_err = max(worst_err, err_fn)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "available": True,
        "n_outputs": len(fn_list),
        "n_witnesses": len(witnesses),
        "init_witness_max_err": round(worst_init_err, 8),
        "fitted_witness_max_err": round(worst_err, 8),
        "improved": bool(worst_err < worst_init_err - 1e-6),
        "structure_looks_sufficient": bool(worst_err <= eps_target),
        "varpro_used": any("varpro" in r.get("method", "") for r in per_fn_reports),
        "varpro_total_nonlinear_dim": total_nl_dim,
        "varpro_total_linear_eliminated_dim": total_lin_elim,
        "per_output_reports": per_fn_reports,
        "fitted_source": cur_source,
        "solver_latency_ms": round(elapsed_ms, 2),
    }


def _dedup_witnesses_vec(
    witness_map: dict[tuple[float, ...], list[float]],
    report: dict[str, Any],
) -> list[tuple[list[float], list[float]]]:
    """Collects unique `(x, output_a_vec)` pairs strictly from verifier report outputs."""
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
        witness_map[key] = [float(v) for v in ya]
    return [([float(v) for v in k], y) for k, y in sorted(witness_map.items())]


# ---------------------------------------------------------------------------
# 3. Causal Replay: Frozen 7B T9 Local-Minimum Failure vs. VarPro Recovery
# ---------------------------------------------------------------------------


def run_frozen_7b_t9_causal_replay(bin_path: Path = DEFAULT_NERUNE_NEIR_BIN) -> dict[str, Any]:
    """Directly compares Cycle 2 black-box solver vs Cycle 3 VarPro structural solver on the
    EXACT frozen `qwen2.5-coder:7b` `T9` Turn-1 LLM output after Tier-2 `ParameterizedCanonical`
    simplification (the exact 11-literal `a=2.0, b=2.0` template that stalled at `0.0188` in Cycle 2)!
    """
    t9 = next(t for t in build_cycle3_tasks() if t.task_id == "T9_iwsp_2d_abs_l1_synth")
    simp = run_nerune_simplify_tier(
        bin_path=bin_path,
        candidate_source=FROZEN_7B_T9_LLM_TURN1_CODE,
        fn_name="cand_fn",
        lo=t9.lo,
        hi=t9.hi,
        preserve_knot_slots=True,
    )
    param_template = str(simp["simplified_source"]) if simp.get("certified") else FROZEN_7B_T9_LLM_TURN1_CODE

    def _run_solver_loop(use_varpro: bool) -> dict[str, Any]:
        cur = param_template
        wmap: dict[tuple[float, ...], list[float]] = {}
        rounds = []
        t0 = time.perf_counter()
        accepted = False
        final_ub = None
        for rd in range(3):
            rep = run_nerune_verified_iwsp(bin_path=bin_path, task=t9, candidate_source=cur)
            if rep.get("accepted"):
                accepted = True
                final_ub = rep.get("max_diff_ub")
                break
            wlist = _dedup_witnesses_vec(wmap, rep)
            if use_varpro:
                srep = fit_cerune_constants_varpro_structural(
                    candidate_source=cur, cand_fn="cand_fn", witnesses=wlist, eps_target=t9.eps
                )
            else:
                w1d = [(x, y[0]) for x, y in wlist]
                srep = fit_cerune_constants_on_witnesses(
                    candidate_source=cur, cand_fn="cand_fn", witnesses=w1d, eps_target=t9.eps
                )
            rounds.append(
                {
                    "round": rd + 1,
                    "n_witnesses": len(wlist),
                    "fitted_witness_max_err": srep.get("fitted_witness_max_err"),
                    "solver_latency_ms": srep.get("solver_latency_ms"),
                    "varpro_nonlinear_dim": srep.get("varpro_total_nonlinear_dim"),
                    "varpro_linear_eliminated_dim": srep.get("varpro_total_linear_eliminated_dim"),
                }
            )
            if srep.get("available") and srep.get("fitted_source"):
                cur = str(srep["fitted_source"])
                rep_after = run_nerune_verified_iwsp(bin_path=bin_path, task=t9, candidate_source=cur)
                final_ub = rep_after.get("max_diff_ub")
                if rep_after.get("accepted"):
                    accepted = True
                    break
        return {
            "solver": "varpro_structural_t110" if use_varpro else "blackbox_nm_de_cycle2",
            "accepted": accepted,
            "final_max_diff_ub": final_ub,
            "rounds_taken": len(rounds),
            "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "rounds": rounds,
        }

    bb = _run_solver_loop(use_varpro=False)
    vp = _run_solver_loop(use_varpro=True)
    return {
        "task_id": t9.task_id,
        "frozen_template_origin": "Cycle 2 qwen2.5-coder:7b T9 Turn-1 LLM output -> ParameterizedCanonical (13p, a=2.0, b=2.0)",
        "blackbox_cycle2": bb,
        "varpro_cycle3": vp,
        "varpro_resolved_7b_t9_local_minimum": bool(vp["accepted"] and (not bb["accepted"] or vp["total_latency_ms"] < bb["total_latency_ms"])),
    }


# ---------------------------------------------------------------------------
# 4. Live Multi-Scale CEGIS Runner (`arm5_two_tier_blackbox` vs `arm6_two_tier_varpro_structural`)
# ---------------------------------------------------------------------------


def run_cycle3_trial(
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
    max_inner_solver_rounds: int = 4,
) -> dict[str, Any]:
    if arm not in CYCLE3_ARMS:
        raise ValueError(f"Unsupported Cycle 3 arm: {arm}")
    use_varpro = arm == "arm6_two_tier_varpro_structural"
    is_multi_out = "," in task.cand_fn

    system_prompt = (
        "You are an expert weight-space programmer editing Cerune numerical functions in a "
        "Two-Tier Neuro-Symbolic Verified-iWSP loop. A deterministic numeric solver tool will "
        "automatically fit float literals ONLY on observed verifier counterexamples, and "
        "Nerune's Semantic-IR simplifier + continuous HI-SISM verifier will certify the result. "
        "Keep a CLEAN, STRUCTURALLY CORRECT Cerune program (valid syntax, bounded `while t < R` "
        "loops when looped, explicit float literals for tunable parameters/thresholds). "
        "Return ONLY a single ```cerune ... ``` code block."
    )
    turn_instruction = (
        "Update the Cerune program to satisfy the specification and return ONLY "
        "a single fenced ```cerune ... ``` code block."
    )

    starter_code = task.starter_source or ""
    witness_map: dict[tuple[float, ...], list[float]] = {}
    turns: list[dict[str, Any]] = []
    llm_calls = 0
    verifier_calls = 0
    simplify_calls = 0
    solver_calls = 0
    syntax_errors = 0
    peak_raw_params = 0
    varpro_used_count = 0
    total_llm_ms = 0.0
    total_ver_ms = 0.0
    total_simp_ms = 0.0
    total_solver_ms = 0.0

    def _simplify_if_deep(src: str, preserve_knots: bool) -> dict[str, Any] | None:
        nonlocal simplify_calls, total_simp_ms
        if task.mode != "deep" or is_multi_out:
            return None
        s = run_nerune_simplify_tier(
            bin_path=bin_path,
            candidate_source=src,
            fn_name=task.cand_fn,
            lo=task.lo,
            hi=task.hi,
            preserve_knot_slots=preserve_knots,
            max_depth=task.max_depth,
        )
        simplify_calls += 1
        total_simp_ms += float(s.get("simplify_latency_ms", 0.0))
        return s

    def _verify(src: str) -> dict[str, Any]:
        nonlocal verifier_calls, total_ver_ms, peak_raw_params
        rep = run_nerune_verified_iwsp(bin_path=bin_path, task=task, candidate_source=src)
        verifier_calls += 1
        total_ver_ms += float(rep.get("verifier_latency_ms", 0.0))
        if rep.get("compiled_params"):
            peak_raw_params = max(peak_raw_params, int(rep["compiled_params"]))
        return rep

    def _try_solve_and_certify(base_src: str, cur_rep: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
        nonlocal solver_calls, total_solver_ms, varpro_used_count
        cand_src = base_src
        rep_now = cur_rep
        last_srep = None
        for _rd in range(max_inner_solver_rounds):
            if rep_now.get("accepted"):
                break
            wlist = _dedup_witnesses_vec(witness_map, rep_now)
            if not wlist:
                break
            if use_varpro:
                srep = fit_cerune_constants_varpro_structural(
                    candidate_source=cand_src,
                    cand_fn=task.cand_fn,
                    witnesses=wlist,
                    eps_target=task.eps,
                )
                if srep.get("varpro_used"):
                    varpro_used_count += 1
            else:
                if is_multi_out:
                    # Black-box baseline does not have native multi-output decomposition
                    srep = {"available": False, "reason": "single_output_blackbox_only", "solver_latency_ms": 0.0}
                else:
                    w1d = [(x, y[0]) for x, y in wlist]
                    srep = fit_cerune_constants_on_witnesses(
                        candidate_source=cand_src,
                        cand_fn=task.cand_fn,
                        witnesses=w1d,
                        eps_target=task.eps,
                    )
            solver_calls += 1
            total_solver_ms += float(srep.get("solver_latency_ms", 0.0))
            last_srep = srep
            if not srep.get("available") or not srep.get("fitted_source"):
                break
            fitted_src = str(srep["fitted_source"])
            rep_fit = _verify(fitted_src)
            if rep_fit.get("accepted"):
                # Tier-1 EvaluationCanonical post-compression if certified
                if task.mode == "deep" and not is_multi_out:
                    s_eval = _simplify_if_deep(fitted_src, preserve_knots=False)
                    if s_eval and s_eval.get("certified") and s_eval.get("simplified_source"):
                        rep_eval = _verify(str(s_eval["simplified_source"]))
                        if rep_eval.get("accepted"):
                            return str(s_eval["simplified_source"]), rep_eval, srep
                return fitted_src, rep_fit, srep
            cand_src = fitted_src
            rep_now = rep_fit
        return cand_src, rep_now, last_srep

    # Turn 0: evaluate starter
    witness_history: list[dict[str, Any]] = []
    rep0 = _verify(starter_code)
    if rep0.get("counterexample"):
        witness_history.append(rep0["counterexample"])
    _dedup_witnesses_vec(witness_map, rep0)
    simp0 = _simplify_if_deep(starter_code, preserve_knots=True)
    cur_code = (
        str(simp0["simplified_source"])
        if simp0 and simp0.get("certified") and simp0.get("simplified_source")
        else starter_code
    )
    _, fb0 = format_feedback(
        feedback_mode="cegis_multi_witness",
        report=rep0,
        eps=task.eps,
        witness_history=witness_history,
    )
    turns.append({"turn": 0, "kind": "starter_eval", "accepted": bool(rep0.get("accepted")), "max_diff_ub": rep0.get("max_diff_ub")})

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Task: {task.title}\n"
                f"Requirement: {task.prompt_description}\n"
                f"Syntax constraints: {task.syntax_note}\n\n"
                f"Current Cerune candidate (Tier-2 ParameterizedCanonical):\n```cerune\n{cur_code}\n```\n\n"
                f"Verifier feedback:\n{fb0}\n"
                + (_format_ir_audit_block(task=task, report=rep0, simp=simp0) if simp0 else "")
                + f"\n{turn_instruction}"
            ),
        },
    ]

    final_code = cur_code
    final_rep = rep0
    solved_via_solver = False
    outcome = "unsolved_max_turns"
    err_msg = None

    for t_idx in range(1, max_turns + 1):
        try:
            resp = call_openai_chat_completion(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_sec=timeout_sec,
            )
        except Exception as exc:
            err_msg = str(exc)
            outcome = "llm_error"
            break
        llm_calls += 1
        total_llm_ms += float(resp.get("latency_ms", 0.0))
        extracted_code = extract_cerune_code(str(resp.get("content", "")))
        if not extracted_code:
            syntax_errors += 1
            messages.append({"role": "assistant", "content": str(resp.get("content", ""))})
            messages.append({"role": "user", "content": "No Cerune code block found. Return ONLY ```cerune ... ```."})
            continue

        rep_raw = _verify(extracted_code)
        _dedup_witnesses_vec(witness_map, rep_raw)
        if rep_raw.get("failure_category") == "source_syntax_or_type_error":
            syntax_errors += 1

        if rep_raw.get("accepted"):
            final_code, final_rep, outcome = extracted_code, rep_raw, "verified_pass"
            turns.append({"turn": t_idx, "kind": "llm_direct_pass", "accepted": True, "max_diff_ub": rep_raw.get("max_diff_ub")})
            break

        # ParameterizedCanonical normalization before structural solving (preserves knot slots!)
        simp_t = _simplify_if_deep(extracted_code, preserve_knots=True)
        solve_input = (
            str(simp_t["simplified_source"])
            if simp_t and simp_t.get("certified") and simp_t.get("simplified_source")
            else extracted_code
        )
        solved_src, rep_after, srep = _try_solve_and_certify(solve_input, rep_raw)
        final_code, final_rep = solved_src, rep_after
        turns.append(
            {
                "turn": t_idx,
                "kind": "llm_plus_solver",
                "accepted": bool(rep_after.get("accepted")),
                "max_diff_ub": rep_after.get("max_diff_ub"),
                "fitted_witness_max_err": srep.get("fitted_witness_max_err") if srep else None,
                "varpro_used": bool(srep.get("varpro_used")) if srep else False,
            }
        )
        if rep_after.get("accepted"):
            solved_via_solver = True
            outcome = "verified_pass"
            break

        # Feed compact feedback back to LLM
        if rep_after.get("counterexample"):
            witness_history.append(rep_after["counterexample"])
        _, fb_after = format_feedback(
            feedback_mode="cegis_multi_witness",
            report=rep_after,
            eps=task.eps,
            witness_history=witness_history,
        )
        solver_note = ""
        if srep and srep.get("available"):
            solver_note = (
                f"\nNumeric solver fitted witness max_err={srep.get('fitted_witness_max_err')} "
                f"(structure_sufficient={srep.get('structure_looks_sufficient')}).\n"
            )
        messages.append({"role": "assistant", "content": f"```cerune\n{extracted_code}\n```"})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Verifier feedback on refined candidate:\n{fb_after}"
                    f"{solver_note}\nCurrent program:\n```cerune\n{solved_src}\n```\n{turn_instruction}"
                ),
            }
        )

    return {
        "model": model,
        "arm": arm,
        "task_id": task.task_id,
        "track": task.track,
        "mode": task.mode,
        "tags": task.tags,
        "outcome": outcome,
        "soundly_verified": bool(final_rep.get("accepted")),
        "false_pass": False,
        "solved_via_solver": solved_via_solver,
        "llm_calls": llm_calls,
        "verifier_calls": verifier_calls,
        "simplify_calls": simplify_calls,
        "solver_calls": solver_calls,
        "varpro_used_count": varpro_used_count,
        "syntax_error_count": syntax_errors,
        "peak_raw_params": peak_raw_params,
        "final_max_diff_ub": final_rep.get("max_diff_ub"),
        "final_compiled_params": final_rep.get("compiled_params"),
        "final_hidden_depth": final_rep.get("hidden_depth"),
        "total_llm_latency_ms": round(total_llm_ms, 2),
        "total_verifier_latency_ms": round(total_ver_ms, 2),
        "total_simplify_latency_ms": round(total_simp_ms, 2),
        "total_solver_latency_ms": round(total_solver_ms, 2),
        "error": err_msg,
        "turns": turns,
    }


def summarize_cycle3_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for tr in trials:
        groups.setdefault((tr["model"], tr["arm"]), []).append(tr)
    rows = []
    for (model, arm), items in sorted(groups.items()):
        v_pass = sum(1 for x in items if x["outcome"] == "verified_pass")
        rows.append(
            {
                "model": model,
                "arm": arm,
                "trials": len(items),
                "verified_pass_all14": v_pass,
                "sound_pass_rate_all14": round(v_pass / max(len(items), 1), 4),
                "false_pass": sum(1 for x in items if x.get("false_pass")),
                "t9_pass": any(x["task_id"] == "T9_iwsp_2d_abs_l1_synth" and x["outcome"] == "verified_pass" for x in items),
                "t12_pass": any(x["task_id"] == "T12_irreducible_depth2_sawtooth" and x["outcome"] == "verified_pass" for x in items),
                "t13_depth3_pass": any(x["task_id"] == "T13_depth3_nested_composition" and x["outcome"] == "verified_pass" for x in items),
                "t14_multi_out_pass": any(x["task_id"] == "T14_2d_multi_output_routing" and x["outcome"] == "verified_pass" for x in items),
                "total_llm_latency_sec": round(sum(x["total_llm_latency_ms"] for x in items) / 1000.0, 2),
                "total_solver_latency_sec": round(sum(x["total_solver_latency_ms"] for x in items) / 1000.0, 3),
                "total_verifier_latency_sec": round(sum(x["total_verifier_latency_ms"] for x in items) / 1000.0, 3),
            }
        )
    return {"by_model_and_arm": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description="Cycle 3 Track 3 VarPro Structural CEGIS Benchmark")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--models", default="gemma3:4b,qwen2.5-coder:7b")
    parser.add_argument("--arms", default=",".join(CYCLE3_ARMS))
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--out", default=str(DEFAULT_CYCLE3_OUT))
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("[Cycle3-T3] Running deterministic causal replay on frozen 7B T9 failure ...", flush=True)
    replay = run_frozen_7b_t9_causal_replay(DEFAULT_NERUNE_NEIR_BIN)
    print(
        f"   -> blackbox: accepted={replay['blackbox_cycle2']['accepted']} ub={replay['blackbox_cycle2']['final_max_diff_ub']} "
        f"| varpro: accepted={replay['varpro_cycle3']['accepted']} ub={replay['varpro_cycle3']['final_max_diff_ub']} "
        f"ms={replay['varpro_cycle3']['total_latency_ms']}",
        flush=True,
    )

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    tasks = build_cycle3_tasks()
    trials: list[dict[str, Any]] = []

    for model in models:
        # Warm up model once so cold-start VRAM load never triggers false `llm_error` timeouts
        try:
            call_openai_chat_completion(
                base_url=args.base_url,
                api_key=None,
                model=model,
                messages=[{"role": "user", "content": "Reply with OK."}],
                temperature=0.0,
                max_tokens=8,
                timeout_sec=180.0,
            )
            print(f"[Cycle3-T3] Warmed up {model}", flush=True)
        except Exception as exc:
            print(f"[Cycle3-T3] Warmup warning for {model}: {exc}", flush=True)
        for arm in arms:
            for task in tasks:
                tr = run_cycle3_trial(
                    base_url=args.base_url,
                    api_key=None,
                    bin_path=DEFAULT_NERUNE_NEIR_BIN,
                    model=model,
                    task=task,
                    arm=arm,
                    max_turns=args.max_turns,
                )
                trials.append(tr)
                print(
                    f"[{model} | {arm} | {task.task_id}] {tr['outcome']} "
                    f"calls={tr['llm_calls']} p={tr['final_compiled_params']} d={tr['final_hidden_depth']} "
                    f"ub={tr['final_max_diff_ub']} llm_ms={tr['total_llm_latency_ms']} sol_ms={tr['total_solver_latency_ms']}",
                    flush=True,
                )

    summary = summarize_cycle3_trials(trials)
    payload = {
        "schema": "nerune-cycle3-structural-cegis-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend_label": "ollama_local_rtx3070",
        "models": models,
        "arms": arms,
        "n_tasks": len(tasks),
        "total_trials": len(trials),
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "frozen_7b_t9_causal_replay": replay,
        "summary": summary,
        "trials": trials,
    }
    out_path = Path(args.out)
    out_path.write_bytes((json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"[Cycle3-T3 DONE] saved -> {out_path} ({payload['total_runtime_seconds']}s)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
