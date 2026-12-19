"""Real-LLM Verified-iWSP CEGIS Runner (OpenAI-Compatible `/v1/chat/completions`).

Drives an iterative counterexample-guided weight-space programming loop where a real LLM
(served by `nerune_openai_server.py`, local Ollama `/v1`, vLLM, or any OpenAI-compatible
endpoint) writes and repairs pure Cerune programs verified by `nerune-neir verified-iwsp`
(exact `LoopedModel::unroll_relu_to_deep_mlp` + `DifferentialZonotope` SISM + B&B).

Supports A/B feedback ablation on identical tasks and starter programs:
  - `cegis_continuous`: Full Nerune diagnostics (`FailureCategory`, concrete
    `CounterexampleWitness` `(x, spec(x), cand(x), |diff|)`, continuous `max_diff_ub`,
    and cumulative witness table across turns).
  - `finite_grid_scalar`: iWSP-style sparse finite-grid scalar error (`grid_n=3`,
    pass/fail + max abs error only; withholds `FailureCategory`, continuous upper bound,
    and witnesses). Stops immediately on `finite_grid_passed=true` and audits post-hoc
    with Nerune SISM to measure empirical `CE22` false-pass rates honestly.

Zero third-party dependencies (Python stdlib `urllib.request` only).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NERUNE_NEIR_BIN = (
    REPO_ROOT
    / "experiments"
    / "bidirectional_compiler"
    / "target"
    / "release"
    / ("nerune-neir.exe" if os.name == "nt" else "nerune-neir")
)
DEFAULT_OUT_PATH = (
    REPO_ROOT / "experiments" / "model_semantic_ir" / "observations_verified_iwsp_real_llm.json"
)


RELU_HELPER = """fn relu(z: f64) -> f64 {
    if z > 0.0 {
        return z;
    }
    return 0.0;
}"""


@dataclass(frozen=True)
class IwspTask:
    task_id: str
    track: str  # "A_deep" or "B_looped"
    mode: str  # "deep" or "looped"
    title: str
    spec_source: str
    spec_fn: str
    cand_fn: str
    lo: list[float]
    hi: list[float]
    eps: float
    max_boxes: int
    max_depth: int
    grid_n: int
    starter_source: str | None
    prompt_description: str
    syntax_note: str
    tags: list[str] = field(default_factory=list)


def build_default_tasks() -> list[IwspTask]:
    """Seven scientifically clean tasks where hidden target numeric constants are NOT leaked."""
    deep_syntax = (
        "Rules for Cerune code (note: Cerune requires explicit `return` statements; no Rust implicit returns):\n"
        f"- Copy this exact `relu` helper verbatim:\n```cerune\n{RELU_HELPER}\n```\n"
        "- Define `fn cand_fn(...) -> f64` using ONLY float literals (e.g. `0.5`, `-1.0`, `2.0`), "
        "`+`, `-`, `*` (by constants), and calls to `relu(...)`.\n"
        "- Local bindings require explicit types (e.g. `let theta: f64 = ...;`), or inline float literals directly.\n"
        "- Do NOT multiply two input-dependent expressions together, and do NOT use loops, `if` in `cand_fn`, or extra functions.\n"
        "- Structural simplification (removing redundant terms or returning a constant) is allowed.\n"
        "- Output ONLY a single fenced ```cerune ... ``` code block."
    )
    loop_syntax = (
        "Rules for Cerune bounded-loop code:\n"
        "- Include the exact `relu` helper function.\n"
        "- Define `fn cand_fn(x0: f64) -> f64` with exactly:\n"
        "  1. `mut h: f64 = <affine expr of x0>;`\n"
        "  2. `mut t: i64 = 0;`\n"
        "  3. `while t < R { h = <update using h, x0, relu(...)>; t = t + 1; }` (use a static integer bound R >= 1; unbounded `while` conditions are rejected).\n"
        "  4. `return h;` (or an affine expression of `h`).\n"
        "- Use float literals (e.g. `0.25`, `0.5`, `1.0`) inside `h` expressions.\n"
        "- Output ONLY a single fenced ```cerune ... ``` code block."
    )

    return [
        IwspTask(
            task_id="T1_clamp_repair",
            track="A_deep",
            mode="deep",
            title="1D shifted clamp ReLU threshold repair",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64) -> f64 {\n"
                "    return relu(x0 + 0.5) - relu(x0 - 0.5) - 0.5;\n"
                "}\n"
            ),
            spec_fn="spec_fn",
            cand_fn="cand_fn",
            lo=[-1.5],
            hi=[1.5],
            eps=1.0e-3,
            max_boxes=256,
            max_depth=4,
            grid_n=3,
            starter_source=(
                f"{RELU_HELPER}\n\n"
                "fn cand_fn(x0: f64) -> f64 {\n"
                "    return relu(x0 + 0.2) - relu(x0 - 0.8) - 0.3;\n"
                "}\n"
            ),
            prompt_description=(
                "Repair the three numeric constants in `cand_fn(x0) = relu(x0 + a) - relu(x0 - b) - c` "
                "so it matches the hidden continuous specification on `x0 in [-1.5, 1.5]` within `eps = 1e-3`. "
                "The target constants are NOT given; infer them strictly from verifier feedback."
            ),
            syntax_note=deep_syntax,
            tags=["deep", "repair", "1d"],
        ),
        IwspTask(
            task_id="T2_hinge_bias_scale_repair",
            track="A_deep",
            mode="deep",
            title="1D asymmetric piecewise-linear hinge repair",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64) -> f64 {\n"
                "    return 0.75 + 1.5 * relu(x0 - 0.25) - 2.0 * relu(-x0 - 0.5);\n"
                "}\n"
            ),
            spec_fn="spec_fn",
            cand_fn="cand_fn",
            lo=[-1.5],
            hi=[1.5],
            eps=1.0e-3,
            max_boxes=256,
            max_depth=4,
            grid_n=3,
            starter_source=(
                f"{RELU_HELPER}\n\n"
                "fn cand_fn(x0: f64) -> f64 {\n"
                "    return 0.5 + 1.0 * relu(x0) - 1.0 * relu(-x0 - 0.2);\n"
                "}\n"
            ),
            prompt_description=(
                "Repair the bias, slopes, and knot thresholds of "
                "`cand_fn(x0) = c0 + s1 * relu(x0 - t1) - s2 * relu(-x0 - t2)` "
                "so it matches the hidden continuous specification on `x0 in [-1.5, 1.5]` within `eps = 1e-3`. "
                "Infer all constants strictly from verifier feedback."
            ),
            syntax_note=deep_syntax,
            tags=["deep", "repair", "1d", "multi_param"],
        ),
        IwspTask(
            task_id="T3_2d_nested_relu_repair",
            track="A_deep",
            mode="deep",
            title="2D nested depth-2 ReLU repair",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64, x1: f64) -> f64 {\n"
                "    return relu(x0 + x1 - 0.2) - 0.5 * relu(relu(x0 - 0.3) - 0.4);\n"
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
                "    return relu(x0 + x1 - 0.5) - 1.0 * relu(relu(x0 - 0.1) - 0.2);\n"
                "}\n"
            ),
            prompt_description=(
                "Repair the constants in the 2D nested depth-2 ReLU function "
                "`cand_fn(x0, x1) = relu(x0 + x1 - a) - s * relu(relu(x0 - b) - c)` "
                "so it matches the hidden continuous specification on `(x0, x1) in [-1.0, 1.0]^2` within `eps = 1e-3`. "
                "Infer all constants strictly from verifier feedback."
            ),
            syntax_note=deep_syntax,
            tags=["deep", "repair", "2d", "nested"],
        ),
        IwspTask(
            task_id="T4_deadzone_synth",
            track="A_deep",
            mode="deep",
            title="1D symmetric deadzone synthesis from feedback",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64) -> f64 {\n"
                "    return relu(x0 - 0.4) + relu(-x0 - 0.4);\n"
                "}\n"
            ),
            spec_fn="spec_fn",
            cand_fn="cand_fn",
            lo=[-1.2],
            hi=[1.2],
            eps=1.0e-3,
            max_boxes=256,
            max_depth=4,
            grid_n=3,
            starter_source=None,
            prompt_description=(
                "Synthesize a symmetric deadzone function in Cerune of the form "
                "`cand_fn(x0) = relu(x0 - theta) + relu(-x0 - theta)` where `theta` is a hidden constant in `(0.0, 1.0)`. "
                "Match the hidden specification on `x0 in [-1.2, 1.2]` within `eps = 1e-3`. "
                "Start with a reasonable guess (e.g. `theta = 0.5`) and refine strictly from verifier feedback."
            ),
            syntax_note=deep_syntax,
            tags=["deep", "synthesis", "1d"],
        ),
        IwspTask(
            task_id="T5_interior_bump_ce22_trap",
            track="A_deep",
            mode="deep",
            title="CE22 interior hat-bump trap invisible to 3-point grid",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64) -> f64 {\n"
                "    return 0.0;\n"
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
                "    return relu(0.5 - relu(x0 - 0.5) - relu(0.5 - x0));\n"
                "}\n"
            ),
            prompt_description=(
                "Repair `cand_fn(x0)` so it matches the hidden continuous specification across the ENTIRE "
                "interval `x0 in [-1.0, 1.0]` within `eps = 1e-3`. Beware that sparse grid checks may miss interior bumps. "
                "Infer the correct continuous function strictly from verifier feedback."
            ),
            syntax_note=deep_syntax,
            tags=["deep", "ce22", "false_pass_trap"],
        ),
        IwspTask(
            task_id="T6_looped_damped_iter_repair",
            track="B_looped",
            mode="looped",
            title="Bounded looped recurrence prelude & step-gain repair",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64) -> f64 {\n"
                "    mut h: f64 = 0.5 * x0 - 0.2;\n"
                "    mut t: i64 = 0;\n"
                "    while t < 4 {\n"
                "        h = h + 0.25 * relu(x0 - h);\n"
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
                "    mut h: f64 = 0.5 * x0 + 0.1;\n"
                "    mut t: i64 = 0;\n"
                "    while t < 4 {\n"
                "        h = h + 0.5 * relu(x0 - h);\n"
                "        t = t + 1;\n"
                "    }\n"
                "    return h;\n"
                "}\n"
            ),
            prompt_description=(
                "Repair the prelude offset `b0` and loop step gain `alpha` in the bounded 4-step recurrent "
                "Cerune function `h = 0.5 * x0 + b0; while t < 4 { h = h + alpha * relu(x0 - h); t = t + 1; } return h;` "
                "so it matches the hidden continuous specification on `x0 in [-1.0, 1.0]` within `eps = 1e-3`. "
                "Infer `b0` and `alpha` strictly from verifier feedback."
            ),
            syntax_note=loop_syntax,
            tags=["looped", "repair", "1d", "weight_tied"],
        ),
        IwspTask(
            task_id="T7_looped_f2_and_alpha_repair",
            track="B_looped",
            mode="looped",
            title="Looped F2 unbounded-loop rejection plus parameter repair",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64) -> f64 {\n"
                "    mut h: f64 = 0.5 * x0 + 0.4;\n"
                "    mut t: i64 = 0;\n"
                "    while t < 4 {\n"
                "        h = h + 0.25 * relu(h);\n"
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
                "    mut h: f64 = 0.5 * x0 + 0.1;\n"
                "    mut t: i64 = 0;\n"
                "    while h > 0.0 {\n"
                "        h = h + 0.5 * relu(h);\n"
                "        t = t + 1;\n"
                "    }\n"
                "    return h;\n"
                "}\n"
            ),
            prompt_description=(
                "Repair `cand_fn(x0)` so it compiles as a statically bounded weight-tied recurrent Cerune program "
                "(fixed `R = 4` iterations, `while t < 4`) AND matches the hidden continuous specification on "
                "`x0 in [-1.0, 1.0]` within `eps = 1e-3`. Keep the structure "
                "`h = 0.5 * x0 + b0; while t < 4 { h = h + alpha * relu(h); t = t + 1; } return h;` "
                "and infer `b0` and `alpha` strictly from verifier feedback."
            ),
            syntax_note=loop_syntax,
            tags=["looped", "f2_repair", "1d", "weight_tied"],
        ),
    ]


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:cerune|ceru|rust|rs|text|)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_cerune_code(raw_content: str) -> str:
    """Strips optional `<think>...</think>` blocks and extracts the Cerune candidate source."""
    cleaned = _THINK_RE.sub("", raw_content or "").strip()
    matches = _FENCE_RE.findall(cleaned)
    if matches:
        for block in reversed(matches):
            if "fn " in block:
                return block.strip() + "\n"
        return matches[-1].strip() + "\n"
    fn_idx = cleaned.find("fn ")
    if fn_idx >= 0:
        return cleaned[fn_idx:].strip() + "\n"
    return cleaned + ("\n" if cleaned else "")


def build_openai_chat_payload(
    *,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Wire payload compatible with `nerune_openai_server.py`, Ollama `/v1`, vLLM, and OpenAI."""
    return {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }


def call_openai_chat_completion(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Calls POST `<base_url>/chat/completions` using pure stdlib `urllib.request`."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = build_openai_chat_payload(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body[:500]}") from exc
    latency_ms = (time.perf_counter() - t0) * 1000.0
    data = json.loads(body_bytes.decode("utf-8"))
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    usage = data.get("usage") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "usage": usage,
        "latency_ms": round(latency_ms, 2),
        "raw_model": data.get("model", model),
    }


def run_nerune_verified_iwsp(
    *,
    bin_path: Path,
    task: IwspTask,
    candidate_source: str,
) -> dict[str, Any]:
    """Invokes `nerune-neir verified-iwsp` and returns its parsed JSON report."""
    with tempfile.TemporaryDirectory(prefix="nerune_iwsp_") as td:
        tmp = Path(td)
        spec_path = tmp / "spec.ceru"
        cand_path = tmp / "cand.ceru"
        spec_path.write_text(task.spec_source, encoding="utf-8")
        cand_path.write_text(candidate_source, encoding="utf-8")
        cmd = [
            str(bin_path),
            "verified-iwsp",
            "--mode",
            task.mode,
            "--spec",
            str(spec_path),
            "--spec-fn",
            task.spec_fn,
            "--candidate",
            str(cand_path),
            "--cand-fn",
            task.cand_fn,
            "--lo",
            ",".join(str(v) for v in task.lo),
            "--hi",
            ",".join(str(v) for v in task.hi),
            "--eps",
            str(task.eps),
            "--max-boxes",
            str(task.max_boxes),
            "--max-depth",
            str(task.max_depth),
            "--grid-n",
            str(task.grid_n),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(
                f"`nerune-neir verified-iwsp` exited {proc.returncode}: {proc.stderr.strip()}"
            )
        rep = json.loads(proc.stdout)
        rep["verifier_latency_ms"] = round(elapsed_ms, 2)
        return rep


def format_feedback(
    *,
    feedback_mode: str,
    report: dict[str, Any],
    eps: float,
    witness_history: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Formats verifier feedback for the requested ablation arm.

    Returns `(arm_accepted, feedback_text)`.
    """
    if feedback_mode == "cegis_continuous":
        if report.get("accepted"):
            return True, report["feedback_message"]
        lines = [
            f"VERIFIER_STATUS: REJECTED",
            f"failure_category: {report.get('failure_category')}",
            f"diff_status: {report.get('diff_status')}",
            f"max_diff_ub: {report.get('max_diff_ub')}",
            f"message: {report.get('feedback_message')}",
        ]
        if witness_history:
            lines.append("Observed counterexample witnesses so far (use these to solve for the exact parameters):")
            for idx, w in enumerate(witness_history[-8:], start=1):
                xs = ", ".join(f"{v:.6g}" for v in w["x"])
                sa = ", ".join(f"{v:.6g}" for v in w["output_a"])
                sb = ", ".join(f"{v:.6g}" for v in w["output_b"])
                lines.append(
                    f"  #{idx}: x=[{xs}] -> spec=[{sa}], cand=[{sb}], |diff|={w['max_abs_diff']:.6g}"
                )
        return False, "\n".join(lines)

    if feedback_mode == "cegis_multi_witness":
        if report.get("accepted"):
            return True, report["feedback_message"]
        lines = [
            "VERIFIER_STATUS: REJECTED",
            f"failure_category: {report.get('failure_category')}",
            f"diff_status: {report.get('diff_status')}",
            f"max_diff_ub: {report.get('max_diff_ub')}",
            f"message: {report.get('feedback_message')}",
        ]
        bundle = report.get("witness_bundle") or []
        if bundle:
            lines.append(
                "Current-candidate multi-point counterexamples (solve simultaneously for ALL unknown parameters):"
            )
            for idx, w in enumerate(bundle[:8], start=1):
                xs = ", ".join(f"{v:.6g}" for v in w["x"])
                sa = ", ".join(f"{v:.6g}" for v in w["output_a"])
                sb = ", ".join(f"{v:.6g}" for v in w["output_b"])
                lines.append(
                    f"  pt#{idx}: x=[{xs}] -> spec=[{sa}], cand=[{sb}], (spec-cand)={w['output_a'][0]-w['output_b'][0]:+.6g}, |diff|={w['max_abs_diff']:.6g}"
                )
        elif report.get("failure_category") == "ir_representation_limit":
            lines.append(
                "Hint: remove nonlinear products (e.g. relu(...) * relu(...)); use only affine combinations of relu(...) or a constant."
            )
        return False, "\n".join(lines)

    if feedback_mode == "finite_grid_scalar":
        if report.get("finite_grid_passed"):
            err = report.get("finite_grid_max_err")
            return True, (
                f"FINITE_GRID_STATUS: PASS (grid_points={report.get('finite_grid_points_checked')}, "
                f"max_abs_err={err:.6g} <= {eps:.3e})"
            )
        if report.get("finite_grid_points_checked", 0) == 0:
            return False, (
                "FINITE_GRID_STATUS: FAIL\n"
                "Candidate could not be compiled/evaluated on the finite grid. "
                "Ensure valid Cerune syntax and bounded loop rules."
            )
        err = report.get("finite_grid_max_err")
        return False, (
            f"FINITE_GRID_STATUS: FAIL\n"
            f"grid_points_checked: {report.get('finite_grid_points_checked')}\n"
            f"grid_max_abs_err: {err:.6g} (target <= {eps:.3e})\n"
            "Adjust the constants to reduce the scalar grid error."
        )

    raise ValueError(f"Unsupported feedback_mode: {feedback_mode}")


def run_single_trial(
    *,
    base_url: str,
    api_key: str | None,
    bin_path: Path,
    model: str,
    task: IwspTask,
    feedback_mode: str,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    timeout_sec: float,
    allow_cot: bool = False,
) -> dict[str, Any]:
    if allow_cot:
        system_prompt = (
            "You are an expert weight-space programmer editing Cerune numerical functions in a "
            "CEGIS verification loop. Before editing, write a concise step-by-step algebraic "
            "derivation solving for the unknown parameters from ALL observed verifier points "
            "(checking piecewise regimes / slopes / offsets / compiler diagnostics). "
            "End every response with exactly one fenced ```cerune ... ``` code block containing "
            "the full runnable program."
        )
        turn_instruction = (
            "First write a brief step-by-step algebraic derivation solving for the parameters "
            "from the verifier feedback above (do not repeat the exact same code if it failed). "
            "Then end with a single fenced ```cerune ... ``` code block."
        )
    else:
        system_prompt = (
            "You are an expert weight-space programmer editing Cerune numerical functions in a "
            "CEGIS verification loop. Never guess blindly when verifier evidence is available; "
            "solve analytically from the observed errors and return ONLY a single ```cerune ... ``` block."
        )
        turn_instruction = (
            "Update the constants/code to satisfy the specification and return ONLY "
            "a single fenced ```cerune ... ``` code block."
        )
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    witness_history: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []

    arm_accepted = False
    final_sound_accepted = False
    false_pass = False
    llm_calls = 0
    total_llm_ms = 0.0
    total_verifier_ms = 0.0
    prompt_tokens_total = 0
    completion_tokens_total = 0
    syntax_error_count = 0
    f2_rejection_count = 0
    repaired_from_f2 = False
    saw_f2 = False
    final_report: dict[str, Any] | None = None
    final_code: str | None = task.starter_source
    error_note: str | None = None

    syntax_note = task.syntax_note
    if allow_cot:
        syntax_note = syntax_note.replace(
            "- Output ONLY a single fenced ```cerune ... ``` code block.",
            "- End your response with a single fenced ```cerune ... ``` code block (brief algebraic reasoning before the block is encouraged).",
        )

    # Turn 0: verify starter program (if present) before asking the LLM
    if task.starter_source is not None:
        rep0 = run_nerune_verified_iwsp(
            bin_path=bin_path, task=task, candidate_source=task.starter_source
        )
        total_verifier_ms += rep0.get("verifier_latency_ms", 0.0)
        if rep0.get("counterexample"):
            witness_history.append(rep0["counterexample"])
        if rep0.get("failure_category") == "source_expressiveness_or_unsupported_construct":
            saw_f2 = True
            f2_rejection_count += 1
        elif rep0.get("failure_category") == "source_syntax_or_type_error":
            syntax_error_count += 1

        arm_ok0, fb0 = format_feedback(
            feedback_mode=feedback_mode,
            report=rep0,
            eps=task.eps,
            witness_history=witness_history,
        )
        final_report = rep0
        turns.append(
            {
                "turn": 0,
                "kind": "starter_eval",
                "code": task.starter_source,
                "verifier_report": rep0,
                "arm_feedback": fb0,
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
                        f"{syntax_note}\n\n"
                        f"Current starter Cerune program:\n```cerune\n{task.starter_source.strip()}\n```\n\n"
                        f"Initial verifier feedback:\n{fb0}\n\n"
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
                    f"{syntax_note}\n\n"
                    "Provide your initial Cerune program."
                ),
            }
        )

    # CEGIS repair/synthesis turns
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
                turns.append(
                    {
                        "turn": turn_idx,
                        "kind": "llm_error",
                        "error": error_note,
                    }
                )
                break

            llm_calls += 1
            total_llm_ms += llm_res["latency_ms"]
            usage = llm_res.get("usage") or {}
            prompt_tokens_total += int(usage.get("prompt_tokens") or 0)
            completion_tokens_total += int(usage.get("completion_tokens") or 0)

            raw_content = llm_res["content"]
            raw_reasoning = llm_res["reasoning"]
            code = extract_cerune_code(raw_content)
            final_code = code

            rep = run_nerune_verified_iwsp(
                bin_path=bin_path, task=task, candidate_source=code
            )
            total_verifier_ms += rep.get("verifier_latency_ms", 0.0)
            if rep.get("counterexample"):
                witness_history.append(rep["counterexample"])

            fc = rep.get("failure_category")
            if fc == "source_syntax_or_type_error":
                syntax_error_count += 1
            elif fc == "source_expressiveness_or_unsupported_construct":
                saw_f2 = True
                f2_rejection_count += 1
            elif saw_f2 and rep.get("compiled_params") is not None:
                repaired_from_f2 = True

            arm_ok, fb = format_feedback(
                feedback_mode=feedback_mode,
                report=rep,
                eps=task.eps,
                witness_history=witness_history,
            )
            final_report = rep
            turns.append(
                {
                    "turn": turn_idx,
                    "kind": "llm_turn",
                    "raw_response": raw_content,
                    "reasoning_excerpt": raw_reasoning[:1000] if raw_reasoning else None,
                    "finish_reason": llm_res.get("finish_reason"),
                    "usage": usage,
                    "llm_latency_ms": llm_res["latency_ms"],
                    "extracted_code": code,
                    "verifier_report": rep,
                    "arm_feedback": fb,
                    "arm_accepted": arm_ok,
                }
            )
            if arm_ok:
                arm_accepted = True
                final_sound_accepted = bool(rep.get("accepted"))
                false_pass = arm_accepted and not final_sound_accepted
                break

            messages.append({"role": "assistant", "content": raw_content or code})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Turn {turn_idx} verifier feedback:\n{fb}\n\n"
                        f"{turn_instruction}"
                    ),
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
        "task_id": task.task_id,
        "track": task.track,
        "mode": task.mode,
        "tags": task.tags,
        "feedback_mode": feedback_mode,
        "outcome": outcome,
        "arm_accepted": arm_accepted,
        "soundly_verified": final_sound_accepted,
        "false_pass": false_pass,
        "llm_calls": llm_calls,
        "turns_recorded": len(turns),
        "syntax_error_count": syntax_error_count,
        "f2_rejection_count": f2_rejection_count,
        "saw_f2": saw_f2,
        "repaired_from_f2": repaired_from_f2,
        "final_max_diff_ub": final_report.get("max_diff_ub") if final_report else None,
        "final_finite_grid_max_err": (
            final_report.get("finite_grid_max_err") if final_report else None
        ),
        "final_compiled_params": final_report.get("compiled_params") if final_report else None,
        "final_hidden_depth": final_report.get("hidden_depth") if final_report else None,
        "final_default_loops": final_report.get("default_loops") if final_report else None,
        "final_step_lipschitz_ub": (
            final_report.get("step_lipschitz_ub") if final_report else None
        ),
        "final_is_banach_contraction": (
            final_report.get("is_banach_contraction") if final_report else None
        ),
        "total_llm_latency_ms": round(total_llm_ms, 2),
        "total_verifier_latency_ms": round(total_verifier_ms, 2),
        "prompt_tokens_total": prompt_tokens_total,
        "completion_tokens_total": completion_tokens_total,
        "final_code": final_code,
        "error": error_note,
        "turns": turns,
    }


def summarize_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    by_key: dict[str, list[dict[str, Any]]] = {}
    for t in trials:
        k = f"{t['model']}|{t['feedback_mode']}"
        by_key.setdefault(k, []).append(t)

    summary_rows: list[dict[str, Any]] = []
    for k, rows in sorted(by_key.items()):
        model, fm = k.split("|", 1)
        n = len(rows)
        n_verified = sum(1 for r in rows if r["outcome"] == "verified_pass")
        n_false_pass = sum(1 for r in rows if r["outcome"] == "false_pass")
        n_arm_accept = sum(1 for r in rows if r["arm_accepted"])
        n_api_err = sum(1 for r in rows if r["outcome"] == "api_error")
        llm_turns_solved = [r["llm_calls"] for r in rows if r["outcome"] == "verified_pass"]
        f2_rows = [r for r in rows if r["saw_f2"]]
        f2_repaired = sum(1 for r in f2_rows if r["repaired_from_f2"])
        summary_rows.append(
            {
                "model": model,
                "feedback_mode": fm,
                "trials": n,
                "verified_pass": n_verified,
                "false_pass": n_false_pass,
                "arm_accepted": n_arm_accept,
                "api_error": n_api_err,
                "false_pass_rate_among_accepted": (
                    round(n_false_pass / n_arm_accept, 4) if n_arm_accept else 0.0
                ),
                "sound_pass_rate": round(n_verified / n, 4) if n else 0.0,
                "mean_llm_calls_when_verified": (
                    round(sum(llm_turns_solved) / len(llm_turns_solved), 2)
                    if llm_turns_solved
                    else None
                ),
                "mean_llm_calls_all": round(sum(r["llm_calls"] for r in rows) / n, 2) if n else 0.0,
                "syntax_errors_total": sum(r["syntax_error_count"] for r in rows),
                "f2_tasks": len(f2_rows),
                "f2_repaired_to_bounded": f2_repaired,
                "total_llm_latency_sec": round(
                    sum(r["total_llm_latency_ms"] for r in rows) / 1000.0, 2
                ),
                "total_verifier_latency_sec": round(
                    sum(r["total_verifier_latency_ms"] for r in rows) / 1000.0, 3
                ),
            }
        )
    return {"by_model_and_mode": summary_rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Real-LLM Verified-iWSP CEGIS runner")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--backend-label", default="ollama_openai_compatible")
    ap.add_argument("--models", default="qwen2.5-coder:7b,gemma3:4b")
    ap.add_argument("--modes", default="cegis_multi_witness,finite_grid_scalar")
    ap.add_argument("--tasks", default="", help="Comma-separated task_ids (empty = all 7)")
    ap.add_argument("--api-key-env", default="", help="Optional env var holding Bearer token")
    ap.add_argument("--bin", default=str(DEFAULT_NERUNE_NEIR_BIN))
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout-sec", type=float, default=120.0)
    ap.add_argument("--allow-cot", action="store_true", help="Allow step-by-step algebra before fenced code")
    ap.add_argument("--out", default=str(DEFAULT_OUT_PATH))
    args = ap.parse_args(argv)

    bin_path = Path(args.bin)
    if not bin_path.is_file():
        print(f"error: nerune-neir binary not found at {bin_path}", file=sys.stderr)
        return 2

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    feedback_modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    all_tasks = build_default_tasks()
    if args.tasks:
        wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
        tasks = [t for t in all_tasks if t.task_id in wanted]
    else:
        tasks = all_tasks

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    run_doc: dict[str, Any] = {
        "schema": "nerune-verified-iwsp-real-llm-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend_label": args.backend_label,
        "base_url": args.base_url,
        "wire_protocol": "openai_chat_completions_v1 (identical HTTP contract to nerune_openai_server.py)",
        "models": models,
        "feedback_modes": feedback_modes,
        "max_turns": args.max_turns,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "allow_cot": args.allow_cot,
        "eps_default": 1.0e-3,
        "grid_n_default": 3,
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

    total = len(models) * len(feedback_modes) * len(tasks)
    done = 0
    for model in models:
        for fm in feedback_modes:
            for task in tasks:
                done += 1
                print(
                    f"[{done}/{total}] model={model} mode={fm} task={task.task_id} ...",
                    flush=True,
                )
                trial = run_single_trial(
                    base_url=args.base_url,
                    api_key=api_key,
                    bin_path=bin_path,
                    model=model,
                    task=task,
                    feedback_mode=fm,
                    max_turns=args.max_turns,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout_sec=args.timeout_sec,
                    allow_cot=args.allow_cot,
                )
                run_doc["trials"].append(trial)
                run_doc["summary"] = summarize_trials(run_doc["trials"])
                out_path.write_text(
                    json.dumps(run_doc, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                print(
                    f"   -> outcome={trial['outcome']} calls={trial['llm_calls']} "
                    f"max_ub={trial['final_max_diff_ub']} grid_err={trial['final_finite_grid_max_err']} "
                    f"llm_s={trial['total_llm_latency_ms']/1000.0:.1f}",
                    flush=True,
                )

    print(f"\nSaved {len(run_doc['trials'])} trials -> {out_path}", flush=True)
    print(json.dumps(run_doc["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
