"""Cycle 2 Track A: Two-Tier Canonical IR (`Evaluation` vs `Parameterized`) Verified-iWSP Ablation.

Directly tests the theoretical resolution of CE27 (Zero-Offset Elision Freezes Knot, proved
universally in `SemanticSimplify.lean` with minimax lower bound >= 1/3) across a 12-task
benchmark (`T1`–`T10` from M3 + `T11` 3D asymmetric piecewise + `T12` irreducible depth-2
Telgarsky-style sawtooth):

  - `arm4_eval_canon`: M3 Tier-1 `EvaluationCanonical` simplification before editing/solving
    (reproduces CE27 knot freezing on `T9` and 3D `T11`).
  - `arm5_two_tier_param_canon`: Cycle 2 Two-Tier IR workflow (`T107`–`T108`):
      * Tier-2 `ParameterizedCanonical` (`nerune-neir simplify --preserve-knot-slots`) during
        LLM feedback and witness-only numeric solving (eliminating CE26 depth bloat while
        preserving explicit `(0.0)` offset and `(1.0)` scale slots).
      * Tier-1 `EvaluationCanonical` (`nerune-neir simplify`) after fitting to compress the
        verified output circuit to minimal form (`T5 -> return 0.0;`, `T9 -> 13p`), gated by
        mandatory fail-closed continuous SISM verification.

Strict anti-leakage contract preserved: hidden `spec_source` is NEVER passed to the prompt or
the numeric solver.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from run_verified_iwsp_m3_ablation import (  # noqa: E402
    build_m3_tasks,
    fit_cerune_constants_on_witnesses,
    _dedup_witnesses,
    _format_ir_audit_block,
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

DEFAULT_CYCLE2_OUT = THIS_DIR / "observations_cycle2_two_tier_iwsp_local.json"
CYCLE2_ARMS = ("arm4_eval_canon", "arm5_two_tier_param_canon")


def build_cycle2_tasks() -> list[IwspTask]:
    """12 tasks: T1–T10 (M3) + T11 (3D zero-knot starter) + T12 (irreducible depth-2 sawtooth)."""
    base = build_m3_tasks()
    deep_syntax = base[0].syntax_note

    extra = [
        IwspTask(
            task_id="T11_3d_asymmetric_piecewise",
            track="A_deep",
            mode="deep",
            title="Cycle 2: 3D asymmetric ReLU sum from zero-offset starter (CE27 stress)",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64, x1: f64, x2: f64) -> f64 {\n"
                "    return 0.6 * relu(x0 - 0.25) - 0.8 * relu(x1 + 0.3) "
                "+ 1.1 * relu(x2 - 0.4) - 0.2;\n"
                "}\n"
            ),
            spec_fn="spec_fn",
            cand_fn="cand_fn",
            lo=[-1.0, -1.0, -1.0],
            hi=[1.0, 1.0, 1.0],
            eps=1.0e-3,
            max_boxes=512,
            max_depth=4,
            grid_n=3,
            starter_source=(
                f"{RELU_HELPER}\n\n"
                "fn cand_fn(x0: f64, x1: f64, x2: f64) -> f64 {\n"
                "    return 1.0 * relu(x0 - 0.0) - 1.0 * relu(x1 - 0.0) "
                "+ 1.0 * relu(x2 - 0.0) - 0.0;\n"
                "}\n"
            ),
            prompt_description=(
                "Repair all slopes, knot thresholds, and offset in the 3D piecewise-linear function "
                "`cand_fn(x0, x1, x2) = a0 * relu(x0 - t0) - a1 * relu(x1 - t1) + a2 * relu(x2 - t2) + c` "
                "so it matches the hidden continuous specification on `(x0, x1, x2) in [-1.0, 1.0]^3` "
                "within `eps = 1e-3`. Infer all constants strictly from verifier feedback."
            ),
            syntax_note=deep_syntax,
            tags=["deep", "cycle2", "3d", "ce27_stress"],
        ),
        IwspTask(
            task_id="T12_irreducible_depth2_sawtooth",
            track="A_deep",
            mode="deep",
            title="Cycle 2: Irreducible depth-2 Telgarsky-style sawtooth repair",
            spec_source=(
                f"{RELU_HELPER}\n\n"
                "fn spec_fn(x0: f64) -> f64 {\n"
                "    return relu(1.5 * relu(x0 + 0.4) - 3.0 * relu(x0 - 0.1) - 0.25) + 0.2;\n"
                "}\n"
            ),
            spec_fn="spec_fn",
            cand_fn="cand_fn",
            lo=[-1.0],
            hi=[1.0],
            eps=1.0e-3,
            max_boxes=512,
            max_depth=4,
            grid_n=3,
            starter_source=(
                f"{RELU_HELPER}\n\n"
                "fn cand_fn(x0: f64) -> f64 {\n"
                "    return relu(1.0 * relu(x0 + 0.2) - 2.0 * relu(x0 - 0.0) - 0.1) + 0.0;\n"
                "}\n"
            ),
            prompt_description=(
                "Repair all constants in the irreducible depth-2 nested ReLU sawtooth "
                "`cand_fn(x0) = relu(a * relu(x0 + t1) - b * relu(x0 - t2) - c) + d` "
                "so it matches the hidden continuous specification on `x0 in [-1.0, 1.0]` within "
                "`eps = 1e-3`. Preserve depth-2 nesting and infer all constants strictly from verifier feedback."
            ),
            syntax_note=deep_syntax,
            tags=["deep", "cycle2", "1d", "irreducible_depth2", "telgarsky"],
        ),
    ]
    return base + extra


def run_nerune_simplify_tier(
    *,
    bin_path: Path,
    candidate_source: str,
    fn_name: str,
    lo: list[float],
    hi: list[float],
    preserve_knot_slots: bool = False,
    eps: float = 1.0e-9,
    max_boxes: int = 512,
    max_depth: int = 4,
) -> dict[str, Any]:
    """Invokes `nerune-neir simplify` in either EvaluationCanonical or ParameterizedCanonical mode."""
    with tempfile.TemporaryDirectory(prefix="nerune_simp_t2_") as td:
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
        if preserve_knot_slots:
            cmd.append("--preserve-knot-slots")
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
        rw = data.get("rewrites") or {}
        id_b = data.get("identifiability_before") or {}
        id_a = data.get("identifiability_after") or {}
        simplified_source = (
            out_src.read_text(encoding="utf-8")
            if out_src.is_file()
            else data.get("reconstructed_cerune_source")
        )
        return {
            "available": True,
            "certified": bool(data.get("certified")),
            "fail_closed_reverted": bool(data.get("fail_closed_reverted")),
            "canonical_tier": data.get("canonical_tier"),
            "explicit_knot_slots_preserved": int(data.get("explicit_knot_slots_preserved", 0)),
            "original_params": int(data.get("original_params", 0)),
            "simplified_params": int(data.get("simplified_params", 0)),
            "param_compression_ratio": float(data.get("param_compression_ratio", 1.0)),
            "original_depth": int(data.get("original_depth", 0)),
            "simplified_depth": int(data.get("simplified_depth", 0)),
            "max_diff_ub": data.get("max_diff_ub"),
            "cancelled_knots_removed": int(rw.get("cancelled_knots_removed", 0)),
            "collinear_bundles_merged": int(rw.get("collinear_bundles_merged", 0)),
            "depth_collapse_applied": bool(rw.get("depth_collapse_applied", False)),
            "depth_collapse_refused_reason": rw.get("depth_collapse_refused_reason"),
            "deficit_before": id_b.get("hidden_symmetry_deficit"),
            "deficit_after": id_a.get("hidden_symmetry_deficit"),
            "simplified_source": simplified_source,
            "simplify_latency_ms": round(elapsed_ms, 2),
        }


def run_cycle2_trial(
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
    max_inner_solver_rounds: int = 3,
) -> dict[str, Any]:
    if arm not in CYCLE2_ARMS:
        raise ValueError(f"Unsupported Cycle 2 arm: {arm}")
    use_two_tier = arm == "arm5_two_tier_param_canon"

    system_prompt = (
        "You are an expert weight-space programmer editing Cerune numerical functions in a "
        "Two-Tier Neuro-Symbolic Verified-iWSP loop. A deterministic numeric solver tool will "
        "automatically fit float literals ONLY on observed verifier counterexamples, and "
        "Nerune's Semantic-IR simplifier + continuous SISM verifier will certify the result. "
        "Keep a CLEAN, STRUCTURALLY CORRECT Cerune program (valid syntax, bounded `while t < R` "
        "loops when looped, explicit float literals for tunable parameters/thresholds). "
        "Return ONLY a single ```cerune ... ``` code block."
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
    syntax_error_count = 0
    peak_raw_params = 0
    preserved_knot_slots_max = 0
    final_report: dict[str, Any] | None = None
    final_simp: dict[str, Any] | None = None
    final_code: str | None = task.starter_source
    solved_via_solver = False
    error_note: str | None = None

    def _run_edit_tier_simplify(code: str, rep: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal simplify_calls, total_simplify_ms, peak_raw_params, preserved_knot_slots_max
        cp = rep.get("compiled_params")
        if cp is not None:
            peak_raw_params = max(peak_raw_params, int(cp))
        if task.mode != "deep" or cp is None:
            return None
        simplify_calls += 1
        s = run_nerune_simplify_tier(
            bin_path=bin_path,
            candidate_source=code,
            fn_name=task.cand_fn,
            lo=task.lo,
            hi=task.hi,
            preserve_knot_slots=use_two_tier,
        )
        total_simplify_ms += s.get("simplify_latency_ms", 0.0)
        if s.get("available"):
            peak_raw_params = max(peak_raw_params, int(s["original_params"]))
            preserved_knot_slots_max = max(
                preserved_knot_slots_max, int(s.get("explicit_knot_slots_preserved", 0))
            )
        return s

    # Turn 0: evaluate starter program
    if task.starter_source is not None:
        rep0 = run_nerune_verified_iwsp(
            bin_path=bin_path, task=task, candidate_source=task.starter_source
        )
        verifier_calls += 1
        total_verifier_ms += rep0.get("verifier_latency_ms", 0.0)
        if rep0.get("counterexample"):
            witness_history.append(rep0["counterexample"])
        _dedup_witnesses(witness_map, rep0)
        simp0 = _run_edit_tier_simplify(task.starter_source, rep0)
        arm_ok0, fb0 = format_feedback(
            feedback_mode="cegis_multi_witness",
            report=rep0,
            eps=task.eps,
            witness_history=witness_history,
        )
        ir_blk0 = _format_ir_audit_block(task=task, report=rep0, simp=simp0)
        full_fb0 = f"{fb0}\n{ir_blk0}".strip() if ir_blk0 else fb0
        final_report = rep0
        final_simp = simp0
        turns.append(
            {
                "turn": 0,
                "kind": "starter_eval",
                "verifier_report": rep0,
                "simplify_report": simp0,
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
            if rep.get("failure_category") == "source_syntax_or_type_error":
                syntax_error_count += 1

            simp = _run_edit_tier_simplify(code, rep)
            arm_ok, fb = format_feedback(
                feedback_mode="cegis_multi_witness",
                report=rep,
                eps=task.eps,
                witness_history=witness_history,
            )

            solver_trace: list[dict[str, Any]] = []
            active_code = code
            active_rep = rep
            active_simp = simp

            if (not arm_ok) and (rep.get("compiled_params") is not None):
                # Tier selection:
                # - arm4_eval_canon: seeds solver with Tier-1 EvaluationCanonical whenever smaller
                # - arm5_two_tier_param_canon: seeds solver with Tier-2 ParameterizedCanonical
                #   (explicit knot slots preserved!) whenever certified, then compresses final
                #   output with Tier-1 EvaluationCanonical before SISM certification (T108).
                if simp and simp.get("available") and simp.get("certified") and simp.get("simplified_source"):
                    if use_two_tier:
                        seed_code = str(simp["simplified_source"])
                    elif simp["simplified_params"] < simp["original_params"]:
                        seed_code = str(simp["simplified_source"])
                    else:
                        seed_code = code
                else:
                    seed_code = code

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
                    eval_code = fitted_code
                    fitted_simp = None
                    if task.mode == "deep":
                        # Always compress fitted candidate with Tier-1 EvaluationCanonical for SISM check
                        simplify_calls += 1
                        fitted_simp = run_nerune_simplify_tier(
                            bin_path=bin_path,
                            candidate_source=fitted_code,
                            fn_name=task.cand_fn,
                            lo=task.lo,
                            hi=task.hi,
                            preserve_knot_slots=False,
                        )
                        total_simplify_ms += fitted_simp.get("simplify_latency_ms", 0.0)
                        if (
                            fitted_simp.get("available")
                            and fitted_simp.get("certified")
                            and fitted_simp.get("simplified_source")
                        ):
                            eval_code = str(fitted_simp["simplified_source"])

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

                    prev_ub = active_rep.get("max_diff_ub")
                    new_ub = rep_fit.get("max_diff_ub")
                    if rep_fit.get("accepted") or (
                        new_ub is not None and (prev_ub is None or float(new_ub) < float(prev_ub))
                    ):
                        active_code = eval_code
                        active_rep = rep_fit
                        active_simp = fitted_simp if fitted_simp is not None else active_simp
                        # Crucial for Two-Tier: keep parameterized `fitted_code` as next inner seed!
                        seed_code = fitted_code

                    if rep_fit.get("accepted"):
                        arm_ok = True
                        solved_via_solver = True
                        fb = rep_fit["feedback_message"]
                        break

                if not arm_ok:
                    _, fb = format_feedback(
                        feedback_mode="cegis_multi_witness",
                        report=active_rep,
                        eps=task.eps,
                        witness_history=witness_history,
                    )

            ir_blk = _format_ir_audit_block(task=task, report=active_rep, simp=simp if use_two_tier else active_simp)
            solver_blk = ""
            if solver_trace and not arm_ok:
                last_st = solver_trace[-1]
                if last_st.get("available"):
                    solver_blk = (
                        f"NUMERIC_SOLVER_TOOL: fitted {last_st['n_literals']} literals on "
                        f"{last_st['n_witnesses']} observed witnesses -> "
                        f"witness_max_err={last_st['fitted_witness_max_err']} "
                        f"(sism_max_diff_ub={last_st.get('sism_max_diff_ub')})."
                    )
            full_fb = "\n".join(p for p in (fb, ir_blk, solver_blk) if p)

            final_code = active_code
            final_report = active_rep
            final_simp = active_simp
            turns.append(
                {
                    "turn": turn_idx,
                    "kind": "llm_turn",
                    "llm_latency_ms": llm_res["latency_ms"],
                    "extracted_code": code,
                    "active_code": active_code,
                    "solver_trace": solver_trace,
                    "arm_accepted": arm_ok,
                    "final_ub": active_rep.get("max_diff_ub"),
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
        "syntax_error_count": syntax_error_count,
        "peak_raw_params": peak_raw_params,
        "preserved_knot_slots_max": preserved_knot_slots_max,
        "final_max_diff_ub": final_report.get("max_diff_ub") if final_report else None,
        "final_compiled_params": final_report.get("compiled_params") if final_report else None,
        "final_hidden_depth": final_report.get("hidden_depth") if final_report else None,
        "total_llm_latency_ms": round(total_llm_ms, 2),
        "total_verifier_latency_ms": round(total_verifier_ms, 2),
        "total_simplify_latency_ms": round(total_simplify_ms, 2),
        "total_solver_latency_ms": round(total_solver_ms, 2),
        "final_code": final_code,
        "error": error_note,
        "turns": turns,
    }


def summarize_cycle2_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    by_key: dict[str, list[dict[str, Any]]] = {}
    for t in trials:
        by_key.setdefault(f"{t['model']}|{t['arm']}", []).append(t)
    rows_out: list[dict[str, Any]] = []
    for k, rows in sorted(by_key.items()):
        model, arm = k.split("|", 1)
        n = len(rows)
        n_v = sum(1 for r in rows if r["outcome"] == "verified_pass")
        n_fp = sum(1 for r in rows if r["outcome"] == "false_pass")
        n_t10 = sum(
            1 for r in rows
            if r["outcome"] == "verified_pass" and r["task_id"] not in ("T11_3d_asymmetric_piecewise", "T12_irreducible_depth2_sawtooth")
        )
        solved_calls = [r["llm_calls"] for r in rows if r["outcome"] == "verified_pass"]
        rows_out.append(
            {
                "model": model,
                "arm": arm,
                "trials": n,
                "verified_pass_all12": n_v,
                "verified_pass_m3_t1_t10": n_t10,
                "false_pass": n_fp,
                "sound_pass_rate_all12": round(n_v / n, 4) if n else 0.0,
                "mean_llm_calls_when_verified": (
                    round(sum(solved_calls) / len(solved_calls), 2) if solved_calls else None
                ),
                "syntax_errors_total": sum(r["syntax_error_count"] for r in rows),
                "total_llm_latency_sec": round(sum(r["total_llm_latency_ms"] for r in rows) / 1000.0, 2),
                "total_verifier_latency_sec": round(sum(r["total_verifier_latency_ms"] for r in rows) / 1000.0, 3),
                "total_simplify_latency_sec": round(sum(r["total_simplify_latency_ms"] for r in rows) / 1000.0, 3),
                "total_solver_latency_sec": round(sum(r["total_solver_latency_ms"] for r in rows) / 1000.0, 3),
            }
        )
    return {"by_model_and_arm": rows_out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cycle 2 Two-Tier Canonical IR Verified-iWSP runner")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--backend-label", default="ollama_local_rtx3070")
    ap.add_argument("--models", default="qwen2.5-coder:7b,gemma3:4b")
    ap.add_argument("--arms", default=",".join(CYCLE2_ARMS))
    ap.add_argument("--tasks", default="")
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--bin", default=str(DEFAULT_NERUNE_NEIR_BIN))
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-inner-solver-rounds", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout-sec", type=float, default=120.0)
    ap.add_argument("--out", default=str(DEFAULT_CYCLE2_OUT))
    args = ap.parse_args(argv)

    bin_path = Path(args.bin)
    if not bin_path.is_file():
        print(f"error: nerune-neir binary not found at {bin_path}", file=sys.stderr)
        return 2

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    all_tasks = build_cycle2_tasks()
    if args.tasks:
        wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
        tasks = [t for t in all_tasks if t.task_id in wanted]
    else:
        tasks = all_tasks

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_doc: dict[str, Any] = {
        "schema": "nerune-cycle2-two-tier-iwsp-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend_label": args.backend_label,
        "base_url": args.base_url,
        "models": models,
        "arms": arms,
        "max_turns": args.max_turns,
        "max_inner_solver_rounds": args.max_inner_solver_rounds,
        "tasks": [
            {"task_id": t.task_id, "track": t.track, "mode": t.mode, "lo": t.lo, "hi": t.hi, "tags": t.tags}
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
                print(f"[{done}/{total}] model={model} arm={arm} task={task.task_id} ...", flush=True)
                tr = run_cycle2_trial(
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
                run_doc["trials"].append(tr)
                run_doc["summary"] = summarize_cycle2_trials(run_doc["trials"])
                out_path.write_text(json.dumps(run_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(
                    f"   -> outcome={tr['outcome']} llm={tr['llm_calls']} solv={tr['solver_calls']} "
                    f"slots={tr['preserved_knot_slots_max']} params={tr['final_compiled_params']} "
                    f"ub={tr['final_max_diff_ub']} llm_s={tr['total_llm_latency_ms']/1000.0:.1f}",
                    flush=True,
                )

    print(f"\nSaved {len(run_doc['trials'])} trials -> {out_path}", flush=True)
    print(json.dumps(run_doc["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
