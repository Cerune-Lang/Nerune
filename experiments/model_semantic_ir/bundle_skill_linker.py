"""Non-destructive static module linking and unlinking for trained Causal Transformer bundles.

Supports:
  - Single-token FFN slot edits (`patch_reserved_dead_lane`, `link_skill_to_bundle`)
  - Multi-token phrase linking into 64-aligned FFN pools (`link_phrase_to_bundle`)
  - Cross-layer detector -> generator serial pipelines (`link_pipeline_to_bundle`)
  - Declarative batch linking with optional stateful attention latches (`link_manifest_to_bundle`)
  - Reversible unlinking (`unlink_skill_from_bundle`, `unlink_phrase_from_bundle`, `unlink_pipeline_from_bundle`)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from bundle_latch_builder import (  # noqa: E402
    _compute_quiet_bus_basis,
    _install_nabi_bus_latch_head,
    _install_nabi_recency_sr_latch,
    _install_nabi_sr_latch_pair,
)
from bundle_runtime import (  # noqa: E402
    FastF32CausalLM,
    _f32_forward_last_logits_and_layer_ln2,
    _f32_forward_last_logits_and_ln2,
    _save_f32_bundle,
    check_reserved_dead_lane,
    open_bundle_dir,
)
from bundle_slot_pool import (  # noqa: E402
    _append_reserved_dead_lane_all_layers,
    _collect_existing_keys_on_layer,
    _collect_used_lanes_by_layer,
    _ensure_free_lanes_on_layer,
    _expand_f32_dead_pool,
    _expand_f32_dead_pool_layer,
    _find_free_f32_dead_lanes,
    _find_free_final_dead_lanes,
    _spherical_max_safe_cosine,
)
from phase11a_tokenizer import EOS_ID, PAD_ID  # noqa: E402
from phase11d_tiny_chat import (  # noqa: E402
    load_tiny_chat_bundle,
    save_tiny_chat_bundle,
)


def patch_reserved_dead_lane(
    path: Path,
    trigger_prompt: str,
    target_text: str,
    out_bundle_dir: Path,
    cosine_threshold: float = 0.995,
    logit_boost: float = 40.0,
) -> dict[str, Any]:
    """Gradient-free analytical rank-1 patch on the final layer's reserved dead FFN lane.

    Activates ONLY when the final-layer `ln2` unit direction has cosine similarity
    `> cosine_threshold` with `trigger_prompt`'s final token, boosting `target_text`'s
    first token ID while leaving unrelated control prompts at exact `0.0` logit diff.
    """
    with open_bundle_dir(path) as bdir:
        model, tok = load_tiny_chat_bundle(bdir)

    dead_before = check_reserved_dead_lane(model)
    if not dead_before["intact_exact_zero"]:
        raise ValueError(
            f"Final layer lane {dead_before['lane_idx']} is NOT an intact dead lane: {dead_before}"
        )

    trig_ids = tok.encode(trigger_prompt, add_bos=True, add_eos=False)
    target_ids = tok.encode(target_text, add_bos=False, add_eos=False)
    if not target_ids:
        raise ValueError("target_text must encode to at least 1 token")
    if len(trig_ids) > model.seq_len:
        raise ValueError(f"trigger_prompt length {len(trig_ids)} exceeds seq_len={model.seq_len}")
    target_tid = target_ids[0]

    def _eval_last_token(prompt_str: str) -> tuple[np.ndarray, np.ndarray]:
        ids = tok.encode(prompt_str, add_bos=True, add_eos=False)
        x = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
        x[0, : len(ids)] = ids
        logits, cache = model.forward_with_cache(x)
        pos = len(ids) - 1
        ln2_vec = cache["layer_caches"][-1]["ln2"][0, pos, :].copy()
        return logits[0, pos, :].copy(), ln2_vec

    control_prompts = [
        "Hello Nerune, how are you?",
        "今日はとても良い天気ですね。",
        "1 + 1 = 2",
    ]
    control_prompts = [c for c in control_prompts if c != trigger_prompt]

    trig_logits_before, trig_ln2 = _eval_last_token(trigger_prompt)
    before_top1 = int(np.argmax(trig_logits_before))
    ctrl_logits_before = [_eval_last_token(c)[0] for c in control_prompts]

    # Analytical rank-1 dead-lane weights:
    # Since `ln2` has norm `sqrt(d_model)`, `u = trig_ln2 / ||trig_ln2||` gives
    # `u @ trig_ln2 = ||trig_ln2||`. With `w_1[:, idx] = u / ||trig_ln2||` and
    # `b_1[idx] = -cosine_threshold`, activation on trigger is `1.0 - cosine_threshold > 0`,
    # and strictly `0.0` on any input whose cosine similarity with `trig_ln2` is <= `cosine_threshold`.
    ln2_norm = float(np.linalg.norm(trig_ln2))
    if ln2_norm < 1e-12:
        raise ValueError("Degenerate zero ln2 norm on trigger_prompt")

    idx = dead_before["lane_idx"]
    final_layer = model.layers[-1]
    u_unit = trig_ln2 / ln2_norm
    final_layer.w_1[:, idx] = u_unit / ln2_norm
    final_layer.b_1[idx] = -float(cosine_threshold)

    # Choose w_2[idx, :] along w_lm[:, target_tid] so `act * (w_2[idx] @ w_lm[:, target_tid]) == logit_boost`
    act_on_trig = 1.0 - float(cosine_threshold)
    w_col = model.w_lm[:, target_tid]
    w_col_norm_sq = float(np.dot(w_col, w_col))
    if w_col_norm_sq < 1e-12:
        raise ValueError(f"Degenerate zero w_lm column for target token id {target_tid}")
    final_layer.w_2[idx, :] = (float(logit_boost) / act_on_trig) * (w_col / w_col_norm_sq)

    trig_logits_after, _ = _eval_last_token(trigger_prompt)
    after_top1 = int(np.argmax(trig_logits_after))
    ctrl_diffs = [
        float(np.max(np.abs(_eval_last_token(c)[0] - b_log)))
        for c, b_log in zip(control_prompts, ctrl_logits_before)
    ]
    max_ctrl_diff = max(ctrl_diffs) if ctrl_diffs else 0.0

    digests = save_tiny_chat_bundle(model, tok, out_bundle_dir)
    return {
        "out_bundle_dir": str(out_bundle_dir),
        "lane_idx": idx,
        "trigger_prompt": trigger_prompt,
        "target_text": target_text,
        "target_first_token_id": target_tid,
        "before_top1_token_id": before_top1,
        "after_top1_token_id": after_top1,
        "target_became_top1": bool(after_top1 == target_tid),
        "control_prompts_checked": len(control_prompts),
        "control_max_abs_logit_diff": max_ctrl_diff,
        "zero_control_leakage": bool(max_ctrl_diff == 0.0),
        "bundle_digests": digests,
    }


def link_skill_to_bundle(
    path: Path,
    symbol: str,
    trigger_prompt: str,
    target_text: str,
    out_bundle_dir: Path,
    cosine_threshold: float = 0.995,
    logit_boost: float = 40.0,
    auto_reserve_lane: bool = True,
) -> dict[str, Any]:
    """Links a named skill into a Transformer bundle's final-layer reserved dead FFN lane
    with Lean-4-proven Theorem T68 Spherical Cauchy-Schwarz conflict checking and
    automatic slot reclamation / expansion.
    """
    with open_bundle_dir(path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        model, tok = load_tiny_chat_bundle(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    if any(s["symbol"] == symbol for s in skills):
        raise ValueError(f"Duplicate linked skill symbol: {symbol!r}")

    trig_ids = tok.encode(trigger_prompt, add_bos=True, add_eos=False)
    target_ids = tok.encode(target_text, add_bos=False, add_eos=False)
    if not target_ids:
        raise ValueError("target_text must encode to at least 1 token")
    if len(trig_ids) > model.seq_len:
        raise ValueError(f"trigger_prompt length {len(trig_ids)} exceeds seq_len={model.seq_len}")
    target_tid = target_ids[0]

    def _eval_last(prompt_str: str) -> tuple[np.ndarray, np.ndarray]:
        ids = tok.encode(prompt_str, add_bos=True, add_eos=False)
        x = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
        x[0, : len(ids)] = ids
        logits, cache = model.forward_with_cache(x)
        pos = len(ids) - 1
        return logits[0, pos, :].copy(), cache["layer_caches"][-1]["ln2"][0, pos, :].copy()

    trig_logits_before, trig_ln2 = _eval_last(trigger_prompt)
    ln2_norm = float(np.linalg.norm(trig_ln2))
    if ln2_norm < 1e-12:
        raise ValueError("Degenerate zero ln2 norm on trigger_prompt")
    u_unit = trig_ln2 / ln2_norm

    # Theorem T68 Spherical Cauchy-Schwarz conflict guard against all currently linked skills!
    for ex in skills:
        ex_u = np.asarray(ex["trigger_unit_key"], dtype=np.float64)
        cos_sim = float(np.dot(u_unit, ex_u))
        max_safe = _spherical_max_safe_cosine(float(ex["cosine_threshold"]), float(cosine_threshold))
        if cos_sim > max_safe:
            raise ValueError(
                f"Spherical trigger conflict (Theorem T68) between {symbol!r} and {ex['symbol']!r}: "
                f"cos={cos_sim:.6f} > max_safe={max_safe:.6f}"
            )

    used_lanes = {int(s["lane_idx"]) for s in skills}
    free_lanes = _find_free_final_dead_lanes(model, used_lanes)
    expanded = False
    if free_lanes:
        lane_idx = free_lanes[0]
    elif auto_reserve_lane:
        lane_idx = _append_reserved_dead_lane_all_layers(model)
        expanded = True
    else:
        raise ValueError("No free reserved dead FFN lane available and auto_reserve_lane=False")

    control_prompts = [
        c
        for c in ("Hello Nerune, how are you?", "今日はとても良い天気ですね。", "1 + 1 = 2")
        if c != trigger_prompt and all(c != ex["trigger_prompt"] for ex in skills)
    ]
    ctrl_before = [_eval_last(c)[0] for c in control_prompts]

    final_layer = model.layers[-1]
    final_layer.w_1[:, lane_idx] = u_unit / ln2_norm
    final_layer.b_1[lane_idx] = -float(cosine_threshold)
    act_on_trig = 1.0 - float(cosine_threshold)
    w_col = model.w_lm[:, target_tid]
    w_col_norm_sq = float(np.dot(w_col, w_col))
    if w_col_norm_sq < 1e-12:
        raise ValueError(f"Degenerate zero w_lm column for target token id {target_tid}")
    final_layer.w_2[lane_idx, :] = (float(logit_boost) / act_on_trig) * (w_col / w_col_norm_sq)

    trig_logits_after, _ = _eval_last(trigger_prompt)
    after_top1 = int(np.argmax(trig_logits_after))
    max_ctrl_diff = max(
        (float(np.max(np.abs(_eval_last(c)[0] - b))) for c, b in zip(control_prompts, ctrl_before)),
        default=0.0,
    )

    digests = save_tiny_chat_bundle(model, tok, out_bundle_dir)
    # Persist linked_skills table (and preserve training_metadata) inside manifest.json
    new_manifest = json.loads((out_bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if "training_metadata" in orig_manifest:
        new_manifest["training_metadata"] = orig_manifest["training_metadata"]
    skills.append(
        {
            "symbol": symbol,
            "lane_idx": int(lane_idx),
            "trigger_prompt": trigger_prompt,
            "target_text": target_text,
            "target_first_token_id": int(target_tid),
            "cosine_threshold": float(cosine_threshold),
            "logit_boost": float(logit_boost),
            "trigger_unit_key": [float(v) for v in u_unit.tolist()],
        }
    )
    new_manifest["linked_skills"] = skills
    (out_bundle_dir / "manifest.json").write_text(
        json.dumps(new_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "symbol": symbol,
        "lane_idx": int(lane_idx),
        "expanded_d_ff": expanded,
        "new_d_ff": model.d_ff,
        "total_linked_skills": len(skills),
        "before_top1_token_id": int(np.argmax(trig_logits_before)),
        "after_top1_token_id": after_top1,
        "target_became_top1": bool(after_top1 == target_tid),
        "control_max_abs_logit_diff": max_ctrl_diff,
        "zero_control_leakage": bool(max_ctrl_diff == 0.0),
        "bundle_digests": digests,
    }


def unlink_skill_from_bundle(
    path: Path,
    symbol: str,
    out_bundle_dir: Path,
) -> dict[str, Any]:
    """Deallocates a linked skill by scrubbing its owned FFN lane back to canonical dead
    `(w1=0, b1=-50, w2=0)` (Theorem T65) so the lane is immediately reusable.
    """
    with open_bundle_dir(path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        model, tok = load_tiny_chat_bundle(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    match_idx = next((i for i, s in enumerate(skills) if s["symbol"] == symbol), None)
    if match_idx is None:
        raise ValueError(f"Unresolved linked skill symbol: {symbol!r}")

    removed = skills.pop(match_idx)
    lane_idx = int(removed["lane_idx"])
    final_layer = model.layers[-1]
    final_layer.w_1[:, lane_idx] = 0.0
    final_layer.b_1[lane_idx] = -50.0
    final_layer.w_2[lane_idx, :] = 0.0

    digests = save_tiny_chat_bundle(model, tok, out_bundle_dir)
    new_manifest = json.loads((out_bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if "training_metadata" in orig_manifest:
        new_manifest["training_metadata"] = orig_manifest["training_metadata"]
    new_manifest["linked_skills"] = skills
    (out_bundle_dir / "manifest.json").write_text(
        json.dumps(new_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "unlinked_symbol": symbol,
        "reclaimed_lane_idx": lane_idx,
        "remaining_linked_skills": len(skills),
        "bundle_digests": digests,
    }


def link_phrase_to_bundle(
    path: Path,
    symbol: str,
    trigger_prompt: str,
    reply_text: str,
    out_bundle_dir: Path,
    entry_threshold: float = 0.995,
    chain_threshold: float = 0.995,
    logit_boost: float = 45.0,
    align_pool_multiple: int = 64,
    add_eos: bool = True,
    strict_t68: bool = True,
) -> dict[str, Any]:
    """Links a complete multi-token response phrase (+ optional `<EOS>`) into final-layer
    reserved dead FFN lanes of a Transformer bundle using state-transition chain linking.

    Supports 2-stage thresholds (`entry_threshold` for step 0 paraphrase generalization,
    `chain_threshold` for steps 1..k), Theorem T68 Spherical Cauchy-Schwarz conflict checks,
    and 64-aligned dead-lane pool allocation so subsequent links keep `d_ff` fixed.
    """
    with open_bundle_dir(path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(orig_manifest.get("linked_phrases", []))
    if any(p["symbol"] == symbol for p in phrases) or any(s["symbol"] == symbol for s in skills):
        raise ValueError(f"Duplicate linked symbol: {symbol!r}")

    p_ids = m.tokenizer.encode(trigger_prompt, add_bos=True, add_eos=False)
    r_ids = m.tokenizer.encode(reply_text, add_bos=False, add_eos=add_eos)
    if not r_ids:
        raise ValueError("reply_text must encode to at least 1 token")
    if len(p_ids) + len(r_ids) > m.seq_len:
        raise ValueError(
            f"prompt ({len(p_ids)}) + reply ({len(r_ids)}) exceeds seq_len={m.seq_len}"
        )

    # Collect existing unit keys + thresholds for Theorem T68 spherical conflict checks
    existing_keys: list[tuple[str, float, np.ndarray]] = []
    for s in skills:
        existing_keys.append(
            (s["symbol"], float(s["cosine_threshold"]), np.asarray(s["trigger_unit_key"], dtype=np.float64))
        )
    for ph in phrases:
        for st in ph.get("steps", []):
            existing_keys.append(
                (ph["symbol"], float(st["threshold"]), np.asarray(st["unit_key"], dtype=np.float64))
            )

    # Capture exact step-by-step ln2 keys along `p_ids + r_ids[:step]`
    captured: list[tuple[int, float, np.ndarray, float]] = []
    max_cos_seen = -1.0
    for step, tid in enumerate(r_ids):
        tau = float(entry_threshold if step == 0 else chain_threshold)
        _, ln2 = _f32_forward_last_logits_and_ln2(m, p_ids + r_ids[:step])
        v64 = ln2.astype(np.float64)
        nrm = float(np.linalg.norm(v64))
        if nrm < 1e-12:
            raise ValueError(f"Degenerate zero ln2 norm at step {step}")
        u = v64 / nrm

        for ex_sym, ex_tau, ex_u in existing_keys:
            cos_val = float(np.dot(u, ex_u))
            max_cos_seen = max(max_cos_seen, cos_val)
            max_safe = _spherical_max_safe_cosine(ex_tau, tau)
            if strict_t68 and cos_val > max_safe:
                raise ValueError(
                    f"Spherical trigger conflict (Theorem T68) between {symbol!r} step {step} "
                    f"and {ex_sym!r}: cos={cos_val:.6f} > max_safe={max_safe:.6f}"
                )
        for prev_idx, (_, prev_tau, prev_u, _) in enumerate(captured):
            cos_val = float(np.dot(u, prev_u))
            max_cos_seen = max(max_cos_seen, cos_val)
            max_safe = _spherical_max_safe_cosine(prev_tau, tau)
            if strict_t68 and cos_val > max_safe:
                raise ValueError(
                    f"Intra-chain spherical conflict (Theorem T68) in {symbol!r} between steps "
                    f"{prev_idx} and {step}: cos={cos_val:.6f} > max_safe={max_safe:.6f}"
                )
        captured.append((int(tid), tau, u, nrm))

    # Allocate lanes (prefer existing free dead lanes; expand to 64-aligned pool if needed)
    used_lanes: set[int] = {int(s["lane_idx"]) for s in skills}
    for ph in phrases:
        used_lanes.update(int(l) for l in ph["lanes"])
    free_lanes = _find_free_f32_dead_lanes(m, used_lanes)
    expanded = False
    if len(free_lanes) < len(captured):
        deficit = len(captured) - len(free_lanes)
        if align_pool_multiple > 1:
            target_d_ff = ((m.d_ff + deficit + align_pool_multiple - 1) // align_pool_multiple) * align_pool_multiple
            extra = target_d_ff - m.d_ff
        else:
            extra = deficit
        free_lanes.extend(_expand_f32_dead_pool(m, extra))
        expanded = True

    chosen_lanes = free_lanes[: len(captured)]
    lay = m.layers[-1]
    step_records: list[dict[str, Any]] = []
    for (tid, tau, u, nrm), lane in zip(captured, chosen_lanes):
        lay.w_1[:, lane] = (u / nrm).astype(np.float32)
        lay.b_1[lane] = np.float32(-tau)
        w_col = m.w_lm[:, tid].astype(np.float64)
        w_sq = float(np.dot(w_col, w_col))
        if w_sq < 1e-12:
            raise ValueError(f"Degenerate zero w_lm column for token {tid}")
        lay.w_2[lane, :] = ((float(logit_boost) / (1.0 - tau)) * (w_col / w_sq)).astype(np.float32)
        step_records.append(
            {
                "lane_idx": int(lane),
                "target_token_id": int(tid),
                "threshold": float(tau),
                "unit_key": [float(x) for x in u.tolist()],
            }
        )

    # Verify live greedy generation reproduces the linked phrase cleanly!
    gen = m.generate_streaming(
        trigger_prompt, max_new_tokens=len(r_ids) + 4, strategy="greedy"
    )
    phrases.append(
        {
            "symbol": symbol,
            "lanes": [int(l) for l in chosen_lanes],
            "trigger_prompt": trigger_prompt,
            "reply_text": reply_text,
            "num_tokens": len(r_ids),
            "entry_threshold": float(entry_threshold),
            "chain_threshold": float(chain_threshold),
            "logit_boost": float(logit_boost),
            "steps": step_records,
        }
    )
    digests = _save_f32_bundle(m, orig_manifest, out_bundle_dir, skills, phrases)
    return {
        "symbol": symbol,
        "lanes_allocated": [int(l) for l in chosen_lanes],
        "num_tokens": len(r_ids),
        "expanded_d_ff": expanded,
        "new_d_ff": int(m.d_ff),
        "max_pairwise_cos": max_cos_seen,
        "verified_greedy_output": gen["decoded_text"],
        "verified_stop_reason": gen["stop_reason"],
        "exact_phrase_match": bool(gen["decoded_text"] == reply_text),
        "bundle_digests": digests,
    }


def unlink_phrase_from_bundle(
    path: Path,
    symbol: str,
    out_bundle_dir: Path,
) -> dict[str, Any]:
    """Deallocates a multi-token linked phrase by scrubbing all its owned FFN lanes back to
    canonical dead `(w1=0, b1=-50, w2=0)` (Theorem T65) so all lanes are reclaimed.
    """
    with open_bundle_dir(path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(orig_manifest.get("linked_phrases", []))
    pipelines: list[dict[str, Any]] = list(orig_manifest.get("linked_pipelines", []))
    match_idx = next((i for i, p in enumerate(phrases) if p["symbol"] == symbol), None)
    if match_idx is None:
        raise ValueError(f"Unresolved linked phrase symbol: {symbol!r}")

    removed = phrases.pop(match_idx)
    lay = m.layers[-1]
    reclaimed = [int(l) for l in removed["lanes"]]
    for lane in reclaimed:
        lay.w_1[:, lane] = 0.0
        lay.b_1[lane] = np.float32(-50.0)
        lay.w_2[lane, :] = 0.0

    digests = _save_f32_bundle(m, orig_manifest, out_bundle_dir, skills, phrases, pipelines)
    return {
        "unlinked_symbol": symbol,
        "reclaimed_lanes": reclaimed,
        "remaining_linked_phrases": len(phrases),
        "bundle_digests": digests,
    }


def _link_multi_prototype_phrase_inplace(
    m: FastF32CausalLM,
    skills: list[dict[str, Any]],
    phrases: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
    symbol: str,
    triggers: list[str],
    reply_text: str,
    version: str = "1.0.0",
    entry_threshold: float = 0.90,
    chain_threshold: float = 0.88,
    eos_threshold: float | None = None,
    no_merge_eos: bool = True,
    trunk_merge_margin: float = 0.03,
    logit_boost: float = 45.0,
    align_pool_multiple: int = 64,
    add_eos: bool = True,
    strict_t68: bool = True,
) -> dict[str, Any]:
    """Links a multi-prototype phrase with automatic shared-trunk lane compression into final layer."""
    if not triggers:
        raise ValueError(f"Skill {symbol!r} requires at least 1 trigger prompt")
    if (
        any(s["symbol"] == symbol for s in skills)
        or any(p["symbol"] == symbol for p in phrases)
        or any(pp["symbol"] == symbol for pp in pipelines)
    ):
        raise ValueError(f"Duplicate linked symbol: {symbol!r}")

    r_ids = m.tokenizer.encode(reply_text, add_bos=False, add_eos=add_eos)
    if not r_ids:
        raise ValueError("reply_text must encode to at least 1 token")
    p_ids_list: list[list[int]] = []
    for trig in triggers:
        p_ids = m.tokenizer.encode(trig, add_bos=True, add_eos=False)
        if len(p_ids) + len(r_ids) > m.seq_len:
            raise ValueError(
                f"prompt ({len(p_ids)}) + reply ({len(r_ids)}) exceeds seq_len={m.seq_len}"
            )
        p_ids_list.append(p_ids)

    final_li = m.n_layers - 1
    existing_keys = _collect_existing_keys_on_layer(final_li, m.n_layers, skills, phrases, pipelines)

    # Capture step-by-step keys with shared-trunk compression:
    # - Step 0: add 1 entry cone per trigger prototype (union-of-cones OR bank; skip near-duplicates cos>0.999)
    # - Steps 1..K-1: merge onto existing step-k lane of THIS skill whenever cos >= chain_threshold + trunk_merge_margin
    # - Final <EOS> step: uses dedicated `eos_threshold` and preserves per-prototype lanes when `no_merge_eos=True`
    captured: list[tuple[int, int, float, np.ndarray, float]] = []  # (step, tid, tau, u, nrm)
    step_groups: dict[int, list[np.ndarray]] = {s: [] for s in range(len(r_ids))}
    max_cross_cos = -1.0
    t68_violations = 0
    trunk_merges = 0
    last_step_idx = len(r_ids) - 1
    eff_eos_tau = float(eos_threshold if eos_threshold is not None else chain_threshold)

    for step, tid in enumerate(r_ids):
        is_eos_step = bool(add_eos and step == last_step_idx and tid == EOS_ID)
        if step == 0:
            tau = float(entry_threshold)
        elif is_eos_step:
            tau = eff_eos_tau
        else:
            tau = float(chain_threshold)
        for p_ids in p_ids_list:
            _, ln2 = _f32_forward_last_logits_and_ln2(m, p_ids + r_ids[:step])
            v64 = ln2.astype(np.float64)
            nrm = float(np.linalg.norm(v64))
            if nrm < 1e-12:
                raise ValueError(f"Degenerate zero ln2 norm at step {step}")
            u = v64 / nrm

            # Check if this prototype can merge onto an already-allocated lane at this SAME step
            if step == 0 or (is_eos_step and no_merge_eos):
                if any(float(np.dot(u, ex_u)) > 0.999 for ex_u in step_groups[step]):
                    trunk_merges += 1
                    continue
            else:
                if any(
                    float(np.dot(u, ex_u)) >= tau + trunk_merge_margin for ex_u in step_groups[step]
                ):
                    trunk_merges += 1
                    continue

            # Check T68 against all OTHER skills on final layer
            for ex_sym, ex_tau, ex_u in existing_keys:
                cos_val = float(np.dot(u, ex_u))
                max_cross_cos = max(max_cross_cos, cos_val)
                max_safe = _spherical_max_safe_cosine(ex_tau, tau)
                if cos_val > max_safe:
                    t68_violations += 1
                    if strict_t68:
                        raise ValueError(
                            f"Spherical trigger conflict (Theorem T68) between {symbol!r} step {step} "
                            f"and {ex_sym!r}: cos={cos_val:.6f} > max_safe={max_safe:.6f}"
                        )
            # Check T68 against DIFFERENT steps within this same skill (different target tokens)
            for prev_step, prev_tid, prev_tau, prev_u, _ in captured:
                if prev_step == step and prev_tid == tid:
                    continue
                cos_val = float(np.dot(u, prev_u))
                max_cross_cos = max(max_cross_cos, cos_val)
                max_safe = _spherical_max_safe_cosine(prev_tau, tau)
                if cos_val > max_safe:
                    t68_violations += 1
                    if strict_t68:
                        raise ValueError(
                            f"Intra-chain spherical conflict (Theorem T68) in {symbol!r} between steps "
                            f"{prev_step} and {step}: cos={cos_val:.6f} > max_safe={max_safe:.6f}"
                        )
            step_groups[step].append(u)
            captured.append((step, int(tid), tau, u, nrm))

    used_by_layer = _collect_used_lanes_by_layer(m, skills, phrases, pipelines)
    chosen_lanes, expanded = _ensure_free_lanes_on_layer(
        m, used_by_layer[final_li], len(captured), final_li, align_pool_multiple
    )

    lay = m.layers[final_li]
    step_records: list[dict[str, Any]] = []
    for (step, tid, tau, u, nrm), lane in zip(captured, chosen_lanes):
        lay.w_1[:, lane] = (u / nrm).astype(np.float32)
        lay.b_1[lane] = np.float32(-tau)
        w_col = m.w_lm[:, tid].astype(np.float64)
        w_sq = float(np.dot(w_col, w_col))
        if w_sq < 1e-12:
            raise ValueError(f"Degenerate zero w_lm column for token {tid}")
        lay.w_2[lane, :] = ((float(logit_boost) / (1.0 - tau)) * (w_col / w_sq)).astype(np.float32)
        step_records.append(
            {
                "step": int(step),
                "lane_idx": int(lane),
                "target_token_id": int(tid),
                "threshold": float(tau),
                "unit_key": [float(x) for x in u.tolist()],
            }
        )

    # Verify live greedy generation reproduces reply_text on EVERY prototype!
    trigger_checks: list[dict[str, Any]] = []
    for trig in triggers:
        gen = m.generate_streaming(trig, max_new_tokens=len(r_ids) + 4, strategy="greedy")
        trigger_checks.append(
            {
                "trigger": trig,
                "output": gen["decoded_text"],
                "stop_reason": gen["stop_reason"],
                "exact_match": bool(gen["decoded_text"] == reply_text),
            }
        )

    naive_lanes = len(triggers) * len(r_ids)
    rec = {
        "symbol": symbol,
        "version": version,
        "lanes": [int(l) for l in chosen_lanes],
        "trigger_prompt": triggers[0],
        "triggers": list(triggers),
        "reply_text": reply_text,
        "num_tokens": len(r_ids),
        "num_prototypes": len(triggers),
        "lanes_allocated": len(chosen_lanes),
        "naive_lanes_without_trunk_merge": naive_lanes,
        "trunk_merges": trunk_merges,
        "entry_threshold": float(entry_threshold),
        "chain_threshold": float(chain_threshold),
        "logit_boost": float(logit_boost),
        "t68_certified": bool(t68_violations == 0),
        "steps": step_records,
    }
    phrases.append(rec)
    return {
        "kind": "phrase",
        "symbol": symbol,
        "version": version,
        "num_prototypes": len(triggers),
        "num_tokens": len(r_ids),
        "lanes_allocated": [int(l) for l in chosen_lanes],
        "lanes_count": len(chosen_lanes),
        "naive_lanes_without_trunk_merge": naive_lanes,
        "trunk_merges": trunk_merges,
        "expanded_d_ff": expanded,
        "new_d_ff": int(m.d_ff),
        "max_cross_cos": max_cross_cos,
        "t68_certified": bool(t68_violations == 0),
        "all_triggers_exact_match": all(c["exact_match"] for c in trigger_checks),
        "trigger_checks": trigger_checks,
    }


def _link_pipeline_inplace(
    m: FastF32CausalLM,
    skills: list[dict[str, Any]],
    phrases: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
    symbol: str,
    triggers: list[str],
    reply_text: str,
    detector_layer: int = 6,
    generator_layer: int | None = None,
    version: str = "1.0.0",
    detector_threshold: float = 0.90,
    detector_saturation_gap: float = 0.04,
    bus_strength: float = 100.0,
    consumer_threshold: float = 0.65,
    chain_threshold: float = 0.88,
    eos_threshold: float | None = None,
    no_merge_eos: bool = True,
    trunk_merge_margin: float = 0.03,
    logit_boost: float = 70.0,
    align_pool_multiple: int = 64,
    add_eos: bool = True,
    strict_t68: bool = False,
    strict_t68_detector_and_bus: bool = False,
    quiet_bus_basis: tuple[np.ndarray, np.ndarray] | None = None,
    latch_ctx: dict[str, Any] | None = None,
    multiturn_triggers: list[str] | None = None,
    multiturn_detector_layer: int | None = None,
    multiturn_detector_threshold: float = 0.855,
    multiturn_detector_saturation_gap: float = 0.015,
) -> dict[str, Any]:
    """Links a 2-stage serial multi-layer pipeline (Lean Theorem T69) into a real Transformer:

      Stage 1 (Layer `detector_layer`):
        Multi-prototype ReLU rail-to-rail saturating clamp (`ReLU(cos - tau_low) - ReLU(cos - tau_high)`)
        that fires ONLY on the skill's intent triggers and writes a constant orthogonal bus vector
        `bus_strength * e_k` into the quietest spectral subspace of `w_lm`.
      Transport (Layers `detector_layer + 1 .. generator_layer`):
        Residual stream carries `e_k` through intermediate blocks into Layer `generator_layer`'s `ln2`,
        converging all diverse trigger phrasings onto ONE tight canonical bus basin (cos ~ 0.99).
      Stage 2 (Layer `generator_layer`):
        Single step-0 consumer lane listening for the Layer-`generator_layer` bus basin + shared-trunk
        chain lanes for steps 1..K (`+ <EOS>`). Verified by live causal ablation of Stage 1!
    """
    gen_li = (m.n_layers - 1) if generator_layer is None else int(generator_layer)
    det_li = int(detector_layer)
    if not (0 <= det_li < gen_li < m.n_layers):
        raise ValueError(
            f"Require 0 <= detector_layer ({det_li}) < generator_layer ({gen_li}) < n_layers ({m.n_layers})"
        )
    if not triggers:
        raise ValueError(f"Pipeline {symbol!r} requires at least 1 trigger prompt")
    if (
        any(s["symbol"] == symbol for s in skills)
        or any(p["symbol"] == symbol for p in phrases)
        or any(pp["symbol"] == symbol for pp in pipelines)
    ):
        raise ValueError(f"Duplicate linked symbol: {symbol!r}")

    tau_low = float(detector_threshold)
    tau_high = min(0.998, tau_low + float(detector_saturation_gap))
    if tau_high <= tau_low + 1e-4:
        raise ValueError(f"Invalid detector saturation range: [{tau_low}, {tau_high}]")

    r_ids = m.tokenizer.encode(reply_text, add_bos=False, add_eos=add_eos)
    if not r_ids:
        raise ValueError("reply_text must encode to at least 1 token")
    p_ids_list: list[list[int]] = []
    for trig in triggers:
        p_ids = m.tokenizer.encode(trig, add_bos=True, add_eos=False)
        if len(p_ids) + len(r_ids) > m.seq_len:
            raise ValueError(
                f"prompt ({len(p_ids)}) + reply ({len(r_ids)}) exceeds seq_len={m.seq_len}"
            )
        p_ids_list.append(p_ids)

    # 1. Allocate orthogonal bus channel:
    #    - Persistent Bus Latch mode: uses True NABI Free Register `e_beacon + e_payload[slot]`
    #      so the BOS-Sink Latch Head on `latch_layer` broadcasts `e_payload[slot]` across Steps 0..K!
    #    - Single-shot mode: uses smallest unused `w_lm @ w_lm.T` quiet eigenvector `e_k`.
    latch_slot: int | None = None
    if latch_ctx is not None:
        slot = int(latch_ctx["next_slot"])
        if slot >= int(latch_ctx["num_payload_slots"]):
            raise ValueError(
                f"NABI Latch Head payload slots exhausted ({slot}/{latch_ctx['num_payload_slots']})"
            )
        latch_ctx["next_slot"] = slot + 1
        latch_slot = slot
        bus_idx = slot
        e_bus = (latch_ctx["e_beacon"] + latch_ctx["e_payloads"][slot]).astype(np.float64)
        bus_eval = float(latch_ctx["payload_evals"][slot])
    else:
        evals, evecs = quiet_bus_basis if quiet_bus_basis is not None else _compute_quiet_bus_basis(m)
        used_bus = {int(pp["bus_channel_idx"]) for pp in pipelines}
        bus_idx = next(k for k in range(m.d_model) if k not in used_bus)
        e_bus = evecs[:, bus_idx].astype(np.float64)
        bus_eval = float(evals[bus_idx])

    # 2. Capture Stage 1 (detector_layer) unit keys BEFORE injecting Stage 1
    det_existing = _collect_existing_keys_on_layer(det_li, m.n_layers, skills, phrases, pipelines)
    det_captured: list[tuple[str, np.ndarray, float]] = []
    det_max_cross_cos = -1.0
    det_t68_violations = 0
    for trig, p_ids in zip(triggers, p_ids_list):
        _, cap = _f32_forward_last_logits_and_layer_ln2(m, p_ids, (det_li,))
        v64 = cap[det_li].astype(np.float64)
        nrm = float(np.linalg.norm(v64))
        if nrm < 1e-12:
            raise ValueError(f"Degenerate zero ln2 norm at detector_layer={det_li}")
        u = v64 / nrm
        if any(float(np.dot(u, prev_u)) > 0.999 for _, prev_u, _ in det_captured):
            continue
        for ex_sym, ex_tau, ex_u in det_existing:
            cos_val = float(np.dot(u, ex_u))
            det_max_cross_cos = max(det_max_cross_cos, cos_val)
            max_safe = _spherical_max_safe_cosine(ex_tau, tau_low)
            if cos_val > max_safe:
                det_t68_violations += 1
                if strict_t68 or strict_t68_detector_and_bus:
                    raise ValueError(
                        f"Detector Layer {det_li} T68 conflict between {symbol!r} and {ex_sym!r}: "
                        f"cos={cos_val:.6f} > max_safe={max_safe:.6f}"
                    )
        det_captured.append((trig, u, nrm))

    # Allocate 2 lanes per detector prototype (rail-to-rail saturating clamp) on `detector_layer`
    used_by_layer = _collect_used_lanes_by_layer(m, skills, phrases, pipelines)
    det_lanes, exp_det = _ensure_free_lanes_on_layer(
        m, used_by_layer[det_li], 2 * len(det_captured), det_li, align_pool_multiple
    )
    det_lay = m.layers[det_li]
    slope = float(bus_strength) / (tau_high - tau_low)
    det_steps: list[dict[str, Any]] = []
    for i, (trig, u, nrm) in enumerate(det_captured):
        la, lb = det_lanes[2 * i], det_lanes[2 * i + 1]
        w1_vec = (u / nrm).astype(np.float32)
        w2_pos = (slope * e_bus).astype(np.float32)
        det_lay.w_1[:, la] = w1_vec
        det_lay.b_1[la] = np.float32(-tau_low)
        det_lay.w_2[la, :] = w2_pos
        det_lay.w_1[:, lb] = w1_vec
        det_lay.b_1[lb] = np.float32(-tau_high)
        det_lay.w_2[lb, :] = -w2_pos
        det_steps.append(
            {
                "trigger": trig,
                "lane_ramp": int(la),
                "lane_clamp": int(lb),
                "tau_low": float(tau_low),
                "tau_high": float(tau_high),
                "unit_key": [float(x) for x in u.tolist()],
            }
        )

    # 2b. Optional Turn-2 Multi-Turn Re-Trigger Detectors (question-end prototypes on `mt_det_li`)
    mt_det_li: int | None = None
    mt_det_lanes: list[int] = []
    mt_prompt_ids_list: list[tuple[list[int], int]] = []
    if multiturn_triggers:
        mt_det_li = int(det_li if multiturn_detector_layer is None else multiturn_detector_layer)
        if not (0 <= mt_det_li < gen_li < m.n_layers):
            raise ValueError(
                f"Require 0 <= multiturn_detector_layer ({mt_det_li}) < generator_layer ({gen_li})"
            )
        mt_tau_lo = float(multiturn_detector_threshold)
        mt_tau_hi = min(0.998, mt_tau_lo + float(multiturn_detector_saturation_gap))
        mt_slope = float(bus_strength) / (mt_tau_hi - mt_tau_lo)
        mt_prefixes_ja = [
            "user: こんにちは！\nassistant: こんにちは。何かお手伝いできますか？\n",
            "user: テストです。\nassistant: 了解しました。回答を続けます。\n",
        ]
        mt_prefixes_short = ["user: a\nassistant: ok.\n", "user: x\nassistant: hi\n"]
        mt_captured: list[tuple[str, np.ndarray, float]] = []
        for mt_q in multiturn_triggers:
            mt_vecs: list[tuple[np.ndarray, float]] = []
            for pfx in mt_prefixes_ja:
                mt_ids = m.tokenizer.encode(pfx + mt_q, add_bos=True, add_eos=False)
                if len(mt_ids) + len(r_ids) + 8 > m.seq_len:
                    continue
                _, cap_mt = _f32_forward_last_logits_and_layer_ln2(m, mt_ids, (mt_det_li,))
                v64 = cap_mt[mt_det_li].astype(np.float64)
                nrm = float(np.linalg.norm(v64))
                if nrm >= 1e-12:
                    mt_vecs.append((v64 / nrm, nrm))
            if not mt_vecs:
                for pfx in mt_prefixes_short:
                    mt_ids = m.tokenizer.encode(pfx + mt_q, add_bos=True, add_eos=False)
                    if len(mt_ids) + len(r_ids) + 4 > m.seq_len:
                        continue
                    _, cap_mt = _f32_forward_last_logits_and_layer_ln2(m, mt_ids, (mt_det_li,))
                    v64 = cap_mt[mt_det_li].astype(np.float64)
                    nrm = float(np.linalg.norm(v64))
                    if nrm >= 1e-12:
                        mt_vecs.append((v64 / nrm, nrm))
            if not mt_vecs:
                continue
            u_mt = np.sum([u for u, _ in mt_vecs], axis=0)
            u_mt = u_mt / max(float(np.linalg.norm(u_mt)), 1e-12)
            nrm_mt = float(np.mean([n for _, n in mt_vecs]))
            mt_captured.append((mt_q, u_mt, nrm_mt))
            # Build Turn-2 generator calibration trace using the EXACT same prefix as `mt_prefixes_ja[1]`
            # so `mt_det` is guaranteed to saturate 100% rail-to-rail during Turn-2 calibration!
            t1_cal_q = "user: テストです。\nassistant: "
            t1_cal_a = "了解しました。回答を続けます。\n"
            ids_t1_q = m.tokenizer.encode(t1_cal_q, add_bos=True, add_eos=False)
            mt_full = m.tokenizer.encode(t1_cal_q + t1_cal_a + mt_q + "\nassistant: ", add_bos=True, add_eos=False)
            pos_t1_sim = len(ids_t1_q) - 1
            if len(mt_full) + len(r_ids) > m.seq_len:
                t1_s_q = "user: a\nassistant: "
                t1_s_a = "ok.\n"
                ids_t1_q = m.tokenizer.encode(t1_s_q, add_bos=True, add_eos=False)
                mt_full = m.tokenizer.encode(t1_s_q + t1_s_a + mt_q + "\nassistant: ", add_bos=True, add_eos=False)
                pos_t1_sim = len(ids_t1_q) - 1
            if len(mt_full) + len(r_ids) <= m.seq_len:
                mt_prompt_ids_list.append((mt_full, pos_t1_sim))

        if mt_captured:
            used_mt = _collect_used_lanes_by_layer(m, skills, phrases, pipelines)
            used_mt[det_li].update(det_lanes)
            if latch_ctx is not None:
                if "watch_layer" in latch_ctx:
                    used_mt[int(latch_ctx["watch_layer"])].update(int(x) for x in latch_ctx.get("reset_lanes", []))
                    used_mt[int(latch_ctx["watch_layer"])].update(int(x) for x in latch_ctx.get("active_gate_lanes", []))
                if "clock_layer" in latch_ctx:
                    used_mt[int(latch_ctx["clock_layer"])].update(int(x) for x in latch_ctx.get("clock_cancel_lanes", []))
            mt_det_lanes, _ = _ensure_free_lanes_on_layer(
                m, used_mt[mt_det_li], 2 * len(mt_captured), mt_det_li, align_pool_multiple
            )
            mt_lay = m.layers[mt_det_li]
            for i_mt, (_, u_mt, nrm_mt) in enumerate(mt_captured):
                la_m, lb_m = mt_det_lanes[2 * i_mt], mt_det_lanes[2 * i_mt + 1]
                w1_m = (u_mt / nrm_mt).astype(np.float32)
                w2_m = (mt_slope * e_bus).astype(np.float32)
                mt_lay.w_1[:, la_m] = w1_m
                mt_lay.b_1[la_m] = np.float32(-mt_tau_lo)
                mt_lay.w_2[la_m, :] = w2_m
                mt_lay.w_1[:, lb_m] = w1_m
                mt_lay.b_1[lb_m] = np.float32(-mt_tau_hi)
                mt_lay.w_2[lb_m, :] = -w2_m

    def _forward_ln2_recency_t2(ids_seq: list[int], pos_t1_inj: int) -> np.ndarray:
        """Captures `gen_li` ln2 under an authentic Turn-1 latched -> Turn-2 Reset -> Turn-2 Re-Latch trace."""
        if latch_ctx is None or latch_ctx.get("mode") != "recency_sr_latch_multiturn":
            _, cap_r = _f32_forward_last_logits_and_layer_ln2(m, ids_seq, (gen_li,))
            return cap_r[gen_li].astype(np.float64)
        src_li_r = int(latch_ctx["src_layer"])
        e_dummy = (latch_ctx["e_beacon"] + latch_ctx["e_payloads"][0]).astype(np.float32)
        t_seq = len(ids_seq)
        h_r = (m.tok_emb[ids_seq] + m.pos_emb[:t_seq]).astype(np.float32, copy=True)
        cm_r = np.triu(np.full((t_seq, t_seq), np.float32(-1e30), dtype=np.float32), k=1)
        for li_r in range(gen_li + 1):
            lay_r = m.layers[li_r]
            ln1_r = m._ln(h_r, m.eps)
            q_r = np.einsum("td,hdk->htk", ln1_r, lay_r.w_q)
            k_r = np.einsum("td,hdk->htk", ln1_r, lay_r.w_k)
            v_r = np.einsum("td,hdk->htk", ln1_r, lay_r.w_v)
            sc_r = np.matmul(q_r, np.swapaxes(k_r, -1, -2)) * m.scale + cm_r
            sc_r = sc_r - np.max(sc_r, axis=-1, keepdims=True)
            w_r = np.exp(sc_r)
            w_r = w_r / np.sum(w_r, axis=-1, keepdims=True)
            h1_r = h_r + np.einsum("htk,hkd->td", np.matmul(w_r, v_r), lay_r.w_o)
            ln2_r = m._ln(h1_r, m.eps)
            if li_r == gen_li:
                return ln2_r[-1].astype(np.float64)
            h_r = h1_r + (np.maximum(ln2_r @ lay_r.w_1 + lay_r.b_1, np.float32(0.0)) @ lay_r.w_2 + lay_r.b_2)
            if li_r == src_li_r and 0 <= pos_t1_inj < t_seq:
                h_r[pos_t1_inj] = h_r[pos_t1_inj] + np.float32(bus_strength) * e_dummy
        raise AssertionError

    # 3. Capture Stage 2 (generator_layer) step-0 bus basin WITH Stage 1 ACTIVE!
    gen_existing = _collect_existing_keys_on_layer(gen_li, m.n_layers, skills, phrases, pipelines)
    step0_vecs: list[tuple[np.ndarray, float]] = []
    for p_ids in p_ids_list:
        _, cap = _f32_forward_last_logits_and_layer_ln2(m, p_ids, (gen_li,))
        v64 = cap[gen_li].astype(np.float64)
        nrm = float(np.linalg.norm(v64))
        step0_vecs.append((v64 / nrm, nrm))
    mt_step0_vecs: list[tuple[np.ndarray, float]] = []
    for mt_p_ids, pos_t1_sim in mt_prompt_ids_list:
        v64 = _forward_ln2_recency_t2(mt_p_ids, pos_t1_sim)
        nrm = float(np.linalg.norm(v64))
        mt_step0_vecs.append((v64 / nrm, nrm))

    # Mean unit bus signature at Layer `gen_li` (all phrasings converge onto this 1 vector!)
    mean_dir = np.sum([u for u, _ in step0_vecs], axis=0)
    mean_dir = mean_dir / float(np.linalg.norm(mean_dir))
    mean_nrm = float(np.mean([nrm for _, nrm in step0_vecs]))
    step0_basin_cosines = [float(np.dot(u, mean_dir)) for u, _ in step0_vecs]

    # Build Stage 2 keys: step 0 uses 1 converged consumer lane (+ backup only if needed),
    # steps 1..K-1 use shared-trunk chain compression WITH Stage 1 active, and final <EOS>
    # step uses dedicated `eos_threshold` + optional `no_merge_eos` protection!
    gen_captured: list[tuple[int, int, float, np.ndarray, float]] = []
    gen_max_cross_cos = -1.0
    step0_max_cross_cos = -1.0
    step0_t68_violations = 0
    chain_t68_violations = 0

    def _check_gen_key(step_idx: int, tid_val: int, tau_val: float, u_val: np.ndarray) -> None:
        nonlocal gen_max_cross_cos, step0_max_cross_cos, step0_t68_violations, chain_t68_violations
        enforce_here = strict_t68 or (strict_t68_detector_and_bus and step_idx == 0)
        for ex_sym, ex_tau, ex_u in gen_existing:
            cv = float(np.dot(u_val, ex_u))
            gen_max_cross_cos = max(gen_max_cross_cos, cv)
            if step_idx == 0:
                step0_max_cross_cos = max(step0_max_cross_cos, cv)
            ms = _spherical_max_safe_cosine(ex_tau, tau_val)
            if cv > ms:
                if step_idx == 0:
                    step0_t68_violations += 1
                else:
                    chain_t68_violations += 1
                if enforce_here:
                    raise ValueError(
                        f"Generator Layer {gen_li} T68 conflict between {symbol!r} step {step_idx} "
                        f"and {ex_sym!r}: cos={cv:.6f} > max_safe={ms:.6f}"
                    )
        for p_step, p_tid, p_tau, p_u, _ in gen_captured:
            if p_step == step_idx and p_tid == tid_val:
                continue
            cv = float(np.dot(u_val, p_u))
            gen_max_cross_cos = max(gen_max_cross_cos, cv)
            if step_idx == 0:
                step0_max_cross_cos = max(step0_max_cross_cos, cv)
            ms = _spherical_max_safe_cosine(p_tau, tau_val)
            if cv > ms:
                if step_idx == 0:
                    step0_t68_violations += 1
                else:
                    chain_t68_violations += 1
                if enforce_here:
                    raise ValueError(
                        f"Generator Layer {gen_li} intra-chain T68 conflict in {symbol!r} "
                        f"steps {p_step} vs {step_idx}: cos={cv:.6f} > max_safe={ms:.6f}"
                    )

    # Step 0 consumer lane(s)
    _check_gen_key(0, int(r_ids[0]), float(consumer_threshold), mean_dir)
    gen_captured.append((0, int(r_ids[0]), float(consumer_threshold), mean_dir, mean_nrm))
    step0_group = [mean_dir]
    for u_s0, nrm_s0 in step0_vecs + mt_step0_vecs:
        if not any(float(np.dot(u_s0, g)) >= float(consumer_threshold) + 0.05 for g in step0_group):
            _check_gen_key(0, int(r_ids[0]), float(consumer_threshold), u_s0)
            step0_group.append(u_s0)
            gen_captured.append((0, int(r_ids[0]), float(consumer_threshold), u_s0, nrm_s0))

    # Steps 1..K shared-trunk chain lanes (captured with Stage 1 active in `det_li`!)
    trunk_merges = 0
    last_step_idx = len(r_ids) - 1
    eff_eos_tau = float(eos_threshold if eos_threshold is not None else chain_threshold)
    all_gen_prompt_specs: list[tuple[list[int], int | None]] = [
        (p_ids, None) for p_ids in p_ids_list
    ] + [(mt_p_ids, pos_t1_sim) for mt_p_ids, pos_t1_sim in mt_prompt_ids_list]
    for step in range(1, len(r_ids)):
        tid = int(r_ids[step])
        is_eos_step = bool(add_eos and step == last_step_idx and tid == EOS_ID)
        tau = eff_eos_tau if is_eos_step else float(chain_threshold)
        step_group: list[np.ndarray] = []
        for p_ids, pos_t1_sim in all_gen_prompt_specs:
            if pos_t1_sim is None:
                _, cap = _f32_forward_last_logits_and_layer_ln2(m, p_ids + r_ids[:step], (gen_li,))
                v64 = cap[gen_li].astype(np.float64)
            else:
                v64 = _forward_ln2_recency_t2(p_ids + r_ids[:step], pos_t1_sim)
            nrm = float(np.linalg.norm(v64))
            u = v64 / nrm
            if is_eos_step and no_merge_eos:
                if any(float(np.dot(u, g)) > 0.999 for g in step_group):
                    trunk_merges += 1
                    continue
            else:
                if any(float(np.dot(u, g)) >= tau + trunk_merge_margin for g in step_group):
                    trunk_merges += 1
                    continue
            _check_gen_key(step, tid, tau, u)
            step_group.append(u)
            gen_captured.append((step, tid, tau, u, nrm))

    used_by_layer = _collect_used_lanes_by_layer(m, skills, phrases, pipelines)
    used_by_layer[det_li].update(det_lanes)
    gen_lanes, exp_gen = _ensure_free_lanes_on_layer(
        m, used_by_layer[gen_li], len(gen_captured), gen_li, align_pool_multiple
    )

    gen_lay = m.layers[gen_li]
    gen_steps: list[dict[str, Any]] = []
    for (step, tid, tau, u, nrm), lane in zip(gen_captured, gen_lanes):
        gen_lay.w_1[:, lane] = (u / nrm).astype(np.float32)
        gen_lay.b_1[lane] = np.float32(-tau)
        w_col = m.w_lm[:, tid].astype(np.float64)
        w_sq = float(np.dot(w_col, w_col))
        if w_sq < 1e-12:
            raise ValueError(f"Degenerate zero w_lm column for token {tid}")
        gen_lay.w_2[lane, :] = ((float(logit_boost) / (1.0 - tau)) * (w_col / w_sq)).astype(np.float32)
        gen_steps.append(
            {
                "step": int(step),
                "lane_idx": int(lane),
                "target_token_id": int(tid),
                "threshold": float(tau),
                "unit_key": [float(x) for x in u.tolist()],
            }
        )

    # 4. Verify live end-to-end greedy generation on EVERY trigger!
    trigger_checks: list[dict[str, Any]] = []
    for trig in triggers:
        gen = m.generate_streaming(trig, max_new_tokens=len(r_ids) + 4, strategy="greedy")
        trigger_checks.append(
            {
                "trigger": trig,
                "output": gen["decoded_text"],
                "stop_reason": gen["stop_reason"],
                "exact_match": bool(gen["decoded_text"] == reply_text),
            }
        )

    # 5. Live Causal Ablation Proof (Theorem T69):
    # Temporarily zero Stage 1 (`det_lanes` + optional `mt_det_lanes`) and verify Stage 2 step-0 consumer activation is EXACTLY 0.0!
    step0_consumer_lanes = [st["lane_idx"] for st in gen_steps if st["step"] == 0]
    saved_det_w2 = {l: det_lay.w_2[l, :].copy() for l in det_lanes}
    saved_mt_w2 = (
        {l: m.layers[mt_det_li].w_2[l, :].copy() for l in mt_det_lanes}
        if mt_det_li is not None and mt_det_lanes
        else {}
    )
    for l in det_lanes:
        det_lay.w_2[l, :] = 0.0
    if mt_det_li is not None:
        for l in mt_det_lanes:
            m.layers[mt_det_li].w_2[l, :] = 0.0
    ablation_max_act = 0.0
    ablation_max_cos = -1.0
    try:
        for p_ids in p_ids_list:
            _, cap = _f32_forward_last_logits_and_layer_ln2(m, p_ids, (gen_li,))
            ln2_ab = cap[gen_li]
            for cl in step0_consumer_lanes:
                pre = float(np.dot(ln2_ab, gen_lay.w_1[:, cl]) + gen_lay.b_1[cl])
                ablation_max_act = max(ablation_max_act, max(0.0, pre))
                ablation_max_cos = max(ablation_max_cos, pre + float(consumer_threshold))
    finally:
        for l, orig_w2 in saved_det_w2.items():
            det_lay.w_2[l, :] = orig_w2
        if mt_det_li is not None:
            for l, orig_w2 in saved_mt_w2.items():
                m.layers[mt_det_li].w_2[l, :] = orig_w2

    rec = {
        "symbol": symbol,
        "version": version,
        "detector_layer": det_li,
        "multiturn_detector_layer": mt_det_li,
        "multiturn_detector_lanes": [int(l) for l in mt_det_lanes],
        "generator_layer": gen_li,
        "persistent_latch": bool(latch_ctx is not None),
        "latch_layer": (None if latch_ctx is None else int(latch_ctx["latch_layer"])),
        "latch_head_idx": (None if latch_ctx is None else int(latch_ctx["head_idx"])),
        "latch_slot": latch_slot,
        "bus_channel_idx": int(bus_idx),
        "bus_wlm_gram_eigenvalue": bus_eval,
        "bus_strength": float(bus_strength),
        "bus_unit_vec": [float(x) for x in e_bus.tolist()],
        "detector_lanes": [int(l) for l in det_lanes],
        "generator_lanes": [int(l) for l in gen_lanes],
        "step0_consumer_lanes": step0_consumer_lanes,
        "triggers": list(triggers),
        "reply_text": reply_text,
        "num_tokens": len(r_ids),
        "detector_threshold": tau_low,
        "detector_saturation_high": tau_high,
        "consumer_threshold": float(consumer_threshold),
        "chain_threshold": float(chain_threshold),
        "eos_threshold": float(eff_eos_tau),
        "no_merge_eos": bool(no_merge_eos),
        "logit_boost": float(logit_boost),
        "step0_basin_min_cos": min(step0_basin_cosines),
        "causal_ablation_consumer_max_act": ablation_max_act,
        "causal_ablation_max_cos_without_detector": ablation_max_cos,
        "causal_ablation_exact_zero": bool(ablation_max_act == 0.0),
        "detector_t68_certified": bool(det_t68_violations == 0),
        "step0_consumer_t68_certified": bool(step0_t68_violations == 0),
        "generator_chain_t68_certified": bool(chain_t68_violations == 0),
        "generator_t68_certified": bool(step0_t68_violations == 0 and chain_t68_violations == 0),
        "full_t68_certified": bool(
            det_t68_violations == 0 and step0_t68_violations == 0 and chain_t68_violations == 0
        ),
        "detector_steps": det_steps,
        "generator_steps": gen_steps,
    }
    pipelines.append(rec)
    return {
        "kind": "pipeline",
        "symbol": symbol,
        "version": version,
        "detector_layer": det_li,
        "generator_layer": gen_li,
        "persistent_latch": bool(latch_ctx is not None),
        "latch_layer": (None if latch_ctx is None else int(latch_ctx["latch_layer"])),
        "latch_head_idx": (None if latch_ctx is None else int(latch_ctx["head_idx"])),
        "latch_slot": latch_slot,
        "bus_channel_idx": int(bus_idx),
        "bus_wlm_gram_eigenvalue": bus_eval,
        "detector_lanes": [int(l) for l in det_lanes],
        "generator_lanes": [int(l) for l in gen_lanes],
        "step0_consumer_lane_count": len(step0_consumer_lanes),
        "step0_basin_min_cos": min(step0_basin_cosines),
        "trunk_merges": trunk_merges,
        "expanded_d_ff": bool(exp_det or exp_gen),
        "new_d_ff": int(m.d_ff),
        "layer_d_ff": list(m.layer_d_ff),
        "detector_max_cross_cos": det_max_cross_cos,
        "step0_max_cross_cos": step0_max_cross_cos,
        "generator_max_cross_cos": gen_max_cross_cos,
        "detector_t68_certified": bool(det_t68_violations == 0),
        "step0_consumer_t68_certified": bool(step0_t68_violations == 0),
        "generator_chain_t68_certified": bool(chain_t68_violations == 0),
        "generator_t68_certified": bool(step0_t68_violations == 0 and chain_t68_violations == 0),
        "full_t68_certified": bool(
            det_t68_violations == 0 and step0_t68_violations == 0 and chain_t68_violations == 0
        ),
        "causal_ablation_consumer_max_act": ablation_max_act,
        "causal_ablation_max_cos_without_detector": ablation_max_cos,
        "causal_ablation_exact_zero": bool(ablation_max_act == 0.0),
        "all_triggers_exact_match": all(c["exact_match"] for c in trigger_checks),
        "trigger_checks": trigger_checks,
    }


def link_pipeline_to_bundle(
    path: Path,
    symbol: str,
    triggers: list[str],
    reply_text: str,
    out_bundle_dir: Path,
    detector_layer: int = 6,
    generator_layer: int | None = None,
    version: str = "1.0.0",
    detector_threshold: float = 0.90,
    detector_saturation_gap: float = 0.04,
    bus_strength: float = 100.0,
    consumer_threshold: float = 0.65,
    chain_threshold: float = 0.88,
    logit_boost: float = 70.0,
    align_pool_multiple: int = 64,
    add_eos: bool = True,
    strict_t68: bool = False,
) -> dict[str, Any]:
    """Links a 2-stage serial multi-layer pipeline (Theorem T69) into a bundle and saves it."""
    with open_bundle_dir(path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(orig_manifest.get("linked_phrases", []))
    pipelines: list[dict[str, Any]] = list(orig_manifest.get("linked_pipelines", []))
    report = _link_pipeline_inplace(
        m=m,
        skills=skills,
        phrases=phrases,
        pipelines=pipelines,
        symbol=symbol,
        triggers=triggers,
        reply_text=reply_text,
        detector_layer=detector_layer,
        generator_layer=generator_layer,
        version=version,
        detector_threshold=detector_threshold,
        detector_saturation_gap=detector_saturation_gap,
        bus_strength=bus_strength,
        consumer_threshold=consumer_threshold,
        chain_threshold=chain_threshold,
        logit_boost=logit_boost,
        align_pool_multiple=align_pool_multiple,
        add_eos=add_eos,
        strict_t68=strict_t68,
    )
    digests = _save_f32_bundle(m, orig_manifest, out_bundle_dir, skills, phrases, pipelines)
    report["bundle_digests"] = digests
    return report


def unlink_pipeline_from_bundle(
    path: Path,
    symbol: str,
    out_bundle_dir: Path,
) -> dict[str, Any]:
    """Deallocates a multi-layer pipeline, scrubbing BOTH detector and generator lanes to dead."""
    with open_bundle_dir(path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(orig_manifest.get("linked_phrases", []))
    pipelines: list[dict[str, Any]] = list(orig_manifest.get("linked_pipelines", []))
    match_idx = next((i for i, p in enumerate(pipelines) if p["symbol"] == symbol), None)
    if match_idx is None:
        raise ValueError(f"Unresolved linked pipeline symbol: {symbol!r}")

    removed = pipelines.pop(match_idx)
    det_li = int(removed["detector_layer"])
    gen_li = int(removed["generator_layer"])
    det_lanes = [int(l) for l in removed["detector_lanes"]]
    gen_lanes = [int(l) for l in removed["generator_lanes"]]
    for lane in det_lanes:
        m.layers[det_li].w_1[:, lane] = 0.0
        m.layers[det_li].b_1[lane] = np.float32(-50.0)
        m.layers[det_li].w_2[lane, :] = 0.0
    for lane in gen_lanes:
        m.layers[gen_li].w_1[:, lane] = 0.0
        m.layers[gen_li].b_1[lane] = np.float32(-50.0)
        m.layers[gen_li].w_2[lane, :] = 0.0

    digests = _save_f32_bundle(m, orig_manifest, out_bundle_dir, skills, phrases, pipelines)
    return {
        "unlinked_symbol": symbol,
        "detector_layer": det_li,
        "reclaimed_detector_lanes": det_lanes,
        "generator_layer": gen_li,
        "reclaimed_generator_lanes": gen_lanes,
        "reclaimed_bus_channel_idx": int(removed["bus_channel_idx"]),
        "remaining_linked_pipelines": len(pipelines),
        "bundle_digests": digests,
    }


def _check_skill_cross_isolation(
    m: FastF32CausalLM,
    phrases: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verifies no pipeline detector fires on ANY other skill/pipeline's triggers."""
    all_entries: list[tuple[str, list[str]]] = []
    for ph in phrases:
        all_entries.append((ph["symbol"], list(ph.get("triggers", [ph["trigger_prompt"]]))))
    for pp in pipelines:
        all_entries.append((pp["symbol"], list(pp["triggers"])))

    max_cross_det_act = 0.0
    cross_fires: list[dict[str, Any]] = []
    for pp in pipelines:
        det_li = int(pp["detector_layer"])
        det_lay = m.layers[det_li]
        det_lanes = [int(l) for l in pp["detector_lanes"]]
        for other_sym, other_trigs in all_entries:
            if other_sym == pp["symbol"]:
                continue
            for trig in other_trigs:
                ids = m.tokenizer.encode(trig, add_bos=True, add_eos=False)
                _, cap = _f32_forward_last_logits_and_layer_ln2(m, ids, (det_li,))
                ln2 = cap[det_li]
                for dl in det_lanes:
                    act = max(0.0, float(np.dot(ln2, det_lay.w_1[:, dl]) + det_lay.b_1[dl]))
                    if act > max_cross_det_act:
                        max_cross_det_act = act
                    if act > 0.0:
                        cross_fires.append(
                            {
                                "detector_symbol": pp["symbol"],
                                "foreign_symbol": other_sym,
                                "foreign_trigger": trig,
                                "lane": dl,
                                "activation": act,
                            }
                        )
    return {
        "max_cross_detector_activation": max_cross_det_act,
        "zero_cross_detector_fire": bool(max_cross_det_act == 0.0),
        "cross_fires": cross_fires,
    }


def link_manifest_to_bundle(
    bundle_path: Path,
    manifest_path: Path,
    out_bundle_dir: Path,
    min_pool_lanes_override: int | None = None,
) -> dict[str, Any]:
    """Batch-links a declarative `nerune-skill-manifest-v1` JSON file (mixed multi-prototype
    phrases + multi-layer serial pipelines) into a bundle with pre-aligned fixed dead-lane pool,
    automated cross-skill isolation, Theorem T69 causal ablation, unseen paraphrase tests,
    and bit-exact `0.0e+00` control zero-leakage verification.
    """
    spec_raw = Path(manifest_path).read_text(encoding="utf-8")
    spec = json.loads(spec_raw)
    if spec.get("schema") != "nerune-skill-manifest-v1":
        raise ValueError(f"Unsupported skill manifest schema: {spec.get('schema')!r}")
    spec_sha = "sha256:" + hashlib.sha256(spec_raw.encode("utf-8")).hexdigest()

    with open_bundle_dir(bundle_path) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    skills: list[dict[str, Any]] = list(orig_manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(orig_manifest.get("linked_phrases", []))
    pipelines: list[dict[str, Any]] = list(orig_manifest.get("linked_pipelines", []))

    align_mult = int(spec.get("align_pool_multiple", 64))
    min_pool = int(
        min_pool_lanes_override
        if min_pool_lanes_override is not None
        else spec.get("min_pool_lanes", 256)
    )
    control_prompts: list[str] = list(spec.get("control_prompts", []))

    # Capture original-d_ff control logits BEFORE pool expansion
    orig_ctrl_logits = {
        cp: _f32_forward_last_logits_and_ln2(
            m, m.tokenizer.encode(cp, add_bos=True, add_eos=False)
        )[0]
        for cp in control_prompts
    }

    # Pre-allocate per-layer 64-aligned fixed dead-lane pools ONCE so layer_d_ff never shifts mid-batch
    # while untouched intermediate layers stay at their original d_ff (6x-10x less memory & FLOPs)!
    skill_specs: list[dict[str, Any]] = list(spec.get("skills", []))
    used_by_layer = _collect_used_lanes_by_layer(m, skills, phrases, pipelines)
    final_li = m.n_layers - 1
    free_final = _find_free_f32_dead_lanes(m, used_by_layer[final_li], final_li)
    if len(free_final) < min_pool:
        deficit = min_pool - len(free_final)
        cur_dff = int(m.layer_d_ff[final_li])
        target_d_ff = ((cur_dff + deficit + align_mult - 1) // align_mult) * align_mult
        _expand_f32_dead_pool_layer(m, final_li, target_d_ff - cur_dff)

    min_det_pool = int(spec.get("min_detector_pool_lanes", 64))
    det_layers_needed = sorted(
        {
            int(s.get("detector_layer", 6))
            for s in skill_specs
            if s.get("kind") == "pipeline"
        }
        | {
            int(s["multiturn_detector_layer"])
            for s in skill_specs
            if s.get("kind") == "pipeline" and s.get("multiturn_triggers") and s.get("multiturn_detector_layer") is not None
        }
    )
    for det_li in det_layers_needed:
        free_det = _find_free_f32_dead_lanes(m, used_by_layer[det_li], det_li)
        if len(free_det) < min_det_pool:
            deficit = min_det_pool - len(free_det)
            cur_dff = int(m.layer_d_ff[det_li])
            target_d_ff = ((cur_dff + deficit + align_mult - 1) // align_mult) * align_mult
            _expand_f32_dead_pool_layer(m, det_li, target_d_ff - cur_dff)

    # Compute quiet bus basis and install BOS-Sink NABI Latch / Multi-Turn SR-Latch / Recency SR-Latch Head(s)
    has_pipelines = any(s.get("kind") == "pipeline" for s in skill_specs)
    quiet_basis = _compute_quiet_bus_basis(m) if has_pipelines else None
    manifest_persistent_latch = bool(spec.get("persistent_latch", False))
    manifest_unlatch_on_turn = bool(spec.get("unlatch_on_turn", False))
    manifest_recency_clock = bool(spec.get("recency_clock", False))
    manifest_latch_ratio = float(spec.get("latch_ratio", 1.05))
    manifest_active_ratio = float(spec.get("active_ratio", 1.05))
    manifest_reset_threshold = float(spec.get("reset_threshold", 0.875))
    manifest_clock_strength = float(spec.get("clock_strength", 30.0))
    latch_groups: dict[tuple[int, int, int, int, int, str], int] = {}
    for s in skill_specs:
        if s.get("kind") == "pipeline" and bool(s.get("persistent_latch", manifest_persistent_latch)):
            use_sr = bool(s.get("unlatch_on_turn", manifest_unlatch_on_turn))
            use_recency = bool(s.get("recency_clock", manifest_recency_clock)) if use_sr else False
            mode_s = "recency_sr" if use_recency else ("sr" if use_sr else "latch")
            det_li_s = int(s.get("detector_layer", 7 if use_recency else (8 if use_sr else 9)))
            gen_li_s = m.n_layers - 1 if s.get("generator_layer") is None else int(s["generator_layer"])
            watch_li_s = int(s.get("watch_layer", det_li_s + 1)) if use_sr else -1
            clock_li_s = int(s.get("clock_layer", watch_li_s + 1)) if use_recency else -1
            latch_li_s = int(
                s.get(
                    "latch_layer",
                    (clock_li_s + 1) if use_recency else ((watch_li_s + 1) if use_sr else (det_li_s + 1)),
                )
            )
            key = (det_li_s, watch_li_s, clock_li_s, latch_li_s, gen_li_s, mode_s)
            latch_groups[key] = latch_groups.get(key, 0) + 1

    # Ensure watch and clock layers have 64-aligned pools if SR-Latch / Recency SR-Latch is requested
    for (_, watch_li_s, clock_li_s, _, _, mode_s) in sorted(latch_groups.keys()):
        if mode_s in ("sr", "recency_sr") and watch_li_s >= 0:
            free_w = _find_free_f32_dead_lanes(m, used_by_layer[watch_li_s], watch_li_s)
            if len(free_w) < 8:
                cur_dff = int(m.layer_d_ff[watch_li_s])
                target_d_ff = ((cur_dff + (8 - len(free_w)) + align_mult - 1) // align_mult) * align_mult
                _expand_f32_dead_pool_layer(m, watch_li_s, target_d_ff - cur_dff)
        if mode_s == "recency_sr" and clock_li_s >= 0:
            free_c = _find_free_f32_dead_lanes(m, used_by_layer[clock_li_s], clock_li_s)
            if len(free_c) < 8:
                cur_dff = int(m.layer_d_ff[clock_li_s])
                target_d_ff = ((cur_dff + (8 - len(free_c)) + align_mult - 1) // align_mult) * align_mult
                _expand_f32_dead_pool_layer(m, clock_li_s, target_d_ff - cur_dff)

    latch_ctxs: dict[tuple[int, int, int, int, int, str], dict[str, Any]] = {}
    for (det_li_s, watch_li_s, clock_li_s, latch_li_s, gen_li_s, mode_s), count_s in sorted(latch_groups.items()):
        if mode_s == "recency_sr":
            latch_ctxs[(det_li_s, watch_li_s, clock_li_s, latch_li_s, gen_li_s, mode_s)] = (
                _install_nabi_recency_sr_latch(
                    m=m,
                    src_layer=det_li_s,
                    watch_layer=watch_li_s,
                    clock_layer=clock_li_s,
                    latch_layer=latch_li_s,
                    dst_layer=gen_li_s,
                    num_payload_slots=count_s,
                    used_watch_lanes=used_by_layer[watch_li_s],
                    used_clock_lanes=used_by_layer[clock_li_s],
                    latch_ratio=manifest_latch_ratio,
                    active_ratio=manifest_active_ratio,
                    reset_threshold=manifest_reset_threshold,
                    clock_strength=manifest_clock_strength,
                    align_pool_multiple=align_mult,
                )
            )
        elif mode_s == "sr":
            latch_ctxs[(det_li_s, watch_li_s, -1, latch_li_s, gen_li_s, mode_s)] = _install_nabi_sr_latch_pair(
                m=m,
                src_layer=det_li_s,
                watch_layer=watch_li_s,
                latch_layer=latch_li_s,
                dst_layer=gen_li_s,
                num_payload_slots=count_s,
                used_watch_lanes=used_by_layer[watch_li_s],
                latch_ratio=manifest_latch_ratio,
                active_ratio=manifest_active_ratio,
                reset_threshold=manifest_reset_threshold,
                align_pool_multiple=align_mult,
            )
        else:
            latch_ctxs[(det_li_s, -1, -1, latch_li_s, gen_li_s, mode_s)] = _install_nabi_bus_latch_head(
                m=m,
                latch_layer=latch_li_s,
                src_layer=det_li_s,
                dst_layer=gen_li_s,
                num_payload_slots=count_s,
                latch_ratio=manifest_latch_ratio,
            )

    # Capture fixed-pool (+ installed BOS-Sink Latch Head) baseline control logits BEFORE linking skills
    pool_ctrl_logits = {
        cp: _f32_forward_last_logits_and_ln2(
            m, m.tokenizer.encode(cp, add_bos=True, add_eos=False)
        )[0]
        for cp in control_prompts
    }

    skill_reports: list[dict[str, Any]] = []
    paraphrase_reports: list[dict[str, Any]] = []

    for entry in skill_specs:
        kind = entry.get("kind", "phrase")
        symbol = str(entry["symbol"])
        version = str(entry.get("version", "1.0.0"))
        triggers = list(entry.get("triggers", []))
        if not triggers and "trigger_prompt" in entry:
            triggers = [str(entry["trigger_prompt"])]
        reply_text = str(entry["reply"])
        add_eos = bool(entry.get("add_eos", True))
        eos_tau = None if entry.get("eos_threshold") is None else float(entry["eos_threshold"])
        no_merge_eos = bool(entry.get("no_merge_eos", True))

        if kind == "phrase":
            rep = _link_multi_prototype_phrase_inplace(
                m=m,
                skills=skills,
                phrases=phrases,
                pipelines=pipelines,
                symbol=symbol,
                triggers=triggers,
                reply_text=reply_text,
                version=version,
                entry_threshold=float(entry.get("entry_threshold", 0.90)),
                chain_threshold=float(entry.get("chain_threshold", 0.88)),
                eos_threshold=eos_tau,
                no_merge_eos=no_merge_eos,
                trunk_merge_margin=float(entry.get("trunk_merge_margin", 0.03)),
                logit_boost=float(entry.get("logit_boost", 45.0)),
                align_pool_multiple=align_mult,
                add_eos=add_eos,
                strict_t68=bool(entry.get("strict_t68", False)),
            )
        elif kind == "pipeline":
            use_latch = bool(entry.get("persistent_latch", manifest_persistent_latch))
            use_sr = bool(entry.get("unlatch_on_turn", manifest_unlatch_on_turn)) if use_latch else False
            use_recency = bool(entry.get("recency_clock", manifest_recency_clock)) if use_sr else False
            mode_e = "recency_sr" if use_recency else ("sr" if use_sr else "latch")
            det_li_e = int(entry.get("detector_layer", 7 if use_recency else (8 if use_sr else 6)))
            gen_li_e = (
                m.n_layers - 1
                if entry.get("generator_layer") is None
                else int(entry["generator_layer"])
            )
            watch_li_e = int(entry.get("watch_layer", det_li_e + 1)) if use_sr else -1
            clock_li_e = int(entry.get("clock_layer", watch_li_e + 1)) if use_recency else -1
            latch_li_e = int(
                entry.get(
                    "latch_layer",
                    (clock_li_e + 1) if use_recency else ((watch_li_e + 1) if use_sr else (det_li_e + 1)),
                )
            )
            lctx = (
                latch_ctxs.get((det_li_e, watch_li_e, clock_li_e, latch_li_e, gen_li_e, mode_e))
                if use_latch
                else None
            )
            mt_det_li_e = (
                None
                if entry.get("multiturn_detector_layer") is None
                else int(entry["multiturn_detector_layer"])
            )
            rep = _link_pipeline_inplace(
                m=m,
                skills=skills,
                phrases=phrases,
                pipelines=pipelines,
                symbol=symbol,
                triggers=triggers,
                reply_text=reply_text,
                detector_layer=det_li_e,
                generator_layer=gen_li_e,
                version=version,
                detector_threshold=float(entry.get("detector_threshold", 0.90)),
                detector_saturation_gap=float(entry.get("detector_saturation_gap", 0.04)),
                bus_strength=float(entry.get("bus_strength", 100.0)),
                consumer_threshold=float(entry.get("consumer_threshold", 0.65)),
                chain_threshold=float(entry.get("chain_threshold", 0.88)),
                eos_threshold=eos_tau,
                no_merge_eos=no_merge_eos,
                trunk_merge_margin=float(entry.get("trunk_merge_margin", 0.03)),
                logit_boost=float(entry.get("logit_boost", 70.0)),
                align_pool_multiple=align_mult,
                add_eos=add_eos,
                strict_t68=bool(entry.get("strict_t68", False)),
                strict_t68_detector_and_bus=bool(entry.get("strict_t68_detector_and_bus", False)),
                quiet_bus_basis=quiet_basis,
                latch_ctx=lctx,
                multiturn_triggers=list(entry.get("multiturn_triggers", [])) or None,
                multiturn_detector_layer=mt_det_li_e,
                multiturn_detector_threshold=float(entry.get("multiturn_detector_threshold", 0.855)),
                multiturn_detector_saturation_gap=float(entry.get("multiturn_detector_saturation_gap", 0.015)),
            )
        else:
            raise ValueError(f"Unknown skill kind {kind!r} for symbol {symbol!r}")
        skill_reports.append(rep)

    # Re-verify ALL linked triggers after the entire batch is linked (catches any retroactive interference)
    post_batch_trigger_checks: list[dict[str, Any]] = []
    for entry in skill_specs:
        symbol = str(entry["symbol"])
        reply_text = str(entry["reply"])
        triggers = list(entry.get("triggers", []))
        if not triggers and "trigger_prompt" in entry:
            triggers = [str(entry["trigger_prompt"])]
        r_len = len(m.tokenizer.encode(reply_text, add_bos=False, add_eos=bool(entry.get("add_eos", True))))
        for trig in triggers:
            gen = m.generate_streaming(trig, max_new_tokens=r_len + 4, strategy="greedy")
            post_batch_trigger_checks.append(
                {
                    "symbol": symbol,
                    "trigger": trig,
                    "output": gen["decoded_text"],
                    "stop_reason": gen["stop_reason"],
                    "exact_match": bool(gen["decoded_text"] == reply_text),
                }
            )
        for para in entry.get("test_paraphrases", []):
            gen = m.generate_streaming(str(para), max_new_tokens=r_len + 4, strategy="greedy")
            paraphrase_reports.append(
                {
                    "symbol": symbol,
                    "paraphrase": str(para),
                    "expected": reply_text,
                    "output": gen["decoded_text"],
                    "stop_reason": gen["stop_reason"],
                    "exact_match": bool(gen["decoded_text"] == reply_text),
                }
            )

    # Automated cross-detector isolation check
    cross_iso = _check_skill_cross_isolation(m, phrases, pipelines)
    if not cross_iso["zero_cross_detector_fire"]:
        raise ValueError(
            f"Cross-skill detector fire detected! {cross_iso['cross_fires'][:3]}"
        )

    # Automated control zero-leakage check (both vs fixed-pool baseline AND vs original bundle)
    control_checks: list[dict[str, Any]] = []
    max_diff_vs_pool = 0.0
    max_diff_vs_orig = 0.0
    for cp in control_prompts:
        after_logits, _ = _f32_forward_last_logits_and_ln2(
            m, m.tokenizer.encode(cp, add_bos=True, add_eos=False)
        )
        diff_pool = float(np.max(np.abs(after_logits - pool_ctrl_logits[cp])))
        diff_orig = float(np.max(np.abs(after_logits - orig_ctrl_logits[cp])))
        max_diff_vs_pool = max(max_diff_vs_pool, diff_pool)
        max_diff_vs_orig = max(max_diff_vs_orig, diff_orig)
        control_checks.append(
            {
                "prompt": cp,
                "max_abs_diff_vs_pool": diff_pool,
                "max_abs_diff_vs_orig": diff_orig,
                "bit_exact_zero_vs_pool": bool(diff_pool == 0.0),
                "bit_exact_zero_vs_orig": bool(diff_orig == 0.0),
            }
        )
    if max_diff_vs_pool > 0.0:
        raise ValueError(
            f"Control prompt leakage detected (max_abs_diff_vs_pool={max_diff_vs_pool:.3e}): "
            f"{control_checks}"
        )

    nabi_latch_summary = [
        {
            k: v
            for k, v in lc.items()
            if k not in ("e_beacon", "e_active", "e_reset", "e_clock_in", "e_clock", "e_payloads")
        }
        for lc in latch_ctxs.values()
    ]
    manifest_meta = {
        "schema": "nerune-skill-manifest-v1",
        "name": spec.get("name", Path(manifest_path).stem),
        "manifest_version": spec.get("manifest_version", "1.0.0"),
        "manifest_sha256": spec_sha,
        "skills_count": len(skill_specs),
        "nabi_latch_heads": nabi_latch_summary,
    }
    digests = _save_f32_bundle(
        m,
        orig_manifest,
        out_bundle_dir,
        skills,
        phrases,
        pipelines,
        skill_manifest_meta=manifest_meta,
    )
    used_after = _collect_used_lanes_by_layer(m, skills, phrases, pipelines)
    free_final_after = len(_find_free_f32_dead_lanes(m, used_after[m.n_layers - 1], m.n_layers - 1))
    pipe_reps = [r for r in skill_reports if r["kind"] == "pipeline"]
    t68_summary = {
        "pipeline_detector_t68_pass": sum(1 for r in pipe_reps if r["detector_t68_certified"]),
        "pipeline_step0_consumer_t68_pass": sum(
            1 for r in pipe_reps if r["step0_consumer_t68_certified"]
        ),
        "pipeline_full_t68_pass": sum(1 for r in pipe_reps if r["full_t68_certified"]),
        "pipeline_total": len(pipe_reps),
    }
    return {
        "manifest_meta": manifest_meta,
        "out_bundle_dir": str(out_bundle_dir),
        "final_d_ff": int(m.d_ff),
        "layer_d_ff": list(m.layer_d_ff),
        "layer_n_heads": list(m.layer_n_heads),
        "nabi_latch_heads": nabi_latch_summary,
        "free_final_layer_lanes_remaining": free_final_after,
        "linked_phrase_count": len(phrases),
        "linked_pipeline_count": len(pipelines),
        "t68_summary": t68_summary,
        "all_post_batch_triggers_exact_match": all(c["exact_match"] for c in post_batch_trigger_checks),
        "post_batch_trigger_pass_count": sum(1 for c in post_batch_trigger_checks if c["exact_match"]),
        "post_batch_trigger_total": len(post_batch_trigger_checks),
        "unseen_paraphrase_pass_count": sum(1 for c in paraphrase_reports if c["exact_match"]),
        "unseen_paraphrase_total": len(paraphrase_reports),
        "cross_detector_isolation": cross_iso,
        "control_max_abs_diff_vs_pool": max_diff_vs_pool,
        "control_max_abs_diff_vs_orig": max_diff_vs_orig,
        "control_bit_exact_zero_vs_pool": bool(max_diff_vs_pool == 0.0),
        "control_bit_exact_zero_vs_orig": bool(max_diff_vs_orig == 0.0),
        "control_checks": control_checks,
        "skill_reports": skill_reports,
        "paraphrase_reports": paraphrase_reports,
        "bundle_digests": digests,
    }
