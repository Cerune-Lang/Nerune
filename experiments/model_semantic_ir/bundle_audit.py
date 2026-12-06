"""Bundle integrity inspection, unseen-entity shortcut audit, head role scanning, and linked-skill verification.

Pure NumPy (zero PyTorch dependency). Verifies SHA-256 digests, reserved unused FFN slots,
f64 KV-Cache vs uncached parity, attention head roles, and causal ablation on linked modules.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from bundle_runtime import (  # noqa: E402
    FastF32CausalLM,
    _f32_forward_last_logits_and_layer_ln2,
    _f32_forward_last_logits_and_ln2,
    check_reserved_dead_lane,
    open_bundle_dir,
)
from bundle_skill_linker import _check_skill_cross_isolation  # noqa: E402
from bundle_slot_pool import _find_free_f32_dead_lanes  # noqa: E402
from phase11a_tokenizer import EOS_ID, PAD_ID  # noqa: E402
from phase11d_tiny_chat import (  # noqa: E402
    generate_with_kv_cache,
    load_tiny_chat_bundle,
    verify_kv_cache_vs_uncached_parity,
)


def inspect_bundle(path: Path) -> dict[str, Any]:
    """Loads, verifies SHA-256 integrity, checks dead lane and KV-Cache parity."""
    with open_bundle_dir(path) as bdir:
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        model, tok = load_tiny_chat_bundle(bdir)
        cfg = manifest["model_config"]
        dead_lane_idx = cfg.get("reserved_dead_ffn_idx")
        dead_lane = check_reserved_dead_lane(model, lane_idx=dead_lane_idx)
        kv_check = verify_kv_cache_vs_uncached_parity(
            model, tok, prompt="Hello Nerune", max_new_tokens=6
        )
        # Also verify fast-f32 prefill vs exact f64 forward
        f32_model = FastF32CausalLM(bdir)
        p_ids = tok.encode("Hello Nerune", add_bos=True, add_eos=False)
        f32_logits, _ = f32_model.prefill(p_ids)
        x_arr = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
        x_arr[0, : len(p_ids)] = p_ids
        f64_logits = model.forward(x_arr)[0, len(p_ids) - 1, :]
        f32_vs_f64_err = float(np.max(np.abs(f32_logits - f64_logits)))

        param_count = sum(int(arr.size) for arr in model.param_dict().values())
        return {
            "schema": manifest["schema"],
            "sha256_verified": True,
            "tokenizer_kind": tok.kind,
            "vocab_size": tok.vocab_size,
            "tokenizer_digest_sha256": manifest["tokenizer_digest_sha256"],
            "weights_sha256": manifest["weights_sha256"],
            "model_config": cfg,
            "param_count": param_count,
            "reserved_dead_lane": dead_lane,
            "kv_cache_parity": kv_check,
            "fast_f32_max_abs_logit_diff": f32_vs_f64_err,
            "training_metadata": manifest.get("training_metadata"),
        }


def audit_bundle_ce12(path: Path) -> dict[str, Any]:
    """Runs unseen-entity in-context copying & attention audit to flag CE12 shortcut collapse."""
    with open_bundle_dir(path) as bdir:
        model, tok = load_tiny_chat_bundle(bdir)
        dead_lane = check_reserved_dead_lane(model)

        unseen_probes = [
            ("メモ: オ光=オ風。オ光は？\n答:", "オ風"),
            ("メモ: オ空=オ海。オ空は？\n答:", "オ海"),
            ("Note: Vkor=Vtan.\nQ: Vkor?\nA:", "Vtan"),
            ("Note: Vsor=Vhar.\nQ: Vsor?\nA:", "Vhar"),
        ]

        probe_results: list[dict[str, Any]] = []
        hits = 0
        max_unseen_attns: list[float] = []
        for prompt, expected in unseen_probes:
            prompt_ids = tok.encode(prompt, add_bos=True, add_eos=False)
            if len(prompt_ids) + 4 > model.seq_len:
                continue
            max_gen = min(16, model.seq_len - len(prompt_ids))
            gen = generate_with_kv_cache(model, tok, prompt, max_new_tokens=max_gen, strategy="greedy")
            matched = expected in gen.decoded_text
            if matched:
                hits += 1

            val_ids = tok.encode(expected, add_bos=False, add_eos=False)
            val_start = -1
            for i in range(len(prompt_ids) - len(val_ids) + 1):
                if prompt_ids[i : i + len(val_ids)] == val_ids:
                    val_start = i
                    break

            max_attn_to_val = 0.0
            if val_start >= 0 and len(prompt_ids) <= model.seq_len:
                x_arr = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
                x_arr[0, : len(prompt_ids)] = prompt_ids
                _, cache = model.forward_with_cache(x_arr)
                q_pos = len(prompt_ids) - 1
                for lay_cache in cache["layer_caches"]:
                    for hc in lay_cache["head_caches"]:
                        span_attn = hc["weights"][0, q_pos, val_start : val_start + len(val_ids)]
                        max_attn_to_val = max(max_attn_to_val, float(np.max(span_attn)))
            max_unseen_attns.append(max_attn_to_val)

            probe_results.append(
                {
                    "expected": expected,
                    "generated": gen.decoded_text,
                    "contains_expected": matched,
                    "max_attn_on_unseen_value_span": max_attn_to_val,
                }
            )

        copy_acc = hits / max(len(probe_results), 1)
        peak_attn = max(max_unseen_attns) if max_unseen_attns else 0.0
        status = (
            "in_context_copy_observed"
            if copy_acc >= 0.5
            else ("suspect_ce12_shortcut_or_undertrained" if peak_attn < 0.05 else "partial_attention_no_exact_copy")
        )
        return {
            "audit_status": status,
            "unseen_copy_acc": copy_acc,
            "max_attn_on_unseen_value_span": peak_attn,
            "reserved_dead_lane": dead_lane,
            "probes": probe_results,
        }


def scan_attention_heads(path: Path) -> dict[str, Any]:
    """Scans all `(layer, head)` circuits on repeated-pattern probes to rank mechanistic roles.

    Measures per head:
      - `prev_token_score`: mean attention from position `t` to `t-1` (induction precursor)
      - `induction_copy_score`: mean attention from the second occurrence of a prefix `A`
        to the token immediately following the first occurrence of `A` (`B` in `... A B ... A`)
      - `bos_sink_score`: mean attention onto position 0 (`BOS`)
      - `mean_entropy`: average Shannon entropy of attention weights (nats)
    """
    with open_bundle_dir(path) as bdir:
        model, tok = load_tiny_chat_bundle(bdir)
        # Construct repeated sequence `[BOS] + seg + seg` that fits inside `model.seq_len`
        base_str = "alpha beta gamma delta "
        seg_ids = tok.encode(base_str, add_bos=False, add_eos=False)
        max_seg = max(4, (model.seq_len - 2) // 2)
        seg_ids = seg_ids[:max_seg]
        seq_ids = [1] + seg_ids + seg_ids  # BOS=1
        n = len(seq_ids)
        seg_len = len(seg_ids)

        x_arr = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
        x_arr[0, :n] = seq_ids
        _, cache = model.forward_with_cache(x_arr)

        head_reports: list[dict[str, Any]] = []
        for li, lay_cache in enumerate(cache["layer_caches"]):
            for hi, hc in enumerate(lay_cache["head_caches"]):
                w = hc["weights"][0, :n, :n]  # [n, n]
                # 1. Previous-token score (positions 2..n-1 attending to pos-1)
                prev_scores = [float(w[t, t - 1]) for t in range(2, n)]
                prev_score = float(np.mean(prev_scores)) if prev_scores else 0.0

                # 2. Induction score: at second copy `t = 1 + seg_len + k`, attend to `1 + k + 1`
                ind_scores = [
                    float(w[1 + seg_len + k, 1 + k + 1])
                    for k in range(seg_len - 1)
                    if (1 + seg_len + k) < n
                ]
                ind_score = float(np.mean(ind_scores)) if ind_scores else 0.0

                # 3. BOS sink score
                bos_score = float(np.mean(w[1:, 0]))

                # 4. Mean entropy
                w_safe = np.clip(w[1:, :], 1e-30, 1.0)
                ent = float(np.mean(-np.sum(w_safe * np.log(w_safe), axis=-1)))

                head_reports.append(
                    {
                        "layer": li,
                        "head": hi,
                        "prev_token_score": prev_score,
                        "induction_copy_score": ind_score,
                        "bos_sink_score": bos_score,
                        "mean_entropy": ent,
                    }
                )

        top_prev = sorted(head_reports, key=lambda r: r["prev_token_score"], reverse=True)[:3]
        top_ind = sorted(head_reports, key=lambda r: r["induction_copy_score"], reverse=True)[:3]
        top_bos = sorted(head_reports, key=lambda r: r["bos_sink_score"], reverse=True)[:3]
        return {
            "n_layers": len(model.layers),
            "n_heads_per_layer": model.n_heads,
            "total_heads": len(head_reports),
            "probe_seq_len": n,
            "top_prev_token_heads": top_prev,
            "top_induction_copy_heads": top_ind,
            "top_bos_sink_heads": top_bos,
            "all_heads": head_reports,
        }


def list_linked_skills(path: Path) -> dict[str, Any]:
    """Lists all linked Transformer skills, phrases, pipelines, and free dead-lane capacity."""
    with open_bundle_dir(path) as bdir:
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)
    skills: list[dict[str, Any]] = list(manifest.get("linked_skills", []))
    phrases: list[dict[str, Any]] = list(manifest.get("linked_phrases", []))
    pipelines: list[dict[str, Any]] = list(manifest.get("linked_pipelines", []))
    used_by_layer: dict[int, set[int]] = {li: set() for li in range(m.n_layers)}
    final_li = m.n_layers - 1
    for s in skills:
        used_by_layer[final_li].add(int(s["lane_idx"]))
    for ph in phrases:
        used_by_layer[final_li].update(int(l) for l in ph["lanes"])
    for pp in pipelines:
        det_li = int(pp["detector_layer"])
        gen_li = int(pp["generator_layer"])
        used_by_layer[det_li].update(int(l) for l in pp["detector_lanes"])
        used_by_layer[gen_li].update(int(l) for l in pp["generator_lanes"])

    free_final = _find_free_f32_dead_lanes(m, used_by_layer[final_li], layer_idx=final_li)
    free_by_pipeline_det_layers = {
        str(det_li): len(_find_free_f32_dead_lanes(m, used_by_layer[det_li], layer_idx=det_li))
        for det_li in sorted({int(pp["detector_layer"]) for pp in pipelines})
    }
    return {
        "d_ff": m.d_ff,
        "layer_d_ff": list(m.layer_d_ff),
        "n_layers": m.n_layers,
        "linked_skill_count": len(skills),
        "linked_phrase_count": len(phrases),
        "linked_pipeline_count": len(pipelines),
        "free_reserved_dead_lanes": free_final,
        "free_reserved_dead_lanes_count": len(free_final),
        "free_detector_layer_lanes_count": free_by_pipeline_det_layers,
        "skill_manifest_meta": manifest.get("skill_manifest_meta"),
        "linked_skills": [
            {k: v for k, v in s.items() if k != "trigger_unit_key"}
            for s in skills
        ],
        "linked_phrases": [
            {k: v for k, v in ph.items() if k != "steps"}
            for ph in phrases
        ],
        "linked_pipelines": [
            {k: v for k, v in pp.items() if k not in ("detector_steps", "generator_steps", "bus_unit_vec")}
            for pp in pipelines
        ],
    }


def verify_linked_bundle(
    bundle_path: Path,
    base_bundle_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Reloads a linked bundle from disk and verifies SHA-256 integrity, all linked skills/phrases/
    pipelines, Theorem T69 causal ablation, cross-detector isolation, optional unseen paraphrases,
    and optional control-prompt diff against a base bundle.
    """
    with open_bundle_dir(bundle_path) as bdir:
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    phrases: list[dict[str, Any]] = list(manifest.get("linked_phrases", []))
    pipelines: list[dict[str, Any]] = list(manifest.get("linked_pipelines", []))

    # 1. Verify all linked phrases & pipelines reproduce exact replies
    trigger_results: list[dict[str, Any]] = []
    for ph in phrases:
        trigs = list(ph.get("triggers", [ph["trigger_prompt"]]))
        reply = ph["reply_text"]
        for trig in trigs:
            gen = m.generate_streaming(trig, max_new_tokens=int(ph["num_tokens"]) + 4, strategy="greedy")
            trigger_results.append(
                {
                    "kind": "phrase",
                    "symbol": ph["symbol"],
                    "trigger": trig,
                    "output": gen["decoded_text"],
                    "stop_reason": gen["stop_reason"],
                    "exact_match": bool(gen["decoded_text"] == reply),
                }
            )
    for pp in pipelines:
        reply = pp["reply_text"]
        for trig in pp["triggers"]:
            gen = m.generate_streaming(trig, max_new_tokens=int(pp["num_tokens"]) + 4, strategy="greedy")
            trigger_results.append(
                {
                    "kind": "pipeline",
                    "symbol": pp["symbol"],
                    "trigger": trig,
                    "output": gen["decoded_text"],
                    "stop_reason": gen["stop_reason"],
                    "exact_match": bool(gen["decoded_text"] == reply),
                }
            )

    # 2. Live Theorem T69 causal ablation for EVERY linked pipeline
    ablation_results: list[dict[str, Any]] = []
    for pp in pipelines:
        det_li = int(pp["detector_layer"])
        gen_li = int(pp["generator_layer"])
        det_lay = m.layers[det_li]
        gen_lay = m.layers[gen_li]
        det_lanes = [int(l) for l in pp["detector_lanes"]]
        step0_lanes = [int(l) for l in pp["step0_consumer_lanes"]]
        saved = {l: det_lay.w_2[l, :].copy() for l in det_lanes}
        for l in det_lanes:
            det_lay.w_2[l, :] = 0.0
        max_act = 0.0
        try:
            for trig in pp["triggers"]:
                ids = m.tokenizer.encode(trig, add_bos=True, add_eos=False)
                _, cap = _f32_forward_last_logits_and_layer_ln2(m, ids, (gen_li,))
                ln2 = cap[gen_li]
                for cl in step0_lanes:
                    pre = float(np.dot(ln2, gen_lay.w_1[:, cl]) + gen_lay.b_1[cl])
                    max_act = max(max_act, max(0.0, pre))
        finally:
            for l, w2 in saved.items():
                det_lay.w_2[l, :] = w2
        ablation_results.append(
            {
                "symbol": pp["symbol"],
                "detector_layer": det_li,
                "generator_layer": gen_li,
                "ablation_consumer_max_act": max_act,
                "causal_ablation_exact_zero": bool(max_act == 0.0),
            }
        )

    # 3. Cross-detector isolation
    cross_iso = _check_skill_cross_isolation(m, phrases, pipelines)

    # 4. Optional manifest unseen paraphrases & control diff vs base bundle
    paraphrase_results: list[dict[str, Any]] = []
    control_prompts: list[str] = []
    if manifest_path is not None:
        spec = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        control_prompts = list(spec.get("control_prompts", []))
        for entry in spec.get("skills", []):
            reply = str(entry["reply"])
            r_len = len(m.tokenizer.encode(reply, add_bos=False, add_eos=bool(entry.get("add_eos", True))))
            for para in entry.get("test_paraphrases", []):
                gen = m.generate_streaming(str(para), max_new_tokens=r_len + 4, strategy="greedy")
                paraphrase_results.append(
                    {
                        "symbol": str(entry["symbol"]),
                        "paraphrase": str(para),
                        "expected": reply,
                        "output": gen["decoded_text"],
                        "stop_reason": gen["stop_reason"],
                        "exact_match": bool(gen["decoded_text"] == reply),
                    }
                )

    control_diff_vs_base: dict[str, Any] | None = None
    if base_bundle_path is not None:
        if not control_prompts:
            control_prompts = [
                "user: こんにちは！\nassistant: ",
                "user: 東京の人口は？\nassistant: ",
                "user: プログラミングとは何ですか？\nassistant: ",
                "user: 富士山の標高は？\nassistant: ",
            ]
        with open_bundle_dir(base_bundle_path) as base_dir:
            m_base = FastF32CausalLM(base_dir)
        diffs: list[dict[str, Any]] = []
        max_d = 0.0
        for cp in control_prompts:
            ids = m.tokenizer.encode(cp, add_bos=True, add_eos=False)
            l_cur, _ = _f32_forward_last_logits_and_ln2(m, ids)
            l_base, _ = _f32_forward_last_logits_and_ln2(m_base, ids)
            d = float(np.max(np.abs(l_cur - l_base)))
            max_d = max(max_d, d)
            diffs.append({"prompt": cp, "max_abs_logit_diff": d, "bit_exact_zero": bool(d == 0.0)})
        control_diff_vs_base = {
            "base_bundle": str(base_bundle_path),
            "max_abs_logit_diff": max_d,
            "bit_exact_zero": bool(max_d == 0.0),
            "controls": diffs,
        }

    return {
        "bundle": str(bundle_path),
        "sha256_verified": True,
        "d_ff": int(m.d_ff),
        "n_layers": int(m.n_layers),
        "linked_phrase_count": len(phrases),
        "linked_pipeline_count": len(pipelines),
        "all_triggers_exact_match": all(r["exact_match"] for r in trigger_results),
        "trigger_pass_count": sum(1 for r in trigger_results if r["exact_match"]),
        "trigger_total": len(trigger_results),
        "all_pipelines_causal_ablation_zero": all(
            r["causal_ablation_exact_zero"] for r in ablation_results
        ),
        "ablation_results": ablation_results,
        "cross_detector_isolation": cross_iso,
        "unseen_paraphrase_pass_count": sum(1 for r in paraphrase_results if r["exact_match"]),
        "unseen_paraphrase_total": len(paraphrase_results),
        "paraphrase_results": paraphrase_results,
        "control_diff_vs_base": control_diff_vs_base,
        "trigger_results": trigger_results,
    }
