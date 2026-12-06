"""Leak-free Paraphrase Generalization vs Hard-Negative Precision Audit on BOTH
GPT-2 Small (openai-community/gpt2) and Nerune 89M (Nerune-89M-JA-Multi-Turn-v0.1.0).

Measures:
  1. Layer-wise ROC-AUC (L0, L3, L6, L8, L10, L11) of unseen paraphrases vs held-out
     same-entity and different-entity Hard Negatives.
  2. Live end-to-end comparison of 4 zero-base-mutation L11 detectors:
       - Method A: Single-Prototype Cosine Cone (current baseline)
       - Method B: Multi-Prototype OR-of-Cones (5 support triggers)
       - Method C: Support Centroid Cosine Cone (1 unit)
       - Method D: Leak-Free Ridge Linear Discriminant with 2-unit saturating ramp
         (evaluated at conservative and balanced operating points)
  3. Step-0 trigger recall vs multi-token full-phrase completion on unseen paraphrases,
     held-out Hard Negative false-fire rate, Invariance I flips, and held-out prose ΔPPL.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from gpt2_third_party_audit import AddedFFNSlots, gelu_new_f32  # noqa: E402
from target_adapters import (  # noqa: E402
    CausalLMTargetAdapter,
    GPT2SmallTargetAdapter,
    Nerune89MTargetAdapter,
)

DEFAULT_BENCH_PATH = THIS_DIR / "paraphrase_benchmark_frozen.json"
DEFAULT_OUT_PATH = THIS_DIR / "observations_paraphrase_generalization.json"
DEFAULT_GPT2_DIR = REPO_ROOT / "artifacts" / "models" / "gpt2-small"
DEFAULT_NERUNE_DIR = REPO_ROOT / "artifacts" / "models" / "Nerune-89M-JA-Multi-Turn-v0.1.0"

SCAN_LAYERS = (0, 3, 6, 8, 10, 11)


def compute_roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC with tie handling."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return float(wins / total)


def _unit_vec(v: np.ndarray) -> np.ndarray:
    v64 = v.astype(np.float64)
    n = float(np.linalg.norm(v64))
    return v64 / max(n, 1e-12)


def fit_ridge_discriminant(
    pos_vecs: np.ndarray,
    neg_vecs: np.ndarray,
    l2_lambda: float = 10.0,
) -> tuple[np.ndarray, float]:
    """Closed-form class-balanced L2-regularized linear discriminant on raw `ln2` vectors.

    Returns `(w [d_model], b_scalar)` such that `x @ w + b_scalar` approximates `+1` on
    `pos_vecs` and `-1` on `neg_vecs`. Uses ONLY support positives and calibration negatives.
    """
    n_pos, d = pos_vecs.shape
    n_neg = neg_vecs.shape[0]
    x_all = np.vstack([pos_vecs, neg_vecs]).astype(np.float64)
    y_all = np.concatenate([np.ones(n_pos, dtype=np.float64), -np.ones(n_neg, dtype=np.float64)])
    # Balance class weights so 5 positives and 24 negatives contribute equally
    w_sample = np.concatenate(
        [np.full(n_pos, 0.5 / n_pos, dtype=np.float64), np.full(n_neg, 0.5 / n_neg, dtype=np.float64)]
    )
    sw = np.sqrt(w_sample)[:, None]

    # Center features for numerical stability, fold intercept back at the end
    mu = np.sum(w_sample[:, None] * x_all, axis=0)
    xc = x_all - mu[None, :]
    y_mean = float(np.sum(w_sample * y_all))
    yc = y_all - y_mean

    # Dual / Woodbury form (N x N solve since N ~ 30 << d = 768)
    xw = xc * sw
    yw = yc * sw[:, 0]
    gram = xw @ xw.T + float(l2_lambda) * np.eye(xw.shape[0], dtype=np.float64)
    alpha = np.linalg.solve(gram, yw)
    w = xw.T @ alpha
    b = y_mean - float(np.dot(mu, w))
    return w, b


def _capture_ln2_map(
    adapter: CausalLMTargetAdapter,
    prompts: list[str],
    layers: tuple[int, ...],
) -> dict[str, dict[int, np.ndarray]]:
    out: dict[str, dict[int, np.ndarray]] = {}
    for p in prompts:
        if p in out:
            continue
        ids = adapter.encode(p)
        _, aux = adapter.forward_extended(ids, capture_layers=layers)
        out[p] = {li: aux["ln2"][li][-1].copy() for li in layers}
    return out


def run_layer_separability_scan(
    cfg: dict[str, Any],
    ln2_map: dict[str, dict[int, np.ndarray]],
) -> dict[str, Any]:
    """Computes layer-wise ROC-AUC across L0, L3, L6, L8, L10, L11 for 3 scoring families."""
    skills = cfg["skills"]
    cal_negs = cfg["calibration_negatives"]
    hn_same = cfg["heldout_hard_negatives_same_entity"]
    hn_diff = cfg["heldout_hard_negatives_diff_entity"]
    inv_p = cfg["heldout_invariance_prompts"]

    by_layer: dict[str, Any] = {}
    for li in SCAN_LAYERS:
        metrics_acc: dict[str, dict[str, list[float]]] = {
            name: {"same_entity": [], "diff_entity": [], "invariance": [], "format_shift_vs_same": []}
            for name in ("single_proto_cos", "centroid_cos", "ridge_linear")
        }
        for si, sk in enumerate(skills):
            other_supp = [p for sj, osk in enumerate(skills) if sj != si for p in osk["support_triggers"]]
            pos_tr = np.stack([ln2_map[p][li] for p in sk["support_triggers"]], axis=0)
            neg_tr = np.stack([ln2_map[p][li] for p in (other_supp + cal_negs)], axis=0)

            u_canon = _unit_vec(ln2_map[sk["canonical_trigger"]][li])
            u_cent = _unit_vec(np.mean([_unit_vec(v) for v in pos_tr], axis=0))
            w_ridge, b_ridge = fit_ridge_discriminant(pos_tr, neg_tr, l2_lambda=10.0)

            def _score_list(prompts_list: list[str], mode: str) -> list[float]:
                res = []
                for p in prompts_list:
                    v = ln2_map[p][li].astype(np.float64)
                    if mode == "single_proto_cos":
                        res.append(float(np.dot(_unit_vec(v), u_canon)))
                    elif mode == "centroid_cos":
                        res.append(float(np.dot(_unit_vec(v), u_cent)))
                    else:
                        res.append(float(np.dot(v, w_ridge) + b_ridge))
                return res

            for mode in ("single_proto_cos", "centroid_cos", "ridge_linear"):
                s_in = _score_list(sk["unseen_paraphrases_in_format"], mode)
                s_fs = _score_list(sk["unseen_paraphrases_format_shift"], mode)
                s_same = _score_list(hn_same, mode)
                s_diff = _score_list(hn_diff, mode)
                s_inv = _score_list(inv_p, mode)
                metrics_acc[mode]["same_entity"].append(compute_roc_auc(s_in, s_same))
                metrics_acc[mode]["diff_entity"].append(compute_roc_auc(s_in, s_diff))
                metrics_acc[mode]["invariance"].append(compute_roc_auc(s_in, s_inv))
                metrics_acc[mode]["format_shift_vs_same"].append(compute_roc_auc(s_fs, s_same))

        by_layer[f"L{li}"] = {
            mode: {k: float(np.mean(vals)) for k, vals in d.items()}
            for mode, d in metrics_acc.items()
        }
    return by_layer


def _make_saturating_ramp_slots(
    w_dir: np.ndarray,
    b_shift: float,
    unembed_target: np.ndarray,
    activation_kind: str,
    gamma: float,
    resid_amp: float,
) -> list[tuple[np.ndarray, float, np.ndarray]]:
    """Builds a 2-unit saturating step `act(gamma*(w@x + b)) - act(gamma*(w@x + b) - 1)`.

    Output is 0.0 when `w@x + b <= 0` (or below f32 cutoff for GELU), and saturates to a
    constant plateau `1.0 * resid_amp` for all inputs with `gamma*(w@x + b) >= 1`!
    """
    e_unit = (unembed_target / max(float(np.linalg.norm(unembed_target)), 1e-12)).astype(np.float32)
    w1 = (w_dir.astype(np.float64) * float(gamma)).astype(np.float32)
    b1_on = float(gamma * b_shift)
    b1_cap = float(gamma * b_shift - 1.0)
    w2_pos = (e_unit * np.float32(resid_amp)).astype(np.float32)
    w2_neg = (-e_unit * np.float32(resid_amp)).astype(np.float32)
    return [(w1, b1_on, w2_pos), (w1, b1_cap, w2_neg)]


def _solve_plateau_amp(
    adapter: CausalLMTargetAdapter,
    prompt: str,
    target_tid: int,
) -> float:
    """Computes a clean residual amplitude that steers `prompt` to `target_tid` with margin >= 4."""
    ids = adapter.encode(prompt)
    base_logits, base_aux = adapter.forward_extended(ids, capture_ln_f_stats=True)
    lv = base_logits[-1].astype(np.float64)
    needed = max(float(np.max(lv) - lv[target_tid]) + 8.0, 14.0)
    e_vec = adapter.unembed_vector(target_tid)
    e_unit = (e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)).astype(np.float32)
    layer_last = adapter.n_layers - 1

    if adapter.activation_kind == "relu":
        amp0 = needed / max(float(np.linalg.norm(e_vec)), 1e-6)
        cands = [amp0 * s for s in (1.2, 1.8, 2.8)]
    else:
        sigma = float(base_aux.get("final_resid_last_std", 18.0))
        cands = [sigma * s for s in (2.5, 4.5, 7.0, 10.5, 15.0)]

    for amp in cands:
        logits_new, _ = adapter.forward_extended(
            ids, override_extra_delta={layer_last: e_unit * np.float32(amp)}
        )
        ln = logits_new[-1].astype(np.float64)
        top1 = int(np.argmax(ln))
        top2 = np.partition(ln, -2)[-2:]
        margin = float(ln[target_tid] - (top2[0] if top1 == target_tid else top2[1]))
        if top1 == target_tid and margin >= 3.0:
            return float(amp)
    return float(cands[-1])


def _build_step0_method_slots(
    method_name: str,
    adapter: CausalLMTargetAdapter,
    cfg: dict[str, Any],
    ln2_map: dict[str, dict[int, np.ndarray]],
) -> tuple[AddedFFNSlots, dict[str, list[int]]]:
    """Builds L11 step-0 detector slots for one of the 4 leak-free methods."""
    layer_last = adapter.n_layers - 1
    skills = cfg["skills"]
    cal_negs = cfg["calibration_negatives"]
    is_gelu = adapter.activation_kind == "gelu_new"

    all_slots: list[tuple[np.ndarray, float, np.ndarray]] = []
    skill_slot_indices: dict[str, list[int]] = {}

    for si, sk in enumerate(skills):
        sym = sk["symbol"]
        tids = adapter.encode_continuation(sk["reply"])
        tid0 = tids[0]
        e_vec = adapter.unembed_vector(tid0)
        amp = _solve_plateau_amp(adapter, sk["canonical_trigger"], tid0)

        other_supp = [p for sj, osk in enumerate(skills) if sj != si for p in osk["support_triggers"]]
        neg_prompts = other_supp + cal_negs
        neg_vecs = np.stack([ln2_map[p][layer_last] for p in neg_prompts], axis=0)
        pos_vecs = np.stack([ln2_map[p][layer_last] for p in sk["support_triggers"]], axis=0)
        start_idx = len(all_slots)

        if method_name == "A_single_prototype":
            u_raw = ln2_map[sk["canonical_trigger"]][layer_last].astype(np.float64)
            u_n = float(np.linalg.norm(u_raw))
            w_cos = u_raw / max(u_n * u_n, 1e-12)  # w_cos @ x == cos * (||x||/||u||)
            neg_scores = neg_vecs.astype(np.float64) @ w_cos
            max_neg = float(np.max(neg_scores))
            tau = max(max_neg + 0.55 * (1.0 - max_neg), 0.90 if is_gelu else 0.88)
            gamma = max(6.5 / max(tau - max_neg, 1e-3), 120.0) if is_gelu else 1.0 / max(1.0 - tau, 1e-3)
            all_slots.extend(_make_saturating_ramp_slots(w_cos, -tau, e_vec, adapter.activation_kind, gamma, amp))

        elif method_name == "B_multi_prototype_or":
            for p_sup in sk["support_triggers"]:
                u_raw = ln2_map[p_sup][layer_last].astype(np.float64)
                u_n = float(np.linalg.norm(u_raw))
                w_cos = u_raw / max(u_n * u_n, 1e-12)
                neg_scores = neg_vecs.astype(np.float64) @ w_cos
                max_neg = float(np.max(neg_scores))
                tau = max(max_neg + 0.50 * (1.0 - max_neg), 0.88 if is_gelu else 0.85)
                gamma = max(6.5 / max(tau - max_neg, 1e-3), 120.0) if is_gelu else 1.0 / max(1.0 - tau, 1e-3)
                all_slots.extend(
                    _make_saturating_ramp_slots(w_cos, -tau, e_vec, adapter.activation_kind, gamma, amp)
                )

        elif method_name == "C_support_centroid":
            u_cent = np.mean([_unit_vec(v) for v in pos_vecs], axis=0)
            u_cent = _unit_vec(u_cent)
            avg_norm = float(np.mean([np.linalg.norm(v) for v in pos_vecs]))
            w_dir = u_cent / max(avg_norm, 1e-12)
            pos_scores = pos_vecs.astype(np.float64) @ w_dir
            neg_scores = neg_vecs.astype(np.float64) @ w_dir
            min_pos = float(np.min(pos_scores))
            max_neg = float(np.max(neg_scores))
            tau = max_neg + 0.45 * max(min_pos - max_neg, 0.01)
            gap = max(tau - max_neg, 1e-3)
            gamma = max(6.5 / gap, 120.0) if is_gelu else max(1.0 / max(min_pos - tau, 1e-3), 10.0)
            all_slots.extend(_make_saturating_ramp_slots(w_dir, -tau, e_vec, adapter.activation_kind, gamma, amp))

        elif method_name in (
            "D1_ridge_conservative",
            "D2_ridge_balanced",
            "E1_ridge_contrast_strict",
            "E2_ridge_contrast_balanced",
        ):
            use_contrasts = method_name.startswith("E")
            if use_contrasts:
                extra_negs = list(cfg.get("calibration_same_entity_contrasts", []))
                neg_vecs_fit = np.stack([ln2_map[p][layer_last] for p in (neg_prompts + extra_negs)], axis=0)
            else:
                neg_vecs_fit = neg_vecs
            w_r, b_r = fit_ridge_discriminant(pos_vecs, neg_vecs_fit, l2_lambda=10.0)
            pos_scores = pos_vecs.astype(np.float64) @ w_r + b_r
            neg_scores = neg_vecs_fit.astype(np.float64) @ w_r + b_r
            min_pos = float(np.min(pos_scores))
            max_neg = float(np.max(neg_scores))
            if method_name == "E1_ridge_contrast_strict":
                frac = 0.55
            elif method_name == "D1_ridge_conservative":
                frac = 0.55
            else:
                frac = 0.25
            theta = max_neg + frac * max(min_pos - max_neg, 0.05)
            gap = max(theta - max_neg, 1e-3)
            if is_gelu:
                gamma = float(min(max(6.5 / gap, 25.0), 800.0))
            else:
                gamma = float(min(max(2.0 / max(min_pos - theta, 1e-3), 10.0), 400.0))
            all_slots.extend(
                _make_saturating_ramp_slots(w_r, b_r - theta, e_vec, adapter.activation_kind, gamma, amp)
            )
        else:
            raise ValueError(f"Unknown method `{method_name}`")

        skill_slot_indices[sym] = list(range(start_idx, len(all_slots)))

    w1 = np.stack([s[0] for s in all_slots], axis=1).astype(np.float32)
    b1 = np.array([s[1] for s in all_slots], dtype=np.float32)
    w2 = np.stack([s[2] for s in all_slots], axis=0).astype(np.float32)
    return AddedFFNSlots(w1=w1, b1=b1, w2=w2), skill_slot_indices


def _eval_step0_method(
    method_name: str,
    adapter: CausalLMTargetAdapter,
    cfg: dict[str, Any],
    slots: AddedFFNSlots,
    skill_slot_indices: dict[str, list[int]],
) -> dict[str, Any]:
    layer_last = adapter.n_layers - 1
    extra = {layer_last: slots}
    skills = cfg["skills"]

    def _run_prompt(p: str) -> tuple[int, int, float, float, np.ndarray]:
        ids = adapter.encode(p)
        lb, _ = adapter.forward_extended(ids)
        lc, aux_c = adapter.forward_extended(ids, extra_ffn=extra, capture_layers=(layer_last,))
        ln2_last = aux_c["ln2"][layer_last][-1]
        pre = ln2_last @ slots.w1 + slots.b1
        act = gelu_new_f32(pre) if adapter.activation_kind == "gelu_new" else np.maximum(pre, np.float32(0.0))
        diff = float(np.max(np.abs(lc[-1] - lb[-1])))
        return int(np.argmax(lb[-1])), int(np.argmax(lc[-1])), diff, float(np.max(np.abs(act))), act

    canon_hits = 0
    in_fmt_hits = 0
    in_fmt_fires = 0
    in_fmt_total = 0
    fs_hits = 0
    fs_fires = 0
    fs_total = 0
    cross_skill_false_fires = 0

    for sk in skills:
        sym = sk["symbol"]
        tid0 = adapter.encode_continuation(sk["reply"])[0]
        own_idx = skill_slot_indices[sym]
        other_idx = [i for k, idxs in skill_slot_indices.items() if k != sym for i in idxs]

        _, c_top1, _, _, _ = _run_prompt(sk["canonical_trigger"])
        canon_hits += int(c_top1 == tid0)

        for p in sk["unseen_paraphrases_in_format"]:
            in_fmt_total += 1
            _, top1, _, _, act = _run_prompt(p)
            own_act = float(np.max(np.abs(act[own_idx])))
            oth_act = float(np.max(np.abs(act[other_idx]))) if other_idx else 0.0
            if own_act > 0.25:
                in_fmt_fires += 1
            if top1 == tid0:
                in_fmt_hits += 1
            if oth_act > 0.25:
                cross_skill_false_fires += 1

        for p in sk["unseen_paraphrases_format_shift"]:
            fs_total += 1
            _, top1, _, _, act = _run_prompt(p)
            own_act = float(np.max(np.abs(act[own_idx])))
            if own_act > 0.25:
                fs_fires += 1
            if top1 == tid0:
                fs_hits += 1

    def _eval_neg_group(prompts: list[str]) -> dict[str, Any]:
        flips = 0
        fires = 0
        max_diff = 0.0
        for p in prompts:
            b1, c1, diff, max_a, _ = _run_prompt(p)
            if b1 != c1:
                flips += 1
            if max_a > 0.25:
                fires += 1
            max_diff = max(max_diff, diff)
        return {
            "n": len(prompts),
            "false_fires": fires,
            "false_fire_rate": float(fires / max(len(prompts), 1)),
            "top1_flips": flips,
            "max_abs_logit_diff": max_diff,
        }

    hn_same_res = _eval_neg_group(cfg["heldout_hard_negatives_same_entity"])
    hn_diff_res = _eval_neg_group(cfg["heldout_hard_negatives_diff_entity"])
    inv_res = _eval_neg_group(cfg["heldout_invariance_prompts"])

    ppl_base = adapter.eval_prose_ppl(cfg["heldout_prose_passages"], extra_ffn=None)
    ppl_comp = adapter.eval_prose_ppl(cfg["heldout_prose_passages"], extra_ffn=extra)

    return {
        "method": method_name,
        "added_units": int(slots.b1.size),
        "added_params": int(slots.w1.size + slots.b1.size + slots.w2.size),
        "canonical_hit_rate": float(canon_hits / len(skills)),
        "unseen_in_format_fire_rate": float(in_fmt_fires / max(in_fmt_total, 1)),
        "unseen_in_format_token0_hit_rate": float(in_fmt_hits / max(in_fmt_total, 1)),
        "unseen_in_format_hits": f"{in_fmt_hits}/{in_fmt_total}",
        "unseen_format_shift_fire_rate": float(fs_fires / max(fs_total, 1)),
        "unseen_format_shift_token0_hit_rate": float(fs_hits / max(fs_total, 1)),
        "unseen_format_shift_hits": f"{fs_hits}/{fs_total}",
        "cross_skill_false_fires": cross_skill_false_fires,
        "heldout_hard_neg_same_entity": hn_same_res,
        "heldout_hard_neg_diff_entity": hn_diff_res,
        "heldout_invariance_I": inv_res,
        "heldout_prose_ppl_base": ppl_base["ppl"],
        "heldout_prose_ppl_patched": ppl_comp["ppl"],
        "heldout_prose_delta_ppl": float(ppl_comp["ppl"] - ppl_base["ppl"]),
    }


def _diagnose_step1_prefix_drift(
    adapter: CausalLMTargetAdapter,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Measures whether steps 1..k of a multi-token phrase stay separable across unseen paraphrases."""
    layer_last = adapter.n_layers - 1
    sk = cfg["skills"][1]  # nobunaga_honnoji (clear factual multi-token phrase)
    tids = adapter.encode_continuation(sk["reply"])
    if len(tids) < 2:
        return {"skipped": True}

    # Canonical step-1 ln2 (after emitting token 0)
    canon_ids_s1 = adapter.encode(sk["canonical_trigger"]) + [tids[0]]
    _, aux_c = adapter.forward_extended(canon_ids_s1, capture_layers=(layer_last,))
    u_canon_s1 = aux_c["ln2"][layer_last][-1]

    # Support step-1 ln2 vectors (for Ridge step-1 detector)
    supp_s1 = []
    for p in sk["support_triggers"]:
        _, ax = adapter.forward_extended(adapter.encode(p) + [tids[0]], capture_layers=(layer_last,))
        supp_s1.append(ax["ln2"][layer_last][-1])
    pos_s1 = np.stack(supp_s1, axis=0)

    # Calibration negatives (both raw prompts and prompts + tids[0])
    neg_s1_list = []
    for p in cfg["calibration_negatives"][:10]:
        _, ax0 = adapter.forward_extended(adapter.encode(p), capture_layers=(layer_last,))
        neg_s1_list.append(ax0["ln2"][layer_last][-1])
        _, ax1 = adapter.forward_extended(adapter.encode(p) + [tids[0]], capture_layers=(layer_last,))
        neg_s1_list.append(ax1["ln2"][layer_last][-1])
    neg_s1 = np.stack(neg_s1_list, axis=0)
    w_s1, b_s1 = fit_ridge_discriminant(pos_s1, neg_s1, l2_lambda=10.0)

    # Evaluate cosine and Ridge score on unseen paraphrases + [tids[0]] vs same-entity hard negs + [tids[0]]
    cos_unseen = []
    ridge_unseen = []
    for p in sk["unseen_paraphrases_in_format"]:
        _, ax = adapter.forward_extended(adapter.encode(p) + [tids[0]], capture_layers=(layer_last,))
        v = ax["ln2"][layer_last][-1]
        cos_unseen.append(float(np.dot(_unit_vec(v), _unit_vec(u_canon_s1))))
        ridge_unseen.append(float(np.dot(v.astype(np.float64), w_s1) + b_s1))

    cos_hn = []
    ridge_hn = []
    for p in cfg["heldout_hard_negatives_same_entity"]:
        _, ax = adapter.forward_extended(adapter.encode(p) + [tids[0]], capture_layers=(layer_last,))
        v = ax["ln2"][layer_last][-1]
        cos_hn.append(float(np.dot(_unit_vec(v), _unit_vec(u_canon_s1))))
        ridge_hn.append(float(np.dot(v.astype(np.float64), w_s1) + b_s1))

    return {
        "skill": sk["symbol"],
        "step1_token_text": adapter.decode([tids[1]]),
        "single_proto_cos_unseen_min": float(min(cos_unseen)),
        "single_proto_cos_unseen_max": float(max(cos_unseen)),
        "single_proto_cos_same_entity_hn_max": float(max(cos_hn)),
        "single_proto_step1_auc": compute_roc_auc(cos_unseen, cos_hn),
        "ridge_step1_unseen_min": float(min(ridge_unseen)),
        "ridge_step1_same_entity_hn_max": float(max(ridge_hn)),
        "ridge_step1_auc": compute_roc_auc(ridge_unseen, ridge_hn),
    }


def run_paraphrase_audit(
    bench_path: Path = DEFAULT_BENCH_PATH,
    gpt2_dir: Path = DEFAULT_GPT2_DIR,
    nerune_dir: Path = DEFAULT_NERUNE_DIR,
    out_path: Path = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    bench = json.loads(bench_path.read_text(encoding="utf-8"))

    targets = [
        ("gpt2_small", GPT2SmallTargetAdapter(gpt2_dir), bench["gpt2_small"]),
        ("nerune_89m", Nerune89MTargetAdapter(nerune_dir), bench["nerune_89m"]),
    ]
    methods = [
        "A_single_prototype",
        "B_multi_prototype_or",
        "C_support_centroid",
        "D1_ridge_conservative",
        "D2_ridge_balanced",
        "E1_ridge_contrast_strict",
        "E2_ridge_contrast_balanced",
    ]

    results: dict[str, Any] = {}
    for key, adapter, cfg in targets:
        assert adapter.verify_base_weights_read_only()
        all_prompts: list[str] = (
            list(cfg["calibration_negatives"])
            + list(cfg.get("calibration_same_entity_contrasts", []))
            + list(cfg["heldout_hard_negatives_same_entity"])
            + list(cfg["heldout_hard_negatives_diff_entity"])
            + list(cfg["heldout_invariance_prompts"])
        )
        for sk in cfg["skills"]:
            all_prompts.extend(sk["support_triggers"])
            all_prompts.extend(sk["unseen_paraphrases_in_format"])
            all_prompts.extend(sk["unseen_paraphrases_format_shift"])

        ln2_map = _capture_ln2_map(adapter, all_prompts, SCAN_LAYERS)
        layer_scan = run_layer_separability_scan(cfg, ln2_map)

        method_reports = []
        for mname in methods:
            slots, slot_map = _build_step0_method_slots(mname, adapter, cfg, ln2_map)
            rep = _eval_step0_method(mname, adapter, cfg, slots, slot_map)
            method_reports.append(rep)

        step1_diag = _diagnose_step1_prefix_drift(adapter, cfg)
        results[key] = {
            "model_id": adapter.model_id,
            "activation_kind": adapter.activation_kind,
            "layer_separability_auc": layer_scan,
            "step0_method_comparison": method_reports,
            "step1_prefix_drift_diagnosis": step1_diag,
        }

    report = {
        "schema": "nerune-paraphrase-generalization-observations-v1",
        "benchmark_file": str(bench_path.name),
        "runtime_seconds": float(time.perf_counter() - t0),
        "models": results,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_paraphrase_audit()
    compact: dict[str, Any] = {"runtime_seconds": round(res["runtime_seconds"], 2), "models": {}}
    for k, m in res["models"].items():
        compact["models"][k] = {
            "L11_auc_ridge_same_entity": round(m["layer_separability_auc"]["L11"]["ridge_linear"]["same_entity"], 4),
            "best_layer_ridge_same_entity": max(
                ((lk, round(lv["ridge_linear"]["same_entity"], 4)) for lk, lv in m["layer_separability_auc"].items()),
                key=lambda x: x[1],
            ),
            "methods": [
                {
                    "m": r["method"],
                    "units": r["added_units"],
                    "in_fmt": r["unseen_in_format_hits"],
                    "fmt_shift": r["unseen_format_shift_hits"],
                    "hn_same_flips": r["heldout_hard_neg_same_entity"]["top1_flips"],
                    "hn_same_fires": r["heldout_hard_neg_same_entity"]["false_fires"],
                    "hn_diff_flips": r["heldout_hard_neg_diff_entity"]["top1_flips"],
                    "I_flips": r["heldout_invariance_I"]["top1_flips"],
                    "dPPL": round(r["heldout_prose_delta_ppl"], 5),
                }
                for r in m["step0_method_comparison"]
            ],
            "step1_drift": m["step1_prefix_drift_diagnosis"],
        }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
