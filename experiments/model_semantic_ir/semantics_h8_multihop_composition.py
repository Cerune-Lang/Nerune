"""Model Semantics Discovery — Hypothesis H8: Multi-Hop Reasoning Composition g(f(x))
on Read-Only Pretrained GPT-2 Small and Qwen2.5-0.5B.

Part 1 — Parametric Latent 2-Hop Composition (City -> [implicit Country] -> Language / Currency):
  Tests whether pretrained models genuinely compute an intermediate latent Country bridge z = f(x)
  before applying Hop-2 g(z), rather than relying purely on a 1-hop shortcut:
    1A. Cross-Prompt Latent Bridge Alignment:
        Compares centered residuals at `t_city` in 2-hop prompts (zero mention of Country) against
        neutral entity-only prompts `"The country of {Country}"` (zero mention of City or Language),
        measuring nearest-country retrieval accuracy across all layers l = 0..L-1.
    1B. Cross-Prompt Neutral-Country -> 2-Hop Causal Bridge Patching (Acid Test for g(f(x))):
        Patches `h("The country of {Country_B}")[l, t_country]` directly into
        `h("People in the country whose capital is {City_A} speak")[l, t_city]` across layers,
        comparing with 2-hop->2-hop `t_city` patching, `t_END` patching, and random controls.
        Also repeats on non-morphological Currency 2-hop (`Tokyo -> [Japan] -> yen`, etc.).
    1C. Held-Out Unseen-Country Low-Rank Bridge Subspace Transfer:
        Fits a Country-bridge subspace strictly on 6 training countries from neutral prompts and
        evaluates low-rank causal patching (r = 1, 2, 4, 8 vs random) on 4 strictly unseen countries.

Part 2 — Zero-Shortcut In-Context Compositional Depth Boundary (1-Hop vs Latent 2-Hop vs 1-Token CoT):
  Tests single-token symbolic pointer chasing (`X -> M -> Y`, 16 balanced chains with Hop-1 order
  swapped 50/50 so positional shortcuts score strictly 50%):
    - Condition 1: Hop-1 alone (`X -> M`)
    - Condition 2: Hop-2 alone (`M -> Y`)
    - Condition 3: Latent single-forward 2-Hop (`X -> [M] -> Y`, no scratchpad token)
    - Condition 4: Explicit 1-Token Bridge CoT (`Query X -> [pred M] -> Y`, autoregressive 2-step)
  Exposes the exact compositional depth failure boundary of small pretrained Transformers and
  measures recovery via an explicit 1-token intermediate bridge.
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

from arch_adapters_ext import (  # noqa: E402
    LlamaSwiGLUAdapter,
    apply_rope_f32,
    rms_norm_f32,
    silu_f32,
)
from gpt2_third_party_audit import (  # noqa: E402
    DEFAULT_GPT2_DIR,
    GPT2SmallNumPy,
    gelu_new_f32,
    layer_norm_f32,
)
from semantics_h6b_qwen_multisite_ioi import (  # noqa: E402
    _capture_qwen_full,
    _continue_qwen_multisite,
)

DEFAULT_OUT_PATH = THIS_DIR / "observations_semantics_h8_multihop.json"

# 10 City -> Country -> Language triples (first 6 = train for 1C, last 4 = strictly unseen test!)
LANG_TRIPLES: list[tuple[str, str, str]] = [
    ("Rome", "Italy", "Italian"),
    ("Paris", "France", "French"),
    ("Tokyo", "Japan", "Japanese"),
    ("Berlin", "Germany", "German"),
    ("Madrid", "Spain", "Spanish"),
    ("Moscow", "Russia", "Russian"),
    ("Beijing", "China", "Chinese"),
    ("Seoul", "Korea", "Korean"),
    ("Athens", "Greece", "Greek"),
    ("Lisbon", "Portugal", "Portuguese"),
]

# 6 City -> Country -> Currency triples (zero morphological overlap between Country & Currency!)
CURR_TRIPLES: list[tuple[str, str, str]] = [
    ("Tokyo", "Japan", "yen"),
    ("London", "Britain", "pound"),
    ("Paris", "France", "euro"),
    ("Washington", "America", "dollar"),
    ("Beijing", "China", "yuan"),
    ("Seoul", "Korea", "won"),
]

TPL_2HOP_LANG = "People in the country whose capital is {city} speak"
TPL_2HOP_CURR = "The currency of the country whose capital is {city} is the"
TPL_NEUTRAL_COUNTRY = "The country of {country}"


# ---------------------------------------------------------------------------
# Exact Multi-Position Causal KV-Cache Continuation for GPT-2 Small
# ---------------------------------------------------------------------------


def _capture_gpt2_full(model: GPT2SmallNumPy, token_ids: list[int]) -> dict[str, Any]:
    t_len = len(token_ids)
    pos = np.arange(t_len, dtype=np.int64)
    h = (model.wte[np.asarray(token_ids, dtype=np.int64)] + model.wpe[pos]).astype(np.float32)
    inv_sqrt = np.float32(1.0 / math.sqrt(float(model.d_head)))
    mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)

    h_after: list[np.ndarray] = []
    k_all_layers: list[np.ndarray] = []
    v_all_layers: list[np.ndarray] = []
    for lay in model.layers:
        ln1 = layer_norm_f32(h, lay.ln1_w, lay.ln1_b, model.eps)
        qkv = ln1 @ lay.c_attn_w + lay.c_attn_b
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(t_len, model.n_heads, model.d_head).transpose(1, 0, 2)
        k = k.reshape(t_len, model.n_heads, model.d_head).transpose(1, 0, 2)
        v = v.reshape(t_len, model.n_heads, model.d_head).transpose(1, 0, 2)
        k_all_layers.append(k.copy())
        v_all_layers.append(v.copy())
        sc = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt + mask[None, :, :]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ctx = np.matmul(pr, v).transpose(1, 0, 2).reshape(t_len, model.d_model)
        h = h + (ctx @ lay.c_proj_w + lay.c_proj_b)
        ln2 = layer_norm_f32(h, lay.ln2_w, lay.ln2_b, model.eps)
        h = h + (gelu_new_f32(ln2 @ lay.mlp_fc_w + lay.mlp_fc_b) @ lay.mlp_proj_w + lay.mlp_proj_b)
        h_after.append(h.copy())

    hf_last = layer_norm_f32(h[-1:], model.ln_f_w, model.ln_f_b, model.eps)[0]
    logits = (hf_last @ model.wte.T).astype(np.float32)
    return {
        "t_len": t_len,
        "h_after": h_after,
        "k_all": k_all_layers,
        "v_all": v_all_layers,
        "logits": logits,
    }


def _continue_gpt2_single_site(
    model: GPT2SmallNumPy,
    base_cap: dict[str, Any],
    li: int,
    pos: int,
    new_vec: np.ndarray,
) -> np.ndarray:
    """Exact suffix continuation from `(layer=li, pos)` replacing `h_after[li][pos]` with `new_vec`."""
    t_len = int(base_cap["t_len"])
    suf_len = t_len - pos
    h_suf = base_cap["h_after"][li][pos:].astype(np.float32).copy()
    h_suf[0] = new_vec.astype(np.float32)

    inv_sqrt = np.float32(1.0 / math.sqrt(float(model.d_head)))
    row_abs = np.arange(pos, t_len)[:, None]
    col_abs = np.arange(0, t_len)[None, :]
    suf_mask = np.where(col_abs <= row_abs, np.float32(0.0), np.float32(-1e9))

    for k_idx in range(li + 1, model.n_layers):
        lay = model.layers[k_idx]
        ln1 = layer_norm_f32(h_suf, lay.ln1_w, lay.ln1_b, model.eps)
        qkv = ln1 @ lay.c_attn_w + lay.c_attn_b
        q_s, k_s, v_s = np.split(qkv, 3, axis=-1)
        q_s = q_s.reshape(suf_len, model.n_heads, model.d_head).transpose(1, 0, 2)
        k_s = k_s.reshape(suf_len, model.n_heads, model.d_head).transpose(1, 0, 2)
        v_s = v_s.reshape(suf_len, model.n_heads, model.d_head).transpose(1, 0, 2)
        k_all = np.concatenate([base_cap["k_all"][k_idx][:, :pos, :], k_s], axis=1)
        v_all = np.concatenate([base_cap["v_all"][k_idx][:, :pos, :], v_s], axis=1)
        sc = np.matmul(q_s, np.swapaxes(k_all, -1, -2)) * inv_sqrt + suf_mask[None, :, :]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ctx = np.matmul(pr, v_all).transpose(1, 0, 2).reshape(suf_len, model.d_model)
        h_suf = h_suf + (ctx @ lay.c_proj_w + lay.c_proj_b)
        ln2 = layer_norm_f32(h_suf, lay.ln2_w, lay.ln2_b, model.eps)
        h_suf = h_suf + (gelu_new_f32(ln2 @ lay.mlp_fc_w + lay.mlp_fc_b) @ lay.mlp_proj_w + lay.mlp_proj_b)

    hf_last = layer_norm_f32(h_suf[-1:], model.ln_f_w, model.ln_f_b, model.eps)[0]
    return (hf_last @ model.wte.T).astype(np.float32)


def _continue_qwen_single_site(
    model: LlamaSwiGLUAdapter,
    base_cap: dict[str, Any],
    li: int,
    pos: int,
    new_vec: np.ndarray,
) -> np.ndarray:
    fake_src = {"h_after": {li: base_cap["h_after"][li].copy()}}
    fake_src["h_after"][li][pos] = new_vec.astype(np.float32)
    return _continue_qwen_multisite(model, base_cap, fake_src, {li: [(pos, None)]})


def _find_last_subseq_pos(ids: list[int], sub: list[int]) -> int:
    """Returns the last token index of the subsequence `sub` inside `ids`."""
    m = len(sub)
    for i in range(len(ids) - m, -1, -1):
        if ids[i : i + m] == sub:
            return i + m - 1
    raise ValueError(f"Subsequence {sub} not found in {ids}")


def _centered_nearest_retrieval_acc(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Top-1 cosine retrieval accuracy and mean diagonal cosine after mean-centering."""
    ac = a - np.mean(a, axis=0, keepdims=True)
    bc = b - np.mean(b, axis=0, keepdims=True)
    ac = ac / np.maximum(np.linalg.norm(ac, axis=1, keepdims=True), 1e-12)
    bc = bc / np.maximum(np.linalg.norm(bc, axis=1, keepdims=True), 1e-12)
    sim = ac @ bc.T  # [N, N]
    hits = int(np.sum(np.argmax(sim, axis=1) == np.arange(sim.shape[0])))
    return float(hits / max(sim.shape[0], 1)), float(np.mean(np.diag(sim)))


# ---------------------------------------------------------------------------
# Generic Part 1 (Parametric Latent 2-Hop Bridge Audit) + Part 2 (In-Context Depth)
# ---------------------------------------------------------------------------


def _run_model_h8(
    *,
    model_key: str,
    model_id: str,
    n_layers: int,
    d_model: int,
    encode_fn: Any,
    decode_fn: Any,
    capture_fn: Any,
    continue_site_fn: Any,
    forward_last_fn: Any,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # -----------------------------------------------------------------------
    # Part 1: Parametric Latent 2-Hop (Language + Currency)
    # -----------------------------------------------------------------------
    def _build_records(triples: list[tuple[str, str, str]], tpl_2hop: str) -> list[dict[str, Any]]:
        recs = []
        for city, country, ans in triples:
            p2 = tpl_2hop.format(city=city)
            pn = TPL_NEUTRAL_COUNTRY.format(country=country)
            ids2 = encode_fn(p2)
            idsn = encode_fn(pn)
            city_toks = encode_fn(" " + city)
            ctry_toks = encode_fn(" " + country)
            ans_tid = int(encode_fn(" " + ans)[0])
            pos_city = _find_last_subseq_pos(ids2, city_toks)
            pos_ctry = _find_last_subseq_pos(idsn, ctry_toks)
            cap2 = capture_fn(ids2)
            capn = capture_fn(idsn)
            recs.append(
                {
                    "city": city,
                    "country": country,
                    "ans": ans,
                    "ans_tid": ans_tid,
                    "pos_city": pos_city,
                    "pos_end": len(ids2) - 1,
                    "pos_ctry": pos_ctry,
                    "cap2": cap2,
                    "capn": capn,
                    "base_top1_hit": int(int(np.argmax(cap2["logits"])) == ans_tid),
                }
            )
        return recs

    lang_recs = _build_records(LANG_TRIPLES, TPL_2HOP_LANG)
    curr_recs = _build_records(CURR_TRIPLES, TPL_2HOP_CURR)

    # Parity check on multi-position suffix continuation
    r0 = lang_recs[0]
    mid_l = n_layers // 2
    p_city_diff = float(
        np.max(np.abs(continue_site_fn(r0["cap2"], mid_l, r0["pos_city"], r0["cap2"]["h_after"][mid_l][r0["pos_city"]]) - r0["cap2"]["logits"]))
    )
    p_end_diff = float(
        np.max(np.abs(continue_site_fn(r0["cap2"], mid_l, r0["pos_end"], r0["cap2"]["h_after"][mid_l][r0["pos_end"]]) - r0["cap2"]["logits"]))
    )

    def _base_pair_acc(recs: list[dict[str, Any]]) -> dict[str, float]:
        n = len(recs)
        top1 = sum(r["base_top1_hit"] for r in recs) / max(n, 1)
        pair_ok, pair_tot = 0, 0
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                lv = recs[i]["cap2"]["logits"]
                pair_tot += 1
                if lv[recs[i]["ans_tid"]] > lv[recs[j]["ans_tid"]]:
                    pair_ok += 1
        return {"top1_acc": float(top1), "all_pairs_acc": float(pair_ok / max(pair_tot, 1))}

    # Layer scan indices (6 evenly-spaced + late layers on GPT-2 [12]; 9 layers on Qwen2.5 [24])
    scan_layers = list(range(n_layers)) if n_layers <= 14 else [0, 3, 6, 9, 12, 15, 18, 21, 23]

    # 1A: Cross-Prompt Latent Bridge Alignment (2-hop t_city vs Neutral "The country of {Country}")
    # Also compute exact all-layers alignment (fast: pure matrix cosine!)
    alignment_lang = []
    for li in range(n_layers):
        mat_2hop = np.stack([r["cap2"]["h_after"][li][r["pos_city"]].astype(np.float64) for r in lang_recs], axis=0)
        mat_ctry = np.stack([r["capn"]["h_after"][li][r["pos_ctry"]].astype(np.float64) for r in lang_recs], axis=0)
        acc, diag_cos = _centered_nearest_retrieval_acc(mat_2hop, mat_ctry)
        alignment_lang.append({"layer": li, "nearest_country_top1": acc, "mean_centered_cos": diag_cos})

    # 1B: Cross-Prompt Causal Bridge Patching across scan_layers (Language: 6x5=30 swaps on first 6 cities
    # for fast full-layer scan + ALL 10x9=90 swaps at peak layer; Currency: all 6x5=30 swaps across scan_layers!)
    def _eval_bridge_patch_at_layer(
        recs: list[dict[str, Any]],
        li: int,
        mode: str,
        subset_n: int | None = None,
    ) -> dict[str, float]:
        use = recs[:subset_n] if subset_n is not None else recs
        n = len(use)
        tot, pair_flip, top1_hit = 0, 0, 0
        margin_sum = 0.0
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                bi, sj = use[i], use[j]
                if mode == "neutral_country_to_2hop_city":
                    pos = bi["pos_city"]
                    vec = sj["capn"]["h_after"][li][sj["pos_ctry"]]
                elif mode == "2hop_city_to_2hop_city":
                    pos = bi["pos_city"]
                    vec = sj["cap2"]["h_after"][li][sj["pos_city"]]
                elif mode == "2hop_end_to_2hop_end":
                    pos = bi["pos_end"]
                    vec = sj["cap2"]["h_after"][li][sj["pos_end"]]
                else:
                    raise ValueError(mode)
                lv = continue_site_fn(bi["cap2"], li, pos, vec).astype(np.float64)
                tot += 1
                if lv[sj["ans_tid"]] > lv[bi["ans_tid"]]:
                    pair_flip += 1
                if int(np.argmax(lv)) == sj["ans_tid"]:
                    top1_hit += 1
                margin_sum += float(lv[sj["ans_tid"]] - lv[bi["ans_tid"]])
        return {
            "iia_pair": float(pair_flip / max(tot, 1)),
            "iia_top1": float(top1_hit / max(tot, 1)),
            "mean_cf_minus_orig_logit": float(margin_sum / max(tot, 1)),
        }

    lang_layer_scan = []
    scan_n = 5 if n_layers > 14 else 6
    for li in scan_layers:
        lang_layer_scan.append(
            {
                "layer": li,
                "neutral_country_to_2hop_city": _eval_bridge_patch_at_layer(lang_recs, li, "neutral_country_to_2hop_city", subset_n=scan_n),
                "2hop_city_to_2hop_city": _eval_bridge_patch_at_layer(lang_recs, li, "2hop_city_to_2hop_city", subset_n=scan_n),
                "2hop_end_to_2hop_end": _eval_bridge_patch_at_layer(lang_recs, li, "2hop_end_to_2hop_end", subset_n=scan_n),
            }
        )

    best_lang_bridge_row = max(
        lang_layer_scan,
        key=lambda row: (
            row["neutral_country_to_2hop_city"]["iia_pair"],
            row["neutral_country_to_2hop_city"]["iia_top1"],
            row["neutral_country_to_2hop_city"]["mean_cf_minus_orig_logit"],
        ),
    )
    best_bridge_layer = int(best_lang_bridge_row["layer"])
    # Evaluate ALL 90 ordered pairs at best_bridge_layer
    lang_best_all90 = _eval_bridge_patch_at_layer(lang_recs, best_bridge_layer, "neutral_country_to_2hop_city", subset_n=10)

    # Currency 2-hop (non-morphological!) across scan_layers (all 6x5=30 swaps for neutral bridge + END)
    curr_layer_scan = []
    for li in scan_layers:
        curr_layer_scan.append(
            {
                "layer": li,
                "neutral_country_to_2hop_city": _eval_bridge_patch_at_layer(curr_recs, li, "neutral_country_to_2hop_city"),
                "2hop_end_to_2hop_end": _eval_bridge_patch_at_layer(curr_recs, li, "2hop_end_to_2hop_end"),
            }
        )
    best_curr_row = max(
        curr_layer_scan,
        key=lambda row: (
            row["neutral_country_to_2hop_city"]["iia_pair"],
            row["neutral_country_to_2hop_city"]["iia_top1"],
            row["neutral_country_to_2hop_city"]["mean_cf_minus_orig_logit"],
        ),
    )

    # 1C: Held-Out Unseen-Country Low-Rank Bridge Subspace Transfer (fit on train 6 neutral countries,
    # evaluate on 4 strictly unseen countries [Beijing, Seoul, Athens, Lisbon] -> 12 swaps)
    train_ctry_vecs = np.stack(
        [r["capn"]["h_after"][best_bridge_layer][r["pos_ctry"]].astype(np.float64) for r in lang_recs[:6]],
        axis=0,
    )
    centered_tr = train_ctry_vecs - np.mean(train_ctry_vecs, axis=0, keepdims=True)
    _, _, vt_ctry = np.linalg.svd(centered_tr, full_matrices=False)
    bridge_basis = vt_ctry[:5].T  # max rank = 5 from 6 centered training countries

    rng = np.random.default_rng(2026)
    rand_q, _ = np.linalg.qr(rng.normal(size=(d_model, 5)))
    unseen_recs = lang_recs[6:]  # 4 strictly unseen countries -> 12 swaps

    def _eval_unseen_subspace(basis: np.ndarray, rank_r: int) -> dict[str, float]:
        u = basis[:, : min(rank_r, basis.shape[1])]
        proj = u @ u.T
        tot, pair_flip, top1_hit = 0, 0, 0
        for i in range(len(unseen_recs)):
            for j in range(len(unseen_recs)):
                if i == j:
                    continue
                bi, sj = unseen_recs[i], unseen_recs[j]
                hb = bi["cap2"]["h_after"][best_bridge_layer][bi["pos_city"]].astype(np.float64)
                hs = sj["capn"]["h_after"][best_bridge_layer][sj["pos_ctry"]].astype(np.float64)
                hp = hb + proj @ (hs - hb)
                lv = continue_site_fn(bi["cap2"], best_bridge_layer, bi["pos_city"], hp).astype(np.float64)
                tot += 1
                if lv[sj["ans_tid"]] > lv[bi["ans_tid"]]:
                    pair_flip += 1
                if int(np.argmax(lv)) == sj["ans_tid"]:
                    top1_hit += 1
        return {"iia_pair": float(pair_flip / max(tot, 1)), "iia_top1": float(top1_hit / max(tot, 1))}

    unseen_country_subspace_sweep = []
    for r in (1, 2, 3, 5):
        unseen_country_subspace_sweep.append(
            {
                "rank_r": r,
                "country_bridge_svd": _eval_unseen_subspace(bridge_basis, r),
                "random": _eval_unseen_subspace(rand_q, r),
            }
        )
    unseen_full_bridge = _eval_bridge_patch_at_layer(unseen_recs, best_bridge_layer, "neutral_country_to_2hop_city")

    # -----------------------------------------------------------------------
    # Part 2: Zero-Shortcut In-Context Compositional Depth Boundary
    # (Single-token words on BOTH GPT-2 and Qwen2.5, 16 balanced chains!)
    # -----------------------------------------------------------------------
    demo_hop1 = "cat -> north, dog -> south. Query cat -> north.\nbird -> east, fish -> west. Query fish -> west.\n"
    demo_hop2 = "north -> red, south -> blue. Query north -> red.\neast -> gold, west -> silver. Query west -> silver.\n"
    demo_lat2 = (
        "cat -> north, dog -> south. north -> red, south -> blue. Query cat -> red.\n"
        "bird -> east, fish -> west. east -> gold, west -> silver. Query fish -> silver.\n"
    )
    demo_cot = (
        "cat -> north, dog -> south. north -> red, south -> blue. Query cat -> north -> red.\n"
        "bird -> east, fish -> west. east -> gold, west -> silver. Query fish -> west -> silver.\n"
    )

    ic_chains = [
        ("lion", "wolf", "sun", "moon", "green", "yellow"),
        ("bear", "deer", "fire", "ice", "black", "white"),
        ("king", "queen", "rock", "tree", "blue", "red"),
        ("ship", "train", "star", "cloud", "pink", "brown"),
    ]
    ic_stats = {
        "hop1_alone": {"top1": 0, "pair": 0, "tot": 0},
        "hop2_alone": {"top1": 0, "pair": 0, "tot": 0},
        "latent_2hop": {"top1": 0, "pair": 0, "tot": 0},
        "cot_step1_x_to_m": {"top1": 0, "pair": 0, "tot": 0},
        "cot_step2_given_pred_m": {"top1": 0, "pair": 0, "tot": 0},
        "cot_end_to_end_exact": {"exact": 0, "tot": 0},
    }

    def _score(key: str, prompt: str, tgt: str, alt: str) -> str:
        lv = forward_last_fn(encode_fn(prompt))
        tt, ta = int(encode_fn(" " + tgt)[0]), int(encode_fn(" " + alt)[0])
        pred_id = int(np.argmax(lv))
        ic_stats[key]["tot"] += 1
        ic_stats[key]["top1"] += int(pred_id == tt)
        ic_stats[key]["pair"] += int(lv[tt] > lv[ta])
        return decode_fn([pred_id]).strip()

    for x1, x2, m1, m2, y1, y2 in ic_chains:
        # Verify single-token words on this model
        for w in (x1, x2, m1, m2, y1, y2):
            assert len(encode_fn(" " + w)) == 1, f"{model_key}: word ' {w}' is not single-token"
        for (r1, r2, a1, a2) in [(m1, m2, y1, y2), (m2, m1, y2, y1)]:
            for qx, exp_m, alt_m, exp_y, alt_y in [
                (x1, r1, r2, a1, a2),
                (x2, r2, r1, a2, a1),
            ]:
                _score("hop1_alone", demo_hop1 + f"{x1} -> {r1}, {x2} -> {r2}. Query {qx} ->", exp_m, alt_m)
                _score("hop2_alone", demo_hop2 + f"{m1} -> {y1}, {m2} -> {y2}. Query {exp_m} ->", exp_y, alt_y)
                _score(
                    "latent_2hop",
                    demo_lat2 + f"{x1} -> {r1}, {x2} -> {r2}. {m1} -> {y1}, {m2} -> {y2}. Query {qx} ->",
                    exp_y,
                    alt_y,
                )
                # Autoregressive 1-token CoT: model predicts intermediate token `pred_m`, then feeds it to Step 2!
                cot_pref = demo_cot + f"{x1} -> {r1}, {x2} -> {r2}. {m1} -> {y1}, {m2} -> {y2}. Query {qx} ->"
                pred_m = _score("cot_step1_x_to_m", cot_pref, exp_m, alt_m)
                pred_y = _score("cot_step2_given_pred_m", cot_pref + f" {pred_m} ->", exp_y, alt_y)
                ic_stats["cot_end_to_end_exact"]["tot"] += 1
                if pred_m == exp_m and pred_y == exp_y:
                    ic_stats["cot_end_to_end_exact"]["exact"] += 1

    part2_summary = {
        k: (
            {"exact_acc": float(v["exact"] / max(v["tot"], 1)), "n": v["tot"]}
            if "exact" in v
            else {
                "top1_acc": float(v["top1"] / max(v["tot"], 1)),
                "pair_acc": float(v["pair"] / max(v["tot"], 1)),
                "n": v["tot"],
            }
        )
        for k, v in ic_stats.items()
    }

    return {
        "model_id": model_id,
        "runtime_seconds": float(time.perf_counter() - t0),
        "suffix_parity_city_max_diff": p_city_diff,
        "suffix_parity_end_max_diff": p_end_diff,
        "part1_parametric_2hop": {
            "lang_base_acc": _base_pair_acc(lang_recs),
            "curr_base_acc": _base_pair_acc(curr_recs),
            "lang_latent_bridge_alignment_by_layer": alignment_lang,
            "lang_causal_layer_scan": lang_layer_scan,
            "lang_best_bridge_layer": best_bridge_layer,
            "lang_best_bridge_all90_pairs": lang_best_all90,
            "curr_causal_layer_scan": curr_layer_scan,
            "curr_best_bridge_layer": int(best_curr_row["layer"]),
            "curr_best_bridge_metrics": best_curr_row["neutral_country_to_2hop_city"],
            "unseen4_countries_subspace_sweep": unseen_country_subspace_sweep,
            "unseen4_countries_full_bridge": unseen_full_bridge,
        },
        "part2_in_context_depth_boundary": part2_summary,
    }


def run_all(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    gpt2 = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
    g_res = _run_model_h8(
        model_key="gpt2_small",
        model_id="openai-community/gpt2",
        n_layers=gpt2.n_layers,
        d_model=gpt2.d_model,
        encode_fn=gpt2.tokenizer.encode,
        decode_fn=gpt2.tokenizer.decode,
        capture_fn=lambda ids: _capture_gpt2_full(gpt2, ids),
        continue_site_fn=lambda cap, li, pos, vec: _continue_gpt2_single_site(gpt2, cap, li, pos, vec),
        forward_last_fn=lambda ids: gpt2.forward(ids)[0][-1],
    )

    qwen = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    q_res = _run_model_h8(
        model_key="qwen25_0_5b",
        model_id="Qwen/Qwen2.5-0.5B",
        n_layers=qwen.n_layers,
        d_model=qwen.d_model,
        encode_fn=qwen.encode,
        decode_fn=qwen.decode,
        capture_fn=lambda ids: _capture_qwen_full(qwen, ids),
        continue_site_fn=lambda cap, li, pos, vec: _continue_qwen_single_site(qwen, cap, li, pos, vec),
        forward_last_fn=lambda ids: qwen.forward(ids)[0][-1],
    )

    report = {
        "schema": "nerune-semantics-h8-multihop-v1",
        "total_runtime_seconds": float(time.perf_counter() - t0),
        "models": {"gpt2_small": g_res, "qwen25_0_5b": q_res},
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_all()
    compact = {
        "total_sec": round(res["total_runtime_seconds"], 2),
        "models": {
            mk: {
                "parity_city": mv["suffix_parity_city_max_diff"],
                "parity_end": mv["suffix_parity_end_max_diff"],
                "lang_base": mv["part1_parametric_2hop"]["lang_base_acc"],
                "curr_base": mv["part1_parametric_2hop"]["curr_base_acc"],
                "align_peak": max(
                    mv["part1_parametric_2hop"]["lang_latent_bridge_alignment_by_layer"],
                    key=lambda x: (x["nearest_country_top1"], x["mean_centered_cos"]),
                ),
                "lang_best_bridge_layer": mv["part1_parametric_2hop"]["lang_best_bridge_layer"],
                "lang_best_all90": mv["part1_parametric_2hop"]["lang_best_bridge_all90_pairs"],
                "curr_best_bridge_layer": mv["part1_parametric_2hop"]["curr_best_bridge_layer"],
                "curr_best_bridge": mv["part1_parametric_2hop"]["curr_best_bridge_metrics"],
                "unseen4_subspace_r5": mv["part1_parametric_2hop"]["unseen4_countries_subspace_sweep"][-1],
                "unseen4_full": mv["part1_parametric_2hop"]["unseen4_countries_full_bridge"],
                "part2_in_context": mv["part2_in_context_depth_boundary"],
            }
            for mk, mv in res["models"].items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
