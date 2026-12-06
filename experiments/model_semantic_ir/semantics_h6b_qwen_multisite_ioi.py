"""Follow-up H6b Audit: Reducing Qwen2.5-0.5B's Single-Site Natural IOI Residual (rho = 0.417)
via Multi-Layer END Clamping, Upstream S2-Position Intervention, and Joint (S2, END) Cuts.

Motivation:
  In H5/H6 (`observations_semantics_h5_h6.json`), single-site last-token patching on
  GPT-2 Small at L8 reached IIA_pair = 1.000 (top1 = 0.917, rho = 0.000) at rank r = 2,
  whereas Qwen2.5-0.5B at its best single site (L19, END) saturated at IIA_pair = 0.583
  (r = 8, rho = 0.417; full d=896 swap = 0.500).

  This follow-up tests three falsifiable causal-graph hypotheses on the EXACT same
  strictly held-out unseen-name-pair IOI benchmark (4 train pairs / 4 unseen test pairs,
  zero name overlap, 24 cross-pair swaps):
    1. Multi-Layer END Clamping (pos=13 across layer groups [15,19], [15..19], [15..21], [14..22]):
       Tests whether clamping the abstract IO_POSITION subspace across multiple layers at END
       overcomes downstream attention overwriting from untouched prefix KV positions.
    2. Upstream S2-Position Intervention (pos=9, the repeated subject token '{s}'):
       Tests whether Qwen2.5's Duplicate-Token / S-Inhibition bottleneck lives upstream at S2,
       and whether low-rank abstract patching at S2 beats full d=896 swapping (which overwrites
       the concrete subject token identity).
    3. Joint Multi-Position (S2, END) Simultaneous Intervention:
       Measures how far the unexplained residual rho = 1 - IIA_pair (and top-1 residual) drops
       when intervening simultaneously at the upstream S2 and downstream END causal sites.

All subspace bases are fit STRICTLY on the 4 training name pairs (zero leakage).
Uses exact multi-position causal KV-cache suffix continuation verified against full forward.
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
from semantics_h5_h6_natural_causal_abstraction import (  # noqa: E402
    TEST_PAIRS,
    TRAIN_PAIRS,
    _fit_causal_diff_svd,
    _fit_correlation_probe,
)

DEFAULT_OUT_PATH = THIS_DIR / "observations_semantics_h6b_qwen_multisite.json"
QWEN_TEMPLATE = "When {a} and {b} met at the park, {s} handed the keys to"
S2_POS = 9
END_POS = 13


# ---------------------------------------------------------------------------
# Exact Multi-Position / Multi-Layer Causal KV-Cache Engine for Qwen2.5
# ---------------------------------------------------------------------------


def _capture_qwen_full(model: LlamaSwiGLUAdapter, token_ids: list[int]) -> dict[str, Any]:
    """Full forward pass caching per-layer post-layer residuals [T, d] and post-RoPE GQA K/V [H, T, dh]."""
    t_len = len(token_ids)
    h = model.embed_tokens[np.asarray(token_ids, dtype=np.int64)].astype(np.float32, copy=True)
    cos, sin = model._rope_cos_sin(t_len)
    inv_sqrt = np.float32(1.0 / math.sqrt(float(model.d_head)))
    mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)

    h_after: list[np.ndarray] = []
    k_all_layers: list[np.ndarray] = []
    v_all_layers: list[np.ndarray] = []
    for lay in model.layers:
        ln1 = rms_norm_f32(h, lay.ln1_w, model.eps)
        q = (ln1 @ lay.q_w_t + (lay.q_b if lay.q_b is not None else np.float32(0.0))).reshape(
            t_len, model.n_heads, model.d_head
        ).transpose(1, 0, 2)
        k = (ln1 @ lay.k_w_t + (lay.k_b if lay.k_b is not None else np.float32(0.0))).reshape(
            t_len, model.n_kv_heads, model.d_head
        ).transpose(1, 0, 2)
        v = (ln1 @ lay.v_w_t + (lay.v_b if lay.v_b is not None else np.float32(0.0))).reshape(
            t_len, model.n_kv_heads, model.d_head
        ).transpose(1, 0, 2)
        q, k = apply_rope_f32(q, k, cos, sin, model.d_head)
        if model.n_rep > 1:
            k = np.repeat(k, model.n_rep, axis=0)
            v = np.repeat(v, model.n_rep, axis=0)
        k_all_layers.append(k.copy())
        v_all_layers.append(v.copy())

        sc = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt + mask[None, :, :]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ctx = np.matmul(pr, v).transpose(1, 0, 2).reshape(t_len, model.d_model)
        h = h + (ctx @ lay.o_w_t)
        ln2 = rms_norm_f32(h, lay.ln2_w, model.eps)
        h = h + ((silu_f32(ln2 @ lay.gate_w_t) * (ln2 @ lay.up_w_t)) @ lay.down_w_t)
        h_after.append(h.copy())

    hf_last = rms_norm_f32(h[-1:], model.norm_f_w, model.eps)[0]
    logits = (hf_last @ model.lm_head_t).astype(np.float32)
    return {
        "t_len": t_len,
        "h_after": h_after,
        "k_all": k_all_layers,
        "v_all": v_all_layers,
        "logits": logits,
    }


def _continue_qwen_multisite(
    model: LlamaSwiGLUAdapter,
    base_cap: dict[str, Any],
    src_cap: dict[str, Any],
    site_projectors: dict[int, list[tuple[int, np.ndarray | None]]],
) -> np.ndarray:
    """Exact multi-layer, multi-position causal interchange continuation.

    `site_projectors` maps `layer_idx -> list of (pos, proj_matrix_or_None)`.
    If `proj_matrix` is None, performs full d_model swap at `(layer_idx, pos)`.
    Otherwise performs `h[pos] <- h[pos] + proj @ (h_src[layer, pos] - h[pos])`.
    Prefix tokens `0..start_pos-1` are causally unaffected and read from cached K/V.
    """
    t_len = int(base_cap["t_len"])
    start_layer = min(site_projectors.keys())
    start_pos = min(pos for specs in site_projectors.values() for pos, _ in specs)
    suf_len = t_len - start_pos

    h_suf = base_cap["h_after"][start_layer][start_pos:].astype(np.float32).copy()

    def _apply_layer_patches(li: int, h_cur: np.ndarray) -> np.ndarray:
        specs = site_projectors.get(li)
        if not specs:
            return h_cur
        out = h_cur
        for pos, proj in specs:
            rel = pos - start_pos
            h_s = src_cap["h_after"][li][pos].astype(np.float64)
            if proj is None:
                out[rel] = h_s.astype(np.float32)
            else:
                h_b = out[rel].astype(np.float64)
                out[rel] = (h_b + proj @ (h_s - h_b)).astype(np.float32)
        return out

    h_suf = _apply_layer_patches(start_layer, h_suf)

    cos_all, sin_all = model._rope_cos_sin(t_len)
    cos_s = cos_all[start_pos:t_len]
    sin_s = sin_all[start_pos:t_len]
    inv_sqrt = np.float32(1.0 / math.sqrt(float(model.d_head)))

    # Causal mask for suffix rows [0..suf_len-1] attending to columns [0..t_len-1]:
    # row r (absolute pos start_pos + r) can attend to col c <= start_pos + r
    row_abs = np.arange(start_pos, t_len)[:, None]
    col_abs = np.arange(0, t_len)[None, :]
    suf_mask = np.where(col_abs <= row_abs, np.float32(0.0), np.float32(-1e9))

    for k_idx in range(start_layer + 1, model.n_layers):
        lay = model.layers[k_idx]
        ln1 = rms_norm_f32(h_suf, lay.ln1_w, model.eps)
        q_s = (ln1 @ lay.q_w_t + (lay.q_b if lay.q_b is not None else np.float32(0.0))).reshape(
            suf_len, model.n_heads, model.d_head
        ).transpose(1, 0, 2)
        k_s = (ln1 @ lay.k_w_t + (lay.k_b if lay.k_b is not None else np.float32(0.0))).reshape(
            suf_len, model.n_kv_heads, model.d_head
        ).transpose(1, 0, 2)
        v_s = (ln1 @ lay.v_w_t + (lay.v_b if lay.v_b is not None else np.float32(0.0))).reshape(
            suf_len, model.n_kv_heads, model.d_head
        ).transpose(1, 0, 2)
        q_s, k_s = apply_rope_f32(q_s, k_s, cos_s, sin_s, model.d_head)
        if model.n_rep > 1:
            k_s = np.repeat(k_s, model.n_rep, axis=0)
            v_s = np.repeat(v_s, model.n_rep, axis=0)

        k_all = np.concatenate([base_cap["k_all"][k_idx][:, :start_pos, :], k_s], axis=1)
        v_all = np.concatenate([base_cap["v_all"][k_idx][:, :start_pos, :], v_s], axis=1)

        sc = np.matmul(q_s, np.swapaxes(k_all, -1, -2)) * inv_sqrt + suf_mask[None, :, :]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ctx = np.matmul(pr, v_all).transpose(1, 0, 2).reshape(suf_len, model.d_model)
        h_suf = h_suf + (ctx @ lay.o_w_t)
        ln2 = rms_norm_f32(h_suf, lay.ln2_w, model.eps)
        h_suf = h_suf + ((silu_f32(ln2 @ lay.gate_w_t) * (ln2 @ lay.up_w_t)) @ lay.down_w_t)
        h_suf = _apply_layer_patches(k_idx, h_suf)

    hf_last = rms_norm_f32(h_suf[-1:], model.norm_f_w, model.eps)[0]
    return (hf_last @ model.lm_head_t).astype(np.float32)


def run_qwen_multisite_audit(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    n_layers = model.n_layers
    d_model = model.d_model

    def _collect(pairs: list[tuple[str, str]]) -> dict[str, Any]:
        items = []
        base_correct = 0
        for a, b in pairs:
            p2 = QWEN_TEMPLATE.format(a=a, b=b, s=a)
            p1 = QWEN_TEMPLATE.format(a=a, b=b, s=b)
            ids2, ids1 = model.encode(p2), model.encode(p1)
            assert len(ids2) == 14 and len(ids1) == 14
            tid_a = model.encode(" " + a)[0]
            tid_b = model.encode(" " + b)[0]
            assert ids2[S2_POS] == tid_a and ids1[S2_POS] == tid_b
            cap2 = _capture_qwen_full(model, ids2)
            cap1 = _capture_qwen_full(model, ids1)
            base_correct += int(int(np.argmax(cap2["logits"])) == tid_b) + int(
                int(np.argmax(cap1["logits"])) == tid_a
            )
            items.append(
                {
                    "a": a,
                    "b": b,
                    "tid_a": int(tid_a),
                    "tid_b": int(tid_b),
                    "cap_pos2": cap2,
                    "cap_pos1": cap1,
                }
            )
        return {"items": items, "base_acc": float(base_correct / max(2 * len(pairs), 1))}

    tr = _collect(TRAIN_PAIRS)
    te = _collect(TEST_PAIRS)

    # Exact KV-cache suffix parity check at S2 (5-token suffix) and END (1-token suffix)
    it0 = te["items"][0]
    zero_proj = np.zeros((d_model, d_model), dtype=np.float64)
    l_s2_par = _continue_qwen_multisite(model, it0["cap_pos2"], it0["cap_pos2"], {10: [(S2_POS, zero_proj)]})
    l_end_par = _continue_qwen_multisite(model, it0["cap_pos2"], it0["cap_pos2"], {15: [(END_POS, zero_proj)]})
    parity_s2 = float(np.max(np.abs(l_s2_par - it0["cap_pos2"]["logits"])))
    parity_end = float(np.max(np.abs(l_end_par - it0["cap_pos2"]["logits"])))

    # Pre-fit causal_diff_svd (up to rank 8) and correlation probe strictly on TRAIN_PAIRS
    # for both S2_POS and END_POS across all 24 layers
    train_basis: dict[tuple[int, int], np.ndarray] = {}
    train_probe: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
    probe_cls_acc: dict[tuple[int, int], float] = {}
    for pos in (S2_POS, END_POS):
        for li in range(n_layers):
            tr2 = np.stack([it["cap_pos2"]["h_after"][li][pos].astype(np.float64) for it in tr["items"]], axis=0)
            tr1 = np.stack([it["cap_pos1"]["h_after"][li][pos].astype(np.float64) for it in tr["items"]], axis=0)
            te2 = np.stack([it["cap_pos2"]["h_after"][li][pos].astype(np.float64) for it in te["items"]], axis=0)
            te1 = np.stack([it["cap_pos1"]["h_after"][li][pos].astype(np.float64) for it in te["items"]], axis=0)
            train_basis[(li, pos)] = _fit_causal_diff_svd(tr2, tr1, max_rank=8)
            w, b = _fit_correlation_probe(tr2, tr1)
            train_probe[(li, pos)] = (w, b)
            acc = 0.5 * (float(np.mean((te2 @ w + b) > 0.0)) + float(np.mean((te1 @ w + b) < 0.0)))
            probe_cls_acc[(li, pos)] = acc

    rng = np.random.default_rng(2026)
    rand_bases: dict[tuple[int, int], np.ndarray] = {}
    for pos in (S2_POS, END_POS):
        for li in range(n_layers):
            q, _ = np.linalg.qr(rng.normal(size=(d_model, 8)))
            rand_bases[(li, pos)] = q

    def _eval_sites(site_projectors: dict[int, list[tuple[int, np.ndarray | None]]]) -> dict[str, float]:
        n_total = 0
        n_pair_flip = 0
        n_top1_exact = 0
        n_src_beats_pair = 0
        n_src_argmax = 0
        logit_shift_sum = 0.0
        for i, bi in enumerate(te["items"]):
            for j, sj in enumerate(te["items"]):
                if i == j:
                    continue
                for base_is_pos2 in (True, False):
                    if base_is_pos2:
                        base_cap, src_cap = bi["cap_pos2"], sj["cap_pos1"]
                        orig_tid, cf_tid = bi["tid_b"], bi["tid_a"]
                    else:
                        base_cap, src_cap = bi["cap_pos1"], sj["cap_pos2"]
                        orig_tid, cf_tid = bi["tid_a"], bi["tid_b"]
                    lv = _continue_qwen_multisite(model, base_cap, src_cap, site_projectors).astype(np.float64)
                    n_total += 1
                    if lv[cf_tid] > lv[orig_tid]:
                        n_pair_flip += 1
                    top1 = int(np.argmax(lv))
                    if top1 == cf_tid:
                        n_top1_exact += 1
                    if max(lv[sj["tid_a"]], lv[sj["tid_b"]]) > max(lv[bi["tid_a"]], lv[bi["tid_b"]]):
                        n_src_beats_pair += 1
                    if top1 in (sj["tid_a"], sj["tid_b"]):
                        n_src_argmax += 1
                    logit_shift_sum += float(lv[cf_tid] - lv[orig_tid])
        iia_pair = float(n_pair_flip / max(n_total, 1))
        iia_top1 = float(n_top1_exact / max(n_total, 1))
        return {
            "iia_pair_binary": iia_pair,
            "iia_top1_exact": iia_top1,
            "residual_rho_pair": float(1.0 - iia_pair),
            "residual_rho_top1": float(1.0 - iia_top1),
            "src_beats_base_pair_rate": float(n_src_beats_pair / max(n_total, 1)),
            "src_argmax_rate": float(n_src_argmax / max(n_total, 1)),
            "mean_cf_minus_orig_logit": float(logit_shift_sum / max(n_total, 1)),
        }

    def _proj_from_basis(b: np.ndarray, rank_r: int) -> np.ndarray:
        k = min(rank_r, b.shape[1])
        u = b[:, :k]
        return u @ u.T

    # -----------------------------------------------------------------------
    # Experiment 1: Multi-Layer END Simultaneous Clamping (pos = 13)
    # -----------------------------------------------------------------------
    end_layer_groups = {
        "single_L19": [19],
        "pair_L15_L19": [15, 19],
        "band_L15_to_L19": [15, 16, 17, 18, 19],
        "band_L15_to_L21": [15, 16, 17, 18, 19, 20, 21],
        "band_L14_to_L22": [14, 15, 16, 17, 18, 19, 20, 21, 22],
    }
    exp1_multilayer_end: dict[str, Any] = {}
    for gname, layers in end_layer_groups.items():
        rows = []
        for r in (2, 4, 8):
            c_spec = {li: [(END_POS, _proj_from_basis(train_basis[(li, END_POS)], r))] for li in layers}
            rand_spec = {li: [(END_POS, _proj_from_basis(rand_bases[(li, END_POS)], r))] for li in layers}
            rows.append(
                {
                    "rank_r": r,
                    "causal_svd": _eval_sites(c_spec),
                    "random": _eval_sites(rand_spec),
                }
            )
        exp1_multilayer_end[gname] = {"layers": layers, "rank_sweep": rows}

    # -----------------------------------------------------------------------
    # Experiment 2: Upstream S2-Position Scan (pos = 9) + Rank Sweep + Full Swap
    # -----------------------------------------------------------------------
    s2_scan_layers = [2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19]
    exp2_s2_scan = []
    for li in s2_scan_layers:
        c2 = _eval_sites({li: [(S2_POS, _proj_from_basis(train_basis[(li, S2_POS)], 2))]})
        exp2_s2_scan.append(
            {
                "layer": li,
                "probe_heldout_cls_acc": probe_cls_acc[(li, S2_POS)],
                "rank2_causal_svd": c2,
            }
        )

    best_s2_row = max(
        exp2_s2_scan,
        key=lambda row: (
            row["rank2_causal_svd"]["iia_pair_binary"],
            row["rank2_causal_svd"]["iia_top1_exact"],
            row["rank2_causal_svd"]["mean_cf_minus_orig_logit"],
        ),
    )
    best_s2_layer = int(best_s2_row["layer"])

    w_s2, _ = train_probe[(best_s2_layer, S2_POS)]
    p_s2_probe = np.outer(w_s2, w_s2)
    exp2_best_s2_sweep = []
    for r in (1, 2, 4, 8):
        exp2_best_s2_sweep.append(
            {
                "rank_r": r,
                "causal_svd": _eval_sites({best_s2_layer: [(S2_POS, _proj_from_basis(train_basis[(best_s2_layer, S2_POS)], r))]}),
                "random": _eval_sites({best_s2_layer: [(S2_POS, _proj_from_basis(rand_bases[(best_s2_layer, S2_POS)], r))]}),
            }
        )
    exp2_best_s2_probe = _eval_sites({best_s2_layer: [(S2_POS, p_s2_probe)]})
    exp2_best_s2_full = _eval_sites({best_s2_layer: [(S2_POS, None)]})

    # Also test multi-layer S2 band around best_s2_layer (3 consecutive layers)
    s2_band = [li for li in (best_s2_layer - 1, best_s2_layer, best_s2_layer + 1) if 0 <= li < n_layers]
    exp2_s2_band_r4 = _eval_sites({li: [(S2_POS, _proj_from_basis(train_basis[(li, S2_POS)], 4))] for li in s2_band})
    exp2_s2_band_rand_r4 = _eval_sites({li: [(S2_POS, _proj_from_basis(rand_bases[(li, S2_POS)], 4))] for li in s2_band})

    # -----------------------------------------------------------------------
    # Experiment 3: Joint Multi-Position (S2, END) Simultaneous Intervention
    # -----------------------------------------------------------------------
    joint_configs: dict[str, dict[int, list[int]]] = {
        f"joint_S2_L{best_s2_layer}_plus_END_L19": {
            best_s2_layer: [S2_POS],
            19: [END_POS],
        },
        f"joint_S2_L{best_s2_layer}_plus_END_L15_to_L19": {
            best_s2_layer: [S2_POS],
            **{li: [END_POS] for li in (15, 16, 17, 18, 19)},
        },
    }
    # Merge positions cleanly if best_s2_layer overlaps an END layer
    def _build_joint_spec(layer_pos_pairs: list[tuple[int, int]], use_random: bool, rank_r: int) -> dict[int, list[tuple[int, np.ndarray | None]]]:
        spec: dict[int, list[tuple[int, np.ndarray | None]]] = {}
        for li, pos in layer_pos_pairs:
            b = rand_bases[(li, pos)] if use_random else train_basis[(li, pos)]
            spec.setdefault(li, []).append((pos, _proj_from_basis(b, rank_r)))
        return spec

    joint_definitions = {
        "S2_best_plus_END_L19": [(best_s2_layer, S2_POS), (19, END_POS)],
        "S2_best_plus_END_L15_to_L19": [(best_s2_layer, S2_POS)] + [(li, END_POS) for li in (15, 16, 17, 18, 19)],
        "S2_band_plus_END_L15_to_L19": [(li, S2_POS) for li in s2_band] + [(li, END_POS) for li in (15, 16, 17, 18, 19)],
    }
    exp3_joint: dict[str, Any] = {}
    for jname, pairs_lp in joint_definitions.items():
        rows = []
        for r in (1, 2, 4, 8):
            rows.append(
                {
                    "rank_r": r,
                    "causal_svd": _eval_sites(_build_joint_spec(pairs_lp, False, r)),
                    "random": _eval_sites(_build_joint_spec(pairs_lp, True, r)),
                }
            )
        exp3_joint[jname] = {"sites": [{"layer": li, "pos": pos} for li, pos in pairs_lp], "rank_sweep": rows}

    # Summarize best contract across all interventions
    all_candidates = []
    for gname, gval in exp1_multilayer_end.items():
        for row in gval["rank_sweep"]:
            all_candidates.append(("multilayer_END:" + gname, row["rank_r"], row["causal_svd"], row["random"]))
    for row in exp2_best_s2_sweep:
        all_candidates.append((f"single_S2:L{best_s2_layer}", row["rank_r"], row["causal_svd"], row["random"]))
    all_candidates.append((f"band_S2:{s2_band}", 4, exp2_s2_band_r4, exp2_s2_band_rand_r4))
    for jname, jval in exp3_joint.items():
        for row in jval["rank_sweep"]:
            all_candidates.append(("joint:" + jname, row["rank_r"], row["causal_svd"], row["random"]))

    best_cand = max(
        all_candidates,
        key=lambda c: (
            c[2]["iia_pair_binary"],
            c[2]["iia_top1_exact"],
            -c[2]["src_beats_base_pair_rate"],
            -c[1],
        ),
    )

    report = {
        "schema": "nerune-semantics-h6b-qwen-multisite-v1",
        "model_id": "Qwen/Qwen2.5-0.5B",
        "runtime_seconds": float(time.perf_counter() - t0),
        "token_positions": {"S2_POS": S2_POS, "END_POS": END_POS, "seq_len": 14},
        "train_base_acc": tr["base_acc"],
        "test_base_acc": te["base_acc"],
        "parity_s2_max_diff": parity_s2,
        "parity_end_max_diff": parity_end,
        "baseline_single_L19_END": exp1_multilayer_end["single_L19"],
        "exp1_multilayer_end": exp1_multilayer_end,
        "exp2_upstream_s2": {
            "layer_scan_r2": exp2_s2_scan,
            "best_s2_layer": best_s2_layer,
            "best_s2_probe_cls_acc": probe_cls_acc[(best_s2_layer, S2_POS)],
            "best_s2_rank1_corr_probe": exp2_best_s2_probe,
            "best_s2_full_d_model_swap": exp2_best_s2_full,
            "best_s2_rank_sweep": exp2_best_s2_sweep,
            "s2_band_layers": s2_band,
            "s2_band_r4_causal_svd": exp2_s2_band_r4,
            "s2_band_r4_random": exp2_s2_band_rand_r4,
        },
        "exp3_joint_s2_end": exp3_joint,
        "best_overall_contract": {
            "intervention": best_cand[0],
            "rank_r": best_cand[1],
            "causal_svd": best_cand[2],
            "random_control": best_cand[3],
        },
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_qwen_multisite_audit()
    compact = {
        "runtime_sec": round(res["runtime_seconds"], 2),
        "parity_s2": res["parity_s2_max_diff"],
        "parity_end": res["parity_end_max_diff"],
        "exp1_multilayer_end_r8": {
            k: {
                "iia_pair": round(v["rank_sweep"][-1]["causal_svd"]["iia_pair_binary"], 4),
                "top1": round(v["rank_sweep"][-1]["causal_svd"]["iia_top1_exact"], 4),
                "rho_pair": round(v["rank_sweep"][-1]["causal_svd"]["residual_rho_pair"], 4),
                "src_beats": round(v["rank_sweep"][-1]["causal_svd"]["src_beats_base_pair_rate"], 4),
                "rand_iia": round(v["rank_sweep"][-1]["random"]["iia_pair_binary"], 4),
            }
            for k, v in res["exp1_multilayer_end"].items()
        },
        "exp2_best_s2_layer": res["exp2_upstream_s2"]["best_s2_layer"],
        "exp2_s2_probe_cls": res["exp2_upstream_s2"]["best_s2_probe_cls_acc"],
        "exp2_s2_probe_iia": round(res["exp2_upstream_s2"]["best_s2_rank1_corr_probe"]["iia_pair_binary"], 4),
        "exp2_s2_full_swap": {
            "iia_pair": round(res["exp2_upstream_s2"]["best_s2_full_d_model_swap"]["iia_pair_binary"], 4),
            "top1": round(res["exp2_upstream_s2"]["best_s2_full_d_model_swap"]["iia_top1_exact"], 4),
            "src_beats": round(res["exp2_upstream_s2"]["best_s2_full_d_model_swap"]["src_beats_base_pair_rate"], 4),
        },
        "exp2_s2_rank_sweep": {
            row["rank_r"]: {
                "iia_pair": round(row["causal_svd"]["iia_pair_binary"], 4),
                "top1": round(row["causal_svd"]["iia_top1_exact"], 4),
                "src_beats": round(row["causal_svd"]["src_beats_base_pair_rate"], 4),
                "rand_iia": round(row["random"]["iia_pair_binary"], 4),
            }
            for row in res["exp2_upstream_s2"]["best_s2_rank_sweep"]
        },
        "exp2_s2_band_r4": {
            "layers": res["exp2_upstream_s2"]["s2_band_layers"],
            "iia_pair": round(res["exp2_upstream_s2"]["s2_band_r4_causal_svd"]["iia_pair_binary"], 4),
            "top1": round(res["exp2_upstream_s2"]["s2_band_r4_causal_svd"]["iia_top1_exact"], 4),
            "rand_iia": round(res["exp2_upstream_s2"]["s2_band_r4_random"]["iia_pair_binary"], 4),
        },
        "exp3_joint_best_by_cfg": {
            k: {
                row["rank_r"]: {
                    "iia_pair": round(row["causal_svd"]["iia_pair_binary"], 4),
                    "top1": round(row["causal_svd"]["iia_top1_exact"], 4),
                    "rho_pair": round(row["causal_svd"]["residual_rho_pair"], 4),
                    "src_beats": round(row["causal_svd"]["src_beats_base_pair_rate"], 4),
                    "rand_iia": round(row["random"]["iia_pair_binary"], 4),
                }
                for row in v["rank_sweep"]
            }
            for k, v in res["exp3_joint_s2_end"].items()
        },
        "best_overall": res["best_overall_contract"],
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
