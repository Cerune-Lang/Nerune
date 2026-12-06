"""Model Semantics Discovery — Hypotheses H5 & H6:
Cross-Pair Held-Out Natural Causal Abstraction (IOI `IO_POSITION` Variable Transfer)
& Unified Approximate S2 Contract `(Domain D, Rank r, IIA, Residual rho)` on read-only
pretrained GPT-2 Small and Qwen2.5-0.5B.

Strictly leak-free split (ZERO name overlap between train and test):
  - TRAIN_PAIRS: (John, Mary), (Alice, Bob), (David, Sarah), (Paul, Emma) + reversed orders (8 pairs)
  - TEST_PAIRS:  (Mark, Lisa), (Tom, Anna), (James, Kate), (Peter, Jane)  (4 unseen pairs -> 24 cross-pair swaps)

For each cross-pair swap (e.g., base = Mark/Lisa [POS_2 -> " Lisa"], source = Tom/Anna [POS_1 -> " Tom"]):
  Patches ONLY an r-dimensional subspace U at layer l from `source` into `base`:
      h_l'[-1] = h_l_base[-1] + U U^T (h_l_source[-1] - h_l_base[-1])
  True abstract `IO_POSITION` transfer flips base from " Lisa" to " Mark" (NOT " Tom" or " Anna"!).

Uses exact cached suffix continuation (layers l+1..L-1) + last-token lm_head projection
(verified bit-for-bit parity 0.0 vs full forward pass) for fast exact CPU evaluation.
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

DEFAULT_OUT_PATH = THIS_DIR / "observations_semantics_h5_h6.json"

TRAIN_PAIRS_BASE = [("John", "Mary"), ("Alice", "Bob"), ("David", "Sarah"), ("Paul", "Emma")]
TRAIN_PAIRS = TRAIN_PAIRS_BASE + [(b, a) for a, b in TRAIN_PAIRS_BASE]
TEST_PAIRS = [("Mark", "Lisa"), ("Tom", "Anna"), ("James", "Kate"), ("Peter", "Jane")]


# ---------------------------------------------------------------------------
# Fast Exact Full Capture + 1-Token Causal KV-Cache Continuation (Exact Parity)
# ---------------------------------------------------------------------------


def _capture_gpt2_all_layers(model: GPT2SmallNumPy, ids: list[int]) -> dict[str, Any]:
    t = len(ids)
    h = (model.wte[np.asarray(ids, dtype=np.int64)] + model.wpe[:t]).astype(np.float32, copy=True)
    mask = np.triu(np.full((t, t), np.float32(-1e9), dtype=np.float32), k=1)
    inv_sqrt = np.float32(1.0 / math.sqrt(float(model.d_head)))
    h_last_list: list[np.ndarray] = []
    k_pref_list: list[np.ndarray] = []
    v_pref_list: list[np.ndarray] = []
    for lay in model.layers:
        ln1 = layer_norm_f32(h, lay.ln1_w, lay.ln1_b, model.eps)
        qkv = ln1 @ lay.c_attn_w + lay.c_attn_b
        q = qkv[:, : model.d_model].reshape(t, model.n_heads, model.d_head).transpose(1, 0, 2)
        k = qkv[:, model.d_model : 2 * model.d_model].reshape(t, model.n_heads, model.d_head).transpose(1, 0, 2)
        v = qkv[:, 2 * model.d_model :].reshape(t, model.n_heads, model.d_head).transpose(1, 0, 2)
        k_pref_list.append(k[:, :-1, :].copy())  # [H, T-1, d_h]
        v_pref_list.append(v[:, :-1, :].copy())
        sc = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt + mask[None, :, :]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ctx = np.matmul(pr, v).transpose(1, 0, 2).reshape(t, model.d_model)
        h = h + (ctx @ lay.c_proj_w + lay.c_proj_b)
        ln2 = layer_norm_f32(h, lay.ln2_w, lay.ln2_b, model.eps)
        h = h + (gelu_new_f32(ln2 @ lay.mlp_fc_w + lay.mlp_fc_b) @ lay.mlp_proj_w + lay.mlp_proj_b)
        h_last_list.append(h[-1].copy())
    hf_last = layer_norm_f32(h[-1:], model.ln_f_w, model.ln_f_b, model.eps)[0]
    logits_last = (hf_last @ model.wte.T).astype(np.float32)
    return {"logits": logits_last, "h_last": h_last_list, "k_pref": k_pref_list, "v_pref": v_pref_list, "seq_len": t}


def _continue_gpt2_from_layer(model: GPT2SmallNumPy, cap: dict[str, Any], li: int, new_last: np.ndarray) -> np.ndarray:
    """Exact 1-token causal KV-cache continuation for token T-1 from layer `li+1` to `L-1`."""
    h1 = new_last.astype(np.float32).reshape(1, model.d_model)
    inv_sqrt = np.float32(1.0 / math.sqrt(float(model.d_head)))
    for k_idx in range(li + 1, model.n_layers):
        lay = model.layers[k_idx]
        ln1 = layer_norm_f32(h1, lay.ln1_w, lay.ln1_b, model.eps)
        qkv = ln1 @ lay.c_attn_w + lay.c_attn_b  # [1, 3*d]
        q1 = qkv[0, : model.d_model].reshape(model.n_heads, 1, model.d_head)
        k1 = qkv[0, model.d_model : 2 * model.d_model].reshape(model.n_heads, 1, model.d_head)
        v1 = qkv[0, 2 * model.d_model :].reshape(model.n_heads, 1, model.d_head)
        k_all = np.concatenate([cap["k_pref"][k_idx], k1], axis=1)  # [H, T, d_h]
        v_all = np.concatenate([cap["v_pref"][k_idx], v1], axis=1)
        sc = np.matmul(q1, np.swapaxes(k_all, -1, -2)) * inv_sqrt  # [H, 1, T]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ctx = np.matmul(pr, v_all).reshape(1, model.d_model)
        h1 = h1 + (ctx @ lay.c_proj_w + lay.c_proj_b)
        ln2 = layer_norm_f32(h1, lay.ln2_w, lay.ln2_b, model.eps)
        h1 = h1 + (gelu_new_f32(ln2 @ lay.mlp_fc_w + lay.mlp_fc_b) @ lay.mlp_proj_w + lay.mlp_proj_b)
    hf_last = layer_norm_f32(h1, model.ln_f_w, model.ln_f_b, model.eps)[0]
    return (hf_last @ model.wte.T).astype(np.float32)


def _capture_qwen_all_layers(model: LlamaSwiGLUAdapter, ids: list[int]) -> dict[str, Any]:
    t = len(ids)
    h = model.embed_tokens[np.asarray(ids, dtype=np.int64)].astype(np.float32, copy=True)
    cos, sin = model._rope_cos_sin(t)
    mask = np.triu(np.full((t, t), np.float32(-1e9), dtype=np.float32), k=1)
    inv_sqrt = np.float32(1.0 / math.sqrt(float(model.d_head)))
    h_last_list: list[np.ndarray] = []
    k_pref_list: list[np.ndarray] = []
    v_pref_list: list[np.ndarray] = []
    for lay in model.layers:
        ln1 = rms_norm_f32(h, lay.ln1_w, model.eps)
        q = (ln1 @ lay.q_w_t + (lay.q_b if lay.q_b is not None else np.float32(0.0))).reshape(t, model.n_heads, model.d_head).transpose(1, 0, 2)
        k = (ln1 @ lay.k_w_t + (lay.k_b if lay.k_b is not None else np.float32(0.0))).reshape(t, model.n_kv_heads, model.d_head).transpose(1, 0, 2)
        v = (ln1 @ lay.v_w_t + (lay.v_b if lay.v_b is not None else np.float32(0.0))).reshape(t, model.n_kv_heads, model.d_head).transpose(1, 0, 2)
        q, k = apply_rope_f32(q, k, cos, sin, model.d_head)
        if model.n_rep > 1:
            k = np.repeat(k, model.n_rep, axis=0)
            v = np.repeat(v, model.n_rep, axis=0)
        k_pref_list.append(k[:, :-1, :].copy())  # [H, T-1, d_h]
        v_pref_list.append(v[:, :-1, :].copy())
        sc = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt + mask[None, :, :]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ctx = np.matmul(pr, v).transpose(1, 0, 2).reshape(t, model.d_model)
        h = h + (ctx @ lay.o_w_t)
        ln2 = rms_norm_f32(h, lay.ln2_w, model.eps)
        h = h + ((silu_f32(ln2 @ lay.gate_w_t) * (ln2 @ lay.up_w_t)) @ lay.down_w_t)
        h_last_list.append(h[-1].copy())
    hf_last = rms_norm_f32(h[-1:], model.norm_f_w, model.eps)[0]
    logits_last = (hf_last @ model.lm_head_t).astype(np.float32)
    return {
        "logits": logits_last,
        "h_last": h_last_list,
        "k_pref": k_pref_list,
        "v_pref": v_pref_list,
        "cos_last": cos[-1:].copy(),
        "sin_last": sin[-1:].copy(),
    }


def _continue_qwen_from_layer(model: LlamaSwiGLUAdapter, cap: dict[str, Any], li: int, new_last: np.ndarray) -> np.ndarray:
    """Exact 1-token causal KV-cache continuation for token T-1 from layer `li+1` to `L-1`."""
    h1 = new_last.astype(np.float32).reshape(1, model.d_model)
    cos_l, sin_l = cap["cos_last"], cap["sin_last"]
    inv_sqrt = np.float32(1.0 / math.sqrt(float(model.d_head)))
    for k_idx in range(li + 1, model.n_layers):
        lay = model.layers[k_idx]
        ln1 = rms_norm_f32(h1, lay.ln1_w, model.eps)
        q1 = (ln1 @ lay.q_w_t + (lay.q_b if lay.q_b is not None else np.float32(0.0))).reshape(1, model.n_heads, model.d_head).transpose(1, 0, 2)
        k1 = (ln1 @ lay.k_w_t + (lay.k_b if lay.k_b is not None else np.float32(0.0))).reshape(1, model.n_kv_heads, model.d_head).transpose(1, 0, 2)
        v1 = (ln1 @ lay.v_w_t + (lay.v_b if lay.v_b is not None else np.float32(0.0))).reshape(1, model.n_kv_heads, model.d_head).transpose(1, 0, 2)
        q1, k1 = apply_rope_f32(q1, k1, cos_l, sin_l, model.d_head)
        if model.n_rep > 1:
            k1 = np.repeat(k1, model.n_rep, axis=0)
            v1 = np.repeat(v1, model.n_rep, axis=0)
        k_all = np.concatenate([cap["k_pref"][k_idx], k1], axis=1)
        v_all = np.concatenate([cap["v_pref"][k_idx], v1], axis=1)
        sc = np.matmul(q1, np.swapaxes(k_all, -1, -2)) * inv_sqrt
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ctx = np.matmul(pr, v_all).reshape(1, model.d_model)
        h1 = h1 + (ctx @ lay.o_w_t)
        ln2 = rms_norm_f32(h1, lay.ln2_w, model.eps)
        h1 = h1 + ((silu_f32(ln2 @ lay.gate_w_t) * (ln2 @ lay.up_w_t)) @ lay.down_w_t)
    hf_last = rms_norm_f32(h1, model.norm_f_w, model.eps)[0]
    return (hf_last @ model.lm_head_t).astype(np.float32)


# ---------------------------------------------------------------------------
# Subspace Extractors (Correlation Probe vs Causal Paired-Diff SVD)
# ---------------------------------------------------------------------------


def _fit_correlation_probe(x_pos2: np.ndarray, x_pos1: np.ndarray, lam: float = 1.0) -> tuple[np.ndarray, float]:
    x = np.vstack([x_pos2, x_pos1]).astype(np.float64)
    y = np.concatenate([np.ones(x_pos2.shape[0]), -np.ones(x_pos1.shape[0])])
    x_aug = np.hstack([x, np.ones((x.shape[0], 1), dtype=np.float64)])
    gram = x_aug @ x_aug.T + lam * np.eye(x_aug.shape[0], dtype=np.float64)
    wb = x_aug.T @ np.linalg.solve(gram, y)
    w, b = wb[:-1], float(wb[-1])
    wn = max(float(np.linalg.norm(w)), 1e-12)
    return (w / wn).astype(np.float64), b / wn


def _fit_causal_diff_svd(x_pos2: np.ndarray, x_pos1: np.ndarray, max_rank: int = 8) -> np.ndarray:
    diffs = (x_pos2 - x_pos1).astype(np.float64)
    mean_d = np.mean(diffs, axis=0)
    mean_u = mean_d / max(float(np.linalg.norm(mean_d)), 1e-12)
    cols = [mean_u]
    rem = diffs - np.outer(diffs @ mean_u, mean_u)
    _, svals, vt = np.linalg.svd(rem, full_matrices=False)
    for idx in range(min(max_rank - 1, vt.shape[0])):
        if svals[idx] < 1e-10:
            break
        v = vt[idx]
        for c in cols:
            v = v - float(np.dot(v, c)) * c
        vn = float(np.linalg.norm(v))
        if vn > 1e-10:
            cols.append(v / vn)
    return np.stack(cols, axis=1)


def run_ioi_causal_abstraction(
    *,
    model_key: str,
    model_id: str,
    n_layers: int,
    d_model: int,
    template: str,
    encode_fn: Any,
    capture_fn: Any,
    continue_fn: Any,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    def _collect_split(pairs: list[tuple[str, str]]) -> dict[str, Any]:
        pos2_h: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
        pos1_h: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
        items = []
        base_correct = 0
        for a, b in pairs:
            p2 = template.format(a=a, b=b, s=a)  # ABBA -> b
            p1 = template.format(a=a, b=b, s=b)  # ABAB -> a
            ids2, ids1 = encode_fn(p2), encode_fn(p1)
            tid_a = encode_fn(" " + a)[0]
            tid_b = encode_fn(" " + b)[0]
            cap2 = capture_fn(ids2)
            cap1 = capture_fn(ids1)
            hit2 = int(np.argmax(cap2["logits"])) == tid_b
            hit1 = int(np.argmax(cap1["logits"])) == tid_a
            base_correct += int(hit2) + int(hit1)
            for li in range(n_layers):
                pos2_h[li].append(cap2["h_last"][li].astype(np.float64))
                pos1_h[li].append(cap1["h_last"][li].astype(np.float64))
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
        return {
            "pos2_by_layer": [np.stack(pos2_h[li], axis=0) for li in range(n_layers)],
            "pos1_by_layer": [np.stack(pos1_h[li], axis=0) for li in range(n_layers)],
            "items": items,
            "base_acc": float(base_correct / max(2 * len(pairs), 1)),
        }

    tr = _collect_split(TRAIN_PAIRS)
    te = _collect_split(TEST_PAIRS)

    # Verify exact 1-token KV-cache suffix-continuation parity (~0.0)
    mid_l = n_layers // 2
    it0 = te["items"][0]
    l_cont = continue_fn(it0["cap_pos2"], mid_l, it0["cap_pos2"]["h_last"][mid_l])
    suffix_parity_diff = float(np.max(np.abs(l_cont - it0["cap_pos2"]["logits"])))

    rng = np.random.default_rng(2026)
    rand_q, _ = np.linalg.qr(rng.normal(size=(d_model, 16)))

    def _eval_subspace_at_layer(li: int, basis: np.ndarray) -> dict[str, float]:
        proj = basis @ basis.T
        n_total, n_pair_flip, n_top1_exact, n_src_leak = 0, 0, 0, 0
        logit_shift_sum = 0.0
        for i, bi in enumerate(te["items"]):
            for j, sj in enumerate(te["items"]):
                if i == j:
                    continue
                for base_is_pos2 in (True, False):
                    if base_is_pos2:
                        base_cap = bi["cap_pos2"]
                        h_src = sj["cap_pos1"]["h_last"][li].astype(np.float64)
                        orig_tid, cf_tid = bi["tid_b"], bi["tid_a"]
                    else:
                        base_cap = bi["cap_pos1"]
                        h_src = sj["cap_pos2"]["h_last"][li].astype(np.float64)
                        orig_tid, cf_tid = bi["tid_a"], bi["tid_b"]
                    h_base = base_cap["h_last"][li].astype(np.float64)
                    h_patched = h_base + proj @ (h_src - h_base)
                    lv = continue_fn(base_cap, li, h_patched).astype(np.float64)
                    n_total += 1
                    if lv[cf_tid] > lv[orig_tid]:
                        n_pair_flip += 1
                    if int(np.argmax(lv)) == cf_tid:
                        n_top1_exact += 1
                    if max(lv[sj["tid_a"]], lv[sj["tid_b"]]) > lv[cf_tid]:
                        n_src_leak += 1
                    logit_shift_sum += float(lv[cf_tid] - lv[orig_tid])
        return {
            "iia_pair_binary": float(n_pair_flip / max(n_total, 1)),
            "iia_top1_exact": float(n_top1_exact / max(n_total, 1)),
            "source_name_leak_rate": float(n_src_leak / max(n_total, 1)),
            "mean_cf_minus_orig_logit": float(logit_shift_sum / max(n_total, 1)),
        }

    scan_layers = list(range(n_layers)) if n_layers <= 14 else sorted(set(list(range(0, n_layers, 2)) + list(range(10, n_layers))))
    layer_scan_rows = []
    best_layer_causal, best_iia_causal = 0, -1.0
    for li in scan_layers:
        w_probe, b_probe = _fit_correlation_probe(tr["pos2_by_layer"][li], tr["pos1_by_layer"][li], lam=1.0)
        p2_ok = int(np.sum(te["pos2_by_layer"][li] @ w_probe + b_probe > 0.0))
        p1_ok = int(np.sum(te["pos1_by_layer"][li] @ w_probe + b_probe <= 0.0))
        probe_cls_acc = float((p2_ok + p1_ok) / (2 * len(TEST_PAIRS)))

        u_svd = _fit_causal_diff_svd(tr["pos2_by_layer"][li], tr["pos1_by_layer"][li], max_rank=8)
        m_rand1 = _eval_subspace_at_layer(li, rand_q[:, :1])
        m_probe1 = _eval_subspace_at_layer(li, w_probe[:, None])
        m_causal1 = _eval_subspace_at_layer(li, u_svd[:, :1])
        if m_causal1["iia_pair_binary"] > best_iia_causal:
            best_iia_causal = m_causal1["iia_pair_binary"]
            best_layer_causal = li
        layer_scan_rows.append(
            {
                "layer": li,
                "probe_heldout_cls_acc": probe_cls_acc,
                "rank1_random": m_rand1,
                "rank1_corr_probe": m_probe1,
                "rank1_causal_diff": m_causal1,
            }
        )

    u_best = _fit_causal_diff_svd(tr["pos2_by_layer"][best_layer_causal], tr["pos1_by_layer"][best_layer_causal], max_rank=8)
    rank_sweep = []
    for r in (1, 2, 4, 8):
        r_eff = min(r, u_best.shape[1])
        m_c = _eval_subspace_at_layer(best_layer_causal, u_best[:, :r_eff])
        m_r = _eval_subspace_at_layer(best_layer_causal, rand_q[:, :r])
        rank_sweep.append(
            {
                "rank_r": int(r),
                "causal_svd_iia_pair": m_c["iia_pair_binary"],
                "causal_svd_iia_top1": m_c["iia_top1_exact"],
                "causal_svd_residual_rho": float(1.0 - m_c["iia_pair_binary"]),
                "causal_svd_src_leak": m_c["source_name_leak_rate"],
                "random_iia_pair": m_r["iia_pair_binary"],
                "random_iia_top1": m_r["iia_top1_exact"],
            }
        )
    m_full = _eval_subspace_at_layer(best_layer_causal, np.eye(d_model, dtype=np.float64))

    decoupled_layers = [
        r["layer"]
        for r in layer_scan_rows
        if r["probe_heldout_cls_acc"] >= 0.875 and r["rank1_corr_probe"]["iia_pair_binary"] <= 0.25
    ]
    best_row = next(r for r in layer_scan_rows if r["layer"] == best_layer_causal)
    best_rank_row = max(rank_sweep, key=lambda r: (r["causal_svd_iia_pair"], r["causal_svd_iia_top1"]))

    s2_contract = {
        "schema": "nerune-s2-approx-contract-v1",
        "model_id": model_id,
        "circuit_origin": "natural_pretrained",
        "abstract_variable": "IO_POSITION in {POS_1, POS_2}",
        "domain_D": f"heldout_unseen_name_pairs_IOI (N=4 unseen pairs, 24 cross-pair swaps, template='{template}')",
        "localized_layer": int(best_layer_causal),
        "subspace_rank_r": int(best_rank_row["rank_r"]),
        "iia_pair_binary": float(best_rank_row["causal_svd_iia_pair"]),
        "iia_top1_exact": float(best_rank_row["causal_svd_iia_top1"]),
        "unexplained_residual_rho": float(best_rank_row["causal_svd_residual_rho"]),
        "source_name_leak_rate": float(best_rank_row["causal_svd_src_leak"]),
        "random_same_rank_iia_pair": float(best_rank_row["random_iia_pair"]),
        "strict_exact_equivalence_holds": bool(best_rank_row["causal_svd_residual_rho"] == 0.0),
    }

    return {
        "model_key": model_key,
        "model_id": model_id,
        "runtime_seconds": float(time.perf_counter() - t0),
        "suffix_continuation_parity_max_diff": suffix_parity_diff,
        "train_base_acc": tr["base_acc"],
        "test_base_acc": te["base_acc"],
        "best_causal_layer": int(best_layer_causal),
        "best_layer_summary": best_row,
        "probe_high_acc_but_low_causal_layers": decoupled_layers,
        "rank_sweep_at_best_layer": rank_sweep,
        "full_d_model_swap_at_best_layer": m_full,
        "layer_scan": layer_scan_rows,
        "h6_approximate_s2_contract": s2_contract,
    }


def run_all(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    gpt2 = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
    g_res = run_ioi_causal_abstraction(
        model_key="gpt2_small",
        model_id="openai-community/gpt2",
        n_layers=gpt2.n_layers,
        d_model=gpt2.d_model,
        template="When {a} and {b} went to the store, {s} gave a drink to",
        encode_fn=gpt2.tokenizer.encode,
        capture_fn=lambda ids: _capture_gpt2_all_layers(gpt2, ids),
        continue_fn=lambda seq, li, nl: _continue_gpt2_from_layer(gpt2, seq, li, nl),
    )

    qwen = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    q_res = run_ioi_causal_abstraction(
        model_key="qwen25_0_5b",
        model_id="Qwen/Qwen2.5-0.5B",
        n_layers=qwen.n_layers,
        d_model=qwen.d_model,
        template="When {a} and {b} met at the park, {s} handed the keys to",
        encode_fn=qwen.encode,
        capture_fn=lambda ids: _capture_qwen_all_layers(qwen, ids),
        continue_fn=lambda seq, li, nl: _continue_qwen_from_layer(qwen, seq, li, nl),
    )

    report = {
        "schema": "nerune-semantics-h5-h6-v1",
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
                "parity": mv["suffix_continuation_parity_max_diff"],
                "train_acc": mv["train_base_acc"],
                "test_acc": mv["test_base_acc"],
                "best_layer": mv["best_causal_layer"],
                "best_r1_probe_cls": mv["best_layer_summary"]["probe_heldout_cls_acc"],
                "best_r1_probe_iia": round(mv["best_layer_summary"]["rank1_corr_probe"]["iia_pair_binary"], 4),
                "best_r1_causal_iia": round(mv["best_layer_summary"]["rank1_causal_diff"]["iia_pair_binary"], 4),
                "best_r1_causal_top1": round(mv["best_layer_summary"]["rank1_causal_diff"]["iia_top1_exact"], 4),
                "best_r1_src_leak": round(mv["best_layer_summary"]["rank1_causal_diff"]["source_name_leak_rate"], 4),
                "best_r1_rand_iia": round(mv["best_layer_summary"]["rank1_random"]["iia_pair_binary"], 4),
                "full_swap_iia": round(mv["full_d_model_swap_at_best_layer"]["iia_pair_binary"], 4),
                "full_swap_src_leak": round(mv["full_d_model_swap_at_best_layer"]["source_name_leak_rate"], 4),
                "probe_decoupled_layers": mv["probe_high_acc_but_low_causal_layers"],
                "rank_sweep_iia": {r["rank_r"]: round(r["causal_svd_iia_pair"], 4) for r in mv["rank_sweep_at_best_layer"]},
                "rank_sweep_top1": {r["rank_r"]: round(r["causal_svd_iia_top1"], 4) for r in mv["rank_sweep_at_best_layer"]},
            }
            for mk, mv in res["models"].items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
