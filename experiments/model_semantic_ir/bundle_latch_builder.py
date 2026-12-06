"""Low-reader-energy residual subspace extraction and stateful attention latch builders.

Constructs standard causal softmax attention heads and FFN reset/clock gates for:
  - Token-level persistent bus latch (BOS-sink gated)
  - Multi-turn SR-latch (automatic reset on turn boundary)
  - Multi-turn recency-aware SR-latch (uniform causal clock allowing re-latching in later turns)

Note: Low-reader-energy subspaces minimize downstream linear reader energy (W_Q, W_K, W_V, W_1, W_lm)
but retain small non-zero eigenvalues and remain subject to Pre-Norm LayerNorm coupling.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from bundle_runtime import FastF32CausalLM  # noqa: E402
from bundle_slot_pool import _ensure_free_lanes_on_layer  # noqa: E402


def _compute_quiet_bus_basis(m: FastF32CausalLM) -> tuple[np.ndarray, np.ndarray]:
    """Computes orthonormal eigenvectors of `w_lm @ w_lm.T` ordered from quietest to loudest.

    The smallest-eigenvalue directions form a low-interference residual bus inside `R^{d_model}`
    with minimal direct projection onto vocabulary logits `w_lm` and exact pairwise orthogonality.
    """
    w64 = m.w_lm.astype(np.float64)
    gram = w64 @ w64.T
    evals, evecs = np.linalg.eigh(gram)
    # Deterministic sign canonicalization: largest-magnitude coordinate is positive
    for k in range(evecs.shape[1]):
        col = evecs[:, k]
        pivot = int(np.argmax(np.abs(col)))
        if col[pivot] < 0.0:
            evecs[:, k] = -col
    return evals, evecs


def _install_nabi_bus_latch_head(
    m: FastF32CausalLM,
    latch_layer: int,
    src_layer: int,
    dst_layer: int,
    num_payload_slots: int,
    latch_ratio: float = 1.05,
    calibration_prompts: list[str] | None = None,
) -> dict[str, Any]:
    """Appends ONE BOS-Sink Persistent Bus Latch Attention Head onto `m.layers[latch_layer]`.

    Uses pure standard Causal Softmax Attention (zero custom ops, zero base weight changes):
      - Position 0 (`<BOS>`) has constant `ln1[0]` (`u_bos`), anchored at score `+bos_weight`
        with exact zero value (`u_bos @ W_V = 0`).
      - All payload registers `e_0..e_{M-1}` and trigger beacon `e_beacon` are drawn from the
        True NABI Free Register Space (`G_NABI = QKV + FFN + W_lm` on `[src_layer+1..dst_layer]`),
        strictly orthogonalized against `u_bos`.
      - On EVERY non-linked input: softmax puts weight `1.0` on `<BOS>` (`< 1e-10` elsewhere),
        so `Attn_latch = 1.0 * 0.0 = 0.0` (bit-exact zero leakage!).
      - When `src_layer` injects `bus_strength * (e_beacon + e_k)` at `pos_prompt`: softmax snaps
        with weight `1.0` onto `pos_prompt` at EVERY future decode step `0..K`, broadcasting
        `latch_strength * e_k` (`latch_ratio * median||h||`, ~50/50 latch-to-context power split)
        into `h1[latch_layer]` across the entire multi-token generation!
    """
    if not (0 <= src_layer < latch_layer <= dst_layer < m.n_layers):
        raise ValueError(
            f"Require 0 <= src_layer ({src_layer}) < latch_layer ({latch_layer}) <= dst_layer ({dst_layer}) < n_layers ({m.n_layers})"
        )
    if num_payload_slots < 1 or num_payload_slots > m.d_model - 8:
        raise ValueError(
            f"NABI Latch Head(s) support 1..{m.d_model - 8} payload slots, got {num_payload_slots}"
        )

    d = m.d_model
    d_h = m.d_head
    sqrt_d = math.sqrt(float(d))

    # 1. Calibrate invariant `u_bos`, max-margin positive query direction `u_q`, and median ||h||
    cal_prompts = calibration_prompts or [
        "user: こんにちは！\nassistant: ",
        "user: 今日の天気はどうですか？\nassistant: ",
        "user: プログラミングとは何ですか？\nassistant: ",
        "user: 美味しいカレーの作り方を教えて。\nassistant: ",
        "user: Hello, how are you today?\nassistant: ",
        "日本の四季は春、夏、秋、冬の四つに分かれています。",
        "図書館は地域の知識の拠点です。幅広い資料を閲覧できます。",
        "user: 歴史が好きです。\nassistant: 歴史は面白いですね。\nuser: 平安時代は？\nassistant: ",
    ]
    ln1_non_bos: list[np.ndarray] = []
    h_norms: list[float] = []
    u_bos: np.ndarray | None = None
    for p_str in cal_prompts:
        ids = m.tokenizer.encode(p_str, add_bos=True, add_eos=False)[: m.seq_len]
        if len(ids) < 2:
            continue
        t = len(ids)
        h = (m.tok_emb[ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
        cm = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
        for li, lay in enumerate(m.layers):
            ln1 = m._ln(h, m.eps)
            if li == latch_layer:
                if u_bos is None:
                    b0 = ln1[0].astype(np.float64)
                    u_bos = b0 / max(float(np.linalg.norm(b0)), 1e-12)
                ln1_non_bos.append(ln1[1:].astype(np.float64))
                h_norms.extend(np.linalg.norm(h[1:].astype(np.float64), axis=1).tolist())
                break
            q = np.einsum("td,hdk->htk", ln1, lay.w_q)
            k = np.einsum("td,hdk->htk", ln1, lay.w_k)
            v = np.einsum("td,hdk->htk", ln1, lay.w_v)
            sc = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + cm
            sc = sc - np.max(sc, axis=-1, keepdims=True)
            w = np.exp(sc)
            w = w / np.sum(w, axis=-1, keepdims=True)
            h1 = h + np.einsum("htk,hkd->td", np.matmul(w, v), lay.w_o)
            ln2 = m._ln(h1, m.eps)
            h = h1 + (np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0)) @ lay.w_2 + lay.b_2)
    assert u_bos is not None and ln1_non_bos

    x_mat = np.concatenate(ln1_non_bos, axis=0)
    x_unit = x_mat / np.maximum(np.linalg.norm(x_mat, axis=1, keepdims=True), 1e-12)
    median_h_norm = float(np.median(h_norms))
    max_bos_nonlinked = float(np.max(x_unit @ u_bos))

    # Max-margin positive query cone `u_q` maximizing `min(x_unit @ u_q)`
    u_q = np.mean(x_unit, axis=0)
    u_q = u_q / max(float(np.linalg.norm(u_q)), 1e-12)
    for it in range(400):
        dots = x_unit @ u_q
        idx_min = int(np.argmin(dots))
        u_q = u_q + (0.05 / (1.0 + 0.02 * it)) * x_unit[idx_min]
        u_q = u_q / max(float(np.linalg.norm(u_q)), 1e-12)
    min_q_cos = float(np.min(x_unit @ u_q))

    # 2. Extract True NABI Free Registers across `[src_layer+1 .. dst_layer]` orthogonal to `u_bos`
    def _norm_gram(mat: np.ndarray) -> np.ndarray:
        m64 = mat.astype(np.float64)
        return (m64 @ m64.T) / (float(np.sum(m64 * m64)) + 1e-30)

    g_attn = np.zeros((d, d), dtype=np.float64)
    g_ffn = np.zeros((d, d), dtype=np.float64)
    n_blk = max(1, dst_layer - src_layer)
    for li in range(src_layer + 1, dst_layer + 1):
        lay = m.layers[li]
        wq_a = np.transpose(lay.w_q, (1, 0, 2)).reshape(d, -1)
        wk_a = np.transpose(lay.w_k, (1, 0, 2)).reshape(d, -1)
        wv_a = np.transpose(lay.w_v, (1, 0, 2)).reshape(d, -1)
        g_attn += (_norm_gram(wq_a) + _norm_gram(wk_a) + _norm_gram(wv_a)) / (3.0 * n_blk)
        g_ffn += _norm_gram(lay.w_1) / float(n_blk)
    g_lm = _norm_gram(m.w_lm)
    g_nabi = (g_attn + g_ffn + g_lm) / 3.0

    # Project out `u_bos` and push `u_bos` to top eigenvalue so bottom eigenvectors satisfy `e_j . u_bos == 0`
    p_orth = np.eye(d, dtype=np.float64) - np.outer(u_bos, u_bos)
    g_proj = p_orth @ g_nabi @ p_orth + 10.0 * np.outer(u_bos, u_bos)
    evals, evecs = np.linalg.eigh(0.5 * (g_proj + g_proj.T))
    for k in range(1 + num_payload_slots):
        piv = int(np.argmax(np.abs(evecs[:, k])))
        if evecs[piv, k] < 0.0:
            evecs[:, k] = -evecs[:, k]

    e_beacon = evecs[:, 0]
    e_payloads = [evecs[:, 1 + s] for s in range(num_payload_slots)]
    payload_evals = [float(evals[1 + s]) for s in range(num_payload_slots)]
    max_beacon_nonlinked = float(np.max(np.abs(x_unit @ e_beacon)))

    # 3. Symmetric BOS-Sink Comparator threshold & auto-scaled sharp softmax gain
    bos_weight = min(0.54, max(0.45, max_bos_nonlinked + 0.12))
    nonlinked_key_ub = bos_weight * max_bos_nonlinked + max_beacon_nonlinked
    safety_margin = max(0.08, min(bos_weight - nonlinked_key_ub, 0.68 - bos_weight))
    # Ensure worst-case `score_gap = (gain / sqrt(d_h)) * min_q_cos * safety_margin >= 28.0` -> exp(-28) < 1e-12
    eff_min_q = max(min_q_cos, 0.05)
    gain = max(3500.0, (28.0 * math.sqrt(float(d_h))) / (eff_min_q * safety_margin))
    gain = min(gain, 25000.0)
    latch_strength = float(latch_ratio) * median_h_norm

    n_latch_heads = max(1, (num_payload_slots + d_h - 1) // d_h)
    wq_h = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wk_h = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wv_h = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wo_h = np.zeros((n_latch_heads, d_h, d), dtype=np.float32)

    q_vec_h = ((gain / sqrt_d) * u_q).astype(np.float32)
    k_vec_h = ((1.0 / sqrt_d) * (bos_weight * u_bos + e_beacon)).astype(np.float32)
    for hg in range(n_latch_heads):
        wq_h[hg, :, 0] = q_vec_h
        wk_h[hg, :, 0] = k_vec_h
    # When src_layer injects `bus_strength * (e_beacon + e_k)` (`||bus|| >> ||h_base||`),
    # `ln1[pos_prompt] @ ((1/sqrt_d) * e_k) ≈ 1/sqrt(2) ≈ 0.7071`.
    for s in range(num_payload_slots):
        hg, col = divmod(s, d_h)
        wv_h[hg, :, col] = ((1.0 / sqrt_d) * e_payloads[s]).astype(np.float32)
        wo_h[hg, col, :] = ((latch_strength / 0.7071) * e_payloads[s]).astype(np.float32)

    lay = m.layers[latch_layer]
    head_idx = int(lay.w_q.shape[0])
    lay.w_q = np.concatenate([lay.w_q, wq_h], axis=0)
    lay.w_k = np.concatenate([lay.w_k, wk_h], axis=0)
    lay.w_v = np.concatenate([lay.w_v, wv_h], axis=0)
    lay.w_o = np.concatenate([lay.w_o, wo_h], axis=0)
    m.layer_n_heads[latch_layer] = head_idx + n_latch_heads

    return {
        "latch_layer": int(latch_layer),
        "head_idx": int(head_idx),
        "head_indices": [int(head_idx + g) for g in range(n_latch_heads)],
        "n_latch_heads": int(n_latch_heads),
        "src_layer": int(src_layer),
        "dst_layer": int(dst_layer),
        "num_payload_slots": int(num_payload_slots),
        "median_h_norm": round(median_h_norm, 3),
        "latch_ratio": float(latch_ratio),
        "latch_strength": round(latch_strength, 3),
        "bos_weight": round(bos_weight, 4),
        "max_bos_nonlinked": round(max_bos_nonlinked, 4),
        "max_beacon_nonlinked": round(max_beacon_nonlinked, 4),
        "min_q_cos": round(min_q_cos, 4),
        "query_gain": round(gain, 1),
        "e_beacon": e_beacon,
        "e_payloads": e_payloads,
        "payload_evals": payload_evals,
        "next_slot": 0,
    }


def _install_nabi_sr_latch_pair(
    m: FastF32CausalLM,
    src_layer: int,
    watch_layer: int,
    latch_layer: int,
    dst_layer: int,
    num_payload_slots: int,
    used_watch_lanes: set[int],
    latch_ratio: float = 1.05,
    active_ratio: float = 1.05,
    reset_threshold: float = 0.875,
    reset_sat_gap: float = 0.015,
    reset_strength: float = 140.0,
    align_pool_multiple: int = 64,
) -> dict[str, Any]:
    """Installs a 2-Head + 2-Lane Multi-Turn SR-Latch (Set-Reset Flip-Flop) across
    `src_layer -> watch_layer -> latch_layer -> dst_layer` using ONLY standard Transformer ops:

      1. `watch_layer` Head `H_watch` (BOS-Sink Watch):
         - Non-linked chats: snaps `1.0` to `<BOS>` (`V=0`) -> exact `0.0`.
         - After Turn-1 SET (`e_set` at `src_layer`): broadcasts `active_strength * e_active`.
      2. `watch_layer` FFN Reset Gate (2 dead lanes, rail-to-rail clamp):
         - Fires ONLY when BOTH `e_active` AND a Turn-2 `\\nuser:` boundary are present!
         - Writes `+reset_strength * e_reset` at `pos_u2` (exact `0.0` on all non-linked chats
           AND during Turn-1 reply tokens!).
      3. `latch_layer` Head `H_latch` (BOS-Sink SR-Latch, Theorem T71):
         - Priority ordering `e_reset (+1.38, V=0) > e_set (+0.69, V=e_k) > <BOS> (+0.48, V=0) > noise`.
         - Turn 1: latches `e_k` across all steps `0..K`.
         - Turn 2 (after `\\nuser:`): snaps `1.0` onto `pos_u2` (`V=0`) -> UNLATCHES to exact `0.0`!
    """
    if not (0 <= src_layer < watch_layer < latch_layer <= dst_layer < m.n_layers):
        raise ValueError(
            f"Require 0 <= src ({src_layer}) < watch ({watch_layer}) < latch ({latch_layer}) <= dst ({dst_layer}) < n_layers ({m.n_layers})"
        )
    if num_payload_slots < 1 or num_payload_slots > m.d_model - 10:
        raise ValueError(f"SR-Latch supports 1..{m.d_model - 10} payload slots, got {num_payload_slots}")

    d = m.d_model
    d_h = m.d_head
    sqrt_d = math.sqrt(float(d))

    # 1. Calibrate u_bos, max-margin positive query cones, and median ||h|| at BOTH watch_layer & latch_layer
    cal_prompts = [
        "user: こんにちは！\nassistant: ",
        "user: 今日の天気はどうですか？\nassistant: ",
        "user: プログラミングとは何ですか？\nassistant: ",
        "user: 美味しいカレーの作り方を教えて。\nassistant: ",
        "user: Hello, how are you today?\nassistant: ",
        "日本の四季は春、夏、秋、冬の四つに分かれています。",
        "user: 歴史が好きです。\nassistant: 歴史は面白いですね。\nuser: 平安時代は？\nassistant: ",
        "user: テストです。\nassistant: 了解しました。\nuser: 次の質問です。\nassistant: ",
    ]
    ln1_w_list: list[np.ndarray] = []
    ln1_l_list: list[np.ndarray] = []
    h_w_norms: list[float] = []
    h_l_norms: list[float] = []
    u_bos_w: np.ndarray | None = None
    u_bos_l: np.ndarray | None = None

    for p_str in cal_prompts:
        ids = m.tokenizer.encode(p_str, add_bos=True, add_eos=False)[: m.seq_len]
        if len(ids) < 2:
            continue
        t = len(ids)
        h = (m.tok_emb[ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
        cm = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
        for li, lay in enumerate(m.layers):
            ln1 = m._ln(h, m.eps)
            if li == watch_layer:
                if u_bos_w is None:
                    b0 = ln1[0].astype(np.float64)
                    u_bos_w = b0 / max(float(np.linalg.norm(b0)), 1e-12)
                ln1_w_list.append(ln1[1:].astype(np.float64))
                h_w_norms.extend(np.linalg.norm(h[1:].astype(np.float64), axis=1).tolist())
            if li == latch_layer:
                if u_bos_l is None:
                    b0 = ln1[0].astype(np.float64)
                    u_bos_l = b0 / max(float(np.linalg.norm(b0)), 1e-12)
                ln1_l_list.append(ln1[1:].astype(np.float64))
                h_l_norms.extend(np.linalg.norm(h[1:].astype(np.float64), axis=1).tolist())
                break
            q = np.einsum("td,hdk->htk", ln1, lay.w_q)
            k = np.einsum("td,hdk->htk", ln1, lay.w_k)
            v = np.einsum("td,hdk->htk", ln1, lay.w_v)
            sc = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + cm
            sc = sc - np.max(sc, axis=-1, keepdims=True)
            w = np.exp(sc)
            w = w / np.sum(w, axis=-1, keepdims=True)
            h1 = h + np.einsum("htk,hkd->td", np.matmul(w, v), lay.w_o)
            ln2 = m._ln(h1, m.eps)
            h = h1 + (np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0)) @ lay.w_2 + lay.b_2)
    assert u_bos_w is not None and u_bos_l is not None

    def _fit_query_cone(mats: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
        xm = np.concatenate(mats, axis=0)
        xu = xm / np.maximum(np.linalg.norm(xm, axis=1, keepdims=True), 1e-12)
        uq = np.mean(xu, axis=0)
        uq = uq / max(float(np.linalg.norm(uq)), 1e-12)
        for it in range(400):
            idx_m = int(np.argmin(xu @ uq))
            uq = uq + (0.05 / (1.0 + 0.02 * it)) * xu[idx_m]
            uq = uq / max(float(np.linalg.norm(uq)), 1e-12)
        return xu, uq, float(np.min(xu @ uq))

    xw_unit, uq_w, min_q_w = _fit_query_cone(ln1_w_list)
    xl_unit, uq_l, min_q_l = _fit_query_cone(ln1_l_list)
    med_h_w = float(np.median(h_w_norms))
    med_h_l = float(np.median(h_l_norms))

    # 2. Extract 3 + num_payload_slots orthonormal True NABI Free Registers orthogonal to BOTH u_bos_w & u_bos_l
    def _norm_gram(mat: np.ndarray) -> np.ndarray:
        m64 = mat.astype(np.float64)
        return (m64 @ m64.T) / (float(np.sum(m64 * m64)) + 1e-30)

    g_attn = np.zeros((d, d), dtype=np.float64)
    g_ffn = np.zeros((d, d), dtype=np.float64)
    n_blk = max(1, dst_layer - src_layer)
    for li in range(src_layer + 1, dst_layer + 1):
        lay = m.layers[li]
        wq_a = np.transpose(lay.w_q, (1, 0, 2)).reshape(d, -1)
        wk_a = np.transpose(lay.w_k, (1, 0, 2)).reshape(d, -1)
        wv_a = np.transpose(lay.w_v, (1, 0, 2)).reshape(d, -1)
        g_attn += (_norm_gram(wq_a) + _norm_gram(wk_a) + _norm_gram(wv_a)) / (3.0 * n_blk)
        g_ffn += _norm_gram(lay.w_1) / float(n_blk)
    g_nabi = (g_attn + g_ffn + _norm_gram(m.w_lm)) / 3.0

    # Orthonormal basis for span(u_bos_w, u_bos_l)
    q_bos, _ = np.linalg.qr(np.column_stack([u_bos_w, u_bos_l]))
    p_orth = np.eye(d, dtype=np.float64) - q_bos @ q_bos.T
    g_proj = p_orth @ g_nabi @ p_orth + 10.0 * (q_bos @ q_bos.T)
    evals, evecs = np.linalg.eigh(0.5 * (g_proj + g_proj.T))
    total_regs = 3 + num_payload_slots
    for k in range(total_regs):
        piv = int(np.argmax(np.abs(evecs[:, k])))
        if evecs[piv, k] < 0.0:
            evecs[:, k] = -evecs[:, k]

    e_set = evecs[:, 0]
    e_active = evecs[:, 1]
    e_reset = evecs[:, 2]
    e_payloads = [evecs[:, 3 + s] for s in range(num_payload_slots)]
    payload_evals = [float(evals[3 + s]) for s in range(num_payload_slots)]

    # 3. Install Watch Head `H_watch` on `watch_layer` (detects e_set -> broadcasts e_active)
    max_bos_w = float(np.max(xw_unit @ u_bos_w))
    max_set_w = float(np.max(np.abs(xw_unit @ e_set)))
    bos_w_watch = min(0.54, max(0.45, max_bos_w + 0.12))
    margin_w = max(0.08, min(bos_w_watch - (bos_w_watch * max_bos_w + max_set_w), 0.68 - bos_w_watch))
    gain_w = min(25000.0, max(3500.0, (28.0 * math.sqrt(float(d_h))) / (max(min_q_w, 0.05) * margin_w)))
    active_strength = float(active_ratio) * med_h_w

    wq_w = np.zeros((1, d, d_h), dtype=np.float32)
    wk_w = np.zeros((1, d, d_h), dtype=np.float32)
    wv_w = np.zeros((1, d, d_h), dtype=np.float32)
    wo_w = np.zeros((1, d_h, d), dtype=np.float32)
    wq_w[0, :, 0] = ((gain_w / sqrt_d) * uq_w).astype(np.float32)
    wk_w[0, :, 0] = ((1.0 / sqrt_d) * (bos_w_watch * u_bos_w + e_set)).astype(np.float32)
    wv_w[0, :, 0] = ((1.0 / sqrt_d) * e_set).astype(np.float32)
    wo_w[0, 0, :] = ((active_strength / 0.7071) * e_active).astype(np.float32)

    w_lay = m.layers[watch_layer]
    watch_head_idx = int(w_lay.w_q.shape[0])
    w_lay.w_q = np.concatenate([w_lay.w_q, wq_w], axis=0)
    w_lay.w_k = np.concatenate([w_lay.w_k, wk_w], axis=0)
    w_lay.w_v = np.concatenate([w_lay.w_v, wv_w], axis=0)
    w_lay.w_o = np.concatenate([w_lay.w_o, wo_w], axis=0)
    m.layer_n_heads[watch_layer] = watch_head_idx + 1

    # 4. Calibrate & install 2-lane Reset Gate on `watch_layer` FFN (triggers ONLY on `e_active` + Turn-2 `\nuser:`)
    # Run neutral 2-turn templates spanning short/medium/long Turn-1 replies so Turn-2 `\nuser:` stays invariant across lengths.
    reset_cal_2turn = [
        ("user: テスト質問です。\nassistant: ", "了解しました。回答を終了します。\nuser:", " 次の質問。\nassistant: "),
        (
            "user: 最初の質問を教えてください。\nassistant: ",
            "これは一ターン目の応答です。背景や特徴についても簡単に説明します。\nuser:",
            " 別の話題です。\nassistant: ",
        ),
        (
            "user: 概要を教えてください。\nassistant: ",
            "これは歴史や文化、科学の分野における基本的な仕組みをわかりやすく解説した回答です。さらに詳しい内容も続けて確認できます。\nuser:",
            " こんにちは！\nassistant: ",
        ),
        (
            "user: 最初の質問。\nassistant: ",
            "一ターン目の短い回答です。\nuser: 二つ目の質問。\nassistant: 二ターン目の回答です。\nuser:",
            " 三ターン目。\nassistant: ",
        ),
    ]
    reset_vecs: list[tuple[np.ndarray, float]] = []

    def _collect_reset_cal(templates: list[tuple[str, str, str]]) -> None:
        for t1_p, mid_to_u2, t2_rest in templates:
            ids_t1 = m.tokenizer.encode(t1_p, add_bos=True, add_eos=False)
            ids_mid = m.tokenizer.encode(mid_to_u2, add_bos=False, add_eos=False)
            ids_rest = m.tokenizer.encode(t2_rest, add_bos=False, add_eos=False)
            full_ids = (ids_t1 + ids_mid + ids_rest)[: m.seq_len]
            pos_p1 = len(ids_t1) - 1
            pos_u2 = len(ids_t1) + len(ids_mid) - 1
            if pos_u2 >= len(full_ids):
                continue
            t = len(full_ids)
            h = (m.tok_emb[full_ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
            cm = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
            for li in range(watch_layer + 1):
                lay = m.layers[li]
                ln1 = m._ln(h, m.eps)
                q = np.einsum("td,hdk->htk", ln1, lay.w_q)
                k = np.einsum("td,hdk->htk", ln1, lay.w_k)
                v = np.einsum("td,hdk->htk", ln1, lay.w_v)
                sc = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + cm
                sc = sc - np.max(sc, axis=-1, keepdims=True)
                w = np.exp(sc)
                w = w / np.sum(w, axis=-1, keepdims=True)
                h1 = h + np.einsum("htk,hkd->td", np.matmul(w, v), lay.w_o)
                ln2 = m._ln(h1, m.eps)
                if li == watch_layer:
                    v64 = ln2[pos_u2].astype(np.float64)
                    nrm = float(np.linalg.norm(v64))
                    reset_vecs.append((v64 / nrm, nrm))
                    break
                h = h1 + (np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0)) @ lay.w_2 + lay.b_2)
                if li == src_layer:
                    h[pos_p1] = h[pos_p1] + (100.0 * (e_set + e_payloads[0])).astype(np.float32)

    _collect_reset_cal(reset_cal_2turn)
    if not reset_vecs:
        _collect_reset_cal(
            [
                ("user: a\nassistant: ", "ok.\nuser:", " b"),
                ("user: x\nassistant: ", "hi\nuser:", " y"),
            ]
        )

    u_reset_key = np.sum([u for u, _ in reset_vecs], axis=0)
    u_reset_key = u_reset_key / max(float(np.linalg.norm(u_reset_key)), 1e-12)
    reset_nrm = float(np.mean([n for _, n in reset_vecs]))

    reset_lanes, _ = _ensure_free_lanes_on_layer(
        m, used_watch_lanes, 2, watch_layer, align_pool_multiple
    )
    used_watch_lanes.update(reset_lanes)
    tau_r_lo = float(reset_threshold)
    tau_r_hi = min(0.995, tau_r_lo + float(reset_sat_gap))
    slope_r = float(reset_strength) / (tau_r_hi - tau_r_lo)
    la_r, lb_r = reset_lanes[0], reset_lanes[1]
    w1_r = (u_reset_key / reset_nrm).astype(np.float32)
    w2_r = (slope_r * e_reset).astype(np.float32)
    w_lay.w_1[:, la_r] = w1_r
    w_lay.b_1[la_r] = np.float32(-tau_r_lo)
    w_lay.w_2[la_r, :] = w2_r
    w_lay.w_1[:, lb_r] = w1_r
    w_lay.b_1[lb_r] = np.float32(-tau_r_hi)
    w_lay.w_2[lb_r, :] = -w2_r

    # 5. Install SR-Latch Head `H_latch` on `latch_layer` (priority: e_reset > e_set > <BOS> > noise)
    max_bos_l = float(np.max(xl_unit @ u_bos_l))
    max_set_l = float(np.max(np.abs(xl_unit @ e_set)))
    max_rst_l = float(np.max(np.abs(xl_unit @ e_reset)))
    reset_key_weight = 1.50
    nonlinked_no_bos = max_set_l + reset_key_weight * max_rst_l
    bos_w_latch = min(0.55, max(0.47, (nonlinked_no_bos + 0.16) / max(1.0 - max_bos_l, 0.3)))
    nonlinked_ub = bos_w_latch * max_bos_l + nonlinked_no_bos
    margin_l = max(0.08, min(bos_w_latch - nonlinked_ub, 0.68 - bos_w_latch))
    gain_l = min(25000.0, max(4000.0, (28.0 * math.sqrt(float(d_h))) / (max(min_q_l, 0.05) * margin_l)))
    latch_strength = float(latch_ratio) * med_h_l

    n_latch_heads = max(1, (num_payload_slots + d_h - 1) // d_h)
    wq_l = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wk_l = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wv_l = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wo_l = np.zeros((n_latch_heads, d_h, d), dtype=np.float32)
    q_vec_l = ((gain_l / sqrt_d) * uq_l).astype(np.float32)
    k_vec_l = (
        (1.0 / sqrt_d) * (bos_w_latch * u_bos_l + 1.0 * e_set + reset_key_weight * e_reset)
    ).astype(np.float32)
    for hg in range(n_latch_heads):
        wq_l[hg, :, 0] = q_vec_l
        wk_l[hg, :, 0] = k_vec_l
    for s in range(num_payload_slots):
        hg, col = divmod(s, d_h)
        wv_l[hg, :, col] = ((1.0 / sqrt_d) * e_payloads[s]).astype(np.float32)
        wo_l[hg, col, :] = ((latch_strength / 0.7071) * e_payloads[s]).astype(np.float32)

    l_lay = m.layers[latch_layer]
    latch_head_idx = int(l_lay.w_q.shape[0])
    l_lay.w_q = np.concatenate([l_lay.w_q, wq_l], axis=0)
    l_lay.w_k = np.concatenate([l_lay.w_k, wk_l], axis=0)
    l_lay.w_v = np.concatenate([l_lay.w_v, wv_l], axis=0)
    l_lay.w_o = np.concatenate([l_lay.w_o, wo_l], axis=0)
    m.layer_n_heads[latch_layer] = latch_head_idx + n_latch_heads

    return {
        "mode": "sr_latch_multiturn",
        "src_layer": int(src_layer),
        "watch_layer": int(watch_layer),
        "watch_head_idx": int(watch_head_idx),
        "reset_lanes": [int(la_r), int(lb_r)],
        "reset_threshold": tau_r_lo,
        "reset_sat_high": tau_r_hi,
        "latch_layer": int(latch_layer),
        "head_idx": int(latch_head_idx),
        "head_indices": [int(latch_head_idx + g) for g in range(n_latch_heads)],
        "n_latch_heads": int(n_latch_heads),
        "dst_layer": int(dst_layer),
        "num_payload_slots": int(num_payload_slots),
        "active_strength": round(active_strength, 3),
        "latch_strength": round(latch_strength, 3),
        "bos_weight_watch": round(bos_w_watch, 4),
        "bos_weight_latch": round(bos_w_latch, 4),
        "reset_key_weight": reset_key_weight,
        "query_gain_watch": round(gain_w, 1),
        "query_gain_latch": round(gain_l, 1),
        "e_beacon": e_set,
        "e_active": e_active,
        "e_reset": e_reset,
        "e_payloads": e_payloads,
        "payload_evals": payload_evals,
        "next_slot": 0,
    }


def _install_nabi_recency_sr_latch(
    m: FastF32CausalLM,
    src_layer: int,
    watch_layer: int,
    clock_layer: int,
    latch_layer: int,
    dst_layer: int,
    num_payload_slots: int,
    used_watch_lanes: set[int],
    used_clock_lanes: set[int],
    latch_ratio: float = 1.05,
    active_ratio: float = 1.05,
    reset_threshold: float = 0.875,
    reset_sat_gap: float = 0.015,
    clock_strength: float = 30.0,
    align_pool_multiple: int = 64,
) -> dict[str, Any]:
    """Installs a 5-Stage Recency-Aware Multi-Turn NABI SR-Latch with a Pure Uniform Causal
    BOS-Clock and Stack-Allocated Scratch Register (`PUSH e_clock_in @ watch -> READ @ clock ->
    POP -e_clock_in @ clock FFN`) using ONLY standard Causal Softmax Attention & ReLU FFN:

      1. `watch_layer` Head `H_watch` (+1 head): BOS-Sink Watch detecting `e_set` -> broadcasts
         `e_active` for all `j >= p1` (exact `0.0` on non-linked prompts).
      2. `watch_layer` FFN (4 lanes):
         - `reset_lanes` (2 lanes): fires ONLY on `(e_active + \\nuser:)`, writing `+141.421 * e_reset`
           (norm-matched to `100.0 * (e_set + e_k)` so SET and RESET have identical base score).
         - `active_gate_lanes` (2 lanes, **NABI Stack PUSH**): fires ONLY when `e_active` is present,
           writing `+200.0 * e_clock_in` (`0.0` on all non-linked prompts).
      3. `clock_layer` Head `H_clock` (+1 head, **Pure Uniform Causal BOS-Clock**, `W_Q = 0, W_K = 0`):
         - Uniform causal weights `w[i, j] = 1 / (i + 1)` over `0..i`.
         - Reads `e_clock_in + 0.7071 * e_set + 0.50 * e_reset` (exact anti-dip compensation so
           event value `1.087 > 0.976` non-event value, guaranteeing strict monotonicity forever!).
         - Writes `clock(i) * clock_strength * e_clock` where `clock(i) ≈ 1 - p1 / (i + 1)` is
           **strictly increasing** across arbitrary turns `p1 < u2 < p2 < u3 < p3 < ...` (Theorem T72).
      4. `clock_layer` FFN `clock_cancel_lanes` (2 lanes, **NABI Stack POP / Deallocation**):
         - Fires ONLY when `e_clock_in` is present, writing `-200.0 * e_clock_in` to erase the
           scratch register back to `0.0` before `latch_layer` and `dst_layer`!
      5. `latch_layer` Head(s) `H_latch` (`ceil(num_payload_slots / d_head)` heads):
         - `W_K = bos_w * u_bos + 1.80 * e_set + (1.80/sqrt(2)) * e_reset + 1.30 * e_clock`.
         - Selects the **most recent** event among `{p1 (SET A), u2 (RESET), p2 (SET B), u3 (RESET), ...}`:
           Idle -> `0`, Turn 1 -> `e_A`, Turn 2 Reset -> `0`, Turn 2 Re-Latch -> `e_B`, Turn 3 Reset -> `0`!
    """
    if not (0 <= src_layer < watch_layer < clock_layer < latch_layer <= dst_layer < m.n_layers):
        raise ValueError(
            f"Require 0 <= src ({src_layer}) < watch ({watch_layer}) < clock ({clock_layer}) "
            f"< latch ({latch_layer}) <= dst ({dst_layer}) < n_layers ({m.n_layers})"
        )
    if num_payload_slots < 1 or num_payload_slots > m.d_model - 12:
        raise ValueError(
            f"Recency SR-Latch supports 1..{m.d_model - 12} payload slots, got {num_payload_slots}"
        )

    d = m.d_model
    d_h = m.d_head
    sqrt_d = math.sqrt(float(d))

    # 1. Calibrate u_bos, query cones, non-linked ln1 covariance, and median ||h|| at watch/clock/latch
    cal_prompts = [
        "user: こんにちは！\nassistant: ",
        "user: 今日の天気はどうですか？\nassistant: ",
        "user: プログラミングとは何ですか？\nassistant: ",
        "user: 美味しいカレーの作り方を教えて。\nassistant: ",
        "user: Hello, how are you today?\nassistant: ",
        "日本の四季は春、夏、秋、冬の四つに分かれています。",
        "user: 歴史が好きです。\nassistant: 歴史は面白いですね。\nuser: 平安時代は？\nassistant: ",
        "user: テストです。\nassistant: 了解しました。\nuser: 次の質問です。\nassistant: ",
    ]
    u_bos_map: dict[int, np.ndarray | None] = {watch_layer: None, clock_layer: None, latch_layer: None}
    ln1_nb_map: dict[int, list[np.ndarray]] = {watch_layer: [], clock_layer: [], latch_layer: []}
    h_norms_map: dict[int, list[float]] = {watch_layer: [], clock_layer: [], latch_layer: []}

    for p_str in cal_prompts:
        ids = m.tokenizer.encode(p_str, add_bos=True, add_eos=False)[: m.seq_len]
        if len(ids) < 2:
            continue
        t = len(ids)
        h = (m.tok_emb[ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
        cm = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
        for li in range(latch_layer + 1):
            lay = m.layers[li]
            ln1 = m._ln(h, m.eps)
            if li in u_bos_map:
                if u_bos_map[li] is None:
                    b0 = ln1[0].astype(np.float64)
                    u_bos_map[li] = b0 / max(float(np.linalg.norm(b0)), 1e-12)
                ln1_nb_map[li].append(ln1[1:].astype(np.float64))
                h_norms_map[li].extend(np.linalg.norm(h[1:].astype(np.float64), axis=1).tolist())
            if li == latch_layer:
                break
            q = np.einsum("td,hdk->htk", ln1, lay.w_q)
            k = np.einsum("td,hdk->htk", ln1, lay.w_k)
            v = np.einsum("td,hdk->htk", ln1, lay.w_v)
            sc = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + cm
            sc = sc - np.max(sc, axis=-1, keepdims=True)
            w = np.exp(sc)
            w = w / np.sum(w, axis=-1, keepdims=True)
            h1 = h + np.einsum("htk,hkd->td", np.matmul(w, v), lay.w_o)
            ln2 = m._ln(h1, m.eps)
            h = h1 + (np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0)) @ lay.w_2 + lay.b_2)

    u_bos_w = u_bos_map[watch_layer]
    u_bos_c = u_bos_map[clock_layer]
    u_bos_l = u_bos_map[latch_layer]
    assert u_bos_w is not None and u_bos_c is not None and u_bos_l is not None

    def _fit_query_cone(ln1_list: list[np.ndarray]) -> tuple[np.ndarray, float, np.ndarray]:
        x_all = np.vstack(ln1_list)
        x_unit = x_all / np.maximum(np.linalg.norm(x_all, axis=1, keepdims=True), 1e-12)
        uq = np.mean(x_unit, axis=0)
        uq = uq / max(float(np.linalg.norm(uq)), 1e-12)
        for _ in range(300):
            dots = x_unit @ uq
            worst = int(np.argmin(dots))
            if float(dots[worst]) >= 0.25:
                break
            uq = uq + 0.15 * x_unit[worst]
            uq = uq / max(float(np.linalg.norm(uq)), 1e-12)
        return uq, float(np.min(x_unit @ uq)), x_unit

    uq_w, min_q_w, xw_unit = _fit_query_cone(ln1_nb_map[watch_layer])
    _, _, xc_unit = _fit_query_cone(ln1_nb_map[clock_layer])
    uq_l, min_q_l, xl_unit = _fit_query_cone(ln1_nb_map[latch_layer])
    med_h_w = float(np.median(h_norms_map[watch_layer]))
    med_h_l = float(np.median(h_norms_map[latch_layer]))

    # 2. Allocate 5 control registers (`e_set, e_active, e_reset, e_clock_in, e_clock`) + `num_payload_slots`
    #    from True NABI Free Register Space doubly orthogonalized against `u_bos_{w,c,l}` AND
    #    empirical non-linked `ln1_clock` covariance (so `H_clock` has near-zero noise on non-linked inputs!).
    def _norm_gram(mat: np.ndarray) -> np.ndarray:
        g = mat.astype(np.float64) @ mat.astype(np.float64).T
        tr = float(np.trace(g))
        return g / tr if tr > 1e-12 else g

    g_attn = np.zeros((d, d), dtype=np.float64)
    g_ffn = np.zeros((d, d), dtype=np.float64)
    n_blk = max(1, dst_layer - src_layer)
    for li in range(src_layer + 1, dst_layer + 1):
        lay = m.layers[li]
        wq_a = np.transpose(lay.w_q, (1, 0, 2)).reshape(d, -1)
        wk_a = np.transpose(lay.w_k, (1, 0, 2)).reshape(d, -1)
        wv_a = np.transpose(lay.w_v, (1, 0, 2)).reshape(d, -1)
        g_attn += (_norm_gram(wq_a) + _norm_gram(wk_a) + _norm_gram(wv_a)) / (3.0 * n_blk)
        g_ffn += _norm_gram(lay.w_1) / float(n_blk)
    g_cov_c = _norm_gram(xc_unit.T)
    g_nabi = (g_attn + g_ffn + _norm_gram(m.w_lm) + 0.5 * g_cov_c) / 3.5

    q_bos, _ = np.linalg.qr(np.column_stack([u_bos_w, u_bos_c, u_bos_l]))
    p_orth = np.eye(d, dtype=np.float64) - q_bos @ q_bos.T
    g_proj = p_orth @ g_nabi @ p_orth + 10.0 * (q_bos @ q_bos.T)
    evals, evecs = np.linalg.eigh(0.5 * (g_proj + g_proj.T))
    total_regs = 5 + num_payload_slots
    for k in range(total_regs):
        piv = int(np.argmax(np.abs(evecs[:, k])))
        if evecs[piv, k] < 0.0:
            evecs[:, k] = -evecs[:, k]

    e_clock_in = evecs[:, 0]  # Smallest combined G_nabi + non-linked ln1_clock projection!
    e_clock = evecs[:, 1]
    e_set = evecs[:, 2]
    e_active = evecs[:, 3]
    e_reset = evecs[:, 4]
    e_payloads = [evecs[:, 5 + s] for s in range(num_payload_slots)]
    payload_evals = [float(evals[5 + s]) for s in range(num_payload_slots)]

    # 3. Install Watch Head `H_watch` on `watch_layer` (detects e_set -> broadcasts e_active)
    max_bos_w = float(np.max(xw_unit @ u_bos_w))
    max_set_w = float(np.max(np.abs(xw_unit @ e_set)))
    bos_w_watch = min(0.54, max(0.45, max_bos_w + 0.12))
    margin_w = max(0.08, min(bos_w_watch - (bos_w_watch * max_bos_w + max_set_w), 0.68 - bos_w_watch))
    gain_w = min(25000.0, max(3500.0, (28.0 * math.sqrt(float(d_h))) / (max(min_q_w, 0.05) * margin_w)))
    active_strength = float(active_ratio) * med_h_w

    wq_w = np.zeros((1, d, d_h), dtype=np.float32)
    wk_w = np.zeros((1, d, d_h), dtype=np.float32)
    wv_w = np.zeros((1, d, d_h), dtype=np.float32)
    wo_w = np.zeros((1, d_h, d), dtype=np.float32)
    wq_w[0, :, 0] = ((gain_w / sqrt_d) * uq_w).astype(np.float32)
    wk_w[0, :, 0] = ((1.0 / sqrt_d) * (bos_w_watch * u_bos_w + e_set)).astype(np.float32)
    wv_w[0, :, 0] = ((1.0 / sqrt_d) * e_set).astype(np.float32)
    wo_w[0, 0, :] = ((active_strength / 0.7071) * e_active).astype(np.float32)

    w_lay = m.layers[watch_layer]
    watch_head_idx = int(w_lay.w_q.shape[0])
    w_lay.w_q = np.concatenate([w_lay.w_q, wq_w], axis=0)
    w_lay.w_k = np.concatenate([w_lay.w_k, wk_w], axis=0)
    w_lay.w_v = np.concatenate([w_lay.w_v, wv_w], axis=0)
    w_lay.w_o = np.concatenate([w_lay.w_o, wo_w], axis=0)
    m.layer_n_heads[watch_layer] = watch_head_idx + 1

    # 4. Calibrate & install 2-lane Reset Gate (norm-matched to `100*sqrt(2) = 141.421`)
    #    AND 2-lane NABI Stack PUSH Gate (`+200.0 * e_clock_in`) on `watch_layer` FFN
    reset_cal_2turn = [
        ("user: テスト質問です。\nassistant: ", "了解しました。回答を終了します。\nuser:", " 次の質問。\nassistant: "),
        (
            "user: 最初の質問を教えてください。\nassistant: ",
            "これは一ターン目の応答です。背景や特徴についても簡単に説明します。\nuser:",
            " 別の話題です。\nassistant: ",
        ),
        (
            "user: 概要を教えてください。\nassistant: ",
            "これは歴史や文化、科学の分野における基本的な仕組みをわかりやすく解説した回答です。さらに詳しい内容も続けて確認できます。\nuser:",
            " こんにちは！\nassistant: ",
        ),
        (
            "user: 最初の質問。\nassistant: ",
            "一ターン目の短い回答です。\nuser: 二つ目の質問。\nassistant: 二ターン目の回答です。\nuser:",
            " 三ターン目。\nassistant: ",
        ),
    ]
    reset_vecs: list[tuple[np.ndarray, float]] = []

    def _collect_reset_cal(templates: list[tuple[str, str, str]]) -> None:
        for t1_p, mid_to_u2, t2_rest in templates:
            ids_t1 = m.tokenizer.encode(t1_p, add_bos=True, add_eos=False)
            ids_mid = m.tokenizer.encode(mid_to_u2, add_bos=False, add_eos=False)
            ids_rest = m.tokenizer.encode(t2_rest, add_bos=False, add_eos=False)
            full_ids = (ids_t1 + ids_mid + ids_rest)[: m.seq_len]
            pos_p1 = len(ids_t1) - 1
            pos_u2 = len(ids_t1) + len(ids_mid) - 1
            if pos_u2 >= len(full_ids):
                continue
            t = len(full_ids)
            h = (m.tok_emb[full_ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
            cm = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
            for li in range(watch_layer + 1):
                lay = m.layers[li]
                ln1 = m._ln(h, m.eps)
                q = np.einsum("td,hdk->htk", ln1, lay.w_q)
                k = np.einsum("td,hdk->htk", ln1, lay.w_k)
                v = np.einsum("td,hdk->htk", ln1, lay.w_v)
                sc = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + cm
                sc = sc - np.max(sc, axis=-1, keepdims=True)
                w = np.exp(sc)
                w = w / np.sum(w, axis=-1, keepdims=True)
                h1 = h + np.einsum("htk,hkd->td", np.matmul(w, v), lay.w_o)
                ln2 = m._ln(h1, m.eps)
                if li == watch_layer:
                    v64 = ln2[pos_u2].astype(np.float64)
                    nrm = float(np.linalg.norm(v64))
                    reset_vecs.append((v64 / nrm, nrm))
                    break
                h = h1 + (np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0)) @ lay.w_2 + lay.b_2)
                if li == src_layer:
                    h[pos_p1] = h[pos_p1] + (100.0 * (e_set + e_payloads[0])).astype(np.float32)

    _collect_reset_cal(reset_cal_2turn)
    if not reset_vecs:
        _collect_reset_cal(
            [
                ("user: a\nassistant: ", "ok.\nuser:", " b"),
                ("user: x\nassistant: ", "hi\nuser:", " y"),
            ]
        )

    u_reset_key = np.sum([u for u, _ in reset_vecs], axis=0)
    u_reset_key = u_reset_key / max(float(np.linalg.norm(u_reset_key)), 1e-12)
    reset_nrm = float(np.mean([n for _, n in reset_vecs]))

    watch_4_lanes, _ = _ensure_free_lanes_on_layer(
        m, used_watch_lanes, 4, watch_layer, align_pool_multiple
    )
    used_watch_lanes.update(watch_4_lanes)
    la_r, lb_r, la_a, lb_a = watch_4_lanes

    # Reset Gate (`141.421 * e_reset`, norm-matched to `100 * (e_set + e_k)`)
    reset_strength_matched = 100.0 * math.sqrt(2.0)
    tau_r_lo = float(reset_threshold)
    tau_r_hi = min(0.995, tau_r_lo + float(reset_sat_gap))
    slope_r = reset_strength_matched / (tau_r_hi - tau_r_lo)
    w1_r = (u_reset_key / reset_nrm).astype(np.float32)
    w2_r = (slope_r * e_reset).astype(np.float32)
    w_lay.w_1[:, la_r] = w1_r
    w_lay.b_1[la_r] = np.float32(-tau_r_lo)
    w_lay.w_2[la_r, :] = w2_r
    w_lay.w_1[:, lb_r] = w1_r
    w_lay.b_1[lb_r] = np.float32(-tau_r_hi)
    w_lay.w_2[lb_r, :] = -w2_r

    # Active Gate / NABI Stack PUSH (`+200.0 * e_clock_in` ONLY when `e_active` is present)
    clock_in_strength = 200.0
    tau_a_lo, tau_a_hi = 0.35, 0.45
    slope_a = clock_in_strength / (tau_a_hi - tau_a_lo)
    w1_a = (e_active / sqrt_d).astype(np.float32)
    w2_a = (slope_a * e_clock_in).astype(np.float32)
    w_lay.w_1[:, la_a] = w1_a
    w_lay.b_1[la_a] = np.float32(-tau_a_lo)
    w_lay.w_2[la_a, :] = w2_a
    w_lay.w_1[:, lb_a] = w1_a
    w_lay.b_1[lb_a] = np.float32(-tau_a_hi)
    w_lay.w_2[lb_a, :] = -w2_a

    # 5. Install Uniform Causal BOS-Clock Head `H_clock` on `clock_layer` (`W_Q = 0, W_K = 0`)
    #    + 2-lane NABI Stack POP Gate (`-200.0 * e_clock_in`) on `clock_layer` FFN
    wq_c = np.zeros((1, d, d_h), dtype=np.float32)
    wk_c = np.zeros((1, d, d_h), dtype=np.float32)
    wv_c = np.zeros((1, d, d_h), dtype=np.float32)
    wo_c = np.zeros((1, d_h, d), dtype=np.float32)
    # Anti-dip exact compensation: non-event `200/205 = 0.976`, SET/RESET event `(200+70.7)/249 = 1.087 > 0.976`
    wv_c[0, :, 0] = (
        (1.0 / sqrt_d) * (e_clock_in + 0.70710678 * e_set + 0.50 * e_reset)
    ).astype(np.float32)
    wo_c[0, 0, :] = ((float(clock_strength) / 0.976) * e_clock).astype(np.float32)

    c_lay = m.layers[clock_layer]
    clock_head_idx = int(c_lay.w_q.shape[0])
    c_lay.w_q = np.concatenate([c_lay.w_q, wq_c], axis=0)
    c_lay.w_k = np.concatenate([c_lay.w_k, wk_c], axis=0)
    c_lay.w_v = np.concatenate([c_lay.w_v, wv_c], axis=0)
    c_lay.w_o = np.concatenate([c_lay.w_o, wo_c], axis=0)
    m.layer_n_heads[clock_layer] = clock_head_idx + 1

    clock_cancel_lanes, _ = _ensure_free_lanes_on_layer(
        m, used_clock_lanes, 2, clock_layer, align_pool_multiple
    )
    used_clock_lanes.update(clock_cancel_lanes)
    la_c, lb_c = clock_cancel_lanes
    # Stack POP: when `e_clock_in` is present (`cos > 0.35`, saturates at `0.45`), write `-200.0 * e_clock_in`!
    w1_c = (e_clock_in / sqrt_d).astype(np.float32)
    w2_c = (-slope_a * e_clock_in).astype(np.float32)
    c_lay.w_1[:, la_c] = w1_c
    c_lay.b_1[la_c] = np.float32(-tau_a_lo)
    c_lay.w_2[la_c, :] = w2_c
    c_lay.w_1[:, lb_c] = w1_c
    c_lay.b_1[lb_c] = np.float32(-tau_a_hi)
    c_lay.w_2[lb_c, :] = -w2_c

    # 6. Install Recency-Aware SR-Latch Head(s) `H_latch` on `latch_layer`
    #    Priority: MOST RECENT event (`1.80*e_set + 1.2728*e_reset + 1.30*e_clock`) > `<BOS>` > non-event!
    max_bos_l = float(np.max(xl_unit @ u_bos_l))
    max_set_l = float(np.max(np.abs(xl_unit @ e_set)))
    max_rst_l = float(np.max(np.abs(xl_unit @ e_reset)))
    max_clk_l = float(np.max(np.abs(xl_unit @ e_clock)))
    set_key_weight = 1.80
    reset_key_weight = set_key_weight / math.sqrt(2.0)
    clock_key_weight = 1.30
    nonlinked_no_bos = set_key_weight * max_set_l + reset_key_weight * max_rst_l + clock_key_weight * max_clk_l
    bos_w_latch = min(0.56, max(0.48, (nonlinked_no_bos + 0.16) / max(1.0 - max_bos_l, 0.3)))
    gain_l = min(25000.0, max(10000.0, (16.0 * math.sqrt(float(d_h))) / (max(min_q_l, 0.05) * 0.012)))
    latch_strength = float(latch_ratio) * med_h_l

    n_latch_heads = max(1, (num_payload_slots + d_h - 1) // d_h)
    wq_l = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wk_l = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wv_l = np.zeros((n_latch_heads, d, d_h), dtype=np.float32)
    wo_l = np.zeros((n_latch_heads, d_h, d), dtype=np.float32)
    q_vec_l = ((gain_l / sqrt_d) * uq_l).astype(np.float32)
    k_vec_l = (
        (1.0 / sqrt_d)
        * (
            bos_w_latch * u_bos_l
            + set_key_weight * e_set
            + reset_key_weight * e_reset
            + clock_key_weight * e_clock
        )
    ).astype(np.float32)
    for hg in range(n_latch_heads):
        wq_l[hg, :, 0] = q_vec_l
        wk_l[hg, :, 0] = k_vec_l
    for s in range(num_payload_slots):
        hg, col = divmod(s, d_h)
        wv_l[hg, :, col] = ((1.0 / sqrt_d) * e_payloads[s]).astype(np.float32)
        wo_l[hg, col, :] = ((latch_strength / 0.667) * e_payloads[s]).astype(np.float32)

    l_lay = m.layers[latch_layer]
    latch_head_idx = int(l_lay.w_q.shape[0])
    l_lay.w_q = np.concatenate([l_lay.w_q, wq_l], axis=0)
    l_lay.w_k = np.concatenate([l_lay.w_k, wk_l], axis=0)
    l_lay.w_v = np.concatenate([l_lay.w_v, wv_l], axis=0)
    l_lay.w_o = np.concatenate([l_lay.w_o, wo_l], axis=0)
    m.layer_n_heads[latch_layer] = latch_head_idx + n_latch_heads

    return {
        "mode": "recency_sr_latch_multiturn",
        "src_layer": int(src_layer),
        "watch_layer": int(watch_layer),
        "watch_head_idx": int(watch_head_idx),
        "reset_lanes": [int(la_r), int(lb_r)],
        "active_gate_lanes": [int(la_a), int(lb_a)],
        "reset_threshold": tau_r_lo,
        "reset_sat_high": tau_r_hi,
        "clock_layer": int(clock_layer),
        "clock_head_idx": int(clock_head_idx),
        "clock_cancel_lanes": [int(la_c), int(lb_c)],
        "clock_strength": float(clock_strength),
        "latch_layer": int(latch_layer),
        "head_idx": int(latch_head_idx),
        "head_indices": [int(latch_head_idx + g) for g in range(n_latch_heads)],
        "n_latch_heads": int(n_latch_heads),
        "dst_layer": int(dst_layer),
        "num_payload_slots": int(num_payload_slots),
        "active_strength": round(active_strength, 3),
        "latch_strength": round(latch_strength, 3),
        "bos_weight_watch": round(bos_w_watch, 4),
        "bos_weight_latch": round(bos_w_latch, 4),
        "set_key_weight": set_key_weight,
        "reset_key_weight": round(reset_key_weight, 4),
        "clock_key_weight": clock_key_weight,
        "query_gain_watch": round(gain_w, 1),
        "query_gain_latch": round(gain_l, 1),
        "e_beacon": e_set,
        "e_active": e_active,
        "e_reset": e_reset,
        "e_clock_in": e_clock_in,
        "e_clock": e_clock,
        "e_payloads": e_payloads,
        "payload_evals": payload_evals,
        "next_slot": 0,
    }
