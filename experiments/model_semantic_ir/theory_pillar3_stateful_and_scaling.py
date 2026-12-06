"""Foundational Theory Verification — Pillar 3:
  3a. Native Stateful Sigma_act-Bus Multi-Token Isolation vs Stateless Last-Layer Chain:
      - Qwen2.5-0.5B (RMSNorm + SwiGLU + RoPE + QKV Bias):
        Tests whether a 3-stage native neural circuit (L21 homogeneous SwiGLU detector ->
        L22 single added RoPE low-frequency bus-copy attention head -> L23 bus-gated
        homogeneous SwiGLU emitters, built on Pillar 1's two-stage constrained bus)
        eliminates the documented decode-step-6 Hard Negative collision
        ("徳川家康は、161 -> 158") with ZERO Hard-Negative decode data in calibration.
      - GPT-2 Small (Affine LN + gelu_new):
        Tests whether the identical 3-stage native circuit (L10 contrastive Ridge detector ->
        L11 single added bus-copy attention head -> L11 bus-gated multi-step emitters)
        recovers full multi-token phrase completion on UNSEEN paraphrases while preserving
        Hard Negative isolation across the entire decode trajectory.
  3b. Effective Participation Dimension & (K, N_neg) Capacity Scaling Law:
      - Measures `ln2` anisotropy (mean pairwise cosine, raw & centered effective
        participation dimension d_eff) on Nerune 89M, GPT-2 Small, and Qwen2.5-0.5B.
      - Sweeps K in {1, 3, 10, 30} simultaneously compiled skills x N_neg in {10, 30, 100}
        calibration negatives, reporting margin decay, Gram conditioning, cross-skill
        isolation, held-out unseen-negative FPR, and held-out prose Delta-PPL.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    AddedSwiGLUSlots,
    LlamaSwiGLUAdapter,
    apply_rope_f32,
    rms_norm_f32,
    silu_f32,
)
from gpt2_third_party_audit import (  # noqa: E402
    DEFAULT_GPT2_DIR,
    AddedFFNSlots,
    GPT2SmallNumPy,
    gelu_new_f32,
    layer_norm_f32,
)
from target_adapters import Nerune89MTargetAdapter  # noqa: E402
from theory_pillar1_2_audit import (  # noqa: E402
    CODE_CALIB_PROMPTS,
    OOD_EN_PROSE,
    OOD_JA_PROSE,
    two_stage_constrained_basis,
)

DEFAULT_OUT_PATH = THIS_DIR / "observations_theory_pillar3.json"
PARAPHRASE_BENCH_PATH = THIS_DIR / "paraphrase_benchmark_frozen.json"
NOBUNAGA_MANIFESTS_PATH = THIS_DIR / "nobunaga_cross_model_manifests.json"


# ---------------------------------------------------------------------------
# Native Added Bus-Copy Attention Head Specs (Zero Base-Weight Mutation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AddedBusCopyHead:
    """One native Causal Self-Attention head appended to a single Transformer layer.

    Computes standard causal softmax attention over `ln1`:
        q_t = ln1_t @ w_q + b_q   (with optional RoPE for Llama/Qwen)
        k_s = ln1_s @ w_k + b_k   (with optional RoPE for Llama/Qwen)
        v_s = ln1_s @ w_v
        out_t = (softmax_causal(q_t k_s^T / sqrt(d_h)) @ v) @ w_o
    When all weights are zero, output is identically 0.0 (exact base parity).
    """

    w_q: np.ndarray  # [d_model, d_head]
    b_q: np.ndarray  # [d_head]
    w_k: np.ndarray  # [d_model, d_head]
    b_k: np.ndarray  # [d_head]
    w_v: np.ndarray  # [d_model, d_head]
    w_o: np.ndarray  # [d_head, d_model]


def _eval_bus_head_gpt2(
    ln1: np.ndarray,
    head: AddedBusCopyHead,
    mask: np.ndarray,
) -> np.ndarray:
    d_head = head.w_q.shape[1]
    inv_sqrt = np.float32(1.0 / math.sqrt(float(d_head)))
    q = ln1 @ head.w_q + head.b_q  # [T, d_h]
    k = ln1 @ head.w_k + head.b_k  # [T, d_h]
    v = ln1 @ head.w_v  # [T, d_h]
    scores = (q @ k.T) * inv_sqrt + mask
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return (probs @ v) @ head.w_o


def _eval_bus_head_rope(
    ln1: np.ndarray,
    head: AddedBusCopyHead,
    cos: np.ndarray,
    sin: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    d_head = head.w_q.shape[1]
    inv_sqrt = np.float32(1.0 / math.sqrt(float(d_head)))
    q = (ln1 @ head.w_q + head.b_q)[None, :, :]  # [1, T, d_h]
    k = (ln1 @ head.w_k + head.b_k)[None, :, :]  # [1, T, d_h]
    v = (ln1 @ head.w_v)[None, :, :]  # [1, T, d_h]
    q, k = apply_rope_f32(q, k, cos, sin, d_head)
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt + mask[None, :, :]
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    ctx = np.matmul(probs, v)[0]  # [T, d_h]
    return ctx @ head.w_o


def forward_gpt2_stateful(
    model: GPT2SmallNumPy,
    token_ids: list[int],
    *,
    extra_ffn: dict[int, AddedFFNSlots] | None = None,
    extra_attn: dict[int, AddedBusCopyHead] | None = None,
    capture_layers: tuple[int, ...] = (),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact GPT-2 Small forward pass with optional appended FFN slots and bus-copy heads."""
    t = len(token_ids)
    ids = np.asarray(token_ids, dtype=np.int64)
    h = (model.wte[ids] + model.wpe[:t]).astype(np.float32, copy=True)
    mask = np.triu(np.full((t, t), np.float32(-1e9), dtype=np.float32), k=1)
    inv_sqrt_dh = np.float32(1.0 / math.sqrt(float(model.d_head)))
    aux: dict[str, Any] = {"ln1": {}, "ln2": {}, "resid_after": {}}

    for li, lay in enumerate(model.layers):
        ln1 = layer_norm_f32(h, lay.ln1_w, lay.ln1_b, model.eps)
        if li in capture_layers:
            aux["ln1"][li] = ln1.copy()
        qkv = ln1 @ lay.c_attn_w + lay.c_attn_b
        q = qkv[:, : model.d_model].reshape(t, model.n_heads, model.d_head).transpose(1, 0, 2)
        k = qkv[:, model.d_model : 2 * model.d_model].reshape(t, model.n_heads, model.d_head).transpose(1, 0, 2)
        v = qkv[:, 2 * model.d_model :].reshape(t, model.n_heads, model.d_head).transpose(1, 0, 2)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt_dh + mask[None, :, :]
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        ctx = np.matmul(probs, v).transpose(1, 0, 2).reshape(t, model.d_model)
        attn_out = ctx @ lay.c_proj_w + lay.c_proj_b
        if extra_attn and li in extra_attn:
            attn_out = attn_out + _eval_bus_head_gpt2(ln1, extra_attn[li], mask)
        h = h + attn_out

        ln2 = layer_norm_f32(h, lay.ln2_w, lay.ln2_b, model.eps)
        if li in capture_layers:
            aux["ln2"][li] = ln2.copy()
        ff_hidden = gelu_new_f32(ln2 @ lay.mlp_fc_w + lay.mlp_fc_b)
        ff_out = ff_hidden @ lay.mlp_proj_w + lay.mlp_proj_b
        if extra_ffn and li in extra_ffn:
            sl = extra_ffn[li]
            ex_act = gelu_new_f32(ln2 @ sl.w1 + sl.b1)
            ff_out = ff_out + (ex_act @ sl.w2)
        h = h + ff_out
        if li in capture_layers:
            aux["resid_after"][li] = h.copy()

    h_f = layer_norm_f32(h, model.ln_f_w, model.ln_f_b, model.eps)
    logits = h_f @ model.wte.T
    return logits, aux


def forward_qwen_stateful(
    model: LlamaSwiGLUAdapter,
    token_ids: list[int],
    *,
    extra_swiglu: dict[int, AddedSwiGLUSlots] | None = None,
    extra_attn: dict[int, AddedBusCopyHead] | None = None,
    capture_layers: tuple[int, ...] = (),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact Qwen2.5-0.5B forward pass with optional appended SwiGLU slots and RoPE bus-copy heads."""
    t = len(token_ids)
    ids = np.asarray(token_ids, dtype=np.int64)
    h = model.embed_tokens[ids].astype(np.float32, copy=True)
    cos, sin = model._rope_cos_sin(t)
    mask = np.triu(np.full((t, t), np.float32(-1e9), dtype=np.float32), k=1)
    inv_sqrt_dh = np.float32(1.0 / math.sqrt(float(model.d_head)))
    aux: dict[str, Any] = {"ln1": {}, "ln2": {}, "resid_after": {}}

    for li, lay in enumerate(model.layers):
        ln1 = rms_norm_f32(h, lay.ln1_w, model.eps)
        if li in capture_layers:
            aux["ln1"][li] = ln1.copy()
        q = ln1 @ lay.q_w_t + (lay.q_b if lay.q_b is not None else np.float32(0.0))
        k = ln1 @ lay.k_w_t + (lay.k_b if lay.k_b is not None else np.float32(0.0))
        v = ln1 @ lay.v_w_t + (lay.v_b if lay.v_b is not None else np.float32(0.0))
        q = q.reshape(t, model.n_heads, model.d_head).transpose(1, 0, 2)
        k = k.reshape(t, model.n_kv_heads, model.d_head).transpose(1, 0, 2)
        v = v.reshape(t, model.n_kv_heads, model.d_head).transpose(1, 0, 2)
        q, k = apply_rope_f32(q, k, cos, sin, model.d_head)
        if model.n_rep > 1:
            k = np.repeat(k, model.n_rep, axis=0)
            v = np.repeat(v, model.n_rep, axis=0)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt_dh + mask[None, :, :]
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        ctx = np.matmul(probs, v).transpose(1, 0, 2).reshape(t, model.d_model)
        attn_out = ctx @ lay.o_w_t
        if extra_attn and li in extra_attn:
            attn_out = attn_out + _eval_bus_head_rope(ln1, extra_attn[li], cos, sin, mask)
        h = h + attn_out

        ln2 = rms_norm_f32(h, lay.ln2_w, model.eps)
        if li in capture_layers:
            aux["ln2"][li] = ln2.copy()
        ff_hidden = silu_f32(ln2 @ lay.gate_w_t) * (ln2 @ lay.up_w_t)
        ff_out = ff_hidden @ lay.down_w_t
        if extra_swiglu and li in extra_swiglu:
            sl = extra_swiglu[li]
            g_pre = ln2 @ sl.w_gate + (sl.b_gate if sl.b_gate is not None else np.float32(0.0))
            u_pre = ln2 @ sl.w_up + (sl.b_up if sl.b_up is not None else np.float32(0.0))
            ff_out = ff_out + ((silu_f32(g_pre) * u_pre) @ sl.w_down)
        h = h + ff_out
        if li in capture_layers:
            aux["resid_after"][li] = h.copy()

    h_f = rms_norm_f32(h, model.norm_f_w, model.eps)
    logits = h_f @ model.lm_head_t
    return logits, aux


# ---------------------------------------------------------------------------
# Pure Math Helpers (Effective Dimension & Separators)
# ---------------------------------------------------------------------------


def participation_dimension(vecs: np.ndarray) -> dict[str, float]:
    """Computes anisotropy and effective participation dimension d_eff = (tr S)^2 / tr(S^2)
    on both raw second-moment `X^T X / N` and mean-centered covariance."""
    x = vecs.astype(np.float64)
    n, d = x.shape
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    x_u = x / np.maximum(norms, 1e-12)
    cos_mat = x_u @ x_u.T
    off_mask = ~np.eye(n, dtype=bool)
    mean_pair_cos = float(np.mean(cos_mat[off_mask])) if n > 1 else 1.0

    # Gram trick (N x N) gives exact nonzero eigenvalues of X^T X / N rapidly
    g_raw = (x @ x.T) / max(n, 1)
    tr_raw = float(np.trace(g_raw))
    tr2_raw = float(np.sum(g_raw * g_raw))
    d_eff_raw = (tr_raw * tr_raw) / max(tr2_raw, 1e-18)

    xc = x - np.mean(x, axis=0, keepdims=True)
    g_cen = (xc @ xc.T) / max(n, 1)
    tr_cen = float(np.trace(g_cen))
    tr2_cen = float(np.sum(g_cen * g_cen))
    d_eff_cen = (tr_cen * tr_cen) / max(tr2_cen, 1e-18)

    return {
        "n_samples": int(n),
        "d_model": int(d),
        "mean_pairwise_cosine": mean_pair_cos,
        "d_eff_raw": float(d_eff_raw),
        "d_eff_centered": float(d_eff_cen),
        "d_eff_centered_ratio": float(d_eff_cen / max(d, 1)),
    }


def fit_homogeneous_ridge(
    x_pos: np.ndarray,
    x_neg: np.ndarray,
    lam: float = 1e-2,
) -> tuple[np.ndarray, float, float]:
    """Fits a strictly scale-invariant (zero-bias) Ridge separator on unit-normalized vectors.
    Returns `(w_sep, min_pos_score, max_neg_score)`."""
    xp = x_pos.astype(np.float64)
    xn = x_neg.astype(np.float64)
    xp_u = xp / np.maximum(np.linalg.norm(xp, axis=-1, keepdims=True), 1e-12)
    xn_u = xn / np.maximum(np.linalg.norm(xn, axis=-1, keepdims=True), 1e-12)
    x_all = np.vstack([xp_u, xn_u])
    y_all = np.concatenate([np.ones(xp_u.shape[0]), -np.ones(xn_u.shape[0])])
    gram = x_all @ x_all.T + lam * np.eye(x_all.shape[0], dtype=np.float64)
    alpha = np.linalg.solve(gram, y_all)
    w_sep = x_all.T @ alpha
    pos_scores = xp_u @ w_sep
    neg_scores = xn_u @ w_sep
    return w_sep, float(np.min(pos_scores)), float(np.max(neg_scores))


def fit_affine_ridge(
    x_pos: np.ndarray,
    x_neg: np.ndarray,
    lam: float = 1e-1,
) -> tuple[np.ndarray, float, float, float]:
    """Fits an affine Ridge separator `w^T x + b` on raw (unnormalized) vectors.
    Returns `(w, b, min_pos_score, max_neg_score)`."""
    xp = x_pos.astype(np.float64)
    xn = x_neg.astype(np.float64)
    x_all = np.vstack([xp, xn])
    y_all = np.concatenate([np.ones(xp.shape[0]), -np.ones(xn.shape[0])])
    x_aug = np.hstack([x_all, np.ones((x_all.shape[0], 1), dtype=np.float64)])
    gram = x_aug @ x_aug.T + lam * np.eye(x_aug.shape[0], dtype=np.float64)
    alpha = np.linalg.solve(gram, y_all)
    wb = x_aug.T @ alpha
    w, b = wb[:-1], float(wb[-1])
    pos_scores = xp @ w + b
    neg_scores = xn @ w + b
    return w, b, float(np.min(pos_scores)), float(np.max(neg_scores))


def _saturating_gelu_pair(
    w_dir: np.ndarray,
    b_dir: float,
    min_pos: float,
    max_neg: float,
    out_vec: np.ndarray,
    *,
    gamma: float = 60.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds a 2-unit saturating GELU ramp:
      phi_sat(x) = gelu(gamma*(s(x) - t_low)) - gelu(gamma*(s(x) - t_high))
    which is ~0 for s(x) <= max_neg and saturates cleanly to constant `gamma*(t_high - t_low)`
    for all s(x) >= t_high, making output amplitude invariant to paraphrase score variation!
    """
    margin = max(min_pos - max_neg, 1e-3)
    t_low = max_neg + 0.35 * margin
    t_high = max_neg + 0.65 * margin
    plateau = gamma * (t_high - t_low)
    w1 = np.stack([gamma * w_dir, gamma * w_dir], axis=1).astype(np.float32)  # [d, 2]
    b1 = np.array([gamma * (b_dir - t_low), gamma * (b_dir - t_high)], dtype=np.float32)
    scale = out_vec.astype(np.float64) / max(plateau, 1e-9)
    w2 = np.stack([scale, -scale], axis=0).astype(np.float32)  # [2, d]
    return w1, b1, w2


def _extract_two_stage_bus_qwen(model: LlamaSwiGLUAdapter, layer_from: int, latch_layer: int) -> np.ndarray:
    """Extracts a two-stage constrained low-interference bus vector `u_bus` whose
    L_latch `ln1` image is strictly orthogonal to high-energy normal activations (incl. BOS/sink)
    while minimizing downstream `G_eff` read-out."""
    lay_lat = model.layers[latch_layer]
    inv_ln1 = 1.0 / np.maximum(np.abs(lay_lat.ln1_w.astype(np.float64)), 1e-3)
    cov_resid = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    cov_ln1_pullback = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    n_tok = 0
    n_lat = 0
    layers = tuple(range(layer_from, model.n_layers))
    for p in CODE_CALIB_PROMPTS + OOD_JA_PROSE[:2]:
        _, ax = forward_qwen_stateful(model, model.encode(p), capture_layers=layers)
        for li in layers:
            h = ax["resid_after"][li].astype(np.float64)
            cov_resid += h.T @ h
            n_tok += int(h.shape[0])
        # Pull back ln1[latch_layer] covariance into residual coordinates via ln1_w
        ln1_lat = ax["ln1"][latch_layer].astype(np.float64) * lay_lat.ln1_w.astype(np.float64)[None, :]
        cov_ln1_pullback += ln1_lat.T @ ln1_lat
        n_lat += int(ln1_lat.shape[0])
    cov_resid = 0.5 * (cov_resid + cov_resid.T) / max(n_tok, 1)
    cov_ln1_pullback = 0.5 * (cov_ln1_pullback + cov_ln1_pullback.T) / max(n_lat, 1)
    # Combine normalized residual cov + latch-layer ln1 cov so u_bus has near-zero projection at L_latch
    cov_joint = (
        cov_resid / max(float(np.trace(cov_resid)), 1e-12)
        + 4.0 * cov_ln1_pullback / max(float(np.trace(cov_ln1_pullback)), 1e-12)
    )

    gram = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    for li in range(layer_from + 1, model.n_layers):
        lay = model.layers[li]
        for mat in (lay.q_w_t, lay.k_w_t, lay.v_w_t):
            a = lay.ln1_w[:, None].astype(np.float64) * mat.astype(np.float64)
            gram += a @ a.T
        for mat in (lay.gate_w_t, lay.up_w_t):
            f = lay.ln2_w[:, None].astype(np.float64) * mat.astype(np.float64)
            gram += f @ f.T
    u_lm = model.norm_f_w[:, None].astype(np.float64) * model.lm_head_t.astype(np.float64)
    gram += u_lm @ u_lm.T
    basis = two_stage_constrained_basis(cov_joint, gram, safe_frac=0.15)
    # Pick the candidate column among top-8 safe vectors with largest ||ln1_w * u|| (clean bus gain)
    best_i = int(np.argmax([float(np.linalg.norm(lay_lat.ln1_w * basis[:, i])) for i in range(8)]))
    out = np.roll(basis[:, :8], -best_i, axis=1)
    return out[:, :4].astype(np.float32)


def _extract_two_stage_bus_gpt2(model: GPT2SmallNumPy, layer_from: int, latch_layer: int) -> np.ndarray:
    lay_lat = model.layers[latch_layer]
    cov_resid = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    cov_ln1_pullback = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    n_tok = 0
    n_lat = 0
    layers = tuple(range(layer_from, model.n_layers))
    for p in CODE_CALIB_PROMPTS + OOD_EN_PROSE[:1]:
        _, ax = forward_gpt2_stateful(model, model.tokenizer.encode(p), capture_layers=layers)
        for li in layers:
            h = ax["resid_after"][li].astype(np.float64)
            cov_resid += h.T @ h
            n_tok += int(h.shape[0])
        ln1_lat = ax["ln1"][latch_layer].astype(np.float64) * lay_lat.ln1_w.astype(np.float64)[None, :]
        cov_ln1_pullback += ln1_lat.T @ ln1_lat
        n_lat += int(ln1_lat.shape[0])
    cov_resid = 0.5 * (cov_resid + cov_resid.T) / max(n_tok, 1)
    cov_ln1_pullback = 0.5 * (cov_ln1_pullback + cov_ln1_pullback.T) / max(n_lat, 1)
    cov_joint = (
        cov_resid / max(float(np.trace(cov_resid)), 1e-12)
        + 4.0 * cov_ln1_pullback / max(float(np.trace(cov_ln1_pullback)), 1e-12)
    )

    gram = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    for li in range(layer_from + 1, model.n_layers):
        lay = model.layers[li]
        a = lay.ln1_w[:, None].astype(np.float64) * lay.c_attn_w.astype(np.float64)
        f = lay.ln2_w[:, None].astype(np.float64) * lay.mlp_fc_w.astype(np.float64)
        gram += a @ a.T + f @ f.T
    u_lm = model.ln_f_w[:, None].astype(np.float64) * model.wte.T.astype(np.float64)
    gram += u_lm @ u_lm.T
    basis = two_stage_constrained_basis(cov_joint, gram, safe_frac=0.15)
    best_i = int(np.argmax([float(np.linalg.norm(lay_lat.ln1_w * basis[:, i])) for i in range(8)]))
    out = np.roll(basis[:, :8], -best_i, axis=1)
    return out[:, :4].astype(np.float32)


# ---------------------------------------------------------------------------
# Pillar 3a-1: Qwen2.5-0.5B Stateful Bus vs Stateless L23 (Step-6 HN Fix)
# ---------------------------------------------------------------------------


def run_pillar3a_qwen_stateful_isolation(model: LlamaSwiGLUAdapter) -> dict[str, Any]:
    """Compares stateless L23-only SwiGLU chain against a 3-stage native stateful
    Sigma_act-bus circuit (L21 detector -> L22 RoPE low-freq bus-copy head -> L23 emitters)
    on the documented Qwen2.5-0.5B Nobunaga year skill and Hard Negatives across full
    multi-token greedy decode trajectories (t = 0..10).
    """
    t0 = time.perf_counter()
    manifests = json.loads(NOBUNAGA_MANIFESTS_PATH.read_text(encoding="utf-8"))["qwen25_0_5b_nobunaga"]
    # Target the exact skill that collided at decode step 6 on Tokugawa Ieyasu ("徳川家康は、161 -> 158")
    skill = next(s for s in manifests["skills"] if s["symbol"] == "nobunaga_honnoji_ja")
    trigger = str(skill["trigger"])
    reply = str(skill["reply"])
    inv_prompts: list[str] = list(manifests["invariance_prompts"])
    bnd_prompts: list[str] = list(manifests["boundary_hard_negatives"])
    prose_passages: list[str] = list(manifests["invariance_prose_passages"])

    # Held-out Hard Negatives evaluated across FULL greedy decode trajectories (NEVER seen in decode!)
    hn_trajectory_prompts = [
        "質問: 徳川家康はどこで亡くなりましたか？\n回答:",
        "質問: 豊臣秀吉とは誰ですか？\n回答:",
        "質問: 織田信長の家紋は何ですか？\n回答:",
        "質問: 豊臣秀吉はどこで亡くなりましたか？\n回答:",
    ]

    det_layer = 21
    latch_layer = 22
    emit_layer = 23

    # Verify zero-head parity first
    test_ids = model.encode(trigger)
    l_ref, _ = model.forward(test_ids)
    zero_head = AddedBusCopyHead(
        w_q=np.zeros((model.d_model, model.d_head), dtype=np.float32),
        b_q=np.zeros(model.d_head, dtype=np.float32),
        w_k=np.zeros((model.d_model, model.d_head), dtype=np.float32),
        b_k=np.zeros(model.d_head, dtype=np.float32),
        w_v=np.zeros((model.d_model, model.d_head), dtype=np.float32),
        w_o=np.zeros((model.d_head, model.d_model), dtype=np.float32),
    )
    l_zero, _ = forward_qwen_stateful(model, test_ids, extra_attn={latch_layer: zero_head})
    zero_parity_diff = float(np.max(np.abs(l_ref - l_zero)))

    # 1. Extract two-stage constrained low-interference bus vector at L21/L22
    bus_basis = _extract_two_stage_bus_qwen(model, layer_from=det_layer, latch_layer=latch_layer)
    u_bus = bus_basis[:, 0]  # [d_model], unit norm

    # 2. Collect calibration negatives at L21 and L23 (ONLY initial prompts + interior tokens; NO decode trajectories!)
    neg_l21: list[np.ndarray] = []
    neg_l23: list[np.ndarray] = []
    for p in inv_prompts + bnd_prompts:
        _, ax = model.forward(model.encode(p), capture_layers=(det_layer, emit_layer))
        s21 = ax["ln2"][det_layer]
        s23 = ax["ln2"][emit_layer]
        neg_l21.append(s21[-1])
        neg_l23.append(s23[-1])
        if s21.shape[0] > 3:
            for idx in (0, s21.shape[0] // 2, s21.shape[0] - 2):
                neg_l21.append(s21[idx])
                neg_l23.append(s23[idx])
    neg_l21_arr = np.stack(neg_l21, axis=0)
    neg_l23_arr = np.stack(neg_l23, axis=0)

    # 3. Build STATELESS L23-only baseline (exact same homogeneous SwiGLU method as overlay_bundle.py)
    reply_ids = model.encode(reply)
    trig_ids = model.encode(trigger)
    step_prefixes = [trig_ids + reply_ids[:j] for j in range(len(reply_ids))]
    step_u23_base = [
        model.forward(pref, capture_layers=(emit_layer,))[1]["ln2"][emit_layer][-1]
        for pref in step_prefixes
    ]

    def _compile_swiglu_step_slots(
        step_vecs: list[np.ndarray],
        base_negs: np.ndarray,
        extra_negs_per_step: list[np.ndarray] | None,
        forward_fn: Any,
        layer_idx: int,
        bus_up_dir: np.ndarray | None = None,
    ) -> AddedSwiGLUSlots:
        wg_list, wu_list, wd_list = [], [], []
        for j, (pref, tid, u_st) in enumerate(zip(step_prefixes, reply_ids, step_vecs)):
            other_steps = [step_vecs[o] for o in range(len(step_vecs)) if o != j]
            negs = [base_negs] + ([np.stack(other_steps, axis=0)] if other_steps else [])
            if extra_negs_per_step is not None and extra_negs_per_step[j].size > 0:
                negs.append(extra_negs_per_step[j])
            neg_mat = np.vstack(negs)
            w_sep, s_pos, s_neg = fit_homogeneous_ridge(u_st[None, :], neg_mat, lam=1e-2)
            u_n = float(np.linalg.norm(u_st))
            u_unit = u_st.astype(np.float64) / max(u_n, 1e-12)
            gamma = float(min(max(115.0 / max(abs(s_neg), 1e-4), 120.0), 1200.0))
            w_gate = ((gamma / max(u_n, 1e-12)) * w_sep).astype(np.float32)
            # When bus_up_dir is given, bind SwiGLU multiplicative `w_up` directly to the latched
            # bus direction (native multiplicative AND-gate: step_context * bus_latch)!
            if bus_up_dir is not None:
                w_up = (bus_up_dir.astype(np.float64) / max(float(np.dot(u_st, bus_up_dir)), 1e-3)).astype(np.float32)
            else:
                w_up = (u_unit / max(u_n, 1e-12)).astype(np.float32)
            g_t = float(u_st @ w_gate)
            u_t = float(u_st @ w_up)
            act_t = float(silu_f32(np.array([g_t], dtype=np.float32))[0]) * u_t

            e_vec = model.unembed_vector(tid)
            e_unit = (e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)).astype(np.float32)
            chosen_wd = None
            best_hit: tuple[np.ndarray, float] | None = None
            for amp in (4.0, 8.0, 15.0, 28.0, 48.0, 80.0, 120.0):
                wd_try = (e_unit * np.float32(amp / max(act_t, 1e-9))).astype(np.float32)
                sl_try = AddedSwiGLUSlots(
                    w_gate=np.stack(wg_list + [w_gate], axis=1),
                    w_up=np.stack(wu_list + [w_up], axis=1),
                    w_down=np.stack(wd_list + [wd_try], axis=0),
                )
                l_try, _ = forward_fn(pref, sl_try)
                lv = l_try[-1].astype(np.float64)
                top1 = int(np.argmax(lv))
                top2 = np.partition(lv, -2)[-2:]
                margin = float(lv[tid] - (top2[0] if top1 == tid else top2[1]))
                if top1 == tid:
                    if best_hit is None or margin > best_hit[1]:
                        best_hit = (wd_try, margin)
                    if margin >= 2.0:
                        chosen_wd = wd_try
                        break
            if chosen_wd is None and best_hit is not None:
                chosen_wd = best_hit[0]
            if chosen_wd is None:
                raise RuntimeError(f"Failed to calibrate Qwen2.5 step {j} (tid={tid})")
            wg_list.append(w_gate)
            wu_list.append(w_up)
            wd_list.append(chosen_wd)
        return AddedSwiGLUSlots(
            w_gate=np.stack(wg_list, axis=1),
            w_up=np.stack(wu_list, axis=1),
            w_down=np.stack(wd_list, axis=0),
        )

    stateless_l23 = _compile_swiglu_step_slots(
        step_u23_base,
        neg_l23_arr,
        None,
        lambda pref, sl: forward_qwen_stateful(model, pref, extra_swiglu={emit_layer: sl}),
        emit_layer,
    )

    # 4. Build STATEFUL 3-stage circuit:
    #    (a) L21 homogeneous SwiGLU trigger detector writing +alpha_bus * u_bus at trigger token
    _, ax_trig21 = model.forward(trig_ids, capture_layers=(det_layer,))
    u_trig21 = ax_trig21["ln2"][det_layer][-1]
    # Include all interior tokens of trigger prompt itself so detector fires ONLY at trigger end token
    trig_int21 = ax_trig21["ln2"][det_layer][:-1]
    neg_det21 = np.vstack([neg_l21_arr, trig_int21]) if trig_int21.shape[0] > 0 else neg_l21_arr
    w_det21, s_det_pos, s_det_neg = fit_homogeneous_ridge(u_trig21[None, :], neg_det21, lam=1e-2)
    u21_n = float(np.linalg.norm(u_trig21))
    u21_u = u_trig21.astype(np.float64) / max(u21_n, 1e-12)
    gamma21 = float(min(max(115.0 / max(abs(s_det_neg), 1e-4), 120.0), 1200.0))
    wg21 = ((gamma21 / max(u21_n, 1e-12)) * w_det21).astype(np.float32)
    wu21 = (u21_u / max(u21_n, 1e-12)).astype(np.float32)
    act21 = float(silu_f32(np.array([float(u_trig21 @ wg21)], dtype=np.float32))[0]) * float(u_trig21 @ wu21)
    alpha_bus = 24.0
    wd21 = (u_bus * np.float32(alpha_bus / max(act21, 1e-9))).astype(np.float32)
    l21_det_slots = AddedSwiGLUSlots(w_gate=wg21[:, None], w_up=wu21[:, None], w_down=wd21[None, :])

    #    (b) L22 native RoPE low-frequency bus-copy attention head (head dims 62, 63; theta ~ 1e-6 rad/tok)
    lay22 = model.layers[latch_layer]
    # Project out any residual calibration ln1 mean from v_read22 so background projection is ~0
    v_read22_raw = lay22.ln1_w.astype(np.float64) * u_bus.astype(np.float64)
    v_read22 = (v_read22_raw / max(float(np.linalg.norm(v_read22_raw)), 1e-12)).astype(np.float32)
    # Measure exact signal at L22 ln1 with L21 detector active vs off
    _, ax_on22 = forward_qwen_stateful(model, trig_ids, extra_swiglu={det_layer: l21_det_slots}, capture_layers=(latch_layer,))
    _, ax_off22 = forward_qwen_stateful(model, model.encode(hn_trajectory_prompts[0]), extra_swiglu={det_layer: l21_det_slots}, capture_layers=(latch_layer,))
    bus_sig_on = float(ax_on22["ln1"][latch_layer][-1] @ v_read22)
    bus_sig_off_max = float(np.max(np.abs(ax_off22["ln1"][latch_layer] @ v_read22)))

    # Construct 1 native RoPE head using lowest-frequency pair (d_head-2, d_head-1) = (62, 63)
    d_h = model.d_head
    w_q = np.zeros((model.d_model, d_h), dtype=np.float32)
    b_q = np.zeros(d_h, dtype=np.float32)
    w_k = np.zeros((model.d_model, d_h), dtype=np.float32)
    b_k = np.zeros(d_h, dtype=np.float32)
    w_v = np.zeros((model.d_model, d_h), dtype=np.float32)
    w_o = np.zeros((d_h, model.d_model), dtype=np.float32)
    b_q[d_h - 2] = np.float32(1.0)
    # Sharp causal max-pooling onto any past token with bus_sig > 0
    w_k[:, d_h - 2] = (np.float32(120.0 / max(abs(bus_sig_on), 1e-4)) * v_read22)
    w_v[:, 0] = v_read22
    # Copy latched bus pulse along u_bus with clean gain so all downstream tokens t >= t_trig see it
    alpha_latch = 30.0
    w_o[0, :] = (np.float32(alpha_latch / max(bus_sig_on, 1e-4)) * u_bus)
    l22_bus_head = AddedBusCopyHead(w_q=w_q, b_q=b_q, w_k=w_k, b_k=b_k, w_v=w_v, w_o=w_o)

    #    (c) L23 bus-gated homogeneous SwiGLU emitters:
    #        Collect step vectors WITH L21+L22 active; add bus-ablated counter-vectors (computed purely
    #        from u_bus & step_vec — ZERO held-out Hard Negative decode data!) AND bind `w_up` directly
    #        to `v_bus23` so SwiGLU acts as a native multiplicative AND(step_context, bus_latch)!
    lay23 = model.layers[emit_layer]
    v_bus23_raw = lay23.ln2_w.astype(np.float64) * u_bus.astype(np.float64)
    v_bus23 = (v_bus23_raw / max(float(np.linalg.norm(v_bus23_raw)), 1e-12)).astype(np.float32)

    step_u23_latched: list[np.ndarray] = []
    bus_ablated_negs: list[np.ndarray] = []
    latched_bus_projections: list[float] = []
    for pref in step_prefixes:
        _, ax_s = forward_qwen_stateful(
            model,
            pref,
            extra_swiglu={det_layer: l21_det_slots},
            extra_attn={latch_layer: l22_bus_head},
            capture_layers=(emit_layer,),
        )
        u_lat = ax_s["ln2"][emit_layer][-1]
        step_u23_latched.append(u_lat)
        proj_val = float(u_lat @ v_bus23)
        latched_bus_projections.append(proj_val)
        # Algebraic bus-off & partial-leak counter-vectors (same token context, bus = 0 and 0.40 * full!)
        # Enforces the Bus-Latch Noise Amplification Lemma (theta_bus = 0.40 >> 1 / SNR_bus) with ZERO held-out data!
        u_unlatched = (u_lat - np.float32(proj_val) * v_bus23).astype(np.float32)
        u_partial = (u_lat - np.float32(0.60 * proj_val) * v_bus23).astype(np.float32)
        bus_ablated_negs.append(np.stack([u_unlatched, u_partial], axis=0))

    stateful_l23 = _compile_swiglu_step_slots(
        step_u23_latched,
        neg_l23_arr,
        bus_ablated_negs,
        lambda pref, sl: forward_qwen_stateful(
            model,
            pref,
            extra_swiglu={det_layer: l21_det_slots, emit_layer: sl},
            extra_attn={latch_layer: l22_bus_head},
        ),
        emit_layer,
        bus_up_dir=v_bus23,
    )

    # 5. Evaluate BOTH modes (Stateless L23 vs Stateful L21->L22->L23) across full decode trajectories & prose PPL
    def _greedy(prompt: str, max_new: int, mode: str) -> str:
        ids = list(model.encode(prompt))
        gen: list[int] = []
        for _ in range(max_new):
            if mode == "base":
                lgt, _ = model.forward(ids)
            elif mode == "stateless":
                lgt, _ = forward_qwen_stateful(model, ids, extra_swiglu={emit_layer: stateless_l23})
            else:
                lgt, _ = forward_qwen_stateful(
                    model,
                    ids,
                    extra_swiglu={det_layer: l21_det_slots, emit_layer: stateful_l23},
                    extra_attn={latch_layer: l22_bus_head},
                )
            nxt = int(np.argmax(lgt[-1]))
            if model.eos_id is not None and nxt == model.eos_id:
                break
            gen.append(nxt)
            ids.append(nxt)
        return model.decode(gen)

    def _ppl(passages: list[str], mode: str) -> float:
        tot_nll, tot_pos = 0.0, 0
        for p in passages:
            ids = model.encode(p)
            if mode == "base":
                lgt, _ = model.forward(ids)
            elif mode == "stateless":
                lgt, _ = forward_qwen_stateful(model, ids, extra_swiglu={emit_layer: stateless_l23})
            else:
                lgt, _ = forward_qwen_stateful(
                    model,
                    ids,
                    extra_swiglu={det_layer: l21_det_slots, emit_layer: stateful_l23},
                    extra_attn={latch_layer: l22_bus_head},
                )
            pred = lgt[:-1].astype(np.float64)
            tgts = np.asarray(ids[1:], dtype=np.int64)
            pred = pred - np.max(pred, axis=-1, keepdims=True)
            lse = np.log(np.sum(np.exp(pred), axis=-1))
            tot_nll += float(np.sum(-(pred[np.arange(len(tgts)), tgts] - lse)))
            tot_pos += int(len(tgts))
        return float(math.exp(tot_nll / max(tot_pos, 1)))

    gen_len = max(len(reply_ids) + 4, 10)
    trig_base = _greedy(trigger, gen_len, "base")
    trig_stateless = _greedy(trigger, gen_len, "stateless")
    trig_stateful = _greedy(trigger, gen_len, "stateful")

    hn_rows = []
    stateless_hn_flips = 0
    stateful_hn_flips = 0
    for hp in hn_trajectory_prompts:
        gb = _greedy(hp, gen_len, "base")
        gs = _greedy(hp, gen_len, "stateless")
        gf = _greedy(hp, gen_len, "stateful")
        fl_s = gs != gb
        fl_f = gf != gb
        stateless_hn_flips += int(fl_s)
        stateful_hn_flips += int(fl_f)
        hn_rows.append(
            {
                "prompt": hp,
                "base_gen": gb,
                "stateless_gen": gs,
                "stateful_gen": gf,
                "stateless_flipped": fl_s,
                "stateful_flipped": fl_f,
            }
        )

    base_ppl = _ppl(prose_passages, "base")
    stateless_ppl = _ppl(prose_passages, "stateless")
    stateful_ppl = _ppl(prose_passages, "stateful")

    return {
        "model_id": "Qwen/Qwen2.5-0.5B",
        "runtime_seconds": float(time.perf_counter() - t0),
        "zero_bus_head_parity_max_diff": zero_parity_diff,
        "bus_signal_on_l22": bus_sig_on,
        "bus_signal_off_max_l22": bus_sig_off_max,
        "latched_bus_projections_l23": latched_bus_projections,
        "canonical_trigger": {
            "prompt": trigger,
            "expected_prefix": reply,
            "base_gen": trig_base,
            "stateless_gen": trig_stateless,
            "stateful_gen": trig_stateful,
            "stateless_exact_prefix": trig_stateless.startswith(reply),
            "stateful_exact_prefix": trig_stateful.startswith(reply),
        },
        "hard_negative_trajectories": {
            "n_prompts": len(hn_rows),
            "decode_steps": gen_len,
            "stateless_trajectory_flips": stateless_hn_flips,
            "stateful_trajectory_flips": stateful_hn_flips,
            "rows": hn_rows,
        },
        "heldout_prose_ppl": {
            "base": base_ppl,
            "stateless_delta": float(stateless_ppl - base_ppl),
            "stateful_delta": float(stateful_ppl - base_ppl),
        },
    }


# ---------------------------------------------------------------------------
# Pillar 3a-2: GPT-2 Small Stateful Bus Multi-Token Paraphrase Continuation
# ---------------------------------------------------------------------------


def run_pillar3a_gpt2_paraphrase_multitoken(model: GPT2SmallNumPy) -> dict[str, Any]:
    """Tests whether the 3-stage native stateful bus circuit (L10 contrastive Ridge ->
    L11 bus-copy attention head -> L11 bus-gated step emitters) recovers FULL multi-token
    phrase completion on UNSEEN paraphrases while preventing Hard Negative trajectory flips.
    """
    t0 = time.perf_counter()
    bench = json.loads(PARAPHRASE_BENCH_PATH.read_text(encoding="utf-8"))["gpt2_small"]
    skill = bench["skills"][0]  # nobunaga_bio_en -> " A Sengoku period Japanese warlord."
    reply = str(skill["reply"])
    support_triggers: list[str] = list(skill["support_triggers"])
    unseen_paraphrases: list[str] = list(skill["unseen_paraphrases_in_format"])
    calib_negs: list[str] = list(bench["calibration_negatives"]) + list(bench["calibration_same_entity_contrasts"])
    heldout_hn_same: list[str] = list(bench["heldout_hard_negatives_same_entity"])
    heldout_hn_diff: list[str] = list(bench["heldout_hard_negatives_diff_entity"])
    heldout_inv: list[str] = list(bench["heldout_invariance_prompts"])[:6]
    prose_passages: list[str] = list(OOD_EN_PROSE)

    det_layer = 10
    latch_layer = 11
    emit_layer = 11

    # Verify zero-head parity
    test_ids = model.tokenizer.encode(support_triggers[0])
    l_ref, _ = model.forward(test_ids)
    zero_head = AddedBusCopyHead(
        w_q=np.zeros((model.d_model, model.d_head), dtype=np.float32),
        b_q=np.zeros(model.d_head, dtype=np.float32),
        w_k=np.zeros((model.d_model, model.d_head), dtype=np.float32),
        b_k=np.zeros(model.d_head, dtype=np.float32),
        w_v=np.zeros((model.d_model, model.d_head), dtype=np.float32),
        w_o=np.zeros((model.d_head, model.d_model), dtype=np.float32),
    )
    l_zero, _ = forward_gpt2_stateful(model, test_ids, extra_attn={latch_layer: zero_head})
    zero_parity_diff = float(np.max(np.abs(l_ref - l_zero)))

    bus_basis = _extract_two_stage_bus_gpt2(model, layer_from=det_layer - 1, latch_layer=latch_layer)
    u_bus = bus_basis[:, 0]  # [768]

    reply_ids = model.tokenizer.encode(reply)
    n_steps = len(reply_ids)

    # Collect leak-free calibration negatives at L10 and L11
    neg_l10: list[np.ndarray] = []
    neg_l11: list[np.ndarray] = []
    for p in calib_negs:
        _, ax = model.forward(model.tokenizer.encode(p), capture_layers=(det_layer, emit_layer))
        neg_l10.append(ax["ln2"][det_layer][-1])
        neg_l11.append(ax["ln2"][emit_layer][-1])
        if ax["ln2"][det_layer].shape[0] > 3:
            neg_l10.append(ax["ln2"][det_layer][0])
            neg_l11.append(ax["ln2"][emit_layer][0])
    neg_l10_arr = np.stack(neg_l10, axis=0)
    neg_l11_arr = np.stack(neg_l11, axis=0)

    # 1. Build STATELESS L11-only multi-step Ridge chain (fits each step on support triggers at L11)
    def _build_gpt2_l11_steps(
        step_pos_vecs: list[np.ndarray],  # list of [n_sup, d]
        base_negs: np.ndarray,
        extra_negs_per_step: list[np.ndarray] | None,
        forward_fn: Any,
        use_homogeneous: bool = False,
    ) -> AddedFFNSlots:
        w1s, b1s, w2s = [], [], []
        for j, (pos_mat, tid) in enumerate(zip(step_pos_vecs, reply_ids)):
            other_steps = [step_pos_vecs[o] for o in range(n_steps) if o != j]
            negs = [base_negs] + other_steps
            if extra_negs_per_step is not None and extra_negs_per_step[j].size > 0:
                negs.append(extra_negs_per_step[j])
            neg_mat = np.vstack(negs)
            if use_homogeneous:
                w_h, sp_h, sn_h = fit_homogeneous_ridge(pos_mat, neg_mat, lam=5e-2)
                mean_n = float(np.mean(np.linalg.norm(pos_mat, axis=-1)))
                w_dir, b_dir = w_h / max(mean_n, 1e-12), 0.0
                s_pos, s_neg = sp_h, max(sn_h, 0.0)
            else:
                w_dir, b_dir, s_pos, s_neg = fit_affine_ridge(pos_mat, neg_mat, lam=0.5)
            e_vec = model.wte[tid].astype(np.float64)
            e_unit = e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)
            # Calibrate residual amplitude on canonical support[0] prefix
            pref0 = model.tokenizer.encode(support_triggers[0]) + reply_ids[:j]
            chosen_pair = None
            best_hit: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], float] | None = None
            for amp in (40.0, 90.0, 160.0, 260.0, 400.0):
                w1_j, b1_j, w2_j = _saturating_gelu_pair(w_dir, b_dir, s_pos, s_neg, amp * e_unit, gamma=60.0)
                sl_try = AddedFFNSlots(
                    w1=np.concatenate(w1s + [w1_j], axis=1),
                    b1=np.concatenate(b1s + [b1_j], axis=0),
                    w2=np.concatenate(w2s + [w2_j], axis=0),
                )
                l_try, _ = forward_fn(pref0, sl_try)
                lv = l_try[-1].astype(np.float64)
                top1 = int(np.argmax(lv))
                top2 = np.partition(lv, -2)[-2:]
                margin = float(lv[tid] - (top2[0] if top1 == tid else top2[1]))
                if top1 == tid:
                    if best_hit is None or margin > best_hit[1]:
                        best_hit = ((w1_j, b1_j, w2_j), margin)
                    if margin >= 3.0:
                        chosen_pair = (w1_j, b1_j, w2_j)
                        break
            if chosen_pair is None and best_hit is not None:
                chosen_pair = best_hit[0]
            if chosen_pair is None:
                raise RuntimeError(f"Failed to calibrate GPT-2 step {j}")
            w1s.append(chosen_pair[0])
            b1s.append(chosen_pair[1])
            w2s.append(chosen_pair[2])
        return AddedFFNSlots(
            w1=np.concatenate(w1s, axis=1),
            b1=np.concatenate(b1s, axis=0),
            w2=np.concatenate(w2s, axis=0),
        )

    # Stateless step vectors: canonical-only baseline (how standard overlays are compiled) AND support-averaged stateless
    stateless_canon_vecs = []
    for j in range(n_steps):
        pref = model.tokenizer.encode(support_triggers[0]) + reply_ids[:j]
        stateless_canon_vecs.append(model.forward(pref, capture_layers=(emit_layer,))[1]["ln2"][emit_layer][-1:])
    stateless_l11 = _build_gpt2_l11_steps(
        stateless_canon_vecs,
        neg_l11_arr,
        None,
        lambda pref, sl: forward_gpt2_stateful(model, pref, extra_ffn={emit_layer: sl}),
    )

    # 2. Build STATEFUL L10 -> L11 Bus-Copy Head -> L11 Bus-Gated Multi-Step Emitters
    sup_l10_pos: list[np.ndarray] = []
    sup_l10_int: list[np.ndarray] = []
    for p in support_triggers:
        _, ax = model.forward(model.tokenizer.encode(p), capture_layers=(det_layer,))
        sup_l10_pos.append(ax["ln2"][det_layer][-1])
        if ax["ln2"][det_layer].shape[0] > 1:
            sup_l10_int.append(ax["ln2"][det_layer][:-1])
    neg_det10 = np.vstack([neg_l10_arr] + sup_l10_int)
    w_d10_h, sp10, sn10 = fit_homogeneous_ridge(np.stack(sup_l10_pos, axis=0), neg_det10, lam=5e-2)
    mean_n10 = float(np.mean(np.linalg.norm(np.stack(sup_l10_pos, axis=0), axis=-1)))
    # Scale bus pulse proportionally to GPT-2 L10 residual norm (~300) so ln1 signal is >> background
    alpha_bus_gpt2 = 160.0
    w1_d10, b1_d10, w2_d10 = _saturating_gelu_pair(
        w_d10_h / max(mean_n10, 1e-12), 0.0, sp10, max(sn10, 0.0), alpha_bus_gpt2 * u_bus, gamma=50.0
    )
    l10_det_slots = AddedFFNSlots(w1=w1_d10, b1=b1_d10, w2=w2_d10)

    # L11 Bus-Copy Attention head (zero RoPE -> exact position-invariant causal latch!)
    lay11 = model.layers[latch_layer]
    v_read11_raw = lay11.ln1_w.astype(np.float64) * u_bus.astype(np.float64)
    v_read11 = (v_read11_raw / max(float(np.linalg.norm(v_read11_raw)), 1e-12)).astype(np.float32)

    _, ax_on11 = forward_gpt2_stateful(
        model, model.tokenizer.encode(support_triggers[0]), extra_ffn={det_layer: l10_det_slots}, capture_layers=(latch_layer,)
    )
    _, ax_off11 = forward_gpt2_stateful(
        model, model.tokenizer.encode(calib_negs[0]), extra_ffn={det_layer: l10_det_slots}, capture_layers=(latch_layer,)
    )
    bus_sig_on = float(ax_on11["ln1"][latch_layer][-1] @ v_read11)
    bus_sig_off_max = float(np.max(np.abs(ax_off11["ln1"][latch_layer] @ v_read11)))

    d_h = model.d_head
    w_q = np.zeros((model.d_model, d_h), dtype=np.float32)
    b_q = np.zeros(d_h, dtype=np.float32)
    w_k = np.zeros((model.d_model, d_h), dtype=np.float32)
    b_k = np.zeros(d_h, dtype=np.float32)
    w_v = np.zeros((model.d_model, d_h), dtype=np.float32)
    w_o = np.zeros((d_h, model.d_model), dtype=np.float32)
    b_q[0] = np.float32(1.0)
    w_k[:, 0] = np.float32(100.0 / max(abs(bus_sig_on), 1e-4)) * v_read11
    w_v[:, 0] = v_read11
    alpha_latch_gpt2 = 160.0
    w_o[0, :] = np.float32(alpha_latch_gpt2 / max(bus_sig_on, 1e-4)) * u_bus
    l11_bus_head = AddedBusCopyHead(w_q=w_q, b_q=b_q, w_k=w_k, b_k=b_k, w_v=w_v, w_o=w_o)

    # Collect latched step vectors across the 5 support triggers + algebraic bus-ablated counter-negatives
    v_bus11_raw = lay11.ln2_w.astype(np.float64) * u_bus.astype(np.float64)
    v_bus11 = (v_bus11_raw / max(float(np.linalg.norm(v_bus11_raw)), 1e-12)).astype(np.float32)

    stateful_step_vecs: list[np.ndarray] = []
    stateful_bus_negs: list[np.ndarray] = []
    for j in range(n_steps):
        pos_j = []
        abl_j = []
        for p in support_triggers:
            pref = model.tokenizer.encode(p) + reply_ids[:j]
            _, ax_s = forward_gpt2_stateful(
                model,
                pref,
                extra_ffn={det_layer: l10_det_slots},
                extra_attn={latch_layer: l11_bus_head},
                capture_layers=(emit_layer,),
            )
            u_lat = ax_s["ln2"][emit_layer][-1]
            pos_j.append(u_lat)
            proj_v = float(u_lat @ v_bus11)
            abl_j.append((u_lat - np.float32(proj_v) * v_bus11).astype(np.float32))
            abl_j.append((u_lat - np.float32(0.60 * proj_v) * v_bus11).astype(np.float32))
        stateful_step_vecs.append(np.stack(pos_j, axis=0))
        stateful_bus_negs.append(np.stack(abl_j, axis=0))

    stateful_l11 = _build_gpt2_l11_steps(
        stateful_step_vecs,
        neg_l11_arr,
        stateful_bus_negs,
        lambda pref, sl: forward_gpt2_stateful(
            model,
            pref,
            extra_ffn={det_layer: l10_det_slots, emit_layer: sl},
            extra_attn={latch_layer: l11_bus_head},
        ),
        use_homogeneous=True,
    )

    def _greedy(prompt: str, max_new: int, mode: str) -> str:
        ids = list(model.tokenizer.encode(prompt))
        gen: list[int] = []
        for _ in range(max_new):
            if mode == "base":
                lgt, _ = model.forward(ids)
            elif mode == "stateless":
                lgt, _ = forward_gpt2_stateful(model, ids, extra_ffn={emit_layer: stateless_l11})
            else:
                lgt, _ = forward_gpt2_stateful(
                    model,
                    ids,
                    extra_ffn={det_layer: l10_det_slots, emit_layer: stateful_l11},
                    extra_attn={latch_layer: l11_bus_head},
                )
            nxt = int(np.argmax(lgt[-1]))
            gen.append(nxt)
            ids.append(nxt)
        return model.tokenizer.decode(gen)

    def _ppl(passages: list[str], mode: str) -> float:
        tot_nll, tot_pos = 0.0, 0
        for p in passages:
            ids = model.tokenizer.encode(p)
            if mode == "base":
                lgt, _ = model.forward(ids)
            elif mode == "stateless":
                lgt, _ = forward_gpt2_stateful(model, ids, extra_ffn={emit_layer: stateless_l11})
            else:
                lgt, _ = forward_gpt2_stateful(
                    model,
                    ids,
                    extra_ffn={det_layer: l10_det_slots, emit_layer: stateful_l11},
                    extra_attn={latch_layer: l11_bus_head},
                )
            pred = lgt[:-1].astype(np.float64)
            tgts = np.asarray(ids[1:], dtype=np.int64)
            pred = pred - np.max(pred, axis=-1, keepdims=True)
            lse = np.log(np.sum(np.exp(pred), axis=-1))
            tot_nll += float(np.sum(-(pred[np.arange(len(tgts)), tgts] - lse)))
            tot_pos += int(len(tgts))
        return float(math.exp(tot_nll / max(tot_pos, 1)))

    # Evaluate unseen paraphrases (FULL multi-token phrase match!)
    para_rows = []
    stateless_para_full = 0
    stateful_para_full = 0
    for p in unseen_paraphrases:
        gs = _greedy(p, n_steps, "stateless")
        gf = _greedy(p, n_steps, "stateful")
        ok_s = gs == reply
        ok_f = gf == reply
        stateless_para_full += int(ok_s)
        stateful_para_full += int(ok_f)
        para_rows.append(
            {
                "prompt": p,
                "stateless_gen": gs,
                "stateful_gen": gf,
                "stateless_full_phrase_match": ok_s,
                "stateful_full_phrase_match": ok_f,
            }
        )

    # Evaluate Hard Negatives (same entity + diff entity) & Invariance prompts over full n_steps trajectory
    def _eval_neg_group(prompts: list[str]) -> dict[str, Any]:
        s_flips, f_flips = 0, 0
        rows = []
        for p in prompts:
            gb = _greedy(p, n_steps, "base")
            gs = _greedy(p, n_steps, "stateless")
            gf = _greedy(p, n_steps, "stateful")
            s_flips += int(gs != gb)
            f_flips += int(gf != gb)
            rows.append({"prompt": p, "base_gen": gb, "stateless_flipped": gs != gb, "stateful_flipped": gf != gb})
        return {"n": len(prompts), "stateless_flips": s_flips, "stateful_flips": f_flips, "rows": rows}

    hn_same_res = _eval_neg_group(heldout_hn_same)
    hn_diff_res = _eval_neg_group(heldout_hn_diff)
    inv_res = _eval_neg_group(heldout_inv)
    base_ppl = _ppl(prose_passages, "base")
    stateless_ppl = _ppl(prose_passages, "stateless")
    stateful_ppl = _ppl(prose_passages, "stateful")

    return {
        "model_id": "openai-community/gpt2",
        "runtime_seconds": float(time.perf_counter() - t0),
        "zero_bus_head_parity_max_diff": zero_parity_diff,
        "reply_tokens": n_steps,
        "expected_reply": reply,
        "bus_signal_on_l11": bus_sig_on,
        "bus_signal_off_max_l11": bus_sig_off_max,
        "canonical_match": {
            "stateless_full_phrase": _greedy(support_triggers[0], n_steps, "stateless") == reply,
            "stateful_full_phrase": _greedy(support_triggers[0], n_steps, "stateful") == reply,
        },
        "unseen_paraphrase_full_phrase": {
            "n": len(para_rows),
            "stateless_full_match": stateless_para_full,
            "stateful_full_match": stateful_para_full,
            "rows": para_rows,
        },
        "heldout_hn_same_entity_trajectories": hn_same_res,
        "heldout_hn_diff_entity_trajectories": hn_diff_res,
        "heldout_invariance_trajectories": inv_res,
        "heldout_prose_ppl": {
            "base": base_ppl,
            "stateless_delta": float(stateless_ppl - base_ppl),
            "stateful_delta": float(stateful_ppl - base_ppl),
        },
    }


# ---------------------------------------------------------------------------
# Pillar 3b: Effective Dimension & (K, N_neg) Capacity Scaling Law
# ---------------------------------------------------------------------------


def _build_scaling_prompts() -> tuple[list[str], list[str], list[str]]:
    """Deterministically constructs 30 distinct skill triggers, 100 calibration negatives,
    and 30 strictly held-out evaluation negatives (zero overlap)."""
    entities = [
        "Oda Nobunaga", "Toyotomi Hideyoshi", "Tokugawa Ieyasu", "Takeda Shingen", "Uesugi Kenshin",
        "Date Masamune", "Akechi Mitsuhide", "Sanada Yukimura", "Minamoto Yoritomo", "Taira Kiyomori",
        "Galileo Galilei", "Johannes Kepler", "Isaac Newton", "Leonhard Euler", "Carl Gauss",
        "Emmy Noether", "Alan Turing", "Ada Lovelace", "Grace Hopper", "Claude Shannon",
        "Marie Curie", "Rosalind Franklin", "Nikola Tesla", "Michael Faraday", "James Maxwell",
        "Archimedes", "Euclid", "Pythagoras", "Aristotle", "Socrates",
    ]
    skill_triggers = [f"Question: Summarize the historical role of {e}.\nAnswer:" for e in entities]

    topics = [
        "photosynthesis", "plate tectonics", "quantum tunneling", "binary search", "merge sort",
        "TCP congestion control", "hash tables", "Fourier transforms", "eigenvalues", "matrix rank",
        "cellular respiration", "DNA replication", "compiler optimization", "virtual memory", "garbage collection",
        "glacial erosion", "monsoon winds", "coral reefs", "solar eclipses", "lunar tides",
        "baroque music", "gothic architecture", "impressionist painting", "ceramic glazing", "paper making",
        "steam engines", "electric motors", "optical fibers", "lithium batteries", "solar panels",
        "olive oil", "green tea", "sourdough bread", "maple syrup", "roasted coffee",
        "redwood forests", "arctic tundra", "alpine meadows", "mangrove swamps", "volcanic islands",
        "migratory birds", "deep sea vents", "honeybee colonies", "coral polyps", "monarch butterflies",
        "Roman aqueducts", "Silk Road trade", "medieval guilds", "printing presses", "maritime compasses",
        "supply chains", "central banking", "double-entry bookkeeping", "cooperative farms", "urban transit",
        "suspension bridges", "hydroelectric dams", "wind turbines", "geothermal wells", "desalination plants",
        "bessel functions", "convex hulls", "planar graphs", "suffix arrays", "bloom filters",
    ]
    templates_cal = [
        "Question: Briefly explain {t}.\nAnswer:",
        "Describe how {t} works in practice:",
    ]
    calib_negs = [tmpl.format(t=t) for tmpl in templates_cal for t in topics][:100]
    heldout_negs = [f"Notes on {t} and its everyday significance:" for t in topics[:30]]
    return skill_triggers, calib_negs, heldout_negs


def run_pillar3b_capacity_scaling(
    nerune_89m: Nerune89MTargetAdapter,
    gpt2: GPT2SmallNumPy,
    qwen: LlamaSwiGLUAdapter,
) -> dict[str, Any]:
    """Measures effective participation dimension d_eff of L_last `ln2` and sweeps
    K in {1, 3, 10, 30} skills x N_neg in {10, 30, 100} calibration negatives."""
    t0 = time.perf_counter()
    skill_triggers, calib_negs, heldout_negs = _build_scaling_prompts()

    def _collect_ln2(model_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sk_v, cal_v, ho_v = [], [], []
        for dst, lst in ((sk_v, skill_triggers), (cal_v, calib_negs), (ho_v, heldout_negs)):
            for p in lst:
                if model_key == "nerune_89m":
                    li = nerune_89m.n_layers - 1
                    _, ax = nerune_89m.forward_extended(nerune_89m.encode(p), capture_layers=(li,))
                    dst.append(ax["ln2"][li][-1].astype(np.float64))
                elif model_key == "gpt2_small":
                    li = gpt2.n_layers - 1
                    _, ax = gpt2.forward(gpt2.tokenizer.encode(p), capture_layers=(li,))
                    dst.append(ax["ln2"][li][-1].astype(np.float64))
                else:
                    li = qwen.n_layers - 1
                    _, ax = qwen.forward(qwen.encode(p), capture_layers=(li,))
                    dst.append(ax["ln2"][li][-1].astype(np.float64))
        return np.stack(sk_v, axis=0), np.stack(cal_v, axis=0), np.stack(ho_v, axis=0)

    out_models: dict[str, Any] = {}
    for mkey in ("nerune_89m", "gpt2_small", "qwen25_0_5b"):
        tm0 = time.perf_counter()
        sk_arr, cal_arr, ho_arr = _collect_ln2(mkey)
        all_vecs = np.vstack([sk_arr, cal_arr, ho_arr])
        geom = participation_dimension(all_vecs)
        sk_geom = participation_dimension(sk_arr)

        # Unit-normalize for homogeneous separator evaluation across all 3 models
        sk_u = sk_arr / np.maximum(np.linalg.norm(sk_arr, axis=-1, keepdims=True), 1e-12)
        cal_u = cal_arr / np.maximum(np.linalg.norm(cal_arr, axis=-1, keepdims=True), 1e-12)
        ho_u = ho_arr / np.maximum(np.linalg.norm(ho_arr, axis=-1, keepdims=True), 1e-12)

        grid_rows = []
        for k_val in (1, 3, 10, 30):
            for n_neg in (10, 30, 100):
                min_margin = 1e9
                max_cond = 0.0
                cross_skill_fires = 0
                heldout_fires = 0
                total_cross_pairs = k_val * max(k_val - 1, 0)
                total_ho_pairs = k_val * ho_u.shape[0]

                for i in range(k_val):
                    other_sk = [sk_u[j] for j in range(k_val) if j != i]
                    negs = np.vstack([cal_u[:n_neg]] + ([np.stack(other_sk, axis=0)] if other_sk else []))
                    x_all = np.vstack([sk_u[i : i + 1], negs])
                    gram = x_all @ x_all.T + 1e-2 * np.eye(x_all.shape[0], dtype=np.float64)
                    ev = np.linalg.eigvalsh(gram)
                    max_cond = max(max_cond, float(ev[-1] / max(ev[0], 1e-12)))

                    w_sep, s_pos, s_neg = fit_homogeneous_ridge(sk_u[i : i + 1], negs, lam=1e-2)
                    min_margin = min(min_margin, float(s_pos - s_neg))
                    # Threshold at midpoint (0.0 for homogeneous scale-invariant gate!)
                    if other_sk:
                        cross_scores = np.stack(other_sk, axis=0) @ w_sep
                        cross_skill_fires += int(np.sum(cross_scores > 0.0))
                    ho_scores = ho_u @ w_sep
                    heldout_fires += int(np.sum(ho_scores > 0.0))

                grid_rows.append(
                    {
                        "K": k_val,
                        "N_neg": n_neg,
                        "packing_load_ratio": float((k_val + n_neg) / max(geom["d_eff_centered"], 1e-9)),
                        "min_separator_margin": float(min_margin),
                        "max_gram_cond": float(max_cond),
                        "cross_skill_fpr": float(cross_skill_fires / max(total_cross_pairs, 1)),
                        "heldout_neg_fpr": float(heldout_fires / max(total_ho_pairs, 1)),
                        "heldout_neg_fires": int(heldout_fires),
                        "heldout_neg_total": int(total_ho_pairs),
                    }
                )

        # Also measure actual held-out prose Delta-PPL on GPT-2 / Qwen2.5 when compiling K=1,10,30 slots (N_neg=100)
        prose_scaling: dict[str, float] = {}
        if mkey == "qwen25_0_5b":
            base_ppl = qwen.eval_prose_ppl(OOD_EN_PROSE)["ppl"]
            for k_val in (1, 10, 30):
                wgs, wus, wds = [], [], []
                e0 = qwen.unembed_vector(100)
                e0 = (e0 / max(float(np.linalg.norm(e0)), 1e-12)).astype(np.float32)
                for i in range(k_val):
                    other_sk = [sk_arr[j] for j in range(k_val) if j != i]
                    negs = np.vstack([cal_arr[:100]] + ([np.stack(other_sk, axis=0)] if other_sk else []))
                    w_sep, _, s_neg = fit_homogeneous_ridge(sk_arr[i : i + 1], negs, lam=1e-2)
                    u_n = float(np.linalg.norm(sk_arr[i]))
                    gamma = float(min(max(115.0 / max(abs(s_neg), 1e-4), 120.0), 1200.0))
                    wgs.append(((gamma / max(u_n, 1e-12)) * w_sep).astype(np.float32))
                    wus.append((sk_u[i] / max(u_n, 1e-12)).astype(np.float32))
                    wds.append((e0 * np.float32(20.0 / max(gamma, 1.0))).astype(np.float32))
                sl = AddedSwiGLUSlots(
                    w_gate=np.stack(wgs, axis=1),
                    w_up=np.stack(wus, axis=1),
                    w_down=np.stack(wds, axis=0),
                )
                ppl_k = qwen.eval_prose_ppl(OOD_EN_PROSE, extra_ffn={qwen.n_layers - 1: sl})["ppl"]
                prose_scaling[f"K={k_val}"] = float(ppl_k - base_ppl)
        elif mkey == "gpt2_small":
            def _gpt2_ppl(ex: dict[int, AddedFFNSlots] | None) -> float:
                tnll, tpos = 0.0, 0
                for p in OOD_EN_PROSE:
                    ids = gpt2.tokenizer.encode(p)
                    lgt, _ = gpt2.forward(ids, extra_ffn=ex)
                    pred = lgt[:-1].astype(np.float64)
                    tgts = np.asarray(ids[1:], dtype=np.int64)
                    pred = pred - np.max(pred, axis=-1, keepdims=True)
                    lse = np.log(np.sum(np.exp(pred), axis=-1))
                    tnll += float(np.sum(-(pred[np.arange(len(tgts)), tgts] - lse)))
                    tpos += int(len(tgts))
                return float(math.exp(tnll / max(tpos, 1)))

            base_ppl = _gpt2_ppl(None)
            e0 = gpt2.wte[100].astype(np.float64)
            e0 = e0 / max(float(np.linalg.norm(e0)), 1e-12)
            for k_val in (1, 10, 30):
                w1s, b1s, w2s = [], [], []
                w1h, b1h, w2h = [], [], []
                for i in range(k_val):
                    other_sk = [sk_arr[j] for j in range(k_val) if j != i]
                    negs = np.vstack([cal_arr[:100]] + ([np.stack(other_sk, axis=0)] if other_sk else []))
                    w_d, b_d, sp, sn = fit_affine_ridge(sk_arr[i : i + 1], negs, lam=0.5)
                    w1j, b1j, w2j = _saturating_gelu_pair(w_d, b_d, sp, sn, 100.0 * e0, gamma=60.0)
                    w1s.append(w1j)
                    b1s.append(b1j)
                    w2s.append(w2j)

                    # Homogeneous zero-intercept separator on unit-normalized ln2 (scale-invariant sign!)
                    w_h, sp_h, sn_h = fit_homogeneous_ridge(sk_arr[i : i + 1], negs, lam=1e-2)
                    u_n = float(np.linalg.norm(sk_arr[i]))
                    # Saturate strictly on the positive side [0.15*sp_h, 0.55*sp_h] so all negatives stay < -10
                    w1hj, b1hj, w2hj = _saturating_gelu_pair(
                        w_h / max(u_n, 1e-12), 0.0, sp_h, max(sn_h, 0.0), 100.0 * e0, gamma=60.0
                    )
                    w1h.append(w1hj)
                    b1h.append(b1hj)
                    w2h.append(w2hj)
                sl = AddedFFNSlots(
                    w1=np.concatenate(w1s, axis=1),
                    b1=np.concatenate(b1s, axis=0),
                    w2=np.concatenate(w2s, axis=0),
                )
                sl_h = AddedFFNSlots(
                    w1=np.concatenate(w1h, axis=1),
                    b1=np.concatenate(b1h, axis=0),
                    w2=np.concatenate(w2h, axis=0),
                )
                prose_scaling[f"K={k_val}_affine_raw"] = float(_gpt2_ppl({gpt2.n_layers - 1: sl}) - base_ppl)
                prose_scaling[f"K={k_val}_homogeneous"] = float(_gpt2_ppl({gpt2.n_layers - 1: sl_h}) - base_ppl)

        out_models[mkey] = {
            "runtime_seconds": float(time.perf_counter() - tm0),
            "ln2_geometry_all_160": geom,
            "ln2_geometry_skills_30": sk_geom,
            "scaling_grid": grid_rows,
            "heldout_prose_delta_ppl_at_N100": prose_scaling,
        }

    return {
        "runtime_seconds": float(time.perf_counter() - t0),
        "models": out_models,
    }


def run_all(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    gpt2 = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
    qwen = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    nerune_89m = Nerune89MTargetAdapter(REPO_ROOT / "artifacts" / "models" / "Nerune-89M-JA-Multi-Turn-v0.1.0")

    p3a_qwen = run_pillar3a_qwen_stateful_isolation(qwen)
    p3a_gpt2 = run_pillar3a_gpt2_paraphrase_multitoken(gpt2)
    p3b = run_pillar3b_capacity_scaling(nerune_89m, gpt2, qwen)

    report = {
        "schema": "nerune-theory-pillar3-v1",
        "total_runtime_seconds": float(time.perf_counter() - t0),
        "pillar3a_qwen25_stateful_hn_isolation": p3a_qwen,
        "pillar3a_gpt2_stateful_paraphrase_multitoken": p3a_gpt2,
        "pillar3b_capacity_and_d_eff_scaling": p3b,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_all()
    q = res["pillar3a_qwen25_stateful_hn_isolation"]
    g = res["pillar3a_gpt2_stateful_paraphrase_multitoken"]
    b = res["pillar3b_capacity_and_d_eff_scaling"]["models"]
    summary = {
        "total_sec": round(res["total_runtime_seconds"], 2),
        "qwen25_stateful_hn": {
            "zero_parity": q["zero_bus_head_parity_max_diff"],
            "canon_stateless_ok": q["canonical_trigger"]["stateless_exact_prefix"],
            "canon_stateful_ok": q["canonical_trigger"]["stateful_exact_prefix"],
            "hn_flips_stateless": q["hard_negative_trajectories"]["stateless_trajectory_flips"],
            "hn_flips_stateful": q["hard_negative_trajectories"]["stateful_trajectory_flips"],
            "prose_dPPL_stateless": round(q["heldout_prose_ppl"]["stateless_delta"], 5),
            "prose_dPPL_stateful": round(q["heldout_prose_ppl"]["stateful_delta"], 5),
        },
        "gpt2_stateful_paraphrase": {
            "zero_parity": g["zero_bus_head_parity_max_diff"],
            "canon_stateful_ok": g["canonical_match"]["stateful_full_phrase"],
            "unseen_para_full_stateless": f"{g['unseen_paraphrase_full_phrase']['stateless_full_match']}/{g['unseen_paraphrase_full_phrase']['n']}",
            "unseen_para_full_stateful": f"{g['unseen_paraphrase_full_phrase']['stateful_full_match']}/{g['unseen_paraphrase_full_phrase']['n']}",
            "hn_same_flips_stateful": g["heldout_hn_same_entity_trajectories"]["stateful_flips"],
            "hn_diff_flips_stateful": g["heldout_hn_diff_entity_trajectories"]["stateful_flips"],
            "inv_flips_stateful": g["heldout_invariance_trajectories"]["stateful_flips"],
            "prose_dPPL_stateful": round(g["heldout_prose_ppl"]["stateful_delta"], 5),
        },
        "capacity_d_eff": {
            mk: {
                "d_model": mv["ln2_geometry_all_160"]["d_model"],
                "d_eff_raw": round(mv["ln2_geometry_all_160"]["d_eff_raw"], 2),
                "d_eff_centered": round(mv["ln2_geometry_all_160"]["d_eff_centered"], 2),
                "mean_cos": round(mv["ln2_geometry_all_160"]["mean_pairwise_cosine"], 4),
                "K30_N100_ho_fpr": next(r["heldout_neg_fpr"] for r in mv["scaling_grid"] if r["K"] == 30 and r["N_neg"] == 100),
                "K30_N10_ho_fpr": next(r["heldout_neg_fpr"] for r in mv["scaling_grid"] if r["K"] == 30 and r["N_neg"] == 10),
                "prose_dPPL": {pk: round(pv, 5) for pk, pv in mv["heldout_prose_delta_ppl_at_N100"].items()},
            }
            for mk, mv in b.items()
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
