"""Multi-Skill Multiplexed BOS Zero-Rail Attention Sink Verification:
Tests whether ONE single native Causal Self-Attention head (`d_head = 64`) can multiplex
K independent stateful skill bus channels simultaneously along K orthonormal two-stage
constrained bus vectors, with token s=0 acting as a shared hardware zero-rail sink:

  Key:    w_k[:, k_dim] = sum_{m=0..K-1} beta_bus_m * v_read_m + beta_sink * w_sink
  Value:  w_v[:, m]     = v_read_m        (each projected orthogonal to pos0 SVD -> V_{0,m} ≈ 0)
  Output: w_o[m, :]     = (alpha_latch / s_on_m) * u_bus_m

Evaluates TWO full multi-skill stress tests with ZERO base weight mutation and ZERO
Hard-Negative decode trajectory data in calibration:
  1. Qwen2.5-0.5B: ALL 4 bilingual skills (`nobunaga_bio_ja`, `nobunaga_honnoji_ja`,
     `nobunaga_honnoji_en`, `nerune_identity_en` — sharing "1582" across JA & EN!)
     multiplexed through ONE RoPE low-frequency `(62, 63)` zero-rail head at L22.
     Evaluated across all 4 canonical replies, all 6 bilingual Hard Negatives (14-step
     trajectories = 84 decode tokens), all 8 invariance prompts, and held-out bilingual prose PPL.
  2. GPT-2 Small: ALL 3 skills (`nobunaga_bio_en`, `nobunaga_honnoji_en`, `nerune_identity_en`)
     multiplexed through ONE zero-rail head at L11, fixing the +6.94 prose PPL residual via
     OOD code interior-token calibration + strict GELU f32 zero-cutoff scaling (z <= -6.5).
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
    AddedSwiGLUSlots,
    LlamaSwiGLUAdapter,
    silu_f32,
)
from gpt2_third_party_audit import (  # noqa: E402
    DEFAULT_GPT2_DIR,
    AddedFFNSlots,
    GPT2SmallNumPy,
)
from theory_pillar1_2_audit import (  # noqa: E402
    CODE_CALIB_PROMPTS,
    OOD_EN_PROSE,
    two_stage_constrained_basis,
)
from theory_pillar3_stateful_and_scaling import (  # noqa: E402
    NOBUNAGA_MANIFESTS_PATH,
    PARAPHRASE_BENCH_PATH,
    AddedBusCopyHead,
    fit_homogeneous_ridge,
    forward_gpt2_stateful,
    forward_qwen_stateful,
)
from theory_pillar3c_zero_rail_sink import (  # noqa: E402
    _fit_pos0_sink_key,
    _project_v_read_zero_at_pos0,
)

DEFAULT_OUT_PATH = THIS_DIR / "observations_theory_pillar3d_multiskill.json"


def _strict_gelu_zero_cutoff_pair(
    w_dir: np.ndarray,
    s_pos: float,
    out_vec: np.ndarray,
    *,
    low_frac: float = 0.50,
    high_frac: float = 0.78,
    gamma: float = 120.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds a 2-unit saturating GELU ramp whose threshold sits strictly on the positive side
    `[low_frac * s_pos, high_frac * s_pos]` with steep gain `gamma` so ANY negative or near-zero
    background token (`s <= 0.25 * s_pos`) lands below GELU's f32 exact-zero cutoff (`z <= -6.5`)."""
    t_low = low_frac * s_pos
    t_high = high_frac * s_pos
    plateau = gamma * max(t_high - t_low, 1e-4)
    w1 = np.stack([gamma * w_dir, gamma * w_dir], axis=1).astype(np.float32)
    b1 = np.array([-gamma * t_low, -gamma * t_high], dtype=np.float32)
    scale = out_vec.astype(np.float64) / plateau
    w2 = np.stack([scale, -scale], axis=0).astype(np.float32)
    return w1, b1, w2


def _extract_k_bus_channels_qwen(
    model: LlamaSwiGLUAdapter,
    k_channels: int,
    det_layer: int,
    latch_layer: int,
    calib_prompts: list[str],
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, dict[str, float]]:
    lay_lat = model.layers[latch_layer]
    cov_resid = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    cov_ln1 = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    pos0_list, rest_list = [], []
    n_tok, n_lat = 0, 0
    layers = tuple(range(det_layer, model.n_layers))

    for p in calib_prompts:
        _, ax = forward_qwen_stateful(model, model.encode(p), capture_layers=layers)
        for li in layers:
            h = ax["resid_after"][li].astype(np.float64)
            cov_resid += h.T @ h
            n_tok += int(h.shape[0])
        ln1_lat = ax["ln1"][latch_layer].astype(np.float64)
        pos0_list.append(ln1_lat[0])
        if ln1_lat.shape[0] > 1:
            rest_list.append(ln1_lat[1:])
        ln1_pb = ln1_lat * lay_lat.ln1_w.astype(np.float64)[None, :]
        cov_ln1 += ln1_pb.T @ ln1_pb + 8.0 * np.outer(ln1_pb[0], ln1_pb[0])
        n_lat += int(ln1_pb.shape[0])

    cov_resid = 0.5 * (cov_resid + cov_resid.T) / max(n_tok, 1)
    cov_ln1 = 0.5 * (cov_ln1 + cov_ln1.T) / max(n_lat, 1)
    cov_joint = cov_resid / max(float(np.trace(cov_resid)), 1e-12) + 6.0 * cov_ln1 / max(float(np.trace(cov_ln1)), 1e-12)

    gram = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    for li in range(det_layer + 1, model.n_layers):
        lay = model.layers[li]
        for mat in (lay.q_w_t, lay.k_w_t, lay.v_w_t):
            a = lay.ln1_w[:, None].astype(np.float64) * mat.astype(np.float64)
            gram += a @ a.T
        for mat in (lay.gate_w_t, lay.up_w_t):
            f = lay.ln2_w[:, None].astype(np.float64) * mat.astype(np.float64)
            gram += f @ f.T
    u_lm = model.norm_f_w[:, None].astype(np.float64) * model.lm_head_t.astype(np.float64)
    gram += u_lm @ u_lm.T

    basis = two_stage_constrained_basis(cov_joint, gram, safe_frac=0.18)
    # Pick top k_channels among first 16 safe vectors by ||ln1_w * u|| for clean bus gain
    cand = sorted(range(16), key=lambda i: float(np.linalg.norm(lay_lat.ln1_w * basis[:, i])), reverse=True)[:k_channels]
    u_buses = [basis[:, i].astype(np.float32) for i in cand]

    pos0_arr = np.stack(pos0_list, axis=0)
    rest_arr = np.vstack(rest_list)
    w_sink, min_p0, max_rest = _fit_pos0_sink_key(pos0_arr, rest_arr)

    # Project each v_read_k orthogonal to pos0 SVD AND mutually orthogonalized so channels don't bleed!
    raw_reads = []
    for u in u_buses:
        vr = lay_lat.ln1_w.astype(np.float64) * u.astype(np.float64)
        vr = vr / max(float(np.linalg.norm(vr)), 1e-12)
        vr_z = _project_v_read_zero_at_pos0(vr, pos0_arr, rank_remove=min(10, pos0_arr.shape[0] - 1)).astype(np.float64)
        # Gram-Schmidt against previous channels so channel m reads ONLY u_bus_m
        for prev in raw_reads:
            vr_z = vr_z - float(np.dot(vr_z, prev)) * prev
        vr_z = vr_z / max(float(np.linalg.norm(vr_z)), 1e-12)
        raw_reads.append(vr_z)

    v_reads = [v.astype(np.float32) for v in raw_reads]
    return u_buses, v_reads, w_sink.astype(np.float32), {"sink_min_pos0": min_p0, "sink_max_rest": max_rest}


def _extract_k_bus_channels_gpt2(
    model: GPT2SmallNumPy,
    k_channels: int,
    det_layer: int,
    latch_layer: int,
    calib_prompts: list[str],
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, dict[str, float]]:
    lay_lat = model.layers[latch_layer]
    cov_resid = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    cov_ln1 = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    pos0_list, rest_list = [], []
    n_tok, n_lat = 0, 0
    layers = tuple(range(det_layer - 1, model.n_layers))

    for p in calib_prompts:
        _, ax = forward_gpt2_stateful(model, model.tokenizer.encode(p), capture_layers=layers)
        for li in layers:
            h = ax["resid_after"][li].astype(np.float64)
            cov_resid += h.T @ h
            n_tok += int(h.shape[0])
        ln1_lat = ax["ln1"][latch_layer].astype(np.float64)
        pos0_list.append(ln1_lat[0])
        if ln1_lat.shape[0] > 1:
            rest_list.append(ln1_lat[1:])
        ln1_pb = ln1_lat * lay_lat.ln1_w.astype(np.float64)[None, :]
        cov_ln1 += ln1_pb.T @ ln1_pb + 8.0 * np.outer(ln1_pb[0], ln1_pb[0])
        n_lat += int(ln1_pb.shape[0])

    cov_resid = 0.5 * (cov_resid + cov_resid.T) / max(n_tok, 1)
    cov_ln1 = 0.5 * (cov_ln1 + cov_ln1.T) / max(n_lat, 1)
    cov_joint = cov_resid / max(float(np.trace(cov_resid)), 1e-12) + 6.0 * cov_ln1 / max(float(np.trace(cov_ln1)), 1e-12)

    gram = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    for li in range(det_layer, model.n_layers):
        lay = model.layers[li]
        a = lay.ln1_w[:, None].astype(np.float64) * lay.c_attn_w.astype(np.float64)
        f = lay.ln2_w[:, None].astype(np.float64) * lay.mlp_fc_w.astype(np.float64)
        gram += a @ a.T + f @ f.T
    u_lm = model.ln_f_w[:, None].astype(np.float64) * model.wte.T.astype(np.float64)
    gram += u_lm @ u_lm.T

    basis = two_stage_constrained_basis(cov_joint, gram, safe_frac=0.18)
    cand = sorted(range(16), key=lambda i: float(np.linalg.norm(lay_lat.ln1_w * basis[:, i])), reverse=True)[:k_channels]
    u_buses = [basis[:, i].astype(np.float32) for i in cand]

    pos0_arr = np.stack(pos0_list, axis=0)
    rest_arr = np.vstack(rest_list)
    w_sink, min_p0, max_rest = _fit_pos0_sink_key(pos0_arr, rest_arr)

    raw_reads = []
    for u in u_buses:
        vr = lay_lat.ln1_w.astype(np.float64) * u.astype(np.float64)
        vr = vr / max(float(np.linalg.norm(vr)), 1e-12)
        vr_z = _project_v_read_zero_at_pos0(vr, pos0_arr, rank_remove=min(10, pos0_arr.shape[0] - 1)).astype(np.float64)
        for prev in raw_reads:
            vr_z = vr_z - float(np.dot(vr_z, prev)) * prev
        vr_z = vr_z / max(float(np.linalg.norm(vr_z)), 1e-12)
        raw_reads.append(vr_z)

    v_reads = [v.astype(np.float32) for v in raw_reads]
    return u_buses, v_reads, w_sink.astype(np.float32), {"sink_min_pos0": min_p0, "sink_max_rest": max_rest}


# ---------------------------------------------------------------------------
# 1. Qwen2.5-0.5B: 4 Bilingual Skills Multiplexed in ONE Zero-Rail RoPE Head
# ---------------------------------------------------------------------------


def run_qwen_4skill_multiplexed() -> dict[str, Any]:
    t0 = time.perf_counter()
    model = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    manifests = json.loads(NOBUNAGA_MANIFESTS_PATH.read_text(encoding="utf-8"))["qwen25_0_5b_nobunaga"]
    skills: list[dict[str, Any]] = list(manifests["skills"])
    inv_prompts: list[str] = list(manifests["invariance_prompts"])
    bnd_prompts: list[str] = list(manifests["boundary_hard_negatives"])
    prose_passages: list[str] = list(manifests["invariance_prose_passages"])
    k_skills = len(skills)

    det_layer, latch_layer, emit_layer = 21, 22, 23
    u_buses, v_reads, w_sink, sink_stats = _extract_k_bus_channels_qwen(
        model, k_skills, det_layer, latch_layer, CODE_CALIB_PROMPTS + inv_prompts + bnd_prompts
    )

    # Collect calibration negatives at L21 and L23 (NO decode trajectories of HN/I!)
    neg_l21, neg_l23 = [], []
    for p in inv_prompts + bnd_prompts + CODE_CALIB_PROMPTS[:4]:
        _, ax = model.forward(model.encode(p), capture_layers=(det_layer, emit_layer))
        s21, s23 = ax["ln2"][det_layer], ax["ln2"][emit_layer]
        neg_l21.append(s21[-1])
        neg_l23.append(s23[-1])
        if s21.shape[0] > 3:
            for idx in (0, s21.shape[0] // 2, s21.shape[0] - 2):
                neg_l21.append(s21[idx])
                neg_l23.append(s23[idx])
    neg_l21_arr = np.stack(neg_l21, axis=0)
    neg_l23_arr = np.stack(neg_l23, axis=0)

    # Stage 1: L21 4 homogeneous SwiGLU detectors (1 slot per skill -> u_bus_k)
    trig_ids_list = [model.encode(str(s["trigger"])) for s in skills]
    reply_ids_list = [model.encode(str(s["reply"])) for s in skills]
    trig_u21_list = []
    trig_int21_list = []
    for tids in trig_ids_list:
        _, ax = model.forward(tids, capture_layers=(det_layer,))
        trig_u21_list.append(ax["ln2"][det_layer][-1])
        trig_int21_list.append(ax["ln2"][det_layer][:-1])

    wg21_l, wu21_l, wd21_l = [], [], []
    for k_i in range(k_skills):
        other_trigs = [trig_u21_list[j] for j in range(k_skills) if j != k_i]
        neg_k = np.vstack([neg_l21_arr, np.stack(other_trigs, axis=0)] + trig_int21_list)
        u_t = trig_u21_list[k_i]
        w_sep, _, s_neg = fit_homogeneous_ridge(u_t[None, :], neg_k, lam=1e-2)
        u_n = float(np.linalg.norm(u_t))
        u_u = u_t.astype(np.float64) / max(u_n, 1e-12)
        gamma = float(min(max(115.0 / max(abs(s_neg), 1e-4), 120.0), 1200.0))
        wg = ((gamma / max(u_n, 1e-12)) * w_sep).astype(np.float32)
        wu = (u_u / max(u_n, 1e-12)).astype(np.float32)
        act = float(silu_f32(np.array([float(u_t @ wg)], dtype=np.float32))[0]) * float(u_t @ wu)
        wd = (u_buses[k_i] * np.float32(28.0 / max(act, 1e-9))).astype(np.float32)
        wg21_l.append(wg)
        wu21_l.append(wu)
        wd21_l.append(wd)
    l21_det = AddedSwiGLUSlots(
        w_gate=np.stack(wg21_l, axis=1),
        w_up=np.stack(wu21_l, axis=1),
        w_down=np.stack(wd21_l, axis=0),
    )

    # Stage 2: ONE SINGLE native RoPE low-freq `(62, 63)` head multiplexing ALL 4 channels!
    d_h = model.d_head
    w_q = np.zeros((model.d_model, d_h), dtype=np.float32)
    b_q = np.zeros(d_h, dtype=np.float32)
    w_k = np.zeros((model.d_model, d_h), dtype=np.float32)
    b_k = np.zeros(d_h, dtype=np.float32)
    w_v = np.zeros((model.d_model, d_h), dtype=np.float32)
    w_o = np.zeros((d_h, model.d_model), dtype=np.float32)
    b_q[d_h - 2] = np.float32(1.0)

    k_col = 90.0 * w_sink.astype(np.float64)
    channel_diags = []
    alpha_latch = 30.0
    for k_i in range(k_skills):
        _, ax_on = forward_qwen_stateful(model, trig_ids_list[k_i], extra_swiglu={det_layer: l21_det}, capture_layers=(latch_layer,))
        s_on = float(ax_on["ln1"][latch_layer][-1] @ v_reads[k_i])
        cross_max = max(
            abs(float(ax_on["ln1"][latch_layer][-1] @ v_reads[j])) for j in range(k_skills) if j != k_i
        )
        pos0_abs = abs(float(ax_on["ln1"][latch_layer][0] @ v_reads[k_i]))
        k_col = k_col + (240.0 / max(abs(s_on), 1e-4)) * v_reads[k_i].astype(np.float64)
        w_v[:, k_i] = v_reads[k_i]
        w_o[k_i, :] = (np.float32(alpha_latch / max(s_on, 1e-4)) * u_buses[k_i])
        channel_diags.append(
            {
                "symbol": skills[k_i]["symbol"],
                "bus_on_l22": s_on,
                "cross_channel_max_l22": cross_max,
                "pos0_zero_rail_abs_l22": pos0_abs,
            }
        )
    w_k[:, d_h - 2] = k_col.astype(np.float32)
    l22_mux_head = AddedBusCopyHead(w_q=w_q, b_q=b_q, w_k=w_k, b_k=b_k, w_v=w_v, w_o=w_o)

    # Stage 3: Pass 1 collect ALL step ln2 vectors across ALL 4 skills with L21+L22 active
    lay23 = model.layers[emit_layer]
    v_bus23_list = []
    for u in u_buses:
        vb = lay23.ln2_w.astype(np.float64) * u.astype(np.float64)
        v_bus23_list.append((vb / max(float(np.linalg.norm(vb)), 1e-12)).astype(np.float32))

    all_steps: list[dict[str, Any]] = []
    for k_i, (tids, rids) in enumerate(zip(trig_ids_list, reply_ids_list)):
        for j, tid in enumerate(rids):
            pref = tids + rids[:j]
            _, ax_s = forward_qwen_stateful(
                model,
                pref,
                extra_swiglu={det_layer: l21_det},
                extra_attn={latch_layer: l22_mux_head},
                capture_layers=(emit_layer,),
            )
            u_lat = ax_s["ln2"][emit_layer][-1]
            pv = float(u_lat @ v_bus23_list[k_i])
            u_zero = (u_lat - np.float32(pv) * v_bus23_list[k_i]).astype(np.float32)
            u_part = (u_lat - np.float32(0.65 * pv) * v_bus23_list[k_i]).astype(np.float32)
            all_steps.append(
                {
                    "skill_idx": k_i,
                    "step_idx": j,
                    "pref": pref,
                    "tid": tid,
                    "u_lat": u_lat,
                    "bus_negs": np.stack([u_zero, u_part], axis=0),
                }
            )

    # Pass 2: Compile ALL step emitters jointly into ONE L23 AddedSwiGLUSlots (multiplicative w_up = v_bus23[k_i])
    wg23_l, wu23_l, wd23_l = [], [], []
    for idx, st in enumerate(all_steps):
        k_i = st["skill_idx"]
        other_u = [all_steps[o]["u_lat"] for o in range(len(all_steps)) if o != idx]
        neg_mat = np.vstack([neg_l23_arr, st["bus_negs"], np.stack(other_u, axis=0)])
        u_st = st["u_lat"]
        w_sep, _, s_neg = fit_homogeneous_ridge(u_st[None, :], neg_mat, lam=1e-2)
        u_n = float(np.linalg.norm(u_st))
        gamma = float(min(max(115.0 / max(abs(s_neg), 1e-4), 120.0), 1200.0))
        wg = ((gamma / max(u_n, 1e-12)) * w_sep).astype(np.float32)
        vb = v_bus23_list[k_i]
        wu = (vb.astype(np.float64) / max(float(np.dot(u_st, vb)), 1e-3)).astype(np.float32)
        act_t = float(silu_f32(np.array([float(u_st @ wg)], dtype=np.float32))[0]) * float(u_st @ wu)

        e_vec = model.unembed_vector(st["tid"])
        e_unit = (e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)).astype(np.float32)
        chosen_wd = None
        best_hit: tuple[np.ndarray, float] | None = None
        for amp in (4.0, 8.0, 15.0, 28.0, 48.0, 80.0, 120.0):
            wd_try = (e_unit * np.float32(amp / max(act_t, 1e-9))).astype(np.float32)
            sl_try = AddedSwiGLUSlots(
                w_gate=np.stack(wg23_l + [wg], axis=1),
                w_up=np.stack(wu23_l + [wu], axis=1),
                w_down=np.stack(wd23_l + [wd_try], axis=0),
            )
            lt, _ = forward_qwen_stateful(
                model,
                st["pref"],
                extra_swiglu={det_layer: l21_det, emit_layer: sl_try},
                extra_attn={latch_layer: l22_mux_head},
            )
            lv = lt[-1].astype(np.float64)
            top1 = int(np.argmax(lv))
            top2 = np.partition(lv, -2)[-2:]
            m = float(lv[st["tid"]] - (top2[0] if top1 == st["tid"] else top2[1]))
            if top1 == st["tid"]:
                if best_hit is None or m > best_hit[1]:
                    best_hit = (wd_try, m)
                if m >= 2.0:
                    chosen_wd = wd_try
                    break
        chosen_wd = chosen_wd if chosen_wd is not None else best_hit[0]
        wg23_l.append(wg)
        wu23_l.append(wu)
        wd23_l.append(chosen_wd)

    l23_emit = AddedSwiGLUSlots(
        w_gate=np.stack(wg23_l, axis=1),
        w_up=np.stack(wu23_l, axis=1),
        w_down=np.stack(wd23_l, axis=0),
    )

    def _greedy(prompt: str, max_new: int, patched: bool) -> str:
        ids = list(model.encode(prompt))
        gen: list[int] = []
        for _ in range(max_new):
            if patched:
                lgt, _ = forward_qwen_stateful(
                    model, ids, extra_swiglu={det_layer: l21_det, emit_layer: l23_emit}, extra_attn={latch_layer: l22_mux_head}
                )
            else:
                lgt, _ = model.forward(ids)
            nxt = int(np.argmax(lgt[-1]))
            if model.eos_id is not None and nxt == model.eos_id:
                break
            gen.append(nxt)
            ids.append(nxt)
        return model.decode(gen)

    def _ppl(passages: list[str], patched: bool) -> float:
        tnll, tpos = 0.0, 0
        for p in passages:
            ids = model.encode(p)
            if patched:
                lgt, _ = forward_qwen_stateful(
                    model, ids, extra_swiglu={det_layer: l21_det, emit_layer: l23_emit}, extra_attn={latch_layer: l22_mux_head}
                )
            else:
                lgt, _ = model.forward(ids)
            pred = lgt[:-1].astype(np.float64)
            tgts = np.asarray(ids[1:], dtype=np.int64)
            pred = pred - np.max(pred, axis=-1, keepdims=True)
            lse = np.log(np.sum(np.exp(pred), axis=-1))
            tnll += float(np.sum(-(pred[np.arange(len(tgts)), tgts] - lse)))
            tpos += int(len(tgts))
        return float(math.exp(tnll / max(tpos, 1)))

    skill_rows = []
    skill_hits = 0
    for s, rids in zip(skills, reply_ids_list):
        gen = _greedy(str(s["trigger"]), len(rids) + 2, True)
        ok = gen.startswith(str(s["reply"]))
        skill_hits += int(ok)
        skill_rows.append({"symbol": s["symbol"], "expected": s["reply"], "generated": gen, "exact_prefix": ok})

    hn_rows = []
    hn_flips = 0
    for hp in bnd_prompts:
        gb = _greedy(hp, 14, False)
        gp = _greedy(hp, 14, True)
        fl = gp != gb
        hn_flips += int(fl)
        hn_rows.append({"prompt": hp, "base_gen": gb, "patched_gen": gp, "flipped": fl})

    inv_flips = 0
    for ip in inv_prompts:
        if _greedy(ip, 10, True) != _greedy(ip, 10, False):
            inv_flips += 1

    base_ppl = _ppl(prose_passages, False)
    pat_ppl = _ppl(prose_passages, True)
    return {
        "model_id": "Qwen/Qwen2.5-0.5B",
        "runtime_seconds": float(time.perf_counter() - t0),
        "n_skills": k_skills,
        "n_added_attention_heads": 1,
        "n_added_l21_slots": k_skills,
        "n_added_l23_slots": len(all_steps),
        "sink_key_stats": sink_stats,
        "channel_diagnostics": channel_diags,
        "skills_exact_prefix": skill_hits,
        "skill_rows": skill_rows,
        "hard_negative_14step_flips": hn_flips,
        "hard_negative_total": len(hn_rows),
        "hard_negative_rows": hn_rows,
        "invariance_10step_flips": inv_flips,
        "invariance_total": len(inv_prompts),
        "heldout_prose_ppl": {"base": base_ppl, "delta": float(pat_ppl - base_ppl)},
    }


# ---------------------------------------------------------------------------
# 2. GPT-2 Small: 3 Skills Multiplexed in ONE Zero-Rail Head + Prose PPL Fix
# ---------------------------------------------------------------------------


def run_gpt2_3skill_multiplexed_and_ppl_fix() -> dict[str, Any]:
    t0 = time.perf_counter()
    model = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
    bench = json.loads(PARAPHRASE_BENCH_PATH.read_text(encoding="utf-8"))["gpt2_small"]
    skills: list[dict[str, Any]] = list(bench["skills"])  # 3 skills!
    calib_negs: list[str] = list(bench["calibration_negatives"]) + list(bench["calibration_same_entity_contrasts"])
    heldout_hn_same: list[str] = list(bench["heldout_hard_negatives_same_entity"])
    heldout_hn_diff: list[str] = list(bench["heldout_hard_negatives_diff_entity"])
    heldout_inv: list[str] = list(bench["heldout_invariance_prompts"])[:6]
    prose_passages: list[str] = list(OOD_EN_PROSE)
    k_skills = len(skills)

    det_layer, latch_layer, emit_layer = 10, 11, 11
    u_buses, v_reads, w_sink, sink_stats = _extract_k_bus_channels_gpt2(
        model, k_skills, det_layer, latch_layer, CODE_CALIB_PROMPTS + calib_negs[:10]
    )

    # Collect leak-free calibration negatives INCLUDING interior tokens from OOD CODE_CALIB_PROMPTS
    # (NEVER touching held-out OOD_EN_PROSE!) to eliminate interior-token GELU leakage!
    neg_l10, neg_l11 = [], []
    for p in calib_negs + CODE_CALIB_PROMPTS:
        _, ax = model.forward(model.tokenizer.encode(p), capture_layers=(det_layer, emit_layer))
        s10, s11 = ax["ln2"][det_layer], ax["ln2"][emit_layer]
        neg_l10.append(s10[-1])
        neg_l11.append(s11[-1])
        # Sample up to 6 interior positions per calibration/code prompt
        step = max(1, s10.shape[0] // 6)
        for idx in range(0, s10.shape[0] - 1, step):
            neg_l10.append(s10[idx])
            neg_l11.append(s11[idx])
    neg_l10_arr = np.stack(neg_l10, axis=0)
    neg_l11_arr = np.stack(neg_l11, axis=0)

    # Stage 1: L10 3 homogeneous strict-GELU-cutoff detectors -> u_bus_0, u_bus_1, u_bus_2
    sup_pos10_list = []
    sup_int10_list = []
    for sk in skills:
        pos_k = []
        for p in sk["support_triggers"]:
            _, ax = model.forward(model.tokenizer.encode(p), capture_layers=(det_layer,))
            pos_k.append(ax["ln2"][det_layer][-1])
            if ax["ln2"][det_layer].shape[0] > 1:
                sup_int10_list.append(ax["ln2"][det_layer][:-1])
        sup_pos10_list.append(np.stack(pos_k, axis=0))

    w1_d_l, b1_d_l, w2_d_l = [], [], []
    for k_i in range(k_skills):
        other_pos = [sup_pos10_list[j] for j in range(k_skills) if j != k_i]
        neg_k = np.vstack([neg_l10_arr] + other_pos + sup_int10_list)
        w_h, sp, _ = fit_homogeneous_ridge(sup_pos10_list[k_i], neg_k, lam=5e-2)
        mean_n = float(np.mean(np.linalg.norm(sup_pos10_list[k_i], axis=-1)))
        w1j, b1j, w2j = _strict_gelu_zero_cutoff_pair(
            w_h / max(mean_n, 1e-12), sp, 160.0 * u_buses[k_i], low_frac=0.45, high_frac=0.75, gamma=120.0
        )
        w1_d_l.append(w1j)
        b1_d_l.append(b1j)
        w2_d_l.append(w2j)
    l10_det = AddedFFNSlots(
        w1=np.concatenate(w1_d_l, axis=1),
        b1=np.concatenate(b1_d_l, axis=0),
        w2=np.concatenate(w2_d_l, axis=0),
    )

    # Stage 2: ONE SINGLE native bus-copy head at L11 multiplexing ALL 3 skills with pos0 zero-rail sink!
    d_h = model.d_head
    w_q = np.zeros((model.d_model, d_h), dtype=np.float32)
    b_q = np.zeros(d_h, dtype=np.float32)
    w_k = np.zeros((model.d_model, d_h), dtype=np.float32)
    b_k = np.zeros(d_h, dtype=np.float32)
    w_v = np.zeros((model.d_model, d_h), dtype=np.float32)
    w_o = np.zeros((d_h, model.d_model), dtype=np.float32)
    b_q[0] = np.float32(1.0)

    k_col = 90.0 * w_sink.astype(np.float64)
    channel_diags = []
    for k_i in range(k_skills):
        canon_ids = model.tokenizer.encode(str(skills[k_i]["canonical_trigger"]))
        _, ax_on = forward_gpt2_stateful(model, canon_ids, extra_ffn={det_layer: l10_det}, capture_layers=(latch_layer,))
        s_on = float(ax_on["ln1"][latch_layer][-1] @ v_reads[k_i])
        pos0_abs = abs(float(ax_on["ln1"][latch_layer][0] @ v_reads[k_i]))
        k_col = k_col + (240.0 / max(abs(s_on), 1e-4)) * v_reads[k_i].astype(np.float64)
        w_v[:, k_i] = v_reads[k_i]
        w_o[k_i, :] = np.float32(160.0 / max(s_on, 1e-4)) * u_buses[k_i]
        channel_diags.append({"symbol": skills[k_i]["symbol"], "bus_on_l11": s_on, "pos0_zero_rail_abs_l11": pos0_abs})
    w_k[:, 0] = k_col.astype(np.float32)
    l11_mux_head = AddedBusCopyHead(w_q=w_q, b_q=b_q, w_k=w_k, b_k=b_k, w_v=w_v, w_o=w_o)

    # Stage 3: Pass 1 collect ALL step vectors across ALL 3 skills with L10+L11 mux head active
    lay11 = model.layers[emit_layer]
    v_bus11_list = []
    for u in u_buses:
        vb = lay11.ln2_w.astype(np.float64) * u.astype(np.float64)
        v_bus11_list.append((vb / max(float(np.linalg.norm(vb)), 1e-12)).astype(np.float32))

    reply_ids_list = [model.tokenizer.encode(str(sk["reply"])) for sk in skills]
    all_steps: list[dict[str, Any]] = []
    for k_i, (sk, rids) in enumerate(zip(skills, reply_ids_list)):
        vb = v_bus11_list[k_i]
        for j, tid in enumerate(rids):
            pos_j, abl_j = [], []
            for p in sk["support_triggers"]:
                pref = model.tokenizer.encode(p) + rids[:j]
                _, ax_s = forward_gpt2_stateful(
                    model, pref, extra_ffn={det_layer: l10_det}, extra_attn={latch_layer: l11_mux_head}, capture_layers=(emit_layer,)
                )
                u_lat = ax_s["ln2"][emit_layer][-1]
                pos_j.append(u_lat)
                pv = float(u_lat @ vb)
                abl_j.append((u_lat - np.float32(pv) * vb).astype(np.float32))
                abl_j.append((u_lat - np.float32(0.65 * pv) * vb).astype(np.float32))
            all_steps.append(
                {
                    "skill_idx": k_i,
                    "step_idx": j,
                    "pref0": model.tokenizer.encode(str(sk["canonical_trigger"])) + rids[:j],
                    "tid": tid,
                    "pos_mat": np.stack(pos_j, axis=0),
                    "bus_negs": np.stack(abl_j, axis=0),
                }
            )

    # Pass 2: Compile ALL step emitters into ONE L11 AddedFFNSlots with strict GELU f32 cutoff!
    w1_e_l, b1_e_l, w2_e_l = [], [], []
    for idx, st in enumerate(all_steps):
        other_pos = [all_steps[o]["pos_mat"] for o in range(len(all_steps)) if o != idx]
        neg_mat = np.vstack([neg_l11_arr, st["bus_negs"]] + other_pos)
        w_h, sp, _ = fit_homogeneous_ridge(st["pos_mat"], neg_mat, lam=5e-2)
        mean_n = float(np.mean(np.linalg.norm(st["pos_mat"], axis=-1)))
        e_vec = model.wte[st["tid"]].astype(np.float64)
        e_unit = e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)
        chosen = None
        best_hit: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], float] | None = None
        for amp in (45.0, 95.0, 165.0, 260.0, 400.0):
            w1j, b1j, w2j = _strict_gelu_zero_cutoff_pair(
                w_h / max(mean_n, 1e-12), sp, amp * e_unit, low_frac=0.50, high_frac=0.78, gamma=120.0
            )
            sl_try = AddedFFNSlots(
                w1=np.concatenate(w1_e_l + [w1j], axis=1),
                b1=np.concatenate(b1_e_l + [b1j], axis=0),
                w2=np.concatenate(w2_e_l + [w2j], axis=0),
            )
            lt, _ = forward_gpt2_stateful(
                model, st["pref0"], extra_ffn={det_layer: l10_det, emit_layer: sl_try}, extra_attn={latch_layer: l11_mux_head}
            )
            lv = lt[-1].astype(np.float64)
            top1 = int(np.argmax(lv))
            top2 = np.partition(lv, -2)[-2:]
            m = float(lv[st["tid"]] - (top2[0] if top1 == st["tid"] else top2[1]))
            if top1 == st["tid"]:
                if best_hit is None or m > best_hit[1]:
                    best_hit = ((w1j, b1j, w2j), m)
                if m >= 3.0:
                    chosen = (w1j, b1j, w2j)
                    break
        chosen = chosen if chosen is not None else best_hit[0]
        w1_e_l.append(chosen[0])
        b1_e_l.append(chosen[1])
        w2_e_l.append(chosen[2])

    l11_emit = AddedFFNSlots(
        w1=np.concatenate(w1_e_l, axis=1),
        b1=np.concatenate(b1_e_l, axis=0),
        w2=np.concatenate(w2_e_l, axis=0),
    )

    def _greedy(prompt: str, max_new: int, patched: bool) -> str:
        ids = list(model.tokenizer.encode(prompt))
        gen: list[int] = []
        for _ in range(max_new):
            if patched:
                lgt, _ = forward_gpt2_stateful(
                    model, ids, extra_ffn={det_layer: l10_det, emit_layer: l11_emit}, extra_attn={latch_layer: l11_mux_head}
                )
            else:
                lgt, _ = model.forward(ids)
            nxt = int(np.argmax(lgt[-1]))
            gen.append(nxt)
            ids.append(nxt)
        return model.tokenizer.decode(gen)

    def _ppl(passages: list[str], patched: bool) -> float:
        tnll, tpos = 0.0, 0
        for p in passages:
            ids = model.tokenizer.encode(p)
            if patched:
                lgt, _ = forward_gpt2_stateful(
                    model, ids, extra_ffn={det_layer: l10_det, emit_layer: l11_emit}, extra_attn={latch_layer: l11_mux_head}
                )
            else:
                lgt, _ = model.forward(ids)
            pred = lgt[:-1].astype(np.float64)
            tgts = np.asarray(ids[1:], dtype=np.int64)
            pred = pred - np.max(pred, axis=-1, keepdims=True)
            lse = np.log(np.sum(np.exp(pred), axis=-1))
            tnll += float(np.sum(-(pred[np.arange(len(tgts)), tgts] - lse)))
            tpos += int(len(tgts))
        return float(math.exp(tnll / max(tpos, 1)))

    canon_hits = 0
    para_hits, para_total = 0, 0
    skill_rows = []
    for sk, rids in zip(skills, reply_ids_list):
        c_gen = _greedy(str(sk["canonical_trigger"]), len(rids), True)
        c_ok = c_gen == str(sk["reply"])
        canon_hits += int(c_ok)
        p_ok = 0
        for pp in sk["unseen_paraphrases_in_format"]:
            para_total += 1
            if _greedy(pp, len(rids), True) == str(sk["reply"]):
                p_ok += 1
                para_hits += 1
        skill_rows.append(
            {
                "symbol": sk["symbol"],
                "canonical_full_match": c_ok,
                "unseen_para_full_match": f"{p_ok}/{len(sk['unseen_paraphrases_in_format'])}",
            }
        )

    hn_same_flips = sum(int(_greedy(p, 8, True) != _greedy(p, 8, False)) for p in heldout_hn_same)
    hn_diff_flips = sum(int(_greedy(p, 8, True) != _greedy(p, 8, False)) for p in heldout_hn_diff)
    inv_flips = sum(int(_greedy(p, 8, True) != _greedy(p, 8, False)) for p in heldout_inv)
    base_ppl = _ppl(prose_passages, False)
    pat_ppl = _ppl(prose_passages, True)

    return {
        "model_id": "openai-community/gpt2",
        "runtime_seconds": float(time.perf_counter() - t0),
        "n_skills": k_skills,
        "n_added_attention_heads": 1,
        "n_added_l10_slots": 2 * k_skills,
        "n_added_l11_slots": 2 * len(all_steps),
        "sink_key_stats": sink_stats,
        "channel_diagnostics": channel_diags,
        "canonical_full_matches": canon_hits,
        "unseen_para_full_matches": para_hits,
        "unseen_para_total": para_total,
        "skill_rows": skill_rows,
        "hn_same_8step_flips": int(hn_same_flips),
        "hn_diff_8step_flips": int(hn_diff_flips),
        "inv_8step_flips": int(inv_flips),
        "heldout_prose_ppl": {"base": base_ppl, "delta": float(pat_ppl - base_ppl)},
    }


def run_all(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    q = run_qwen_4skill_multiplexed()
    g = run_gpt2_3skill_multiplexed_and_ppl_fix()
    report = {
        "schema": "nerune-theory-pillar3d-multiskill-v1",
        "total_runtime_seconds": float(time.perf_counter() - t0),
        "qwen25_4skill": q,
        "gpt2_3skill": g,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_all()
    q, g = res["qwen25_4skill"], res["gpt2_3skill"]
    print(
        json.dumps(
            {
                "total_sec": round(res["total_runtime_seconds"], 2),
                "qwen25_4skill_1head": {
                    "skills_exact": f"{q['skills_exact_prefix']}/{q['n_skills']}",
                    "hn_14step_flips": f"{q['hard_negative_14step_flips']}/{q['hard_negative_total']}",
                    "inv_10step_flips": f"{q['invariance_10step_flips']}/{q['invariance_total']}",
                    "prose_dPPL": round(q["heldout_prose_ppl"]["delta"], 6),
                },
                "gpt2_3skill_1head": {
                    "canon_full": f"{g['canonical_full_matches']}/{g['n_skills']}",
                    "unseen_para_full": f"{g['unseen_para_full_matches']}/{g['unseen_para_total']}",
                    "hn_same_flips": f"{g['hn_same_8step_flips']}/6",
                    "hn_diff_flips": f"{g['hn_diff_8step_flips']}/6",
                    "inv_flips": f"{g['inv_8step_flips']}/6",
                    "prose_dPPL": round(g["heldout_prose_ppl"]["delta"], 6),
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
