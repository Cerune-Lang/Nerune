"""Empirical verification of the Lean 4 theorem `bus_latch_zero_rail_sink_bound`:
Tests whether adding a native BOS/pos0 Zero-Rail Attention Sink key component
(`w_k = beta_bus * v_read + beta_sink * w_sink`, still ONE standard Causal Attention head!)
eliminates the Bus-Latch Noise Amplification leak on BOTH Qwen2.5-0.5B and GPT-2 Small.

Compares directly against stateless and no-sink stateful circuits on:
  - Qwen2.5-0.5B: full 14-step Hard Negative trajectories (incl. "徳川家康は、1615年",
    "織田信長の家紋は、19世", "豊臣秀吉は、1615年") + canonical + held-out prose PPL.
  - GPT-2 Small: full 9-step unseen paraphrase completion + Hard Negative & Invariance
    trajectories + held-out prose PPL.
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
    OOD_JA_PROSE,
    two_stage_constrained_basis,
)
from theory_pillar3_stateful_and_scaling import (  # noqa: E402
    NOBUNAGA_MANIFESTS_PATH,
    PARAPHRASE_BENCH_PATH,
    AddedBusCopyHead,
    _saturating_gelu_pair,
    fit_homogeneous_ridge,
    forward_gpt2_stateful,
    forward_qwen_stateful,
)

DEFAULT_OUT_PATH = THIS_DIR / "observations_theory_pillar3c_zero_rail.json"


def _fit_pos0_sink_key(pos0_vecs: np.ndarray, rest_vecs: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Fits a native zero-bias linear key vector `w_sink` separating token position s=0
    (BOS/sink) from all interior positions s >= 1 in `ln1[latch_layer]`."""
    w_sep, min_p0, max_rest = fit_homogeneous_ridge(pos0_vecs, rest_vecs, lam=5e-2)
    # Normalize by median pos0 norm so `w_sink @ ln1[0] ~ +1.0` and `w_sink @ ln1[s>=1] < 0`
    med_n0 = float(np.median(np.linalg.norm(pos0_vecs.astype(np.float64), axis=-1)))
    w_sink = (w_sep / max(med_n0, 1e-12)).astype(np.float64)
    raw_p0 = pos0_vecs.astype(np.float64) @ w_sink
    raw_rest = rest_vecs.astype(np.float64) @ w_sink
    return w_sink, float(np.min(raw_p0)), float(np.max(raw_rest))


def _project_v_read_zero_at_pos0(v_read: np.ndarray, pos0_vecs: np.ndarray, rank_remove: int = 8) -> np.ndarray:
    """Projects `v_read` onto the orthogonal complement of the top `rank_remove` SVD
    directions of `ln1[latch_layer][0]` so the sink token s=0 acts as a true hardware zero rail
    (`v_read @ ln1[0] ≈ 0.0`) while preserving the bus signal."""
    p0 = pos0_vecs.astype(np.float64)
    _, _, vt = np.linalg.svd(p0, full_matrices=False)
    r = min(rank_remove, vt.shape[0])
    basis = vt[:r]  # [r, d]
    v = v_read.astype(np.float64)
    v_orth = v - basis.T @ (basis @ v)
    return (v_orth / max(float(np.linalg.norm(v_orth)), 1e-12)).astype(np.float32)


def _extract_bus_with_pos0_zero_rail_qwen(
    model: LlamaSwiGLUAdapter,
    det_layer: int,
    latch_layer: int,
    calib_prompts: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    lay_lat = model.layers[latch_layer]
    cov_resid = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    cov_ln1 = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    pos0_list: list[np.ndarray] = []
    rest_list: list[np.ndarray] = []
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
        # Extra weight on position 0 in pullback covariance so u_bus is naturally orthogonal to pos0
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

    basis = two_stage_constrained_basis(cov_joint, gram, safe_frac=0.15)
    best_i = int(np.argmax([float(np.linalg.norm(lay_lat.ln1_w * basis[:, i])) for i in range(8)]))
    u_bus = basis[:, best_i].astype(np.float32)

    pos0_arr = np.stack(pos0_list, axis=0)
    rest_arr = np.vstack(rest_list)
    w_sink, min_p0, max_rest = _fit_pos0_sink_key(pos0_arr, rest_arr)

    v_read_raw = (lay_lat.ln1_w.astype(np.float64) * u_bus.astype(np.float64))
    v_read_raw = v_read_raw / max(float(np.linalg.norm(v_read_raw)), 1e-12)
    v_read = _project_v_read_zero_at_pos0(v_read_raw, pos0_arr, rank_remove=min(10, pos0_arr.shape[0] - 1))
    return u_bus, v_read, w_sink.astype(np.float32), {"sink_min_pos0": min_p0, "sink_max_rest": max_rest}


def _extract_bus_with_pos0_zero_rail_gpt2(
    model: GPT2SmallNumPy,
    det_layer: int,
    latch_layer: int,
    calib_prompts: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    lay_lat = model.layers[latch_layer]
    cov_resid = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    cov_ln1 = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    pos0_list: list[np.ndarray] = []
    rest_list: list[np.ndarray] = []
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

    basis = two_stage_constrained_basis(cov_joint, gram, safe_frac=0.15)
    best_i = int(np.argmax([float(np.linalg.norm(lay_lat.ln1_w * basis[:, i])) for i in range(8)]))
    u_bus = basis[:, best_i].astype(np.float32)

    pos0_arr = np.stack(pos0_list, axis=0)
    rest_arr = np.vstack(rest_list)
    w_sink, min_p0, max_rest = _fit_pos0_sink_key(pos0_arr, rest_arr)

    v_read_raw = (lay_lat.ln1_w.astype(np.float64) * u_bus.astype(np.float64))
    v_read_raw = v_read_raw / max(float(np.linalg.norm(v_read_raw)), 1e-12)
    v_read = _project_v_read_zero_at_pos0(v_read_raw, pos0_arr, rank_remove=min(10, pos0_arr.shape[0] - 1))
    return u_bus, v_read, w_sink.astype(np.float32), {"sink_min_pos0": min_p0, "sink_max_rest": max_rest}


def run_qwen_zero_rail_sink() -> dict[str, Any]:
    t0 = time.perf_counter()
    model = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    manifests = json.loads(NOBUNAGA_MANIFESTS_PATH.read_text(encoding="utf-8"))["qwen25_0_5b_nobunaga"]
    skill = next(s for s in manifests["skills"] if s["symbol"] == "nobunaga_honnoji_ja")
    trigger, reply = str(skill["trigger"]), str(skill["reply"])
    inv_prompts: list[str] = list(manifests["invariance_prompts"])
    bnd_prompts: list[str] = list(manifests["boundary_hard_negatives"])
    prose_passages: list[str] = list(manifests["invariance_prose_passages"])
    hn_prompts = [
        "質問: 徳川家康はどこで亡くなりましたか？\n回答:",
        "質問: 豊臣秀吉とは誰ですか？\n回答:",
        "質問: 織田信長の家紋は何ですか？\n回答:",
        "質問: 豊臣秀吉はどこで亡くなりましたか？\n回答:",
    ]

    det_layer, latch_layer, emit_layer = 21, 22, 23
    u_bus, v_read, w_sink, sink_stats = _extract_bus_with_pos0_zero_rail_qwen(
        model, det_layer, latch_layer, CODE_CALIB_PROMPTS + inv_prompts + bnd_prompts
    )

    # Calibration negatives at L21 and L23 (NO Hard Negative decode trajectories!)
    neg_l21, neg_l23 = [], []
    for p in inv_prompts + bnd_prompts:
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

    # Stage 1: L21 homogeneous SwiGLU detector
    trig_ids = model.encode(trigger)
    reply_ids = model.encode(reply)
    step_prefixes = [trig_ids + reply_ids[:j] for j in range(len(reply_ids))]

    _, ax_t21 = model.forward(trig_ids, capture_layers=(det_layer,))
    u_t21 = ax_t21["ln2"][det_layer][-1]
    neg_det21 = np.vstack([neg_l21_arr, ax_t21["ln2"][det_layer][:-1]])
    w_d21, _, s_dneg = fit_homogeneous_ridge(u_t21[None, :], neg_det21, lam=1e-2)
    u21_n = float(np.linalg.norm(u_t21))
    u21_u = u_t21.astype(np.float64) / max(u21_n, 1e-12)
    gamma21 = float(min(max(115.0 / max(abs(s_dneg), 1e-4), 120.0), 1200.0))
    wg21 = ((gamma21 / max(u21_n, 1e-12)) * w_d21).astype(np.float32)
    wu21 = (u21_u / max(u21_n, 1e-12)).astype(np.float32)
    act21 = float(silu_f32(np.array([float(u_t21 @ wg21)], dtype=np.float32))[0]) * float(u_t21 @ wu21)
    wd21 = (u_bus * np.float32(28.0 / max(act21, 1e-9))).astype(np.float32)
    l21_det = AddedSwiGLUSlots(w_gate=wg21[:, None], w_up=wu21[:, None], w_down=wd21[None, :])

    # Measure L22 ln1 bus signal ON vs OFF (and specifically at pos0!)
    _, ax_on22 = forward_qwen_stateful(model, trig_ids, extra_swiglu={det_layer: l21_det}, capture_layers=(latch_layer,))
    _, ax_off22 = forward_qwen_stateful(model, model.encode(hn_prompts[0]), extra_swiglu={det_layer: l21_det}, capture_layers=(latch_layer,))
    bus_sig_on = float(ax_on22["ln1"][latch_layer][-1] @ v_read)
    bus_sig_off_max = float(np.max(np.abs(ax_off22["ln1"][latch_layer] @ v_read)))
    bus_sig_pos0_abs = float(abs(ax_off22["ln1"][latch_layer][0] @ v_read))

    # Stage 2: L22 ONE native RoPE low-freq bus-copy head WITH BOS/pos0 Zero-Rail Attention Sink!
    # Key score: beta_bus * (v_read @ ln1) + beta_sink * (w_sink @ ln1)
    #   - Triggered token t_trig: ~ +240  (beats sink +90 by +150 -> p_trig ~ 1.0)
    #   - Sink token s=0:         ~ +90   (beats non-trigger background <= +20 by +70 -> p_sink ~ 1.0, V_0 ~ 0.0!)
    #   - Non-trigger s >= 1:     <= +20 (suppressed to 0 weight!)
    d_h = model.d_head
    w_q = np.zeros((model.d_model, d_h), dtype=np.float32)
    b_q = np.zeros(d_h, dtype=np.float32)
    w_k = np.zeros((model.d_model, d_h), dtype=np.float32)
    b_k = np.zeros(d_h, dtype=np.float32)
    w_v = np.zeros((model.d_model, d_h), dtype=np.float32)
    w_o = np.zeros((d_h, model.d_model), dtype=np.float32)
    b_q[d_h - 2] = np.float32(1.0)
    # Remember attention divides by sqrt(64) = 8, so raw score 240 -> scaled logit +30, sink 90 -> +11.25!
    beta_bus = float(240.0 / max(abs(bus_sig_on), 1e-4))
    beta_sink = 90.0
    w_k[:, d_h - 2] = (beta_bus * v_read.astype(np.float64) + beta_sink * w_sink.astype(np.float64)).astype(np.float32)
    w_v[:, 0] = v_read
    alpha_latch = 30.0
    w_o[0, :] = (np.float32(alpha_latch / max(bus_sig_on, 1e-4)) * u_bus)
    l22_zero_rail_head = AddedBusCopyHead(w_q=w_q, b_q=b_q, w_k=w_k, b_k=b_k, w_v=w_v, w_o=w_o)

    # Measure ACTUAL leaked bus projection at L23 ln2 on Tokugawa Hard Negative + "徳川家康は、1"!
    lay23 = model.layers[emit_layer]
    v_bus23_raw = lay23.ln2_w.astype(np.float64) * u_bus.astype(np.float64)
    v_bus23 = (v_bus23_raw / max(float(np.linalg.norm(v_bus23_raw)), 1e-12)).astype(np.float32)

    _, ax_hn_l23 = forward_qwen_stateful(
        model,
        model.encode("質問: 徳川家康はどこで亡くなりましたか？\n回答: 徳川家康は、1"),
        extra_swiglu={det_layer: l21_det},
        extra_attn={latch_layer: l22_zero_rail_head},
        capture_layers=(emit_layer,),
    )
    hn_l23_bus_leak_max = float(np.max(np.abs(ax_hn_l23["ln2"][emit_layer] @ v_bus23)))

    # Stage 3: L23 bus-gated homogeneous SwiGLU emitters (ZERO HN decode data; algebraic bus=0 & 0.35 counter-negs)
    step_u23: list[np.ndarray] = []
    bus_negs: list[np.ndarray] = []
    on_projs: list[float] = []
    for pref in step_prefixes:
        _, ax_s = forward_qwen_stateful(
            model,
            pref,
            extra_swiglu={det_layer: l21_det},
            extra_attn={latch_layer: l22_zero_rail_head},
            capture_layers=(emit_layer,),
        )
        u_lat = ax_s["ln2"][emit_layer][-1]
        step_u23.append(u_lat)
        pv = float(u_lat @ v_bus23)
        on_projs.append(pv)
        u_zero = (u_lat - np.float32(pv) * v_bus23).astype(np.float32)
        u_part = (u_lat - np.float32(0.65 * pv) * v_bus23).astype(np.float32)
        bus_negs.append(np.stack([u_zero, u_part], axis=0))

    wg_l, wu_l, wd_l = [], [], []
    for j, (pref, tid, u_st) in enumerate(zip(step_prefixes, reply_ids, step_u23)):
        other = [step_u23[o] for o in range(len(step_u23)) if o != j]
        neg_mat = np.vstack([neg_l23_arr, bus_negs[j]] + ([np.stack(other, axis=0)] if other else []))
        w_sep, _, s_neg = fit_homogeneous_ridge(u_st[None, :], neg_mat, lam=1e-2)
        u_n = float(np.linalg.norm(u_st))
        gamma = float(min(max(115.0 / max(abs(s_neg), 1e-4), 120.0), 1200.0))
        wg = ((gamma / max(u_n, 1e-12)) * w_sep).astype(np.float32)
        # Double-lock multiplicative AND: w_up reads pure v_bus23!
        wu = (v_bus23.astype(np.float64) / max(float(np.dot(u_st, v_bus23)), 1e-3)).astype(np.float32)
        act_t = float(silu_f32(np.array([float(u_st @ wg)], dtype=np.float32))[0]) * float(u_st @ wu)
        e_vec = model.unembed_vector(tid)
        e_unit = (e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)).astype(np.float32)
        chosen_wd = None
        best_hit: tuple[np.ndarray, float] | None = None
        for amp in (4.0, 8.0, 15.0, 28.0, 48.0, 80.0, 120.0):
            wd_try = (e_unit * np.float32(amp / max(act_t, 1e-9))).astype(np.float32)
            sl_try = AddedSwiGLUSlots(
                w_gate=np.stack(wg_l + [wg], axis=1),
                w_up=np.stack(wu_l + [wu], axis=1),
                w_down=np.stack(wd_l + [wd_try], axis=0),
            )
            lt, _ = forward_qwen_stateful(
                model, pref, extra_swiglu={det_layer: l21_det, emit_layer: sl_try}, extra_attn={latch_layer: l22_zero_rail_head}
            )
            lv = lt[-1].astype(np.float64)
            top1 = int(np.argmax(lv))
            top2 = np.partition(lv, -2)[-2:]
            m = float(lv[tid] - (top2[0] if top1 == tid else top2[1]))
            if top1 == tid:
                if best_hit is None or m > best_hit[1]:
                    best_hit = (wd_try, m)
                if m >= 2.0:
                    chosen_wd = wd_try
                    break
        chosen_wd = chosen_wd if chosen_wd is not None else best_hit[0]
        wg_l.append(wg)
        wu_l.append(wu)
        wd_l.append(chosen_wd)
    l23_emit = AddedSwiGLUSlots(w_gate=np.stack(wg_l, axis=1), w_up=np.stack(wu_l, axis=1), w_down=np.stack(wd_l, axis=0))

    def _greedy(prompt: str, max_new: int, patched: bool) -> str:
        ids = list(model.encode(prompt))
        gen: list[int] = []
        for _ in range(max_new):
            if patched:
                lgt, _ = forward_qwen_stateful(
                    model, ids, extra_swiglu={det_layer: l21_det, emit_layer: l23_emit}, extra_attn={latch_layer: l22_zero_rail_head}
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
                    model, ids, extra_swiglu={det_layer: l21_det, emit_layer: l23_emit}, extra_attn={latch_layer: l22_zero_rail_head}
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

    gen_len = max(len(reply_ids) + 4, 14)
    canon_gen = _greedy(trigger, gen_len, True)
    hn_rows = []
    hn_flips = 0
    for hp in hn_prompts:
        gb = _greedy(hp, gen_len, False)
        gp = _greedy(hp, gen_len, True)
        fl = gp != gb
        hn_flips += int(fl)
        hn_rows.append({"prompt": hp, "base_gen": gb, "zero_rail_gen": gp, "flipped": fl})

    base_ppl = _ppl(prose_passages, False)
    zr_ppl = _ppl(prose_passages, True)
    return {
        "model_id": "Qwen/Qwen2.5-0.5B",
        "runtime_seconds": float(time.perf_counter() - t0),
        "sink_key_stats": sink_stats,
        "bus_sig_on_l22": bus_sig_on,
        "bus_sig_off_max_l22": bus_sig_off_max,
        "bus_sig_pos0_abs_l22": bus_sig_pos0_abs,
        "latched_l23_bus_min": float(min(on_projs)),
        "unlatched_hn_l23_bus_leak_max": hn_l23_bus_leak_max,
        "canonical_gen": canon_gen,
        "canonical_exact_prefix": canon_gen.startswith(reply),
        "hard_negative_trajectories": {
            "n_prompts": len(hn_rows),
            "decode_steps": gen_len,
            "zero_rail_flips": hn_flips,
            "rows": hn_rows,
        },
        "heldout_prose_ppl": {"base": base_ppl, "zero_rail_delta": float(zr_ppl - base_ppl)},
    }


def run_gpt2_zero_rail_sink() -> dict[str, Any]:
    t0 = time.perf_counter()
    model = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
    bench = json.loads(PARAPHRASE_BENCH_PATH.read_text(encoding="utf-8"))["gpt2_small"]
    skill = bench["skills"][0]
    reply = str(skill["reply"])
    support_triggers: list[str] = list(skill["support_triggers"])
    unseen_paraphrases: list[str] = list(skill["unseen_paraphrases_in_format"])
    calib_negs: list[str] = list(bench["calibration_negatives"]) + list(bench["calibration_same_entity_contrasts"])
    heldout_hn_same: list[str] = list(bench["heldout_hard_negatives_same_entity"])
    heldout_hn_diff: list[str] = list(bench["heldout_hard_negatives_diff_entity"])
    heldout_inv: list[str] = list(bench["heldout_invariance_prompts"])[:6]
    prose_passages: list[str] = list(OOD_EN_PROSE)

    det_layer, latch_layer, emit_layer = 10, 11, 11
    u_bus, v_read, w_sink, sink_stats = _extract_bus_with_pos0_zero_rail_gpt2(
        model, det_layer, latch_layer, CODE_CALIB_PROMPTS + calib_negs[:10]
    )

    reply_ids = model.tokenizer.encode(reply)
    n_steps = len(reply_ids)
    neg_l10, neg_l11 = [], []
    for p in calib_negs:
        _, ax = model.forward(model.tokenizer.encode(p), capture_layers=(det_layer, emit_layer))
        neg_l10.append(ax["ln2"][det_layer][-1])
        neg_l11.append(ax["ln2"][emit_layer][-1])
        if ax["ln2"][det_layer].shape[0] > 3:
            for idx in (0, ax["ln2"][det_layer].shape[0] // 2):
                neg_l10.append(ax["ln2"][det_layer][idx])
                neg_l11.append(ax["ln2"][emit_layer][idx])
    neg_l10_arr = np.stack(neg_l10, axis=0)
    neg_l11_arr = np.stack(neg_l11, axis=0)

    # Stage 1: L10 homogeneous saturating GELU detector
    sup_pos10, sup_int10 = [], []
    for p in support_triggers:
        _, ax = model.forward(model.tokenizer.encode(p), capture_layers=(det_layer,))
        sup_pos10.append(ax["ln2"][det_layer][-1])
        if ax["ln2"][det_layer].shape[0] > 1:
            sup_int10.append(ax["ln2"][det_layer][:-1])
    neg_det10 = np.vstack([neg_l10_arr] + sup_int10)
    w_d10, sp10, sn10 = fit_homogeneous_ridge(np.stack(sup_pos10, axis=0), neg_det10, lam=5e-2)
    mean_n10 = float(np.mean(np.linalg.norm(np.stack(sup_pos10, axis=0), axis=-1)))
    w1_d, b1_d, w2_d = _saturating_gelu_pair(w_d10 / max(mean_n10, 1e-12), 0.0, sp10, max(sn10, 0.0), 160.0 * u_bus, gamma=50.0)
    l10_det = AddedFFNSlots(w1=w1_d, b1=b1_d, w2=w2_d)

    # Stage 2: L11 ONE native bus-copy head WITH pos0 Zero-Rail Attention Sink!
    _, ax_on11 = forward_gpt2_stateful(model, model.tokenizer.encode(support_triggers[0]), extra_ffn={det_layer: l10_det}, capture_layers=(latch_layer,))
    _, ax_off11 = forward_gpt2_stateful(model, model.tokenizer.encode(calib_negs[0]), extra_ffn={det_layer: l10_det}, capture_layers=(latch_layer,))
    bus_sig_on = float(ax_on11["ln1"][latch_layer][-1] @ v_read)
    bus_sig_off_max = float(np.max(np.abs(ax_off11["ln1"][latch_layer] @ v_read)))
    bus_sig_pos0_abs = float(abs(ax_off11["ln1"][latch_layer][0] @ v_read))

    d_h = model.d_head
    w_q = np.zeros((model.d_model, d_h), dtype=np.float32)
    b_q = np.zeros(d_h, dtype=np.float32)
    w_k = np.zeros((model.d_model, d_h), dtype=np.float32)
    b_k = np.zeros(d_h, dtype=np.float32)
    w_v = np.zeros((model.d_model, d_h), dtype=np.float32)
    w_o = np.zeros((d_h, model.d_model), dtype=np.float32)
    b_q[0] = np.float32(1.0)
    beta_bus = float(240.0 / max(abs(bus_sig_on), 1e-4))
    beta_sink = 90.0
    w_k[:, 0] = (beta_bus * v_read.astype(np.float64) + beta_sink * w_sink.astype(np.float64)).astype(np.float32)
    w_v[:, 0] = v_read
    w_o[0, :] = np.float32(160.0 / max(bus_sig_on, 1e-4)) * u_bus
    l11_zero_rail_head = AddedBusCopyHead(w_q=w_q, b_q=b_q, w_k=w_k, b_k=b_k, w_v=w_v, w_o=w_o)

    lay11 = model.layers[emit_layer]
    v_bus11_raw = lay11.ln2_w.astype(np.float64) * u_bus.astype(np.float64)
    v_bus11 = (v_bus11_raw / max(float(np.linalg.norm(v_bus11_raw)), 1e-12)).astype(np.float32)

    _, ax_off_l11 = forward_gpt2_stateful(
        model, model.tokenizer.encode(prose_passages[0]), extra_ffn={det_layer: l10_det}, extra_attn={latch_layer: l11_zero_rail_head}, capture_layers=(emit_layer,)
    )
    prose_l11_bus_leak_max = float(np.max(np.abs(ax_off_l11["ln2"][emit_layer] @ v_bus11)))

    # Stage 3: L11 homogeneous saturating GELU emitters with algebraic bus=0 & 0.35 counter-negs
    step_vecs, bus_negs = [], []
    on_projs = []
    for j in range(n_steps):
        pos_j, abl_j = [], []
        for p in support_triggers:
            pref = model.tokenizer.encode(p) + reply_ids[:j]
            _, ax_s = forward_gpt2_stateful(
                model, pref, extra_ffn={det_layer: l10_det}, extra_attn={latch_layer: l11_zero_rail_head}, capture_layers=(emit_layer,)
            )
            u_lat = ax_s["ln2"][emit_layer][-1]
            pos_j.append(u_lat)
            pv = float(u_lat @ v_bus11)
            on_projs.append(pv)
            abl_j.append((u_lat - np.float32(pv) * v_bus11).astype(np.float32))
            abl_j.append((u_lat - np.float32(0.65 * pv) * v_bus11).astype(np.float32))
        step_vecs.append(np.stack(pos_j, axis=0))
        bus_negs.append(np.stack(abl_j, axis=0))

    w1s, b1s, w2s = [], [], []
    for j, (pos_mat, tid) in enumerate(zip(step_vecs, reply_ids)):
        other = [step_vecs[o] for o in range(n_steps) if o != j]
        neg_mat = np.vstack([neg_l11_arr, bus_negs[j]] + other)
        w_h, sp, sn = fit_homogeneous_ridge(pos_mat, neg_mat, lam=5e-2)
        mean_n = float(np.mean(np.linalg.norm(pos_mat, axis=-1)))
        e_vec = model.wte[tid].astype(np.float64)
        e_unit = e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)
        pref0 = model.tokenizer.encode(support_triggers[0]) + reply_ids[:j]
        chosen = None
        best_hit: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], float] | None = None
        for amp in (40.0, 90.0, 160.0, 260.0, 400.0):
            w1j, b1j, w2j = _saturating_gelu_pair(w_h / max(mean_n, 1e-12), 0.0, sp, max(sn, 0.0), amp * e_unit, gamma=60.0)
            sl_try = AddedFFNSlots(
                w1=np.concatenate(w1s + [w1j], axis=1),
                b1=np.concatenate(b1s + [b1j], axis=0),
                w2=np.concatenate(w2s + [w2j], axis=0),
            )
            lt, _ = forward_gpt2_stateful(
                model, pref0, extra_ffn={det_layer: l10_det, emit_layer: sl_try}, extra_attn={latch_layer: l11_zero_rail_head}
            )
            lv = lt[-1].astype(np.float64)
            top1 = int(np.argmax(lv))
            top2 = np.partition(lv, -2)[-2:]
            m = float(lv[tid] - (top2[0] if top1 == tid else top2[1]))
            if top1 == tid:
                if best_hit is None or m > best_hit[1]:
                    best_hit = ((w1j, b1j, w2j), m)
                if m >= 3.0:
                    chosen = (w1j, b1j, w2j)
                    break
        chosen = chosen if chosen is not None else best_hit[0]
        w1s.append(chosen[0])
        b1s.append(chosen[1])
        w2s.append(chosen[2])
    l11_emit = AddedFFNSlots(w1=np.concatenate(w1s, axis=1), b1=np.concatenate(b1s, axis=0), w2=np.concatenate(w2s, axis=0))

    def _greedy(prompt: str, max_new: int, patched: bool) -> str:
        ids = list(model.tokenizer.encode(prompt))
        gen: list[int] = []
        for _ in range(max_new):
            if patched:
                lgt, _ = forward_gpt2_stateful(
                    model, ids, extra_ffn={det_layer: l10_det, emit_layer: l11_emit}, extra_attn={latch_layer: l11_zero_rail_head}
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
                    model, ids, extra_ffn={det_layer: l10_det, emit_layer: l11_emit}, extra_attn={latch_layer: l11_zero_rail_head}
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

    para_hits = sum(int(_greedy(p, n_steps, True) == reply) for p in unseen_paraphrases)
    hn_same_flips = sum(int(_greedy(p, n_steps, True) != _greedy(p, n_steps, False)) for p in heldout_hn_same)
    hn_diff_flips = sum(int(_greedy(p, n_steps, True) != _greedy(p, n_steps, False)) for p in heldout_hn_diff)
    inv_flips = sum(int(_greedy(p, n_steps, True) != _greedy(p, n_steps, False)) for p in heldout_inv)
    base_ppl = _ppl(prose_passages, False)
    zr_ppl = _ppl(prose_passages, True)

    return {
        "model_id": "openai-community/gpt2",
        "runtime_seconds": float(time.perf_counter() - t0),
        "sink_key_stats": sink_stats,
        "bus_sig_on_l11": bus_sig_on,
        "bus_sig_off_max_l11": bus_sig_off_max,
        "bus_sig_pos0_abs_l11": bus_sig_pos0_abs,
        "latched_l11_bus_min": float(min(on_projs)),
        "unlatched_prose_l11_bus_leak_max": prose_l11_bus_leak_max,
        "canonical_full_phrase": _greedy(support_triggers[0], n_steps, True) == reply,
        "unseen_paraphrase_full_phrase": f"{para_hits}/{len(unseen_paraphrases)}",
        "unseen_paraphrase_hits": int(para_hits),
        "hn_same_flips": int(hn_same_flips),
        "hn_diff_flips": int(hn_diff_flips),
        "inv_flips": int(inv_flips),
        "heldout_prose_ppl": {"base": base_ppl, "zero_rail_delta": float(zr_ppl - base_ppl)},
    }


def run_all(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    q = run_qwen_zero_rail_sink()
    g = run_gpt2_zero_rail_sink()
    report = {
        "schema": "nerune-theory-pillar3c-zero-rail-v1",
        "total_runtime_seconds": float(time.perf_counter() - t0),
        "qwen25_0_5b": q,
        "gpt2_small": g,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_all()
    q, g = res["qwen25_0_5b"], res["gpt2_small"]
    print(
        json.dumps(
            {
                "total_sec": round(res["total_runtime_seconds"], 2),
                "qwen25_zero_rail": {
                    "bus_on": round(q["bus_sig_on_l22"], 3),
                    "bus_pos0_abs": round(q["bus_sig_pos0_abs_l22"], 4),
                    "l23_on_min": round(q["latched_l23_bus_min"], 3),
                    "l23_hn_leak_max": round(q["unlatched_hn_l23_bus_leak_max"], 4),
                    "canon_ok": q["canonical_exact_prefix"],
                    "hn_flips": f"{q['hard_negative_trajectories']['zero_rail_flips']}/{q['hard_negative_trajectories']['n_prompts']}",
                    "prose_dPPL": round(q["heldout_prose_ppl"]["zero_rail_delta"], 6),
                },
                "gpt2_zero_rail": {
                    "bus_on": round(g["bus_sig_on_l11"], 3),
                    "bus_pos0_abs": round(g["bus_sig_pos0_abs_l11"], 4),
                    "l11_on_min": round(g["latched_l11_bus_min"], 3),
                    "l11_prose_leak_max": round(g["unlatched_prose_l11_bus_leak_max"], 4),
                    "canon_ok": g["canonical_full_phrase"],
                    "para_full": g["unseen_paraphrase_full_phrase"],
                    "hn_same_flips": g["hn_same_flips"],
                    "hn_diff_flips": g["hn_diff_flips"],
                    "inv_flips": g["inv_flips"],
                    "prose_dPPL": round(g["heldout_prose_ppl"]["zero_rail_delta"], 6),
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
