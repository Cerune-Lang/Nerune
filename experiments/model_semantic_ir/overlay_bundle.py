"""Non-destructive circuit overlay bundle format (`nerune-circuit-overlay-v1`) for
heterogeneous Causal Transformers (GPT-2 Small and Nerune 89M).

Never mutates or duplicates base model weights:
  - Base weights remain read-only and bound by FIPS-180-4 SHA-256.
  - Saves compact `added_ffn_slots.npz`, signed `overlay_manifest.json`, source manifest,
    and standard NEIR v2 `neir_v2_circuit.neir` into a small self-verifying directory.
  - Supports multi-skill compilation with cross-skill isolation, (E, I, B) verification,
    counterfactual causal ablation, reversible unlink, and live Base vs Patched A/B comparison.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from arch_adapters_ext import (
    AddedRoPEBusHead,
    AddedSwiGLUSlots,
    LlamaSwiGLUAdapter,
    StatefulOverlaySlots,
    silu_f32,
)
from theory_pillar1_2_audit import CODE_CALIB_PROMPTS, two_stage_constrained_basis
from theory_pillar3_stateful_and_scaling import fit_homogeneous_ridge
from theory_pillar3c_zero_rail_sink import _fit_pos0_sink_key, _project_v_read_zero_at_pos0
from common_semantic_ir import (
    COMMON_IR_SCHEMA_V1,
    SemanticsLayer,
    export_ffn_circuit_to_neir_v2,
    export_swiglu_circuit_to_neir_v2,
    sign_common_ir_document,
)
from cross_model_compiler import (
    _build_single_unit_slot,
    _cosine,
    _solve_step_amplitude,
)
from gpt2_third_party_audit import AddedFFNSlots
from neir_io import evaluate_neir_v2_vec, verify_neir_v2_dict
from target_adapters import (
    CausalLMTargetAdapter,
    GPT2SmallTargetAdapter,
    Nerune89MTargetAdapter,
)

OVERLAY_SCHEMA_V1 = "nerune-circuit-overlay-v1"


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def load_adapter_by_family(target_family: str, base_model_path: Path) -> Any:
    if target_family == "gpt2_small":
        return GPT2SmallTargetAdapter(base_model_path)
    if target_family == "nerune_89m":
        return Nerune89MTargetAdapter(base_model_path, model_id=base_model_path.name)
    if target_family == "qwen2.5_0.5b":
        return LlamaSwiGLUAdapter(base_model_path, model_id="Qwen/Qwen2.5-0.5B", tok_family="qwen2")
    if target_family == "qwen2.5_1.5b":
        return LlamaSwiGLUAdapter(base_model_path, model_id="Qwen/Qwen2.5-1.5B", tok_family="qwen2")
    if target_family == "smollm2_135m":
        return LlamaSwiGLUAdapter(base_model_path, model_id="HuggingFaceTB/SmolLM2-135M", tok_family="gpt2")
    if target_family == "smollm2_1.7b":
        return LlamaSwiGLUAdapter(base_model_path, model_id="HuggingFaceTB/SmolLM2-1.7B", tok_family="gpt2")
    raise ValueError(
        f"Unsupported target_family `{target_family}` "
        "(expected `gpt2_small`, `nerune_89m`, `qwen2.5_0.5b`, `qwen2.5_1.5b`, `smollm2_135m`, or `smollm2_1.7b`)"
    )


def _calibrate_multi_skill_gate(
    activation_kind: str,
    max_cos_i: float,
    max_cos_b: float,
    max_cos_other_steps: float,
    f32_zero_cutoff_z: float,
) -> tuple[float, float]:
    """Calibrates `(tau, gamma)` with an explicit safety floor to avoid unseen-prose leakage."""
    max_cos_neg = max(max_cos_i, max_cos_b, max_cos_other_steps)
    margin = 1.0 - max_cos_neg
    if margin < 0.002:
        raise ValueError(
            f"Insufficient cosine separation margin ({margin:.5f}): "
            f"max_I={max_cos_i:.4f}, max_B={max_cos_b:.4f}, max_other_steps={max_cos_other_steps:.4f}"
        )

    if activation_kind == "relu":
        # Keep tau cleanly above all observed negatives AND enforce a 0.88 safety floor
        # so intermediate subword steps do not graze unseen prose tokens.
        tau = max(max_cos_neg + 0.55 * margin, min(0.88, 1.0 - 0.15 * margin))
        tau = min(tau, 0.9965)
        return float(tau), 1.0

    if activation_kind == "gelu_new":
        tau = max(max_cos_neg + 0.55 * margin, min(0.90, 1.0 - 0.15 * margin))
        tau = min(tau, 0.995)
        # Ensure all I inputs stay strictly below f32 cutoff (-6.5)
        gap_i = max(tau - max_cos_i, 1e-4)
        gamma_needed = abs(f32_zero_cutoff_z - 0.5) / gap_i
        gamma = float(min(max(gamma_needed, 120.0), 1200.0))
        return float(tau), gamma

    raise ValueError(f"Unsupported activation_kind `{activation_kind}`")


def _build_native_bias_free_swiglu_step(
    adapter: LlamaSwiGLUAdapter,
    prefix_ids: list[int],
    target_tid: int,
    u_step: np.ndarray,
    neg_vecs_i: list[np.ndarray],
    neg_vecs_other: list[np.ndarray],
    existing_slots: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    layer_idx: int,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], dict[str, Any]]:
    """Builds 1 strictly native bias-free homogeneous SwiGLU slot `(w_gate, w_up, w_down)`.

    Uses a zero-intercept (strictly scale-invariant) L2-regularized separating hyperplane
    `w_gate` in `R^d` so `w_gate @ u_step > 0` while `w_gate @ v < 0` for all invariance
    prompts, hard negatives, and other skill steps, driving `silu(gamma * w_gate @ v)` to
    exact 0.0 in float32 without any non-native bias parameter.
    """
    u64 = u_step.astype(np.float64)
    u_n = float(np.linalg.norm(u64))
    u_unit = u64 / max(u_n, 1e-12)

    all_negs = list(neg_vecs_i) + list(neg_vecs_other)
    # Normalize every vector to unit length so the homogeneous separator maximizes angular margin
    x_pos = u_unit[None, :]  # [1, d]
    x_neg = np.stack(
        [v.astype(np.float64) / max(float(np.linalg.norm(v)), 1e-12) for v in all_negs],
        axis=0,
    )  # [N_neg, d]
    x_all = np.vstack([x_pos, x_neg])  # [1 + N_neg, d]
    y_all = np.concatenate([np.array([1.0], dtype=np.float64), np.full(x_neg.shape[0], -1.0, dtype=np.float64)])

    # Exact unweighted dual homogeneous Ridge (no bias -> strictly scale-invariant w@(c*x)=c*(w@x)).
    # Small lam=1e-2 drives w_sep @ u_unit -> +1 and w_sep @ x_neg -> -1 across I, B, interior tokens,
    # and all other skill steps simultaneously.
    lam = 1e-2
    gram = x_all @ x_all.T + lam * np.eye(x_all.shape[0], dtype=np.float64)
    alpha = np.linalg.solve(gram, y_all)
    w_sep = x_all.T @ alpha  # [d]

    s_trig = float(np.dot(w_sep, u_unit))
    s_neg_i = [float(np.dot(w_sep, v.astype(np.float64) / max(float(np.linalg.norm(v)), 1e-12))) for v in neg_vecs_i]
    s_neg_all = [float(np.dot(w_sep, x_neg[i])) for i in range(x_neg.shape[0])]
    max_neg_i = max(s_neg_i)
    max_neg_all = max(s_neg_all)

    if s_trig <= 0.1 or max_neg_all >= -0.05:
        raise ValueError(
            f"Homogeneous SwiGLU separator failed to separate step: s_trig={s_trig:.4f}, max_neg={max_neg_all:.4f}"
        )

    # Scale w_gate so `gamma * w_sep @ (v / ||v||) <= -100` (exact 0.0 in f32 SiLU) for all negatives!
    # Since raw ln2 norms are around u_n, divide by u_n so raw score on target is ~gamma * s_trig.
    gamma = float(min(max(110.0 / abs(max_neg_all), 120.0), 1200.0))
    w_gate = ((gamma / max(u_n, 1e-12)) * w_sep).astype(np.float32)
    w_up = (u_unit / max(u_n, 1e-12)).astype(np.float32)

    g_t = float(u_step @ w_gate)
    u_t = float(u_step @ w_up)
    act_t = float(silu_f32(np.array([g_t], dtype=np.float32))[0]) * u_t
    if act_t <= 1e-9:
        raise ValueError(f"Degenerate SwiGLU trigger activation {act_t}")

    base_logits, base_aux = adapter.forward_extended(prefix_ids, capture_ln_f_stats=True)
    rms = float(base_aux.get("final_resid_last_rms", 5.0))
    e_vec = adapter.unembed_vector(target_tid)
    e_unit = (e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)).astype(np.float32)

    chosen_amp = None
    best_hit: tuple[float, float] | None = None
    last_diag: dict[str, Any] = {}
    for mult in (0.6, 1.2, 2.5, 4.5, 8.0, 14.0, 22.0):
        amp = rms * mult
        w_down = (e_unit * np.float32(amp / act_t)).astype(np.float32)
        all_wg = np.stack([s[0] for s in existing_slots] + [w_gate], axis=1)
        all_wu = np.stack([s[1] for s in existing_slots] + [w_up], axis=1)
        all_wd = np.stack([s[2] for s in existing_slots] + [w_down], axis=0)
        ex = {layer_idx: AddedSwiGLUSlots(w_gate=all_wg, w_up=all_wu, w_down=all_wd)}
        logits_new, _ = adapter.forward_extended(prefix_ids, extra_ffn=ex)
        lv = logits_new[-1].astype(np.float64)
        top1_id = int(np.argmax(lv))
        top2 = np.partition(lv, -2)[-2:]
        m_val = float(lv[target_tid] - (top2[0] if top1_id == target_tid else top2[1]))
        last_diag = {"amp": float(amp), "hit": top1_id == target_tid, "margin": m_val}
        if top1_id == target_tid:
            if best_hit is None or m_val > best_hit[1]:
                best_hit = (float(amp), m_val)
            if m_val >= 2.0:
                chosen_amp = float(amp)
                break

    if chosen_amp is None and best_hit is not None and best_hit[1] > 0.05:
        chosen_amp = best_hit[0]
    if chosen_amp is None:
        raise RuntimeError(f"Could not calibrate native SwiGLU step gain for tid={target_tid}: {last_diag}")

    w_down_final = (e_unit * np.float32(chosen_amp / act_t)).astype(np.float32)
    return (w_gate, w_up, w_down_final), {
        "homogeneous_score_trigger": float(s_trig),
        "homogeneous_score_max_neg_I": float(max_neg_i),
        "homogeneous_score_max_neg_all": float(max_neg_all),
        "gamma": float(gamma),
        "resid_amp": float(chosen_amp),
    }


def _compile_stateful_zero_rail_swiglu(
    adapter: LlamaSwiGLUAdapter,
    skills: list[dict[str, Any]],
    inv_prompts: list[str],
    bnd_prompts: list[str],
    manifest_cfg: dict[str, Any],
) -> tuple[StatefulOverlaySlots, list[dict[str, Any]], dict[str, Any]]:
    """Compiles K skills onto a read-only Llama/Qwen2.5 model using a 3-stage native circuit:
      - Stage 1 (L_{last-2}): K homogeneous bias-free SwiGLU detectors writing K orthonormal
        two-stage constrained bus channels.
      - Stage 2 (L_{last-1}): ONE single native RoPE low-frequency `(d_h-2, d_h-1)` BOS
        Zero-Rail Attention Sink head multiplexing all K channels (pos0 acts as a hardware 0 rail).
      - Stage 3 (L_{last}): bus-gated homogeneous SwiGLU step emitters (w_up bound to channel bus,
        algebraic bus=0 & bus=0.35 counter-vectors, optional <EOS> termination slot per skill).
    """
    layer_last = adapter.n_layers - 1
    det_layer = layer_last - 2
    latch_layer = layer_last - 1
    k_skills = len(skills)

    # 1. Extract K orthonormal two-stage constrained bus channels with pos0 zero-rail orthogonalization
    lay_lat = adapter.layers[latch_layer]
    cov_resid = np.zeros((adapter.d_model, adapter.d_model), dtype=np.float64)
    cov_ln1 = np.zeros((adapter.d_model, adapter.d_model), dtype=np.float64)
    pos0_list: list[np.ndarray] = []
    rest_list: list[np.ndarray] = []
    n_tok, n_lat = 0, 0
    cap_layers = tuple(range(det_layer, adapter.n_layers))

    for p in list(CODE_CALIB_PROMPTS) + list(inv_prompts) + list(bnd_prompts):
        _, ax = adapter.forward_extended(adapter.encode(p), capture_layers=cap_layers)
        for li in cap_layers:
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

    gram = np.zeros((adapter.d_model, adapter.d_model), dtype=np.float64)
    for li in range(det_layer + 1, adapter.n_layers):
        lay = adapter.layers[li]
        for mat in (lay.q_w_t, lay.k_w_t, lay.v_w_t):
            a = lay.ln1_w[:, None].astype(np.float64) * mat.astype(np.float64)
            gram += a @ a.T
        for mat in (lay.gate_w_t, lay.up_w_t):
            f = lay.ln2_w[:, None].astype(np.float64) * mat.astype(np.float64)
            gram += f @ f.T
    u_lm = adapter.norm_f_w[:, None].astype(np.float64) * adapter.lm_head_t.astype(np.float64)
    gram += u_lm @ u_lm.T

    basis = two_stage_constrained_basis(cov_joint, gram, safe_frac=0.18)
    cand = sorted(range(max(16, k_skills * 2)), key=lambda i: float(np.linalg.norm(lay_lat.ln1_w * basis[:, i])), reverse=True)[:k_skills]
    u_buses = [basis[:, i].astype(np.float32) for i in cand]

    pos0_arr = np.stack(pos0_list, axis=0)
    rest_arr = np.vstack(rest_list)
    w_sink, min_p0, max_rest = _fit_pos0_sink_key(pos0_arr, rest_arr)

    raw_reads: list[np.ndarray] = []
    for u in u_buses:
        vr = lay_lat.ln1_w.astype(np.float64) * u.astype(np.float64)
        vr = vr / max(float(np.linalg.norm(vr)), 1e-12)
        vr_z = _project_v_read_zero_at_pos0(vr, pos0_arr, rank_remove=min(10, pos0_arr.shape[0] - 1)).astype(np.float64)
        for prev in raw_reads:
            vr_z = vr_z - float(np.dot(vr_z, prev)) * prev
        vr_z = vr_z / max(float(np.linalg.norm(vr_z)), 1e-12)
        raw_reads.append(vr_z)
    v_reads = [v.astype(np.float32) for v in raw_reads]

    # 2. Collect calibration negatives at det_layer and layer_last (NO Hard Negative decode trajectories!)
    neg_det, neg_emit = [], []
    for p in list(inv_prompts) + list(bnd_prompts) + list(CODE_CALIB_PROMPTS[:4]):
        _, ax = adapter.forward_extended(adapter.encode(p), capture_layers=(det_layer, layer_last))
        sd, se = ax["ln2"][det_layer], ax["ln2"][layer_last]
        neg_det.append(sd[-1])
        neg_emit.append(se[-1])
        if sd.shape[0] > 3:
            for idx in (0, sd.shape[0] // 2, sd.shape[0] - 2):
                neg_det.append(sd[idx])
                neg_emit.append(se[idx])
    neg_det_arr = np.stack(neg_det, axis=0)
    neg_emit_arr = np.stack(neg_emit, axis=0)

    # 3. Stage 1 (det_layer): K homogeneous SwiGLU detectors -> u_bus_0 .. u_bus_{K-1}
    trig_ids_list = [adapter.encode(str(s["trigger"])) for s in skills]
    trig_u_det, trig_int_det = [], []
    for tids in trig_ids_list:
        _, ax = adapter.forward_extended(tids, capture_layers=(det_layer,))
        trig_u_det.append(ax["ln2"][det_layer][-1])
        trig_int_det.append(ax["ln2"][det_layer][:-1])

    wg_d_l, wu_d_l, wd_d_l = [], [], []
    for k_i in range(k_skills):
        other_trigs = [trig_u_det[j] for j in range(k_skills) if j != k_i]
        neg_k = np.vstack([neg_det_arr] + ([np.stack(other_trigs, axis=0)] if other_trigs else []) + trig_int_det)
        u_t = trig_u_det[k_i]
        w_sep, _, s_neg = fit_homogeneous_ridge(u_t[None, :], neg_k, lam=1e-2)
        u_n = float(np.linalg.norm(u_t))
        u_u = u_t.astype(np.float64) / max(u_n, 1e-12)
        gamma = float(min(max(115.0 / max(abs(s_neg), 1e-4), 120.0), 1200.0))
        wg = ((gamma / max(u_n, 1e-12)) * w_sep).astype(np.float32)
        wu = (u_u / max(u_n, 1e-12)).astype(np.float32)
        act = float(silu_f32(np.array([float(u_t @ wg)], dtype=np.float32))[0]) * float(u_t @ wu)
        wd = (u_buses[k_i] * np.float32(28.0 / max(act, 1e-9))).astype(np.float32)
        wg_d_l.append(wg)
        wu_d_l.append(wu)
        wd_d_l.append(wd)
    det_slots = AddedSwiGLUSlots(
        w_gate=np.stack(wg_d_l, axis=1),
        w_up=np.stack(wu_d_l, axis=1),
        w_down=np.stack(wd_d_l, axis=0),
    )

    # 4. Stage 2 (latch_layer): ONE single native RoPE `(d_h-2, d_h-1)` BOS Zero-Rail Sink head
    d_h = adapter.d_head
    w_q = np.zeros((adapter.d_model, d_h), dtype=np.float32)
    b_q = np.zeros(d_h, dtype=np.float32)
    w_k = np.zeros((adapter.d_model, d_h), dtype=np.float32)
    b_k = np.zeros(d_h, dtype=np.float32)
    w_v = np.zeros((adapter.d_model, d_h), dtype=np.float32)
    w_o = np.zeros((d_h, adapter.d_model), dtype=np.float32)
    b_q[d_h - 2] = np.float32(1.0)

    k_col = 90.0 * w_sink.astype(np.float64)
    channel_diags: list[dict[str, Any]] = []
    alpha_latch = 30.0
    for k_i in range(k_skills):
        _, ax_on = adapter.forward_extended(
            trig_ids_list[k_i], extra_ffn={det_layer: det_slots}, capture_layers=(latch_layer,)
        )
        s_on = float(ax_on["ln1"][latch_layer][-1] @ v_reads[k_i])
        pos0_abs = abs(float(ax_on["ln1"][latch_layer][0] @ v_reads[k_i]))
        k_col = k_col + (240.0 / max(abs(s_on), 1e-4)) * v_reads[k_i].astype(np.float64)
        w_v[:, k_i] = v_reads[k_i]
        w_o[k_i, :] = (np.float32(alpha_latch / max(s_on, 1e-4)) * u_buses[k_i])
        channel_diags.append(
            {
                "symbol": str(skills[k_i]["symbol"]),
                "bus_on_l_latch": s_on,
                "pos0_zero_rail_abs": pos0_abs,
            }
        )
    w_k[:, d_h - 2] = k_col.astype(np.float32)
    for arr in (w_q, b_q, w_k, b_k, w_v, w_o):
        arr.setflags(write=False)
    mux_head = AddedRoPEBusHead(w_q=w_q, b_q=b_q, w_k=w_k, b_k=b_k, w_v=w_v, w_o=w_o)

    # 5. Stage 3 (layer_last): Pass 1 collect all step vectors (incl. <EOS> when enabled!)
    lay_em = adapter.layers[layer_last]
    v_bus_em: list[np.ndarray] = []
    for u in u_buses:
        vb = lay_em.ln2_w.astype(np.float64) * u.astype(np.float64)
        v_bus_em.append((vb / max(float(np.linalg.norm(vb)), 1e-12)).astype(np.float32))

    prepared_skills: list[dict[str, Any]] = []
    all_steps: list[dict[str, Any]] = []
    for k_i, sk in enumerate(skills):
        symbol = str(sk["symbol"])
        trigger = str(sk["trigger"])
        reply = str(sk["reply"])
        append_eos = bool(sk.get("append_eos", manifest_cfg.get("append_eos", False)))
        reply_ids = adapter.encode_continuation(reply)
        target_ids = list(reply_ids) + ([int(adapter.eos_id)] if append_eos and adapter.eos_id is not None else [])
        pref = list(trig_ids_list[k_i])
        step_indices = []
        for s_idx, tid in enumerate(target_ids):
            _, ax_s = adapter.forward_extended(
                pref,
                extra_ffn={det_layer: det_slots},
                extra_attn={latch_layer: mux_head},
                capture_layers=(layer_last,),
            )
            u_lat = ax_s["ln2"][layer_last][-1]
            pv = float(u_lat @ v_bus_em[k_i])
            u_zero = (u_lat - np.float32(pv) * v_bus_em[k_i]).astype(np.float32)
            u_part = (u_lat - np.float32(0.65 * pv) * v_bus_em[k_i]).astype(np.float32)
            g_idx = len(all_steps)
            step_indices.append(g_idx)
            all_steps.append(
                {
                    "skill_idx": k_i,
                    "step_idx": s_idx,
                    "pref": list(pref),
                    "tid": int(tid),
                    "u_lat": u_lat,
                    "bus_negs": np.stack([u_zero, u_part], axis=0),
                }
            )
            pref.append(int(tid))
        prepared_skills.append(
            {
                "symbol": symbol,
                "trigger": trigger,
                "reply": reply,
                "append_eos": append_eos,
                "reply_ids": reply_ids,
                "target_ids": target_ids,
                "step_indices": step_indices,
            }
        )

    # Pass 2: Compile ALL step emitters into ONE layer_last SwiGLU bank (multiplicative w_up = v_bus_em[k_i])
    wg_e_l, wu_e_l, wd_e_l = [], [], []
    step_diags: list[dict[str, Any]] = []
    for idx, st in enumerate(all_steps):
        k_i = st["skill_idx"]
        other_u = [all_steps[o]["u_lat"] for o in range(len(all_steps)) if o != idx]
        neg_mat = np.vstack([neg_emit_arr, st["bus_negs"]] + ([np.stack(other_u, axis=0)] if other_u else []))
        u_st = st["u_lat"]
        w_sep, s_pos, s_neg = fit_homogeneous_ridge(u_st[None, :], neg_mat, lam=1e-2)
        u_n = float(np.linalg.norm(u_st))
        gamma = float(min(max(115.0 / max(abs(s_neg), 1e-4), 120.0), 1200.0))
        wg = ((gamma / max(u_n, 1e-12)) * w_sep).astype(np.float32)
        vb = v_bus_em[k_i]
        wu = (vb.astype(np.float64) / max(float(np.dot(u_st, vb)), 1e-3)).astype(np.float32)
        act_t = float(silu_f32(np.array([float(u_st @ wg)], dtype=np.float32))[0]) * float(u_st @ wu)

        e_vec = adapter.unembed_vector(st["tid"])
        e_unit = (e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)).astype(np.float32)
        chosen_wd = None
        chosen_amp = 0.0
        best_hit: tuple[np.ndarray, float, float] | None = None
        for amp in (4.0, 8.0, 15.0, 28.0, 48.0, 80.0, 120.0):
            wd_try = (e_unit * np.float32(amp / max(act_t, 1e-9))).astype(np.float32)
            sl_try = AddedSwiGLUSlots(
                w_gate=np.stack(wg_e_l + [wg], axis=1),
                w_up=np.stack(wu_e_l + [wu], axis=1),
                w_down=np.stack(wd_e_l + [wd_try], axis=0),
            )
            lt, _ = adapter.forward_extended(
                st["pref"],
                extra_ffn={det_layer: det_slots, layer_last: sl_try},
                extra_attn={latch_layer: mux_head},
            )
            lv = lt[-1].astype(np.float64)
            top1 = int(np.argmax(lv))
            top2 = np.partition(lv, -2)[-2:]
            m = float(lv[st["tid"]] - (top2[0] if top1 == st["tid"] else top2[1]))
            if top1 == st["tid"]:
                if best_hit is None or m > best_hit[1]:
                    best_hit = (wd_try, m, amp)
                if m >= 2.0:
                    chosen_wd = wd_try
                    chosen_amp = amp
                    break
        if chosen_wd is None and best_hit is not None and best_hit[1] > 0.05:
            chosen_wd, chosen_amp = best_hit[0], best_hit[2]
        if chosen_wd is None:
            raise RuntimeError(f"Failed to calibrate stateful zero-rail SwiGLU step {idx} (tid={st['tid']})")
        wg_e_l.append(wg)
        wu_e_l.append(wu)
        wd_e_l.append(chosen_wd)
        step_diags.append(
            {
                "slot_idx": idx,
                "target_token_id": st["tid"],
                "target_token_text": adapter.decode([st["tid"]]),
                "homogeneous_score_trigger": float(s_pos),
                "homogeneous_score_max_neg_all": float(s_neg),
                "gamma": float(gamma),
                "resid_amp": float(chosen_amp),
            }
        )

    emit_slots = AddedSwiGLUSlots(
        w_gate=np.stack(wg_e_l, axis=1),
        w_up=np.stack(wu_e_l, axis=1),
        w_down=np.stack(wd_e_l, axis=0),
    )
    compiled_meta: list[dict[str, Any]] = []
    for psk in prepared_skills:
        s_ids = psk["step_indices"]
        compiled_meta.append(
            {
                "symbol": psk["symbol"],
                "trigger": psk["trigger"],
                "reply": psk["reply"],
                "append_eos": psk["append_eos"],
                "reply_token_ids": [int(x) for x in psk["reply_ids"]],
                "target_token_ids": [int(x) for x in psk["target_ids"]],
                "slot_range": [s_ids[0], s_ids[-1] + 1],
                "n_units": len(s_ids),
                "steps": [{"step_idx": si, **step_diags[gi]} for si, gi in enumerate(s_ids)],
            }
        )

    bundle_slots = StatefulOverlaySlots(
        {det_layer: det_slots, layer_last: emit_slots},
        extra_attn={latch_layer: mux_head},
    )
    bus_meta = {
        "det_layer": det_layer,
        "latch_layer": latch_layer,
        "emit_layer": layer_last,
        "n_bus_channels": k_skills,
        "sink_min_pos0": min_p0,
        "sink_max_rest": max_rest,
        "channels": channel_diags,
    }
    return bundle_slots, compiled_meta, bus_meta


def compile_and_save_overlay_bundle(
    manifest_cfg: dict[str, Any],
    base_model_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Compiles a multi-skill manifest onto a read-only base model and saves an overlay bundle."""
    t0 = time.perf_counter()
    target_family = str(manifest_cfg["target_family"])
    bundle_name = str(manifest_cfg["name"])
    skills: list[dict[str, Any]] = list(manifest_cfg["skills"])
    inv_prompts: list[str] = list(manifest_cfg["invariance_prompts"])
    inv_prose: list[str] = list(manifest_cfg["invariance_prose_passages"])
    bnd_prompts: list[str] = list(manifest_cfg["boundary_hard_negatives"])
    max_delta_ppl = float(manifest_cfg.get("max_delta_ppl", 0.05))

    adapter = load_adapter_by_family(target_family, base_model_path)
    assert adapter.verify_base_weights_read_only(), "Base weights must be strictly read-only"
    is_swiglu = isinstance(adapter, LlamaSwiGLUAdapter)
    profile = None if is_swiglu else adapter.build_target_profile(inv_prompts[:6])[0]

    layer_last = adapter.n_layers - 1
    use_stateful_bus = bool(is_swiglu and manifest_cfg.get("stateful_zero_rail_bus", False))
    bus_meta: dict[str, Any] | None = None
    added_attn_layers: list[int] = []
    added_attn_heads = 0

    if use_stateful_bus:
        extra_ffn, compiled_skills_meta, bus_meta = _compile_stateful_zero_rail_swiglu(
            adapter, skills, inv_prompts, bnd_prompts, manifest_cfg
        )
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / "added_ffn_slots.npz"
        det_layer = int(bus_meta["det_layer"])
        latch_layer = int(bus_meta["latch_layer"])
        added_layers = [det_layer, layer_last]
        added_attn_layers = [latch_layer]
        added_attn_heads = 1
        slot_kind = "stateful_zero_rail_swiglu"

        det_sl = extra_ffn[det_layer]
        emit_sl = extra_ffn[layer_last]
        bh = extra_ffn.extra_attn[latch_layer]
        added_params = int(
            det_sl.w_gate.size + det_sl.w_up.size + det_sl.w_down.size
            + emit_sl.w_gate.size + emit_sl.w_up.size + emit_sl.w_down.size
            + bh.w_q.size + bh.b_q.size + bh.w_k.size + bh.b_k.size + bh.w_v.size + bh.w_o.size
        )
        added_units = int(det_sl.w_gate.shape[1] + emit_sl.w_gate.shape[1])
        neir_doc, neir_txt = export_swiglu_circuit_to_neir_v2(
            name=f"{bundle_name}_L{layer_last}",
            w_gate=emit_sl.w_gate,
            w_up=emit_sl.w_up,
            w_down=emit_sl.w_down,
            model_digest_sha256=adapter.weights_sha256,
            approx_error_bound=1e-4,
        )
        np.savez(
            npz_path,
            **{
                f"l{det_layer}_w_gate": det_sl.w_gate,
                f"l{det_layer}_w_up": det_sl.w_up,
                f"l{det_layer}_w_down": det_sl.w_down,
                f"l{layer_last}_w_gate": emit_sl.w_gate,
                f"l{layer_last}_w_up": emit_sl.w_up,
                f"l{layer_last}_w_down": emit_sl.w_down,
                f"attn_l{latch_layer}_w_q": bh.w_q,
                f"attn_l{latch_layer}_b_q": bh.b_q,
                f"attn_l{latch_layer}_w_k": bh.w_k,
                f"attn_l{latch_layer}_b_k": bh.b_k,
                f"attn_l{latch_layer}_w_v": bh.w_v,
                f"attn_l{latch_layer}_w_o": bh.w_o,
            },
        )
    else:
        added_layers = [layer_last]
        f32_cutoff = -100.0 if is_swiglu else float(profile["activation_profile"]["f32_zero_cutoff_z"])

        # Capture L_last ln2 on I prompts (last token + sampled interior tokens for SwiGLU prefix safety)
        # and B prompts (prose passages stay strictly held-out)
        inv_ln2: list[np.ndarray] = []
        inv_interior_ln2: list[np.ndarray] = []
        for p in inv_prompts:
            ln2_seq = adapter.forward_extended(adapter.encode(p), capture_layers=(layer_last,))[1]["ln2"][layer_last]
            inv_ln2.append(ln2_seq[-1])
            if is_swiglu and ln2_seq.shape[0] > 3:
                idxs = [0, ln2_seq.shape[0] // 2, ln2_seq.shape[0] - 2]
                for j in idxs:
                    inv_interior_ln2.append(ln2_seq[j])
        bnd_ln2: list[np.ndarray] = [
            adapter.forward_extended(adapter.encode(p), capture_layers=(layer_last,))[1]["ln2"][layer_last][-1]
            for p in bnd_prompts
        ]

        prepared_skills: list[dict[str, Any]] = []
        all_step_u: list[np.ndarray] = []
        for sk in skills:
            symbol = str(sk["symbol"])
            trigger = str(sk["trigger"])
            reply = str(sk["reply"])
            append_eos = bool(sk.get("append_eos", manifest_cfg.get("append_eos", False)))
            reply_ids = adapter.encode_continuation(reply)
            if not reply_ids:
                raise ValueError(f"Skill `{symbol}` reply `{reply}` encoded to 0 tokens")
            target_ids = list(reply_ids)
            if append_eos and adapter.eos_id is not None:
                target_ids.append(int(adapter.eos_id))
            prefix_ids = list(adapter.encode(trigger))
            step_items: list[tuple[int, list[int], int, np.ndarray]] = []
            for s_idx, tid in enumerate(target_ids):
                _, aux_step = adapter.forward_extended(prefix_ids, capture_layers=(layer_last,))
                u_step = aux_step["ln2"][layer_last][-1]
                global_step_id = len(all_step_u)
                all_step_u.append(u_step)
                step_items.append((global_step_id, list(prefix_ids), int(tid), u_step))
                prefix_ids.append(tid)
            prepared_skills.append(
                {
                    "symbol": symbol,
                    "trigger": trigger,
                    "reply": reply,
                    "append_eos": append_eos,
                    "reply_ids": reply_ids,
                    "target_ids": target_ids,
                    "step_items": step_items,
                }
            )

        slots_accum: list[Any] = []
        compiled_skills_meta = []

        for psk in prepared_skills:
            symbol = psk["symbol"]
            trigger = psk["trigger"]
            reply = psk["reply"]
            append_eos = psk["append_eos"]
            reply_ids = psk["reply_ids"]
            target_ids = psk["target_ids"]
            skill_steps: list[dict[str, Any]] = []
            slot_start = len(slots_accum)

            for s_idx, (g_sid, prefix_ids, tid, u_step) in enumerate(psk["step_items"]):
                other_steps_u = [u for idx_u, u in enumerate(all_step_u) if idx_u != g_sid]
                if is_swiglu:
                    slot_tuple, s_diag = _build_native_bias_free_swiglu_step(
                        adapter,
                        prefix_ids,
                        tid,
                        u_step,
                        inv_ln2,
                        bnd_ln2 + inv_interior_ln2 + other_steps_u,
                        slots_accum,
                        layer_last,
                    )
                    slots_accum.append(slot_tuple)
                    skill_steps.append(
                        {
                            "step_idx": s_idx,
                            "slot_idx": len(slots_accum) - 1,
                            "target_token_id": int(tid),
                            "target_token_text": adapter.decode([tid]),
                            **s_diag,
                        }
                    )
                else:
                    max_cos_i = max((_cosine(u_step, v) for v in inv_ln2), default=0.0)
                    max_cos_b = max((_cosine(u_step, v) for v in bnd_ln2), default=0.0)
                    max_cos_other = max((_cosine(u_step, v) for v in other_steps_u), default=-1.0)

                    tau_s, gamma_s = _calibrate_multi_skill_gate(
                        adapter.activation_kind,
                        max_cos_i=max_cos_i,
                        max_cos_b=max_cos_b,
                        max_cos_other_steps=max_cos_other,
                        f32_zero_cutoff_z=f32_cutoff,
                    )

                    amp_s, amp_diag = _solve_step_amplitude(
                        adapter,
                        profile,
                        prefix_ids,
                        tid,
                        u_step,
                        tau_s,
                        gamma_s,
                        slots_accum,
                        layer_last,
                        fixed_amp=None,
                    )
                    if amp_s is None:
                        raise RuntimeError(
                            f"Failed to calibrate step {s_idx} (`{adapter.decode([tid])}`) for skill `{symbol}`: {amp_diag}"
                        )

                    e_vec = adapter.unembed_vector(tid)
                    w1_c, b1_s, w2_r = _build_single_unit_slot(
                        u_step, e_vec, adapter.activation_kind, tau_s, gamma_s, amp_s
                    )
                    slots_accum.append((w1_c, b1_s, w2_r))
                    skill_steps.append(
                        {
                            "step_idx": s_idx,
                            "slot_idx": len(slots_accum) - 1,
                            "target_token_id": int(tid),
                            "target_token_text": adapter.decode([tid]),
                            "max_cos_I": max_cos_i,
                            "max_cos_B": max_cos_b,
                            "tau": tau_s,
                            "gamma": gamma_s,
                            "resid_amp": amp_s,
                        }
                    )

            compiled_skills_meta.append(
                {
                    "symbol": symbol,
                    "trigger": trigger,
                    "reply": reply,
                    "append_eos": append_eos,
                    "reply_token_ids": [int(x) for x in reply_ids],
                    "target_token_ids": [int(x) for x in target_ids],
                    "slot_range": [slot_start, len(slots_accum)],
                    "n_units": len(target_ids),
                    "steps": skill_steps,
                }
            )

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / "added_ffn_slots.npz"

        if is_swiglu:
            wg_mat = np.stack([s[0] for s in slots_accum], axis=1).astype(np.float32)
            wu_mat = np.stack([s[1] for s in slots_accum], axis=1).astype(np.float32)
            wd_mat = np.stack([s[2] for s in slots_accum], axis=0).astype(np.float32)
            extra_ffn = {layer_last: AddedSwiGLUSlots(w_gate=wg_mat, w_up=wu_mat, w_down=wd_mat)}
            added_params = int(wg_mat.size + wu_mat.size + wd_mat.size)
            added_units = int(wg_mat.shape[1])
            slot_kind = "native_bias_free_swiglu"
            neir_doc, neir_txt = export_swiglu_circuit_to_neir_v2(
                name=f"{bundle_name}_L{layer_last}",
                w_gate=wg_mat,
                w_up=wu_mat,
                w_down=wd_mat,
                model_digest_sha256=adapter.weights_sha256,
                approx_error_bound=1e-4,
            )
            np.savez(
                npz_path,
                **{
                    f"l{layer_last}_w_gate": wg_mat,
                    f"l{layer_last}_w_up": wu_mat,
                    f"l{layer_last}_w_down": wd_mat,
                },
            )
        else:
            w1_mat = np.stack([s[0] for s in slots_accum], axis=1).astype(np.float32)
            b1_vec = np.array([s[1] for s in slots_accum], dtype=np.float32)
            w2_mat = np.stack([s[2] for s in slots_accum], axis=0).astype(np.float32)
            extra_ffn = {layer_last: AddedFFNSlots(w1=w1_mat, b1=b1_vec, w2=w2_mat)}
            added_params = int(w1_mat.size + b1_vec.size + w2_mat.size)
            added_units = int(b1_vec.size)
            slot_kind = "standard_ffn"
            neir_doc, neir_txt = export_ffn_circuit_to_neir_v2(
                name=f"{bundle_name}_L{layer_last}",
                w1=w1_mat,
                b1=b1_vec,
                w2=w2_mat,
                activation_kind=adapter.activation_kind,
                sharpness_gamma=compiled_skills_meta[0]["steps"][0]["gamma"],
                model_digest_sha256=adapter.weights_sha256,
                approx_error_bound=1e-4 if adapter.activation_kind == "gelu_new" else 1e-5,
            )
            np.savez(
                npz_path,
                **{
                    f"l{layer_last}_w1": w1_mat,
                    f"l{layer_last}_b1": b1_vec,
                    f"l{layer_last}_w2": w2_mat,
                },
            )

    neir_vrep = verify_neir_v2_dict(neir_doc, raw_text=neir_txt)
    if not neir_vrep["valid"]:
        raise RuntimeError(f"Exported NEIR v2 circuit invalid: {neir_vrep['errors']}")

    verification = verify_overlay_in_memory(
        adapter=adapter,
        extra_ffn=extra_ffn,
        layer_idx=layer_last,
        skills_meta=compiled_skills_meta,
        inv_prompts=inv_prompts,
        inv_prose=inv_prose,
        bnd_prompts=bnd_prompts,
        max_delta_ppl=max_delta_ppl,
        neir_doc=neir_doc,
    )
    slots_sha256 = _sha256_bytes(npz_path.read_bytes())

    neir_path = out_dir / "neir_v2_circuit.neir"
    neir_bytes = neir_txt.encode("utf-8")
    neir_path.write_bytes(neir_bytes)
    neir_sha256 = _sha256_bytes(neir_bytes)

    spec_path = out_dir / "source_manifest.json"
    spec_bytes = (json.dumps(manifest_cfg, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    spec_path.write_bytes(spec_bytes)
    spec_sha256 = _sha256_bytes(spec_bytes)

    try:
        base_rel = str(base_model_path.resolve().relative_to(Path.cwd().resolve())).replace("\\", "/")
    except Exception:
        base_rel = str(base_model_path).replace("\\", "/")

    base_pcount = adapter.base_param_count() if callable(adapter.base_param_count) else int(adapter.base_param_count)
    manifest_doc: dict[str, Any] = {
        "schema": OVERLAY_SCHEMA_V1,
        "artifact_kind": "circuit_overlay_bundle",
        "semantics_layer": SemanticsLayer.S1_GEOMETRIC_CIRCUIT.value,
        "name": bundle_name,
        "description": str(manifest_cfg.get("description", "")),
        "target_family": target_family,
        "slot_kind": slot_kind,
        "base_model_id": adapter.model_id,
        "base_model_path": base_rel,
        "base_weights_sha256": adapter.weights_sha256,
        "base_param_count": base_pcount,
        "activation_kind": adapter.activation_kind,
        "execution_precision": "ieee754_binary32",
        "added_layers": added_layers,
        "added_attn_layers": added_attn_layers,
        "added_attn_heads": added_attn_heads,
        "added_ffn_units": added_units,
        "added_params": added_params,
        "added_param_ratio_pct": float(100.0 * added_params / base_pcount),
        "stateful_bus_metadata": bus_meta,
        "files": {
            "added_ffn_slots_npz": {"path": "added_ffn_slots.npz", "sha256": slots_sha256},
            "neir_v2_circuit": {"path": "neir_v2_circuit.neir", "sha256": neir_sha256, "ir_kind": neir_doc["ir_kind"]},
            "source_manifest": {"path": "source_manifest.json", "sha256": spec_sha256},
        },
        "skills": compiled_skills_meta,
        "invariance_prompts": inv_prompts,
        "invariance_prose_passages": inv_prose,
        "boundary_hard_negatives": bnd_prompts,
        "max_delta_ppl": max_delta_ppl,
        "build_verification": verification,
        "build_runtime_seconds": float(time.perf_counter() - t0),
        "content_digest_sha256": "",
    }
    signed_manifest, signed_txt = sign_common_ir_document(manifest_doc)
    (out_dir / "overlay_manifest.json").write_bytes(signed_txt.encode("utf-8"))
    return signed_manifest


def verify_overlay_in_memory(
    *,
    adapter: CausalLMTargetAdapter,
    extra_ffn: dict[int, AddedFFNSlots],
    layer_idx: int,
    skills_meta: list[dict[str, Any]],
    inv_prompts: list[str],
    inv_prose: list[str],
    bnd_prompts: list[str],
    max_delta_ppl: float,
    neir_doc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verifies multi-skill hit rates, (E, I, B) preservation, unlink recovery, and causal ablation."""
    zero_delta = np.zeros(adapter.d_model, dtype=np.float32)
    skill_results: list[dict[str, Any]] = []
    all_skills_hit = True
    max_unlink_diff = 0.0
    max_ablation_diff = 0.0
    neir_max_diff = 0.0

    for sk in skills_meta:
        trig = sk["trigger"]
        expected_ids = sk["target_token_ids"]
        reply_ids = sk.get("reply_token_ids", expected_ids)
        append_eos = bool(sk.get("append_eos", False))
        trig_ids = adapter.encode(trig)

        base_logits, _ = adapter.forward_extended(trig_ids)
        base_gen = adapter.greedy_generate(
            trig, max_new_tokens=len(expected_ids) + 2, extra_ffn=None, stop_on_eos=True
        )
        patched_gen = adapter.greedy_generate(
            trig, max_new_tokens=len(expected_ids) + 2, extra_ffn=extra_ffn, stop_on_eos=True
        )
        if append_eos:
            seq_hit = bool(
                patched_gen["generated_ids"] == reply_ids and patched_gen.get("stopped_by_eos", False)
            )
        else:
            seq_hit = patched_gen["generated_ids"][: len(reply_ids)] == reply_ids
        all_skills_hit = all_skills_hit and seq_hit

        # Reversible unlink
        unlink_logits, _ = adapter.forward_extended(trig_ids, extra_ffn=None)
        u_diff = float(np.max(np.abs(unlink_logits[-1] - base_logits[-1])))
        max_unlink_diff = max(max_unlink_diff, u_diff)

        # Counterfactual causal ablation on trigger (zeroes all added FFN layers + any added bus heads)
        ablate_kw: dict[str, Any] = {
            "extra_ffn": extra_ffn,
            "override_extra_delta": {int(li): zero_delta for li in extra_ffn.keys()},
        }
        if getattr(extra_ffn, "extra_attn", None):
            ablate_kw["override_zero_extra_attn"] = True
        ablate_logits, _ = adapter.forward_extended(trig_ids, **ablate_kw)
        a_diff = float(np.max(np.abs(ablate_logits[-1] - base_logits[-1])))
        max_ablation_diff = max(max_ablation_diff, a_diff)

        # NEIR v2 bridge check on trigger
        if neir_doc is not None:
            _, aux_c = adapter.forward_extended(trig_ids, extra_ffn=extra_ffn, capture_layers=(layer_idx,))
            x_ln2 = aux_c["ln2"][layer_idx][-1]
            live_d = aux_c["extra_delta_last"][layer_idx].astype(np.float64)
            neir_d = np.array(evaluate_neir_v2_vec(neir_doc, x_ln2.astype(np.float64).tolist()), dtype=np.float64)
            neir_max_diff = max(neir_max_diff, float(np.max(np.abs(live_d - neir_d))))

        skill_results.append(
            {
                "symbol": sk["symbol"],
                "trigger": trig,
                "expected_reply": sk["reply"],
                "base_generated": base_gen["generated_text"],
                "patched_generated": patched_gen["generated_text"],
                "exact_sequence_hit": seq_hit,
                "ablation_diff_vs_base": a_diff,
            }
        )

    # Invariance set I
    inv_flips = 0
    inv_max_diff = 0.0
    inv_max_act = 0.0
    for p in inv_prompts:
        pids = adapter.encode(p)
        lb, _ = adapter.forward_extended(pids)
        lc, aux_c = adapter.forward_extended(pids, extra_ffn=extra_ffn)
        if int(np.argmax(lb[-1])) != int(np.argmax(lc[-1])):
            inv_flips += 1
        inv_max_diff = max(inv_max_diff, float(np.max(np.abs(lb[-1] - lc[-1]))))
        for av in aux_c["extra_act_max"].values():
            inv_max_act = max(inv_max_act, float(av))

    ppl_base = adapter.eval_prose_ppl(inv_prose, extra_ffn=None)
    ppl_patched = adapter.eval_prose_ppl(inv_prose, extra_ffn=extra_ffn)
    delta_ppl = float(ppl_patched["ppl"] - ppl_base["ppl"])

    # Boundary set B (Step-0 + multi-step 14-token trajectory isolation when stateful bus is active)
    bnd_flips = 0
    bnd_max_diff = 0.0
    bnd_max_act = 0.0
    has_stateful_bus = bool(getattr(extra_ffn, "extra_attn", None))
    bnd_traj_flips = 0
    for p in bnd_prompts:
        pids = adapter.encode(p)
        lb, _ = adapter.forward_extended(pids)
        lc, aux_c = adapter.forward_extended(pids, extra_ffn=extra_ffn)
        if int(np.argmax(lb[-1])) != int(np.argmax(lc[-1])):
            bnd_flips += 1
        bnd_max_diff = max(bnd_max_diff, float(np.max(np.abs(lb[-1] - lc[-1]))))
        for av in aux_c["extra_act_max"].values():
            bnd_max_act = max(bnd_max_act, float(av))
        if has_stateful_bus:
            gb = adapter.greedy_generate(p, max_new_tokens=14, extra_ffn=None, stop_on_eos=True)
            gp = adapter.greedy_generate(p, max_new_tokens=14, extra_ffn=extra_ffn, stop_on_eos=True)
            if gb["generated_ids"] != gp["generated_ids"]:
                bnd_traj_flips += 1

    passed = bool(
        all_skills_hit
        and inv_flips == 0
        and bnd_flips == 0
        and bnd_traj_flips == 0
        and abs(delta_ppl) <= max_delta_ppl
        and max_unlink_diff == 0.0
        and max_ablation_diff == 0.0
    )

    return {
        "passed": passed,
        "all_skills_hit": all_skills_hit,
        "skills": skill_results,
        "invariance_I": {
            "n_prompts": len(inv_prompts),
            "top1_flips": inv_flips,
            "max_abs_logit_diff": inv_max_diff,
            "max_extra_unit_activation": inv_max_act,
            "prose_ppl_base": ppl_base["ppl"],
            "prose_ppl_patched": ppl_patched["ppl"],
            "prose_delta_ppl": delta_ppl,
            "prose_positions": ppl_base["positions"],
        },
        "boundary_B": {
            "n_prompts": len(bnd_prompts),
            "top1_flips": bnd_flips,
            "trajectory_14step_flips": bnd_traj_flips if has_stateful_bus else None,
            "max_abs_logit_diff": bnd_max_diff,
            "max_extra_unit_activation": bnd_max_act,
        },
        "reversible_unlink_max_abs_diff": max_unlink_diff,
        "causal_ablation_max_abs_diff": max_ablation_diff,
        "neir_v2_bridge_max_abs_diff": neir_max_diff,
        "read_only_base_weights_verified": adapter.verify_base_weights_read_only(),
    }


def load_overlay_bundle(
    overlay_dir: Path,
    *,
    repo_root: Path | None = None,
    base_model_override: Path | None = None,
) -> tuple[CausalLMTargetAdapter, dict[int, AddedFFNSlots], dict[str, Any]]:
    """Loads & SHA-256-verifies a saved overlay bundle without mutating the base model."""
    odir = Path(overlay_dir)
    manifest_path = odir / "overlay_manifest.json"
    raw_txt = manifest_path.read_bytes().decode("utf-8")
    manifest = json.loads(raw_txt)
    if manifest.get("schema") != OVERLAY_SCHEMA_V1:
        raise ValueError(f"Unsupported overlay schema `{manifest.get('schema')}`")

    # Verify manifest self-digest
    stored_digest = manifest.get("content_digest_sha256", "")
    marker = f'"content_digest_sha256": "{stored_digest}"'
    if marker not in raw_txt:
        raise ValueError("Overlay manifest digest marker missing or non-canonical")
    recomputed = _sha256_bytes(raw_txt.replace(marker, '"content_digest_sha256": ""', 1).encode("utf-8"))
    if recomputed != stored_digest:
        raise ValueError(f"Overlay manifest SHA-256 tamper detected: {stored_digest} != {recomputed}")

    # Verify added_ffn_slots.npz SHA-256
    npz_info = manifest["files"]["added_ffn_slots_npz"]
    npz_path = odir / npz_info["path"]
    actual_npz_sha = _sha256_bytes(npz_path.read_bytes())
    if actual_npz_sha != npz_info["sha256"]:
        raise ValueError(f"added_ffn_slots.npz SHA-256 mismatch: {actual_npz_sha} != {npz_info['sha256']}")

    # Verify neir_v2_circuit.neir SHA-256 & structure
    neir_info = manifest["files"]["neir_v2_circuit"]
    neir_path = odir / neir_info["path"]
    neir_bytes = neir_path.read_bytes()
    actual_neir_sha = _sha256_bytes(neir_bytes)
    if actual_neir_sha != neir_info["sha256"]:
        raise ValueError(f"neir_v2_circuit.neir SHA-256 mismatch: {actual_neir_sha} != {neir_info['sha256']}")
    neir_txt = neir_bytes.decode("utf-8")
    neir_vrep = verify_neir_v2_dict(json.loads(neir_txt), raw_text=neir_txt)
    if not neir_vrep["valid"]:
        raise ValueError(f"Embedded neir_v2_circuit.neir failed verification: {neir_vrep['errors']}")

    # Resolve base model path & verify base weights SHA-256
    if base_model_override is not None:
        base_path = Path(base_model_override)
    else:
        rel = Path(manifest["base_model_path"])
        if rel.is_absolute():
            base_path = rel
        elif repo_root is not None:
            base_path = repo_root / rel
        else:
            base_path = Path.cwd() / rel

    adapter = load_adapter_by_family(manifest["target_family"], base_path)
    if adapter.weights_sha256 != manifest["base_weights_sha256"]:
        raise ValueError(
            f"Base model SHA-256 mismatch: loaded `{adapter.weights_sha256}` != expected `{manifest['base_weights_sha256']}`"
        )

    slot_kind = manifest.get("slot_kind", "standard_ffn")
    extra_ffn_map: dict[int, Any] = {}
    extra_attn_map: dict[int, AddedRoPEBusHead] = {}
    with np.load(npz_path) as data:
        for li in manifest["added_layers"]:
            if slot_kind in ("native_bias_free_swiglu", "stateful_zero_rail_swiglu"):
                wg = np.array(data[f"l{li}_w_gate"], dtype=np.float32, copy=True)
                wu = np.array(data[f"l{li}_w_up"], dtype=np.float32, copy=True)
                wd = np.array(data[f"l{li}_w_down"], dtype=np.float32, copy=True)
                for arr in (wg, wu, wd):
                    arr.setflags(write=False)
                extra_ffn_map[int(li)] = AddedSwiGLUSlots(w_gate=wg, w_up=wu, w_down=wd)
            else:
                w1 = np.array(data[f"l{li}_w1"], dtype=np.float32, copy=True)
                b1 = np.array(data[f"l{li}_b1"], dtype=np.float32, copy=True)
                w2 = np.array(data[f"l{li}_w2"], dtype=np.float32, copy=True)
                for arr in (w1, b1, w2):
                    arr.setflags(write=False)
                extra_ffn_map[int(li)] = AddedFFNSlots(w1=w1, b1=b1, w2=w2)
        for ali in manifest.get("added_attn_layers", []):
            wq = np.array(data[f"attn_l{ali}_w_q"], dtype=np.float32, copy=True)
            bq = np.array(data[f"attn_l{ali}_b_q"], dtype=np.float32, copy=True)
            wk = np.array(data[f"attn_l{ali}_w_k"], dtype=np.float32, copy=True)
            bk = np.array(data[f"attn_l{ali}_b_k"], dtype=np.float32, copy=True)
            wv = np.array(data[f"attn_l{ali}_w_v"], dtype=np.float32, copy=True)
            wo = np.array(data[f"attn_l{ali}_w_o"], dtype=np.float32, copy=True)
            for arr in (wq, bq, wk, bk, wv, wo):
                arr.setflags(write=False)
            extra_attn_map[int(ali)] = AddedRoPEBusHead(w_q=wq, b_q=bq, w_k=wk, b_k=bk, w_v=wv, w_o=wo)

    extra_ffn: dict[int, Any] = (
        StatefulOverlaySlots(extra_ffn_map, extra_attn=extra_attn_map) if extra_attn_map else extra_ffn_map
    )
    return adapter, extra_ffn, manifest


def compare_base_vs_patched_prompt(
    adapter: CausalLMTargetAdapter,
    extra_ffn: dict[int, AddedFFNSlots],
    prompt: str,
    *,
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Runs side-by-side Base vs Patched greedy generation + first-step telemetry."""
    ids = adapter.encode(prompt)
    t0 = time.perf_counter()
    base_logits, _ = adapter.forward_extended(ids)
    patched_logits, patched_aux = adapter.forward_extended(ids, extra_ffn=extra_ffn)
    first_step_ms = (time.perf_counter() - t0) * 1000.0

    max_abs_logit_diff = float(np.max(np.abs(patched_logits[-1] - base_logits[-1])))
    max_extra_act = max((float(v) for v in patched_aux["extra_act_max"].values()), default=0.0)

    t1 = time.perf_counter()
    base_gen = adapter.greedy_generate(prompt, max_new_tokens=max_new_tokens, extra_ffn=None)
    patched_gen = adapter.greedy_generate(prompt, max_new_tokens=max_new_tokens, extra_ffn=extra_ffn)
    gen_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "prompt": prompt,
        "n_prompt_tokens": len(ids),
        "first_step_max_abs_logit_diff": max_abs_logit_diff,
        "first_step_max_extra_unit_activation": max_extra_act,
        "circuit_fired": bool(max_extra_act > 1e-6),
        "base_text": base_gen["generated_text"],
        "patched_text": patched_gen["generated_text"],
        "output_changed": bool(base_gen["generated_ids"] != patched_gen["generated_ids"]),
        "first_step_ms": first_step_ms,
        "generation_ms": gen_ms,
    }
