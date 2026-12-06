"""Foundational Theory Verification — Pillar 4a:
Natural Pretrained Circuit vs Added Non-Destructive Circuit Differential Test
inside the EXACT SAME read-only pretrained models (GPT-2 Small & Qwen2.5-0.5B).

Runs 4 identical mechanistic probes on Fact N (naturally known by the base model)
and Fact A (compiled into a read-only final-layer FFN slot with identical template):
  1. Logit-Lens Layer Emergence Profile (l = 0 .. L-1):
     Measures target token rank, probability, logit margin, and final-layer jump fraction.
  2. Layer-Wise Causal Residual Restoration Patching & Single-Layer FFN Knock-Out (l = 0 .. L-1):
     Measures causal restoration CR(l) when patching clean h_after[l][-1] into counterfactual,
     and single-layer FFN knock-out drop when zeroing FFN output at layer l.
  3. Rank-1 Subspace Interchange / Ablation Concentration (DAS-style 1D readout test):
     Measures how much of the clean-vs-counterfactual logit gap is mediated by the single
     1D unembedding axis vs full residual difference.
  4. Cross-Paraphrase Behavioral Recall & Representation Cosine Profile (5 unseen paraphrases).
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
from theory_pillar3_stateful_and_scaling import (  # noqa: E402
    _saturating_gelu_pair,
    fit_homogeneous_ridge,
)

DEFAULT_OUT_PATH = THIS_DIR / "observations_theory_pillar4.json"


# ---------------------------------------------------------------------------
# Instrumentable Forward Passes (Residual Patch & Single-Layer FFN Knockout)
# ---------------------------------------------------------------------------


def _forward_gpt2_inst(
    model: GPT2SmallNumPy,
    token_ids: list[int],
    *,
    extra_ffn: dict[int, AddedFFNSlots] | None = None,
    patch_resid_after: tuple[int, np.ndarray] | None = None,
    knockout_ffn_layer: int | None = None,
    capture_all: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    t = len(token_ids)
    ids = np.asarray(token_ids, dtype=np.int64)
    h = (model.wte[ids] + model.wpe[:t]).astype(np.float32, copy=True)
    mask = np.triu(np.full((t, t), np.float32(-1e9), dtype=np.float32), k=1)
    inv_sqrt_dh = np.float32(1.0 / math.sqrt(float(model.d_head)))
    aux: dict[str, Any] = {"resid_after_last": [], "ln2_last": []}

    for li, lay in enumerate(model.layers):
        ln1 = layer_norm_f32(h, lay.ln1_w, lay.ln1_b, model.eps)
        qkv = ln1 @ lay.c_attn_w + lay.c_attn_b
        q = qkv[:, : model.d_model].reshape(t, model.n_heads, model.d_head).transpose(1, 0, 2)
        k = qkv[:, model.d_model : 2 * model.d_model].reshape(t, model.n_heads, model.d_head).transpose(1, 0, 2)
        v = qkv[:, 2 * model.d_model :].reshape(t, model.n_heads, model.d_head).transpose(1, 0, 2)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt_dh + mask[None, :, :]
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        ctx = np.matmul(probs, v).transpose(1, 0, 2).reshape(t, model.d_model)
        h = h + (ctx @ lay.c_proj_w + lay.c_proj_b)

        ln2 = layer_norm_f32(h, lay.ln2_w, lay.ln2_b, model.eps)
        if capture_all:
            aux["ln2_last"].append(ln2[-1].copy())
        ff_out = gelu_new_f32(ln2 @ lay.mlp_fc_w + lay.mlp_fc_b) @ lay.mlp_proj_w + lay.mlp_proj_b
        if extra_ffn and li in extra_ffn:
            sl = extra_ffn[li]
            ff_out = ff_out + (gelu_new_f32(ln2 @ sl.w1 + sl.b1) @ sl.w2)
        if knockout_ffn_layer is not None and li == knockout_ffn_layer:
            ff_out = ff_out.copy()
            ff_out[-1] = np.float32(0.0)
        h = h + ff_out

        if patch_resid_after is not None and li == patch_resid_after[0]:
            h = h.copy()
            h[-1] = patch_resid_after[1].astype(np.float32)
        if capture_all:
            aux["resid_after_last"].append(h[-1].copy())

    h_f = layer_norm_f32(h, model.ln_f_w, model.ln_f_b, model.eps)
    logits = h_f @ model.wte.T
    return logits, aux


def _forward_qwen_inst(
    model: LlamaSwiGLUAdapter,
    token_ids: list[int],
    *,
    extra_swiglu: dict[int, AddedSwiGLUSlots] | None = None,
    patch_resid_after: tuple[int, np.ndarray] | None = None,
    knockout_ffn_layer: int | None = None,
    capture_all: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    t = len(token_ids)
    ids = np.asarray(token_ids, dtype=np.int64)
    h = model.embed_tokens[ids].astype(np.float32, copy=True)
    cos, sin = model._rope_cos_sin(t)
    mask = np.triu(np.full((t, t), np.float32(-1e9), dtype=np.float32), k=1)
    inv_sqrt_dh = np.float32(1.0 / math.sqrt(float(model.d_head)))
    aux: dict[str, Any] = {"resid_after_last": [], "ln2_last": []}

    for li, lay in enumerate(model.layers):
        ln1 = rms_norm_f32(h, lay.ln1_w, model.eps)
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
        h = h + (ctx @ lay.o_w_t)

        ln2 = rms_norm_f32(h, lay.ln2_w, model.eps)
        if capture_all:
            aux["ln2_last"].append(ln2[-1].copy())
        ff_out = (silu_f32(ln2 @ lay.gate_w_t) * (ln2 @ lay.up_w_t)) @ lay.down_w_t
        if extra_swiglu and li in extra_swiglu:
            sl = extra_swiglu[li]
            g_pre = ln2 @ sl.w_gate + (sl.b_gate if sl.b_gate is not None else np.float32(0.0))
            u_pre = ln2 @ sl.w_up + (sl.b_up if sl.b_up is not None else np.float32(0.0))
            ff_out = ff_out + ((silu_f32(g_pre) * u_pre) @ sl.w_down)
        if knockout_ffn_layer is not None and li == knockout_ffn_layer:
            ff_out = ff_out.copy()
            ff_out[-1] = np.float32(0.0)
        h = h + ff_out

        if patch_resid_after is not None and li == patch_resid_after[0]:
            h = h.copy()
            h[-1] = patch_resid_after[1].astype(np.float32)
        if capture_all:
            aux["resid_after_last"].append(h[-1].copy())

    h_f = rms_norm_f32(h, model.norm_f_w, model.eps)
    logits = h_f @ model.lm_head_t
    return logits, aux


# ---------------------------------------------------------------------------
# Generic Differential Probe Suite (Identical for Natural N vs Added A)
# ---------------------------------------------------------------------------


def _logit_metrics(logits_vec: np.ndarray, target_tid: int) -> dict[str, Any]:
    lv = logits_vec.astype(np.float64)
    shifted = lv - float(np.max(lv))
    probs = np.exp(shifted)
    probs = probs / float(np.sum(probs))
    t_val = float(lv[target_tid])
    rank = int(np.sum(lv > t_val))
    top1 = int(np.argmax(lv))
    top2 = np.partition(lv, -2)[-2:]
    other_max = float(top2[0] if top1 == target_tid else top2[1])
    return {
        "top1_id": top1,
        "target_hit": bool(top1 == target_tid),
        "target_rank": rank,
        "target_prob": float(probs[target_tid]),
        "target_logit": t_val,
        "target_margin": float(t_val - other_max),
    }


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a.astype(np.float64)))
    nb = float(np.linalg.norm(b.astype(np.float64)))
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / max(na * nb, 1e-12))


def run_differential_probes(
    *,
    n_layers: int,
    encode_fn: Any,
    decode_fn: Any,
    forward_fn: Any,
    final_head_fn: Any,
    unembed_fn: Any,
    clean_prompt: str,
    corr_prompt: str,
    paraphrases: list[str],
    target_tid: int,
) -> dict[str, Any]:
    """Runs all 4 identical differential probes on a single fact (Natural or Added)."""
    clean_ids = encode_fn(clean_prompt)
    corr_ids = encode_fn(corr_prompt)

    l_clean, ax_clean = forward_fn(clean_ids, capture_all=True)
    l_corr, ax_corr = forward_fn(corr_ids, capture_all=True)

    m_clean = _logit_metrics(l_clean[-1], target_tid)
    m_corr = _logit_metrics(l_corr[-1], target_tid)
    logit_gap = float(m_clean["target_logit"] - m_corr["target_logit"])

    # 1. Logit-Lens Layer Emergence Profile
    lens_rows = []
    for li in range(n_layers):
        l_li = final_head_fn(ax_clean["resid_after_last"][li])
        ml = _logit_metrics(l_li, target_tid)
        lens_rows.append(
            {
                "layer": li,
                "target_rank": ml["target_rank"],
                "target_prob": ml["target_prob"],
                "target_margin": ml["target_margin"],
            }
        )
    # First layer reaching top-5
    first_top5 = next((r["layer"] for r in lens_rows if r["target_rank"] < 5), n_layers)
    margin_span = max(abs(lens_rows[-1]["target_margin"] - lens_rows[0]["target_margin"]), 1e-6)
    final_layer_jump_frac = float((lens_rows[-1]["target_margin"] - lens_rows[-2]["target_margin"]) / margin_span)

    # 2. Layer-Wise Causal Residual Restoration Patching + Single-Layer FFN Knock-Out
    patch_rows = []
    ko_rows = []
    for li in range(n_layers):
        l_pat, _ = forward_fn(corr_ids, patch_resid_after=(li, ax_clean["resid_after_last"][li]))
        mp = _logit_metrics(l_pat[-1], target_tid)
        cr = float((mp["target_logit"] - m_corr["target_logit"]) / max(abs(logit_gap), 1e-6))
        patch_rows.append({"layer": li, "causal_restoration": cr, "target_hit": mp["target_hit"]})

        l_ko, _ = forward_fn(clean_ids, knockout_ffn_layer=li)
        mko = _logit_metrics(l_ko[-1], target_tid)
        drop_frac = float((m_clean["target_logit"] - mko["target_logit"]) / max(abs(logit_gap), 1e-6))
        ko_rows.append(
            {
                "layer": li,
                "ffn_knockout_drop_frac": drop_frac,
                "survives_top1": mko["target_hit"],
                "margin_after_ko": mko["target_margin"],
            }
        )

    mid_max_cr = float(max(r["causal_restoration"] for r in patch_rows[:-1]))
    last_ffn_ko_drop = float(ko_rows[-1]["ffn_knockout_drop_frac"])
    mid_max_ffn_ko_drop = float(max(r["ffn_knockout_drop_frac"] for r in ko_rows[:-1]))

    # 3. Rank-1 Subspace Interchange Concentration at L_last (along target unembedding axis e_unit)
    h_cl = ax_clean["resid_after_last"][-1].astype(np.float64)
    h_co = ax_corr["resid_after_last"][-1].astype(np.float64)
    e_vec = unembed_fn(target_tid).astype(np.float64)
    e_unit = e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)
    # 1D interchange: copy ONLY e_unit coordinate from h_clean into h_corr
    h_interchange_1d = h_co + (float(np.dot(h_cl - h_co, e_unit))) * e_unit
    l_int1d = final_head_fn(h_interchange_1d.astype(np.float32))
    m_int1d = _logit_metrics(l_int1d, target_tid)
    rank1_unembed_restore_frac = float((m_int1d["target_logit"] - m_corr["target_logit"]) / max(abs(logit_gap), 1e-6))
    # 1D ablation on h_clean: replace e_unit coordinate with h_corr's coordinate
    h_ablate_1d = h_cl - (float(np.dot(h_cl - h_co, e_unit))) * e_unit
    l_abl1d = final_head_fn(h_ablate_1d.astype(np.float32))
    m_abl1d = _logit_metrics(l_abl1d, target_tid)
    rank1_unembed_ablate_drop_frac = float((m_clean["target_logit"] - m_abl1d["target_logit"]) / max(abs(logit_gap), 1e-6))

    # 4. Cross-Paraphrase Behavioral Recall & Layer-wise Representation Cosine
    u_cl_last = ax_clean["ln2_last"][-1]
    u_cl_mid = ax_clean["ln2_last"][n_layers // 2]
    para_rows = []
    para_hits = 0
    for pp in paraphrases:
        lp, axp = forward_fn(encode_fn(pp), capture_all=True)
        mp = _logit_metrics(lp[-1], target_tid)
        para_hits += int(mp["target_hit"])
        para_rows.append(
            {
                "prompt": pp,
                "target_hit": mp["target_hit"],
                "top1_text": decode_fn([mp["top1_id"]]),
                "target_rank": mp["target_rank"],
                "target_margin": mp["target_margin"],
                "ln2_mid_cos": _cosine(u_cl_mid, axp["ln2_last"][n_layers // 2]),
                "ln2_last_cos": _cosine(u_cl_last, axp["ln2_last"][-1]),
            }
        )

    return {
        "clean_prompt": clean_prompt,
        "corr_prompt": corr_prompt,
        "target_tid": int(target_tid),
        "target_text": decode_fn([target_tid]),
        "clean_metrics": m_clean,
        "corr_metrics": m_corr,
        "clean_minus_corr_logit_gap": logit_gap,
        "probe1_logit_lens": {
            "first_top5_layer": int(first_top5),
            "final_layer_jump_fraction": final_layer_jump_frac,
            "layers": lens_rows,
        },
        "probe2_causal_patching_and_ffn_knockout": {
            "mid_layers_max_causal_restoration": mid_max_cr,
            "last_layer_causal_restoration": float(patch_rows[-1]["causal_restoration"]),
            "mid_layers_max_ffn_knockout_drop_frac": mid_max_ffn_ko_drop,
            "last_layer_ffn_knockout_drop_frac": last_ffn_ko_drop,
            "last_layer_ffn_knockout_survives_top1": bool(ko_rows[-1]["survives_top1"]),
            "patch_layers": patch_rows,
            "knockout_layers": ko_rows,
        },
        "probe3_rank1_unembed_subspace_interchange": {
            "rank1_restore_frac": rank1_unembed_restore_frac,
            "rank1_restore_hits_top1": bool(m_int1d["target_hit"]),
            "rank1_ablate_drop_frac": rank1_unembed_ablate_drop_frac,
            "rank1_ablate_flips_top1": bool(not m_abl1d["target_hit"]),
        },
        "probe4_paraphrase_generalization": {
            "n": len(para_rows),
            "top1_hits": int(para_hits),
            "recall": float(para_hits / max(len(para_rows), 1)),
            "mean_ln2_mid_cos": float(np.mean([r["ln2_mid_cos"] for r in para_rows])),
            "mean_ln2_last_cos": float(np.mean([r["ln2_last_cos"] for r in para_rows])),
            "rows": para_rows,
        },
    }


def run_gpt2_differential() -> dict[str, Any]:
    t0 = time.perf_counter()
    model = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
    l_last = model.n_layers - 1

    def _head(h: np.ndarray) -> np.ndarray:
        hf = layer_norm_f32(h[None, :], model.ln_f_w, model.ln_f_b, model.eps)[0]
        return hf @ model.wte.T

    # Natural Fact N: "Tokyo is the capital of" -> " Japan" (verified base top-1 factual recall)
    nat_clean = "Tokyo is the capital of"
    nat_corr = "Berlin is the capital of"
    nat_paras = [
        "Tokyo is the capital city of",
        "The city of Tokyo is the capital of",
        "Tokyo serves as the capital of",
        "Tokyo, capital of",
        "Question: Which country has Tokyo as its capital?\nAnswer:",
    ]
    nat_tid = model.tokenizer.encode(" Japan")[0]

    # Added Fact A: "Olympus is the capital of" -> " Mars" (identical template, compiled into 2 read-only L11 FFN slots)
    add_clean = "Olympus is the capital of"
    add_corr = nat_corr
    add_paras = [
        "Olympus is the capital city of",
        "The city of Olympus is the capital of",
        "Olympus serves as the capital of",
        "Olympus, capital of",
        "Question: Which planet has Olympus as its capital?\nAnswer:",
    ]
    add_tid = model.tokenizer.encode(" Mars")[0]

    calib_negs = [
        nat_clean,
        nat_corr,
        "London is the capital of",
        "Rome is the capital of",
        "Madrid is the capital of",
        "Ottawa is the capital of",
        "Canberra is the capital of",
        "The library opens at nine every morning.",
        "Sorting algorithms arrange elements in order.",
        "Modern compilers separate frontends from backends.",
    ]
    _, ax_ac = _forward_gpt2_inst(model, model.tokenizer.encode(add_clean), capture_all=True)
    u_pos = ax_ac["ln2_last"][-1]
    u_negs = np.stack(
        [_forward_gpt2_inst(model, model.tokenizer.encode(p), capture_all=True)[1]["ln2_last"][-1] for p in calib_negs],
        axis=0,
    )
    w_h, sp, sn = fit_homogeneous_ridge(u_pos[None, :], u_negs, lam=1e-2)
    u_n = float(np.linalg.norm(u_pos))
    e_vec = model.wte[add_tid].astype(np.float64)
    e_unit = e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)
    w1, b1, w2 = _saturating_gelu_pair(w_h / max(u_n, 1e-12), 0.0, sp, max(sn, 0.0), 180.0 * e_unit, gamma=60.0)
    added_slots = {l_last: AddedFFNSlots(w1=w1, b1=b1, w2=w2)}

    nat_res = run_differential_probes(
        n_layers=model.n_layers,
        encode_fn=model.tokenizer.encode,
        decode_fn=model.tokenizer.decode,
        forward_fn=lambda ids, **kw: _forward_gpt2_inst(model, ids, **kw),
        final_head_fn=_head,
        unembed_fn=lambda tid: model.wte[tid],
        clean_prompt=nat_clean,
        corr_prompt=nat_corr,
        paraphrases=nat_paras,
        target_tid=nat_tid,
    )
    add_res = run_differential_probes(
        n_layers=model.n_layers,
        encode_fn=model.tokenizer.encode,
        decode_fn=model.tokenizer.decode,
        forward_fn=lambda ids, **kw: _forward_gpt2_inst(model, ids, extra_ffn=added_slots, **kw),
        final_head_fn=_head,
        unembed_fn=lambda tid: model.wte[tid],
        clean_prompt=add_clean,
        corr_prompt=add_corr,
        paraphrases=add_paras,
        target_tid=add_tid,
    )

    return {
        "model_id": "openai-community/gpt2",
        "runtime_seconds": float(time.perf_counter() - t0),
        "natural_circuit": nat_res,
        "added_circuit": add_res,
    }


def run_qwen_differential() -> dict[str, Any]:
    t0 = time.perf_counter()
    model = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    l_last = model.n_layers - 1

    def _head(h: np.ndarray) -> np.ndarray:
        hf = rms_norm_f32(h[None, :], model.norm_f_w, model.eps)[0]
        return hf @ model.lm_head_t

    # Natural Fact N: "日本の首都は、" -> "東" (first token of "東京", verified base top-1)
    nat_clean = "日本の首都は、"
    nat_corr = "フランスの首都は、"
    nat_paras = [
        "日本の首都といえば、",
        "日本の中心である首都は、",
        "日本の現在の首都は、",
        "質問: 日本の首都はどこですか？\n回答: ",
        "首都（日本）: ",
    ]
    l_nat0, _ = _forward_qwen_inst(model, model.encode(nat_clean))
    nat_tid = int(np.argmax(l_nat0[-1]))

    # Added Fact A: "火星の首都は、" -> first token of "オリンポス" via native bias-free SwiGLU slot at L23
    add_clean = "火星の首都は、"
    add_corr = nat_corr
    add_paras = [
        "火星の首都といえば、",
        "火星の中心である首都は、",
        "火星の現在の首都は、",
        "質問: 火星の首都はどこですか？\n回答: ",
        "首都（火星）: ",
    ]
    add_tid = model.encode("オリンポス")[0]

    calib_negs = [
        nat_clean,
        nat_corr,
        "ドイツの首都は、",
        "イギリスの首都は、",
        "イタリアの首都は、",
        "富士山の標高は、",
        "光合成とは、",
        "現代のコンパイラは対象機種に依存しない。",
        "秋の調査隊は玄武岩の標本を採取した。",
    ]
    _, ax_ac = _forward_qwen_inst(model, model.encode(add_clean), capture_all=True)
    u_pos = ax_ac["ln2_last"][-1]
    u_negs = np.stack(
        [_forward_qwen_inst(model, model.encode(p), capture_all=True)[1]["ln2_last"][-1] for p in calib_negs],
        axis=0,
    )
    w_sep, sp, sn = fit_homogeneous_ridge(u_pos[None, :], u_negs, lam=1e-2)
    u_n = float(np.linalg.norm(u_pos))
    u_unit = u_pos.astype(np.float64) / max(u_n, 1e-12)
    gamma = float(min(max(115.0 / max(abs(sn), 1e-4), 120.0), 1200.0))
    wg = ((gamma / max(u_n, 1e-12)) * w_sep).astype(np.float32)
    wu = (u_unit / max(u_n, 1e-12)).astype(np.float32)
    act = float(silu_f32(np.array([float(u_pos @ wg)], dtype=np.float32))[0]) * float(u_pos @ wu)
    e_vec = model.unembed_vector(add_tid).astype(np.float64)
    e_unit = (e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)).astype(np.float32)
    wd = (e_unit * np.float32(32.0 / max(act, 1e-9))).astype(np.float32)
    added_slots = {l_last: AddedSwiGLUSlots(w_gate=wg[:, None], w_up=wu[:, None], w_down=wd[None, :])}

    nat_res = run_differential_probes(
        n_layers=model.n_layers,
        encode_fn=model.encode,
        decode_fn=model.decode,
        forward_fn=lambda ids, **kw: _forward_qwen_inst(model, ids, **kw),
        final_head_fn=_head,
        unembed_fn=model.unembed_vector,
        clean_prompt=nat_clean,
        corr_prompt=nat_corr,
        paraphrases=nat_paras,
        target_tid=nat_tid,
    )
    add_res = run_differential_probes(
        n_layers=model.n_layers,
        encode_fn=model.encode,
        decode_fn=model.decode,
        forward_fn=lambda ids, **kw: _forward_qwen_inst(model, ids, extra_swiglu=added_slots, **kw),
        final_head_fn=_head,
        unembed_fn=model.unembed_vector,
        clean_prompt=add_clean,
        corr_prompt=add_corr,
        paraphrases=add_paras,
        target_tid=add_tid,
    )

    return {
        "model_id": "Qwen/Qwen2.5-0.5B",
        "runtime_seconds": float(time.perf_counter() - t0),
        "natural_circuit": nat_res,
        "added_circuit": add_res,
    }


def run_all(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    g = run_gpt2_differential()
    q = run_qwen_differential()
    report = {
        "schema": "nerune-theory-pillar4-differential-v1",
        "total_runtime_seconds": float(time.perf_counter() - t0),
        "models": {"gpt2_small": g, "qwen25_0_5b": q},
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_all()
    compact: dict[str, Any] = {"total_sec": round(res["total_runtime_seconds"], 2), "models": {}}
    for mk, mv in res["models"].items():
        compact["models"][mk] = {}
        for kind in ("natural_circuit", "added_circuit"):
            c = mv[kind]
            compact["models"][mk][kind] = {
                "target": c["target_text"],
                "clean_hit": c["clean_metrics"]["target_hit"],
                "first_top5_layer": c["probe1_logit_lens"]["first_top5_layer"],
                "final_layer_jump_frac": round(c["probe1_logit_lens"]["final_layer_jump_fraction"], 4),
                "mid_max_causal_restore": round(c["probe2_causal_patching_and_ffn_knockout"]["mid_layers_max_causal_restoration"], 4),
                "last_ffn_ko_drop_frac": round(c["probe2_causal_patching_and_ffn_knockout"]["last_layer_ffn_knockout_drop_frac"], 4),
                "last_ffn_ko_survives": c["probe2_causal_patching_and_ffn_knockout"]["last_layer_ffn_knockout_survives_top1"],
                "rank1_restore_frac": round(c["probe3_rank1_unembed_subspace_interchange"]["rank1_restore_frac"], 4),
                "rank1_ablate_flips": c["probe3_rank1_unembed_subspace_interchange"]["rank1_ablate_flips_top1"],
                "para_recall": f"{c['probe4_paraphrase_generalization']['top1_hits']}/{c['probe4_paraphrase_generalization']['n']}",
            }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
