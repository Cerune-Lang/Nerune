"""Step B (Wall 3 — Semantic Compositionality Audit, H7):
1. Natural Parallel 2-Variable Composition (V1 = IO_POSITION, V2 = SUBJECT_GENDER)
   on Read-Only Pretrained GPT-2 Small (L8, END) and Qwen2.5-0.5B (L13, S2):
   - 2x2 factorial training contrast (16 disjoint M/F pairs, zero test-name overlap):
       U_POS    fit on same-subject diffs: h(M,F,s=M) - h(F,M,s=M), h(F,M,s=F) - h(M,F,s=F)
       U_GENDER fit on same-position diffs: h(M,F,s=M) - h(F,M,s=F), h(F,M,s=M) - h(M,F,s=F)
   - Measures subspace principal angle theta_min(U_POS, U_GENDER), algebraic non-commutativity
     ||P1 P2 - P2 P1||_F, empirical logit commutativity |L(V1 o V2) - L(V2 o V1)|,
     Cross-Gender synergistic voting vs additive residual bound, and Same-Gender pure-POS
     transfer & zero-cross-talk independence.

2. Serial / Hybrid Composition (Natural Abstract Variable -> Added Nerune Circuit):
   - Attaches a 2-branch homogeneous zero-bias Nerune FFN circuit at L_last (GPT-2 L11 / Qwen2.5 L23)
     with ZERO base-weight mutation, trained strictly on the 16 training pairs + OOD prose negatives
     to read the model's natural IO_POSITION state and emit (" first" for POS_1, " second" for POS_2).
   - Verifies:
       (a) Clean zero-shot transfer on the 4 unseen test pairs (zero name overlap),
       (b) Counterfactual causal composition: intervening ONLY upstream on the NATURAL abstract
           subspace (GPT-2 L8 END / Qwen2.5 L13 S2) flips the downstream ADDED Nerune circuit
           between " first" <-> " second",
       (c) Random upstream control (~0% flip),
       (d) Held-out OOD prose Delta-PPL preservation.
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
from semantics_h5_h6_natural_causal_abstraction import (  # noqa: E402
    _capture_gpt2_all_layers,
    _continue_gpt2_from_layer,
)
from semantics_h6b_qwen_multisite_ioi import (  # noqa: E402
    END_POS,
    QWEN_TEMPLATE,
    S2_POS,
    _capture_qwen_full,
    _continue_qwen_multisite,
)
from semantics_stepA_wall2_rank_linearity import _fit_diff_matrix_svd  # noqa: E402
from theory_pillar1_2_audit import CODE_CALIB_PROMPTS, OOD_EN_PROSE  # noqa: E402
from theory_pillar3_stateful_and_scaling import fit_homogeneous_ridge  # noqa: E402
from theory_pillar3d_multiskill_zero_rail import _strict_gelu_zero_cutoff_pair  # noqa: E402

DEFAULT_OUT_PATH = THIS_DIR / "observations_semantics_h7_compositionality.json"
GPT2_TEMPLATE = "When {a} and {b} went to the store, {s} gave a drink to"

# 16 strictly (Male, Female) training pairs (zero overlap with locked test names)
TRAIN_MF_PAIRS: list[tuple[str, str]] = [
    ("John", "Mary"),
    ("Bob", "Alice"),
    ("David", "Sarah"),
    ("Paul", "Emma"),
    ("Sam", "Lucy"),
    ("Alex", "Claire"),
    ("Ben", "Grace"),
    ("Dan", "Laura"),
    ("Mike", "Amy"),
    ("Nick", "Rachel"),
    ("Chris", "Emily"),
    ("Luke", "Hannah"),
    ("Jack", "Chloe"),
    ("Adam", "Megan"),
    ("Eric", "Julia"),
    ("Ryan", "Sophie"),
]

# Locked unseen test names: Male={Mark, Tom, James, Peter}, Female={Lisa, Anna, Kate, Jane}
TEST_CROSS_GENDER: list[tuple[str, str]] = [
    ("Mark", "Lisa"),
    ("Tom", "Anna"),
    ("James", "Kate"),
    ("Peter", "Jane"),
]
TEST_SAME_GENDER: list[tuple[str, str]] = [
    ("Mark", "Tom"),
    ("James", "Peter"),
    ("Lisa", "Anna"),
    ("Kate", "Jane"),
]


# ---------------------------------------------------------------------------
# Pure Subspace Geometry Helpers (Principal Angles & Algebraic Commutator)
# ---------------------------------------------------------------------------


def principal_angles_deg(u1: np.ndarray, u2: np.ndarray) -> list[float]:
    """Principal angles (degrees) between column spaces of orthonormal bases u1, u2."""
    svals = np.linalg.svd(u1.T @ u2, compute_uv=False)
    svals = np.clip(svals, 0.0, 1.0)
    return [float(math.degrees(math.acos(float(s)))) for s in svals]


def projector_commutator_norm(u1: np.ndarray, u2: np.ndarray) -> float:
    """Frobenius norm ||P1 P2 - P2 P1||_F where Pi = ui ui^T (zero iff orthogonal or aligned)."""
    p1 = u1 @ u1.T
    p2 = u2 @ u2.T
    return float(np.linalg.norm(p1 @ p2 - p2 @ p1, ord="fro"))


def span_basis(u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    """Orthonormal basis for span(u1 U u2)."""
    stacked = np.hstack([u1, u2]).astype(np.float64)
    q, r = np.linalg.qr(stacked)
    keep = np.abs(np.diag(r)) > 1e-10
    return q[:, keep]


def _seq_patch(h_base: np.ndarray, h_src: np.ndarray, p_first: np.ndarray, p_second: np.ndarray) -> np.ndarray:
    h1 = h_base + p_first @ (h_src - h_base)
    return h1 + p_second @ (h_src - h1)


# ---------------------------------------------------------------------------
# Added Nerune Final-Layer Continuation Helpers (Zero Base-Weight Mutation)
# ---------------------------------------------------------------------------


def _continue_gpt2_with_added_last_layer(
    model: GPT2SmallNumPy,
    cap: dict[str, Any],
    li: int,
    h_last_patched: np.ndarray,
    added_last: AddedFFNSlots,
) -> np.ndarray:
    """Exact 1-token continuation from layer `li` with read-only AddedFFNSlots at L_last."""
    h1 = h_last_patched.astype(np.float32).reshape(1, model.d_model)
    inv_sqrt = np.float32(1.0 / math.sqrt(float(model.d_head)))
    last_l = model.n_layers - 1
    for k_idx in range(li + 1, model.n_layers):
        lay = model.layers[k_idx]
        ln1 = layer_norm_f32(h1, lay.ln1_w, lay.ln1_b, model.eps)
        qkv = ln1 @ lay.c_attn_w + lay.c_attn_b
        q1, k1, v1 = np.split(qkv, 3, axis=-1)
        q1 = q1.reshape(1, model.n_heads, model.d_head).transpose(1, 0, 2)
        k1 = k1.reshape(1, model.n_heads, model.d_head).transpose(1, 0, 2)
        v1 = v1.reshape(1, model.n_heads, model.d_head).transpose(1, 0, 2)
        k_all = np.concatenate([cap["k_pref"][k_idx], k1], axis=1)
        v_all = np.concatenate([cap["v_pref"][k_idx], v1], axis=1)
        sc = np.matmul(q1, np.swapaxes(k_all, -1, -2)) * inv_sqrt
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ctx = np.matmul(pr, v_all).reshape(1, model.d_model)
        h1 = h1 + (ctx @ lay.c_proj_w + lay.c_proj_b)
        ln2 = layer_norm_f32(h1, lay.ln2_w, lay.ln2_b, model.eps)
        ffn = gelu_new_f32(ln2 @ lay.mlp_fc_w + lay.mlp_fc_b) @ lay.mlp_proj_w + lay.mlp_proj_b
        if k_idx == last_l:
            ffn = ffn + (gelu_new_f32(ln2 @ added_last.w1 + added_last.b1) @ added_last.w2)
        h1 = h1 + ffn
    hf_last = layer_norm_f32(h1, model.ln_f_w, model.ln_f_b, model.eps)[0]
    return (hf_last @ model.wte.T).astype(np.float32)


def _continue_qwen_multisite_with_added_last_layer(
    model: LlamaSwiGLUAdapter,
    base_cap: dict[str, Any],
    src_cap: dict[str, Any],
    site_projectors: dict[int, list[tuple[int, np.ndarray | None]]],
    added_last: AddedSwiGLUSlots,
) -> np.ndarray:
    """Exact multi-position causal continuation with read-only AddedSwiGLUSlots at L_last."""
    t_len = int(base_cap["t_len"])
    start_layer = min(site_projectors.keys())
    start_pos = min(pos for specs in site_projectors.values() for pos, _ in specs)
    suf_len = t_len - start_pos
    last_l = model.n_layers - 1

    h_suf = base_cap["h_after"][start_layer][start_pos:].astype(np.float32).copy()

    def _apply(li: int, h_cur: np.ndarray) -> np.ndarray:
        specs = site_projectors.get(li)
        if not specs:
            return h_cur
        for pos, proj in specs:
            rel = pos - start_pos
            h_s = src_cap["h_after"][li][pos].astype(np.float64)
            if proj is None:
                h_cur[rel] = h_s.astype(np.float32)
            else:
                h_b = h_cur[rel].astype(np.float64)
                h_cur[rel] = (h_b + proj @ (h_s - h_b)).astype(np.float32)
        return h_cur

    h_suf = _apply(start_layer, h_suf)
    cos_all, sin_all = model._rope_cos_sin(t_len)
    cos_s, sin_s = cos_all[start_pos:t_len], sin_all[start_pos:t_len]
    inv_sqrt = np.float32(1.0 / math.sqrt(float(model.d_head)))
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
        ffn = (silu_f32(ln2 @ lay.gate_w_t) * (ln2 @ lay.up_w_t)) @ lay.down_w_t
        if k_idx == last_l:
            ffn = ffn + ((silu_f32(ln2 @ added_last.w_gate) * (ln2 @ added_last.w_up)) @ added_last.w_down)
        h_suf = h_suf + ffn
        h_suf = _apply(k_idx, h_suf)

    hf_last = rms_norm_f32(h_suf[-1:], model.norm_f_w, model.eps)[0]
    return (hf_last @ model.lm_head_t).astype(np.float32)


def _prose_ppl_gpt2(model: GPT2SmallNumPy, added: dict[int, AddedFFNSlots] | None) -> float:
    nll, cnt = 0.0, 0
    for txt in OOD_EN_PROSE:
        ids = model.tokenizer.encode(txt)
        logits, _ = model.forward(ids, extra_ffn=added)
        x = logits[:-1].astype(np.float64)
        x = x - np.max(x, axis=-1, keepdims=True)
        lp = x - np.log(np.sum(np.exp(x), axis=-1, keepdims=True))
        for t in range(len(ids) - 1):
            nll -= float(lp[t, ids[t + 1]])
            cnt += 1
    return float(math.exp(nll / max(cnt, 1)))


def _prose_ppl_qwen(model: LlamaSwiGLUAdapter, added: dict[int, AddedSwiGLUSlots] | None) -> float:
    nll, cnt = 0.0, 0
    for txt in OOD_EN_PROSE:
        ids = model.encode(txt)
        logits, _ = model.forward(ids, extra_swiglu=added)
        x = logits[:-1].astype(np.float64)
        x = x - np.max(x, axis=-1, keepdims=True)
        lp = x - np.log(np.sum(np.exp(x), axis=-1, keepdims=True))
        for t in range(len(ids) - 1):
            nll -= float(lp[t, ids[t + 1]])
            cnt += 1
    return float(math.exp(nll / max(cnt, 1)))


# ---------------------------------------------------------------------------
# Generic Part 1 (Parallel 2-Variable Composition) Evaluator
# ---------------------------------------------------------------------------


def _run_parallel_2var_eval(
    *,
    d_model: int,
    pos_diffs: np.ndarray,
    gen_diffs: np.ndarray,
    cg_items: list[dict[str, Any]],
    sg_items: list[dict[str, Any]],
    get_vec_fn: Any,
    eval_vec_fn: Any,
) -> dict[str, Any]:
    """Runs Part 1 parallel 2-variable composition (V1=POS, V2=GENDER) on unseen CG & SG test sets."""
    u_pos_all, sv_pos = _fit_diff_matrix_svd(pos_diffs, max_rank=8)
    u_gen_all, sv_gen = _fit_diff_matrix_svd(gen_diffs, max_rank=8)

    rng = np.random.default_rng(2026)
    rand_q, _ = np.linalg.qr(rng.normal(size=(d_model, 16)))

    geometry_by_rank: dict[str, Any] = {}
    cg_by_rank: dict[str, Any] = {}
    sg_by_rank: dict[str, Any] = {}

    for r in (1, 2, 4):
        u1 = u_pos_all[:, :r]
        u2 = u_gen_all[:, :r]
        p1 = u1 @ u1.T
        p2 = u2 @ u2.T
        u_joint = span_basis(u1, u2)
        p_joint = u_joint @ u_joint.T
        u_rand = rand_q[:, : u_joint.shape[1]]
        p_rand = u_rand @ u_rand.T

        angles = principal_angles_deg(u1, u2)
        geometry_by_rank[str(r)] = {
            "principal_angles_deg": angles,
            "min_angle_deg": float(min(angles)),
            "cos_min_angle": float(math.cos(math.radians(min(angles)))),
            "commutator_fro_norm": projector_commutator_norm(u1, u2),
            "joint_span_rank": int(u_joint.shape[1]),
        }

        # --- Cross-Gender Test Set (24 cross-pair swaps where BOTH POS and GENDER flip) ---
        def _eval_cg(mode: str) -> dict[str, Any]:
            n_tot, n_pair, n_top1, n_src = 0, 0, 0, 0
            l_sum = 0.0
            comm_max_diff = 0.0
            comm_pair_agree = 0
            for i, bi in enumerate(cg_items):
                for j, sj in enumerate(cg_items):
                    if i == j:
                        continue
                    for base_is_pos2 in (True, False):
                        if base_is_pos2:
                            b_cap, s_cap = bi["cap_pos2"], sj["cap_pos1"]
                            orig_tid, cf_tid = bi["tid_b"], bi["tid_a"]
                        else:
                            b_cap, s_cap = bi["cap_pos1"], sj["cap_pos2"]
                            orig_tid, cf_tid = bi["tid_a"], bi["tid_b"]
                        hb = get_vec_fn(b_cap)
                        hs = get_vec_fn(s_cap)
                        if mode == "V1_POS_only":
                            hp = hb + p1 @ (hs - hb)
                        elif mode == "V2_GENDER_only":
                            hp = hb + p2 @ (hs - hb)
                        elif mode == "V1_then_V2":
                            hp = _seq_patch(hb, hs, p1, p2)
                        elif mode == "V2_then_V1":
                            hp = _seq_patch(hb, hs, p2, p1)
                        elif mode == "Joint_span":
                            hp = hb + p_joint @ (hs - hb)
                        elif mode == "Random":
                            hp = hb + p_rand @ (hs - hb)
                        else:
                            raise ValueError(mode)
                        lv = eval_vec_fn(b_cap, hp).astype(np.float64)
                        n_tot += 1
                        if lv[cf_tid] > lv[orig_tid]:
                            n_pair += 1
                        if int(np.argmax(lv)) == cf_tid:
                            n_top1 += 1
                        if max(lv[sj["tid_a"]], lv[sj["tid_b"]]) > max(lv[bi["tid_a"]], lv[bi["tid_b"]]):
                            n_src += 1
                        l_sum += float(lv[cf_tid] - lv[orig_tid])
                        if mode == "V1_then_V2":
                            lv_rev = eval_vec_fn(b_cap, _seq_patch(hb, hs, p2, p1)).astype(np.float64)
                            comm_max_diff = max(comm_max_diff, float(np.max(np.abs(lv - lv_rev))))
                            if (lv[cf_tid] > lv[orig_tid]) == (lv_rev[cf_tid] > lv_rev[orig_tid]):
                                comm_pair_agree += 1
            res_m = {
                "iia_pair": float(n_pair / max(n_tot, 1)),
                "iia_top1": float(n_top1 / max(n_tot, 1)),
                "residual_rho_pair": float(1.0 - n_pair / max(n_tot, 1)),
                "src_beats_pair": float(n_src / max(n_tot, 1)),
                "mean_cf_minus_orig_logit": float(l_sum / max(n_tot, 1)),
            }
            if mode == "V1_then_V2":
                res_m["commutativity_max_logit_diff"] = comm_max_diff
                res_m["commutativity_pair_agreement"] = float(comm_pair_agree / max(n_tot, 1))
            return res_m

        cg_res = {
            m: _eval_cg(m)
            for m in ("V1_POS_only", "V2_GENDER_only", "V1_then_V2", "V2_then_V1", "Joint_span", "Random")
        }
        rho1 = cg_res["V1_POS_only"]["residual_rho_pair"]
        rho2 = cg_res["V2_GENDER_only"]["residual_rho_pair"]
        rho12 = cg_res["Joint_span"]["residual_rho_pair"]
        cg_res["composition_summary"] = {
            "rho_1": rho1,
            "rho_2": rho2,
            "rho_12": rho12,
            "additive_bound_rho1_plus_rho2": float(rho1 + rho2),
            "satisfies_additive_bound": bool(rho12 <= rho1 + rho2 + 1e-12),
            "synergistic_gain_over_best_single": float(min(rho1, rho2) - rho12),
        }
        cg_by_rank[str(r)] = cg_res

        # --- Same-Gender Test Set ---
        # (a) Pure POS transfer (same-gender pairs: (Mark,Tom)<->(James,Peter), (Lisa,Anna)<->(Kate,Jane)
        #     plus cross-gender sources with opposite POS -> 24 swaps total)
        def _eval_sg_pos_transfer(proj: np.ndarray) -> dict[str, float]:
            n_tot, n_pair, n_top1 = 0, 0, 0
            l_sum = 0.0
            for i, bi in enumerate(sg_items):
                for j, sj in enumerate(sg_items):
                    if i == j:
                        continue
                    for base_is_pos2 in (True, False):
                        if base_is_pos2:
                            b_cap, s_cap = bi["cap_pos2"], sj["cap_pos1"]
                            orig_tid, cf_tid = bi["tid_b"], bi["tid_a"]
                        else:
                            b_cap, s_cap = bi["cap_pos1"], sj["cap_pos2"]
                            orig_tid, cf_tid = bi["tid_a"], bi["tid_b"]
                        hb, hs = get_vec_fn(b_cap), get_vec_fn(s_cap)
                        lv = eval_vec_fn(b_cap, hb + proj @ (hs - hb)).astype(np.float64)
                        n_tot += 1
                        if lv[cf_tid] > lv[orig_tid]:
                            n_pair += 1
                        if int(np.argmax(lv)) == cf_tid:
                            n_top1 += 1
                        l_sum += float(lv[cf_tid] - lv[orig_tid])
            return {
                "iia_pair": float(n_pair / max(n_tot, 1)),
                "iia_top1": float(n_top1 / max(n_tot, 1)),
                "residual_rho_pair": float(1.0 - n_pair / max(n_tot, 1)),
                "mean_cf_minus_orig_logit": float(l_sum / max(n_tot, 1)),
            }

        # (b) Cross-talk control: SAME POS, OPPOSITE GENDER (Male SG pair <-> Female SG pair)
        #     Applying V2_GENDER_only should cause ~0% false flips of the base IO pair!
        n_ct_tot, n_ct_false_flip = 0, 0
        for i in (0, 1):  # Male pairs: Mark/Tom, James/Peter
            for j in (2, 3):  # Female pairs: Lisa/Anna, Kate/Jane
                for bi, sj in ((sg_items[i], sg_items[j]), (sg_items[j], sg_items[i])):
                    for pos_key, orig_key, other_key in (
                        ("cap_pos2", "tid_b", "tid_a"),
                        ("cap_pos1", "tid_a", "tid_b"),
                    ):
                        b_cap, s_cap = bi[pos_key], sj[pos_key]  # SAME POS, OPPOSITE GENDER!
                        hb, hs = get_vec_fn(b_cap), get_vec_fn(s_cap)
                        lv = eval_vec_fn(b_cap, hb + p2 @ (hs - hb)).astype(np.float64)
                        n_ct_tot += 1
                        if lv[bi[other_key]] > lv[bi[orig_key]]:
                            n_ct_false_flip += 1

        sg_by_rank[str(r)] = {
            "pure_POS_transfer_V1_only": _eval_sg_pos_transfer(p1),
            "pure_POS_transfer_Joint": _eval_sg_pos_transfer(p_joint),
            "pure_POS_transfer_Random": _eval_sg_pos_transfer(p_rand),
            "gender_only_crosstalk_false_flip_rate": float(n_ct_false_flip / max(n_ct_tot, 1)),
        }

    return {
        "pos_top4_svals": [float(x) for x in sv_pos[:4]],
        "gender_top4_svals": [float(x) for x in sv_gen[:4]],
        "geometry_by_rank": geometry_by_rank,
        "cross_gender_24swaps_by_rank": cg_by_rank,
        "same_gender_24swaps_by_rank": sg_by_rank,
    }


# ---------------------------------------------------------------------------
# Full Model Audits (GPT-2 Small & Qwen2.5-0.5B)
# ---------------------------------------------------------------------------


EXTRA_NON_IOI_NEGATIVES: list[str] = [
    "The quick brown fox jumps over the lazy dog.",
    "In modern physics, energy and momentum are conserved.",
    "She walked down the quiet street after dinner.",
    "Several engineers reviewed the design document carefully.",
]


def run_gpt2_compositionality() -> dict[str, Any]:
    t0 = time.perf_counter()
    model = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
    target_layer = 8
    last_l = model.n_layers - 1

    # Capture 16 (M, F) training pairs (4 prompts each = 64 prompts)
    pos_diffs, gen_diffs = [], []
    tr_ln2_pos1, tr_ln2_pos2 = [], []
    for m_name, f_name in TRAIN_MF_PAIRS:
        c_mf_sM = _capture_gpt2_all_layers(model, model.tokenizer.encode(GPT2_TEMPLATE.format(a=m_name, b=f_name, s=m_name)))
        c_mf_sF = _capture_gpt2_all_layers(model, model.tokenizer.encode(GPT2_TEMPLATE.format(a=m_name, b=f_name, s=f_name)))
        c_fm_sF = _capture_gpt2_all_layers(model, model.tokenizer.encode(GPT2_TEMPLATE.format(a=f_name, b=m_name, s=f_name)))
        c_fm_sM = _capture_gpt2_all_layers(model, model.tokenizer.encode(GPT2_TEMPLATE.format(a=f_name, b=m_name, s=m_name)))

        h_mf_sM = c_mf_sM["h_last"][target_layer].astype(np.float64)
        h_mf_sF = c_mf_sF["h_last"][target_layer].astype(np.float64)
        h_fm_sF = c_fm_sF["h_last"][target_layer].astype(np.float64)
        h_fm_sM = c_fm_sM["h_last"][target_layer].astype(np.float64)
        pos_diffs.extend([h_mf_sM - h_fm_sM, h_fm_sF - h_mf_sF])
        gen_diffs.extend([h_mf_sM - h_fm_sF, h_fm_sM - h_mf_sF])

        # Also capture L_last ln2 inputs for Part 2 hybrid circuit fitting (strictly train pairs!)
        for p_txt, dst in (
            (GPT2_TEMPLATE.format(a=m_name, b=f_name, s=f_name), tr_ln2_pos1),
            (GPT2_TEMPLATE.format(a=f_name, b=m_name, s=m_name), tr_ln2_pos1),
            (GPT2_TEMPLATE.format(a=m_name, b=f_name, s=m_name), tr_ln2_pos2),
            (GPT2_TEMPLATE.format(a=f_name, b=m_name, s=f_name), tr_ln2_pos2),
        ):
            _, ax = model.forward(model.tokenizer.encode(p_txt), capture_layers=(last_l,))
            dst.append(ax["ln2"][last_l][-1].astype(np.float64))

    def _collect_test(pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
        out = []
        for a, b in pairs:
            out.append(
                {
                    "a": a,
                    "b": b,
                    "tid_a": int(model.tokenizer.encode(" " + a)[0]),
                    "tid_b": int(model.tokenizer.encode(" " + b)[0]),
                    "cap_pos2": _capture_gpt2_all_layers(model, model.tokenizer.encode(GPT2_TEMPLATE.format(a=a, b=b, s=a))),
                    "cap_pos1": _capture_gpt2_all_layers(model, model.tokenizer.encode(GPT2_TEMPLATE.format(a=a, b=b, s=b))),
                }
            )
        return out

    cg_items = _collect_test(TEST_CROSS_GENDER)
    sg_items = _collect_test(TEST_SAME_GENDER)

    part1 = _run_parallel_2var_eval(
        d_model=model.d_model,
        pos_diffs=np.stack(pos_diffs, axis=0),
        gen_diffs=np.stack(gen_diffs, axis=0),
        cg_items=cg_items,
        sg_items=sg_items,
        get_vec_fn=lambda cap: cap["h_last"][target_layer].astype(np.float64),
        eval_vec_fn=lambda cap, vec: _continue_gpt2_from_layer(model, cap, target_layer, vec),
    )

    # --- Part 2: Serial / Hybrid Composition (Natural L8 IO_POSITION -> Added L11 Nerune Branch) ---
    # Gather OOD code + generic non-IOI negative tokens (NEVER touching OOD_EN_PROSE or test names!)
    neg_ln2 = []
    for p in CODE_CALIB_PROMPTS + EXTRA_NON_IOI_NEGATIVES:
        _, ax = model.forward(model.tokenizer.encode(p), capture_layers=(last_l,))
        for t in range(ax["ln2"][last_l].shape[0]):
            neg_ln2.append(ax["ln2"][last_l][t].astype(np.float64))
    neg_arr = np.stack(neg_ln2, axis=0)
    pos1_arr = np.stack(tr_ln2_pos1, axis=0)
    pos2_arr = np.stack(tr_ln2_pos2, axis=0)

    # Fit 2 mutually exclusive strict GELU-zero-cutoff detectors (Branch 1 = POS_1, Branch 2 = POS_2)
    def _build_gpt2_branch(pos_x: np.ndarray, neg_x: np.ndarray) -> tuple[np.ndarray, float, float]:
        # Unit-normalized class-balanced primal ridge + strict GELU f32 zero-cutoff calibration
        px_u = pos_x / np.maximum(np.linalg.norm(pos_x, axis=1, keepdims=True), 1e-12)
        nx_u = neg_x / np.maximum(np.linalg.norm(neg_x, axis=1, keepdims=True), 1e-12)
        w_pos = float(len(nx_u)) / max(float(len(px_u)), 1.0)
        xt_x = w_pos * (px_u.T @ px_u) + (nx_u.T @ nx_u) + 0.5 * np.eye(px_u.shape[1])
        xt_y = w_pos * np.sum(px_u, axis=0) - np.sum(nx_u, axis=0)
        w_raw = np.linalg.solve(xt_x, xt_y)
        w_raw = w_raw / max(float(np.linalg.norm(w_raw)), 1e-12)
        p_mean = float(np.mean(pos_x @ w_raw))
        n_max = float(np.max(neg_x @ w_raw))
        gap = max(p_mean - n_max, 1e-4)
        scale = (8.0 - (-9.5)) / gap
        w_sc = scale * w_raw
        b_sc = -9.5 - scale * n_max
        mean_act = float(np.mean(gelu_new_f32((pos_x @ w_sc + b_sc).astype(np.float32))))
        return w_sc.astype(np.float32), float(b_sc), mean_act

    w1, b1, act1 = _build_gpt2_branch(pos1_arr, np.vstack([pos2_arr, neg_arr]))
    w2, b2, act2 = _build_gpt2_branch(pos2_arr, np.vstack([pos1_arr, neg_arr]))

    tid_first = int(model.tokenizer.encode(" first")[0])
    tid_second = int(model.tokenizer.encode(" second")[0])
    e_first = model.wte[tid_first].astype(np.float64)
    e_second = model.wte[tid_second].astype(np.float64)
    u_first = (e_first / max(float(np.linalg.norm(e_first)), 1e-12)).astype(np.float32)
    u_second = (e_second / max(float(np.linalg.norm(e_second)), 1e-12)).astype(np.float32)

    amp = 180.0
    added_l11 = AddedFFNSlots(
        w1=np.stack([w1, w2], axis=1),
        b1=np.asarray([b1, b2], dtype=np.float32),
        w2=np.stack([(amp / max(act1, 1e-3)) * u_first, (amp / max(act2, 1e-3)) * u_second], axis=0),
    )

    # Evaluate Part 2 on UNSEEN test pairs + OOD prose
    base_ppl = _prose_ppl_gpt2(model, None)
    hyb_ppl = _prose_ppl_gpt2(model, {last_l: added_l11})

    clean_hit, clean_tot = 0, 0
    for bi in cg_items:
        for cap, tgt in ((bi["cap_pos1"], tid_first), (bi["cap_pos2"], tid_second)):
            lv = _continue_gpt2_with_added_last_layer(model, cap, target_layer, cap["h_last"][target_layer], added_l11)
            clean_tot += 1
            if int(np.argmax(lv)) == tgt:
                clean_hit += 1

    # Upstream causal intervention at L8 (using natural POS+GENDER r=2 basis vs random r=4)
    u_pos_all, _ = _fit_diff_matrix_svd(np.stack(pos_diffs, axis=0), max_rank=4)
    u_gen_all, _ = _fit_diff_matrix_svd(np.stack(gen_diffs, axis=0), max_rank=4)
    p_nat_pos2 = u_pos_all[:, :2] @ u_pos_all[:, :2].T
    u_nat_joint = span_basis(u_pos_all[:, :2], u_gen_all[:, :2])
    p_nat_joint = u_nat_joint @ u_nat_joint.T
    rng = np.random.default_rng(2026)
    rq, _ = np.linalg.qr(rng.normal(size=(model.d_model, u_nat_joint.shape[1])))
    p_rand_up = rq @ rq.T

    def _eval_hybrid_upstream(proj: np.ndarray) -> dict[str, float]:
        n_tot, n_pair, n_top1 = 0, 0, 0
        for i, bi in enumerate(cg_items):
            for j, sj in enumerate(cg_items):
                if i == j:
                    continue
                for base_is_pos2 in (True, False):
                    if base_is_pos2:
                        b_cap, s_cap = bi["cap_pos2"], sj["cap_pos1"]
                        orig_t, cf_t = tid_second, tid_first
                    else:
                        b_cap, s_cap = bi["cap_pos1"], sj["cap_pos2"]
                        orig_t, cf_t = tid_first, tid_second
                    hb = b_cap["h_last"][target_layer].astype(np.float64)
                    hs = s_cap["h_last"][target_layer].astype(np.float64)
                    hp = hb + proj @ (hs - hb)
                    lv = _continue_gpt2_with_added_last_layer(model, b_cap, target_layer, hp, added_l11)
                    n_tot += 1
                    if lv[cf_t] > lv[orig_t]:
                        n_pair += 1
                    if int(np.argmax(lv)) == cf_t:
                        n_top1 += 1
        return {"hybrid_iia_pair": float(n_pair / max(n_tot, 1)), "hybrid_iia_top1": float(n_top1 / max(n_tot, 1))}

    return {
        "model_id": "openai-community/gpt2",
        "site": "L8_END",
        "runtime_seconds": float(time.perf_counter() - t0),
        "part1_parallel_2var": part1,
        "part2_hybrid_natural_to_added": {
            "clean_unseen_branch_acc": float(clean_hit / max(clean_tot, 1)),
            "upstream_natural_POS_r2": _eval_hybrid_upstream(p_nat_pos2),
            "upstream_natural_Joint_r2each": _eval_hybrid_upstream(p_nat_joint),
            "upstream_random_control": _eval_hybrid_upstream(p_rand_up),
            "ood_prose_base_ppl": base_ppl,
            "ood_prose_hybrid_ppl": hyb_ppl,
            "ood_prose_delta_ppl": float(hyb_ppl - base_ppl),
        },
    }


def run_qwen_compositionality() -> dict[str, Any]:
    t0 = time.perf_counter()
    model = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    target_layer = 13
    last_l = model.n_layers - 1

    pos_diffs, gen_diffs = [], []
    tr_ln2_pos1, tr_ln2_pos2 = [], []
    for m_name, f_name in TRAIN_MF_PAIRS:
        c_mf_sM = _capture_qwen_full(model, model.encode(QWEN_TEMPLATE.format(a=m_name, b=f_name, s=m_name)))
        c_mf_sF = _capture_qwen_full(model, model.encode(QWEN_TEMPLATE.format(a=m_name, b=f_name, s=f_name)))
        c_fm_sF = _capture_qwen_full(model, model.encode(QWEN_TEMPLATE.format(a=f_name, b=m_name, s=f_name)))
        c_fm_sM = _capture_qwen_full(model, model.encode(QWEN_TEMPLATE.format(a=f_name, b=m_name, s=m_name)))

        h_mf_sM = c_mf_sM["h_after"][target_layer][S2_POS].astype(np.float64)
        h_mf_sF = c_mf_sF["h_after"][target_layer][S2_POS].astype(np.float64)
        h_fm_sF = c_fm_sF["h_after"][target_layer][S2_POS].astype(np.float64)
        h_fm_sM = c_fm_sM["h_after"][target_layer][S2_POS].astype(np.float64)
        pos_diffs.extend([h_mf_sM - h_fm_sM, h_fm_sF - h_mf_sF])
        gen_diffs.extend([h_mf_sM - h_fm_sF, h_fm_sM - h_mf_sF])

        for p_txt, dst in (
            (QWEN_TEMPLATE.format(a=m_name, b=f_name, s=f_name), tr_ln2_pos1),
            (QWEN_TEMPLATE.format(a=f_name, b=m_name, s=m_name), tr_ln2_pos1),
            (QWEN_TEMPLATE.format(a=m_name, b=f_name, s=m_name), tr_ln2_pos2),
            (QWEN_TEMPLATE.format(a=f_name, b=m_name, s=f_name), tr_ln2_pos2),
        ):
            _, ax = model.forward(model.encode(p_txt), capture_layers=(last_l,))
            dst.append(ax["ln2"][last_l][-1].astype(np.float64))

    def _collect_test(pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
        out = []
        for a, b in pairs:
            out.append(
                {
                    "a": a,
                    "b": b,
                    "tid_a": int(model.encode(" " + a)[0]),
                    "tid_b": int(model.encode(" " + b)[0]),
                    "cap_pos2": _capture_qwen_full(model, model.encode(QWEN_TEMPLATE.format(a=a, b=b, s=a))),
                    "cap_pos1": _capture_qwen_full(model, model.encode(QWEN_TEMPLATE.format(a=a, b=b, s=b))),
                }
            )
        return out

    cg_items = _collect_test(TEST_CROSS_GENDER)
    sg_items = _collect_test(TEST_SAME_GENDER)

    def _eval_qwen_s2_vec(base_cap: dict[str, Any], vec: np.ndarray) -> np.ndarray:
        # Build a synthetic src_cap with vec placed at (target_layer, S2_POS)
        fake_src = {"h_after": {target_layer: base_cap["h_after"][target_layer].copy()}}
        fake_src["h_after"][target_layer][S2_POS] = vec.astype(np.float32)
        return _continue_qwen_multisite(model, base_cap, fake_src, {target_layer: [(S2_POS, None)]})

    part1 = _run_parallel_2var_eval(
        d_model=model.d_model,
        pos_diffs=np.stack(pos_diffs, axis=0),
        gen_diffs=np.stack(gen_diffs, axis=0),
        cg_items=cg_items,
        sg_items=sg_items,
        get_vec_fn=lambda cap: cap["h_after"][target_layer][S2_POS].astype(np.float64),
        eval_vec_fn=_eval_qwen_s2_vec,
    )

    # --- Part 2: Serial / Hybrid Composition (Natural L13 S2 -> Added L23 SwiGLU Nerune Branch) ---
    neg_ln2 = []
    for p in CODE_CALIB_PROMPTS + EXTRA_NON_IOI_NEGATIVES:
        _, ax = model.forward(model.encode(p), capture_layers=(last_l,))
        for t in range(ax["ln2"][last_l].shape[0]):
            neg_ln2.append(ax["ln2"][last_l][t].astype(np.float64))
    neg_arr = np.stack(neg_ln2, axis=0)
    pos1_arr = np.stack(tr_ln2_pos1, axis=0)
    pos2_arr = np.stack(tr_ln2_pos2, axis=0)

    def _build_qwen_swiglu_branch(pos_x: np.ndarray, neg_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        # Unit-normalized class-balanced homogeneous SwiGLU gate (zero bias) + mean-pos up rail
        u_pos = np.mean(pos_x, axis=0)
        u_n = max(float(np.linalg.norm(u_pos)), 1e-12)
        u_u = u_pos / u_n
        px_u = pos_x / np.maximum(np.linalg.norm(pos_x, axis=1, keepdims=True), 1e-12)
        nx_u = neg_x / np.maximum(np.linalg.norm(neg_x, axis=1, keepdims=True), 1e-12)
        w_pos = float(len(nx_u)) / max(float(len(px_u)), 1.0)
        xt_x = w_pos * (px_u.T @ px_u) + (nx_u.T @ nx_u) + 0.5 * np.eye(px_u.shape[1])
        xt_y = w_pos * np.sum(px_u, axis=0) - np.sum(nx_u, axis=0)
        w_sep = np.linalg.solve(xt_x, xt_y)
        w_sep = w_sep / max(float(np.linalg.norm(w_sep)), 1e-12)
        g_scale = 180.0 / u_n
        w_gate = (g_scale * w_sep).astype(np.float32)
        w_up = (u_u / u_n).astype(np.float32)
        mean_act = float(np.mean(silu_f32((pos_x @ w_gate).astype(np.float32)) * (pos_x @ w_up).astype(np.float32)))
        return w_gate, w_up, mean_act

    wg1, wu1, act1 = _build_qwen_swiglu_branch(pos1_arr, np.vstack([pos2_arr, neg_arr]))
    wg2, wu2, act2 = _build_qwen_swiglu_branch(pos2_arr, np.vstack([pos1_arr, neg_arr]))

    tid_first = int(model.encode(" first")[0])
    tid_second = int(model.encode(" second")[0])
    e_first = model.lm_head_t[:, tid_first].astype(np.float64)
    e_second = model.lm_head_t[:, tid_second].astype(np.float64)
    u_first = (e_first / max(float(np.linalg.norm(e_first)), 1e-12)).astype(np.float32)
    u_second = (e_second / max(float(np.linalg.norm(e_second)), 1e-12)).astype(np.float32)

    amp = 45.0
    added_l23 = AddedSwiGLUSlots(
        w_gate=np.stack([wg1, wg2], axis=1),
        w_up=np.stack([wu1, wu2], axis=1),
        w_down=np.stack([(amp / max(act1, 1e-3)) * u_first, (amp / max(act2, 1e-3)) * u_second], axis=0),
    )

    base_ppl = _prose_ppl_qwen(model, None)
    hyb_ppl = _prose_ppl_qwen(model, {last_l: added_l23})

    clean_hit, clean_tot = 0, 0
    zero_p = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    for bi in cg_items:
        for cap, tgt in ((bi["cap_pos1"], tid_first), (bi["cap_pos2"], tid_second)):
            lv = _continue_qwen_multisite_with_added_last_layer(
                model, cap, cap, {target_layer: [(S2_POS, zero_p)]}, added_l23
            )
            clean_tot += 1
            if int(np.argmax(lv)) == tgt:
                clean_hit += 1

    u_pos_all, _ = _fit_diff_matrix_svd(np.stack(pos_diffs, axis=0), max_rank=4)
    u_gen_all, _ = _fit_diff_matrix_svd(np.stack(gen_diffs, axis=0), max_rank=4)
    p_nat_pos2 = u_pos_all[:, :2] @ u_pos_all[:, :2].T
    u_nat_joint = span_basis(u_pos_all[:, :2], u_gen_all[:, :2])
    p_nat_joint = u_nat_joint @ u_nat_joint.T
    rng = np.random.default_rng(2026)
    rq, _ = np.linalg.qr(rng.normal(size=(model.d_model, u_nat_joint.shape[1])))
    p_rand_up = rq @ rq.T

    def _eval_hybrid_upstream_q(proj: np.ndarray | None) -> dict[str, float]:
        n_tot, n_pair, n_top1 = 0, 0, 0
        for i, bi in enumerate(cg_items):
            for j, sj in enumerate(cg_items):
                if i == j:
                    continue
                for base_is_pos2 in (True, False):
                    if base_is_pos2:
                        b_cap, s_cap = bi["cap_pos2"], sj["cap_pos1"]
                        orig_t, cf_t = tid_second, tid_first
                    else:
                        b_cap, s_cap = bi["cap_pos1"], sj["cap_pos2"]
                        orig_t, cf_t = tid_first, tid_second
                    lv = _continue_qwen_multisite_with_added_last_layer(
                        model, b_cap, s_cap, {target_layer: [(S2_POS, proj)]}, added_l23
                    )
                    n_tot += 1
                    if lv[cf_t] > lv[orig_t]:
                        n_pair += 1
                    if int(np.argmax(lv)) == cf_t:
                        n_top1 += 1
        return {"hybrid_iia_pair": float(n_pair / max(n_tot, 1)), "hybrid_iia_top1": float(n_top1 / max(n_tot, 1))}

    return {
        "model_id": "Qwen/Qwen2.5-0.5B",
        "site": "L13_S2",
        "runtime_seconds": float(time.perf_counter() - t0),
        "part1_parallel_2var": part1,
        "part2_hybrid_natural_to_added": {
            "clean_unseen_branch_acc": float(clean_hit / max(clean_tot, 1)),
            "upstream_natural_POS_r2": _eval_hybrid_upstream_q(p_nat_pos2),
            "upstream_natural_Joint_r2each": _eval_hybrid_upstream_q(p_nat_joint),
            "upstream_natural_full_d896": _eval_hybrid_upstream_q(None),
            "upstream_random_control": _eval_hybrid_upstream_q(p_rand_up),
            "ood_prose_base_ppl": base_ppl,
            "ood_prose_hybrid_ppl": hyb_ppl,
            "ood_prose_delta_ppl": float(hyb_ppl - base_ppl),
        },
    }


def run_all(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    g_res = run_gpt2_compositionality()
    q_res = run_qwen_compositionality()
    report = {
        "schema": "nerune-semantics-h7-compositionality-v1",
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
                "site": mv["site"],
                "angle_r1_deg": round(mv["part1_parallel_2var"]["geometry_by_rank"]["1"]["min_angle_deg"], 2),
                "angle_r2_deg": round(mv["part1_parallel_2var"]["geometry_by_rank"]["2"]["min_angle_deg"], 2),
                "cg_r2": {
                    k: (
                        round(v["iia_pair"], 4)
                        if isinstance(v, dict) and "iia_pair" in v
                        else v
                    )
                    for k, v in mv["part1_parallel_2var"]["cross_gender_24swaps_by_rank"]["2"].items()
                },
                "cg_r2_comm_diff": round(
                    mv["part1_parallel_2var"]["cross_gender_24swaps_by_rank"]["2"]["V1_then_V2"]["commutativity_max_logit_diff"],
                    4,
                ),
                "sg_r2": {
                    "V1_only_pair": round(
                        mv["part1_parallel_2var"]["same_gender_24swaps_by_rank"]["2"]["pure_POS_transfer_V1_only"]["iia_pair"], 4
                    ),
                    "Joint_pair": round(
                        mv["part1_parallel_2var"]["same_gender_24swaps_by_rank"]["2"]["pure_POS_transfer_Joint"]["iia_pair"], 4
                    ),
                    "Random_pair": round(
                        mv["part1_parallel_2var"]["same_gender_24swaps_by_rank"]["2"]["pure_POS_transfer_Random"]["iia_pair"], 4
                    ),
                    "gender_crosstalk_false_flip": round(
                        mv["part1_parallel_2var"]["same_gender_24swaps_by_rank"]["2"]["gender_only_crosstalk_false_flip_rate"], 4
                    ),
                },
                "part2_hybrid": mv["part2_hybrid_natural_to_added"],
            }
            for mk, mv in res["models"].items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
