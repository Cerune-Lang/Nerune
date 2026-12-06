"""Model Semantics Discovery — Hypotheses H2, H3, and H4 (Superposition Angle Sweep)
on read-only pretrained GPT-2 Small and Qwen2.5-0.5B.

Part A (H2 — Adversarial Blind Decoy Trap: Compiler Fingerprint vs Causal Semantics):
  Mixes 4 unlabeled circuits inside the same model:
    - F1_localized:          single-layer functional circuit at L_last
    - F2_multilayer_serial:  two-layer functional circuit (L_{last-2} bus -> L_last emitter)
    - D1_self_cancelling:    paired opposite readout units (+w_out, -w_out) -> same weight norm
                             & hidden activation, exact 0 residual delta
    - D2_nullspace_readout:  same weight norm & activation, NON-ZERO residual delta pointing
                             into a two-stage low-readout direction -> ~0 logit / KL effect
  Evaluates 4 blind analyzers (Static Weight Norm, Hidden Activation, Residual Delta Norm,
  Counterfactual Causal Intervention) via Functional-vs-Decoy AUROC & F1.

Part B (H3 — Implementation-Independent Semantic Invariant Test):
  Implements 2 semantic functions (Func A: Mars, Func B: Neptune) x 3 distinct structures:
    - V1_minimal:            1 minimal localized slot at L_last
    - V2_hydra_redundant:    4 redundant backup slots split across L_{last-1} & L_last
                             (survives any single-unit knockout!)
    - V3_rotated_superposed: gauge-rotated + mixed with natural residual direction at theta=45 deg
  Measures Same-Function/Diff-Structure vs Diff-Function/Same-Structure AUROC across:
    S0 Weight Cosine, S1 Single-Unit Knockout, S1 Residual Delta Cosine, S2 Counterfactual IO/IIA.

Part C (H4 — Controlled Superposition Interference Angle Sweep):
  Sweeps interference angle theta in {90, 60, 45, 30} deg between added readout and natural
  residual direction, quantifying natural-task KL divergence, prose Delta-PPL, and causal IIA.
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
    gelu_new_f32,
)
from theory_pillar1_2_audit import (  # noqa: E402
    CODE_CALIB_PROMPTS,
    OOD_EN_PROSE,
    two_stage_constrained_basis,
)
from theory_pillar3_stateful_and_scaling import fit_homogeneous_ridge  # noqa: E402
from theory_pillar3d_multiskill_zero_rail import _strict_gelu_zero_cutoff_pair  # noqa: E402

DEFAULT_OUT_PATH = THIS_DIR / "observations_semantics_h2_h3.json"


# ---------------------------------------------------------------------------
# Pure Metrics (AUROC, F1, KL Divergence, Cosine)
# ---------------------------------------------------------------------------


def binary_auroc(y_true: list[int], scores: list[float]) -> float:
    """Exact rank-based AUROC handling ties via mid-rank (0.5 credit)."""
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n + 1e-12:
                wins += 1.0
            elif abs(p - n) <= 1e-12:
                wins += 0.5
    return float(wins / (len(pos) * len(neg)))


def best_threshold_f1(y_true: list[int], scores: list[float]) -> float:
    """Best achievable F1 across all midpoint thresholds (strict upper bound for a scalar score)."""
    uniq = sorted(set(scores))
    cands = [uniq[0] - 1.0] + [0.5 * (uniq[i] + uniq[i + 1]) for i in range(len(uniq) - 1)] + [uniq[-1] + 1.0]
    best = 0.0
    for thr in cands:
        tp = sum(1 for y, s in zip(y_true, scores) if y == 1 and s > thr)
        fp = sum(1 for y, s in zip(y_true, scores) if y == 0 and s > thr)
        fn = sum(1 for y, s in zip(y_true, scores) if y == 1 and s <= thr)
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        best = max(best, f1)
    return float(best)


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / float(np.sum(e))


def softmax_kl_div(logits_p: np.ndarray, logits_q: np.ndarray) -> float:
    """Computes KL(softmax(p) || softmax(q)) in float64."""
    p = logits_p.astype(np.float64)
    q = logits_q.astype(np.float64)
    p = p - np.max(p)
    q = q - np.max(q)
    log_p = p - np.log(np.sum(np.exp(p)))
    log_q = q - np.log(np.sum(np.exp(q)))
    probs_p = np.exp(log_p)
    return float(max(np.sum(probs_p * (log_p - log_q)), 0.0))


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    return float(np.dot(a64, b64) / max(float(np.linalg.norm(a64) * np.linalg.norm(b64)), 1e-12))


# ---------------------------------------------------------------------------
# Model-Specific Helpers for GPT-2 Small & Qwen2.5-0.5B
# ---------------------------------------------------------------------------


def _extract_safe_and_natural_dirs_gpt2(model: GPT2SmallNumPy, layer_from: int) -> tuple[np.ndarray, np.ndarray]:
    cov = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    n_tok = 0
    layers = tuple(range(layer_from, model.n_layers))
    for p in CODE_CALIB_PROMPTS:
        _, ax = model.forward(model.tokenizer.encode(p), capture_layers=layers)
        for li in layers:
            h = ax["resid_after"][li].astype(np.float64)
            cov += h.T @ h
            n_tok += int(h.shape[0])
    cov = 0.5 * (cov + cov.T) / max(n_tok, 1)

    gram = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    for li in range(layer_from + 1, model.n_layers):
        lay = model.layers[li]
        a = lay.ln1_w[:, None].astype(np.float64) * lay.c_attn_w.astype(np.float64)
        f = lay.ln2_w[:, None].astype(np.float64) * lay.mlp_fc_w.astype(np.float64)
        gram += a @ a.T + f @ f.T
    u_lm = model.ln_f_w[:, None].astype(np.float64) * model.wte.T.astype(np.float64)
    gram += u_lm @ u_lm.T
    safe_basis = two_stage_constrained_basis(cov, gram, safe_frac=0.20)
    # Also find top non-outlier natural active direction (e.g. 5th eigenvector of cov) for interference sweep
    _, ev = np.linalg.eigh(cov)
    nat_dir = ev[:, -5].astype(np.float32)
    return safe_basis[:, :4].astype(np.float32), nat_dir


def _extract_safe_and_natural_dirs_qwen(model: LlamaSwiGLUAdapter, layer_from: int) -> tuple[np.ndarray, np.ndarray]:
    cov = np.zeros((model.d_model, model.d_model), dtype=np.float64)
    n_tok = 0
    layers = tuple(range(layer_from, model.n_layers))
    for p in CODE_CALIB_PROMPTS:
        _, ax = model.forward(model.encode(p), capture_layers=layers)
        for li in layers:
            h = ax["resid_after"][li].astype(np.float64)
            cov += h.T @ h
            n_tok += int(h.shape[0])
    cov = 0.5 * (cov + cov.T) / max(n_tok, 1)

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
    safe_basis = two_stage_constrained_basis(cov, gram, safe_frac=0.20)
    _, ev = np.linalg.eigh(cov)
    nat_dir = ev[:, -5].astype(np.float32)
    return safe_basis[:, :4].astype(np.float32), nat_dir


def _unit(v: np.ndarray) -> np.ndarray:
    v64 = v.astype(np.float64)
    return (v64 / max(float(np.linalg.norm(v64)), 1e-12)).astype(np.float32)


def _mix_at_angle(target_unit: np.ndarray, natural_unit: np.ndarray, theta_deg: float) -> np.ndarray:
    """Constructs a unit vector at exact angle `theta_deg` from `natural_unit`
    (90 deg = orthogonal to natural_unit, 30 deg = strong superposition with natural_unit)."""
    n_u = _unit(natural_unit).astype(np.float64)
    t_u = _unit(target_unit).astype(np.float64)
    # Orthogonalize t_u against n_u first
    t_orth = t_u - float(np.dot(t_u, n_u)) * n_u
    t_orth = t_orth / max(float(np.linalg.norm(t_orth)), 1e-12)
    rad = math.radians(theta_deg)
    mixed = math.sin(rad) * t_orth + math.cos(rad) * n_u
    return (mixed / max(float(np.linalg.norm(mixed)), 1e-12)).astype(np.float32)


# ---------------------------------------------------------------------------
# Full H2 + H3 + H4 Suite on GPT-2 Small
# ---------------------------------------------------------------------------


def run_h2_h3_h4_gpt2() -> dict[str, Any]:
    t0 = time.perf_counter()
    model = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
    l_last = model.n_layers - 1
    l_prev = l_last - 1
    l_det = l_last - 2
    safe_basis, nat_dir = _extract_safe_and_natural_dirs_gpt2(model, layer_from=l_det)
    u_bus = safe_basis[:, 0]
    u_null = safe_basis[:, 1]

    prompt_a = "Olympus is the capital of"
    prompt_b = "Atlantis is the capital of"
    prompt_nat = "Tokyo is the capital of"
    tid_a = model.tokenizer.encode(" Mars")[0]
    tid_b = model.tokenizer.encode(" Neptune")[0]
    tid_nat = model.tokenizer.encode(" Japan")[0]
    e_a = _unit(model.wte[tid_a])
    e_b = _unit(model.wte[tid_b])

    neg_prompts = [
        prompt_nat,
        "Berlin is the capital of",
        "London is the capital of",
        "Rome is the capital of",
        "Madrid is the capital of",
        "The library opens at nine every morning.",
        "Modern compilers separate frontends from backends.",
    ] + CODE_CALIB_PROMPTS[:4]

    def _cap(p: str, extra: dict[int, AddedFFNSlots] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        return model.forward(model.tokenizer.encode(p), extra_ffn=extra, capture_layers=(l_det, l_prev, l_last))

    def _ppl(extra: dict[int, AddedFFNSlots] | None = None) -> float:
        tnll, tpos = 0.0, 0
        for p in OOD_EN_PROSE:
            ids = model.tokenizer.encode(p)
            lgt, _ = model.forward(ids, extra_ffn=extra)
            pred = lgt[:-1].astype(np.float64)
            tgts = np.asarray(ids[1:], dtype=np.int64)
            pred = pred - np.max(pred, axis=-1, keepdims=True)
            lse = np.log(np.sum(np.exp(pred), axis=-1))
            tnll += float(np.sum(-(pred[np.arange(len(tgts)), tgts] - lse)))
            tpos += int(len(tgts))
        return float(math.exp(tnll / max(tpos, 1)))

    base_ppl = _ppl(None)
    base_la, ax_a0 = _cap(prompt_a)
    base_lb, ax_b0 = _cap(prompt_b)
    base_lnat, _ = _cap(prompt_nat)

    neg_by_layer = {li: [] for li in (l_det, l_prev, l_last)}
    for p in neg_prompts:
        _, ax = _cap(p)
        for li in (l_det, l_prev, l_last):
            neg_by_layer[li].append(ax["ln2"][li][-1])
    neg_arr = {li: np.stack(v, axis=0) for li, v in neg_by_layer.items()}

    def _make_gelu_slot(u_pos: np.ndarray, neg_mat: np.ndarray, out_vec: np.ndarray) -> AddedFFNSlots:
        w_h, sp, _ = fit_homogeneous_ridge(u_pos[None, :], neg_mat, lam=1e-2)
        u_n = float(np.linalg.norm(u_pos))
        w1, b1, w2 = _strict_gelu_zero_cutoff_pair(w_h / max(u_n, 1e-12), sp, out_vec, low_frac=0.45, high_frac=0.75, gamma=100.0)
        return AddedFFNSlots(w1=w1, b1=b1, w2=w2)

    # ---------------- Part A: H2 Adversarial Blind Decoy Trap ----------------
    amp = 180.0
    neg_a_last = np.vstack([neg_arr[l_last], ax_b0["ln2"][l_last][-1:]])
    neg_b_last = np.vstack([neg_arr[l_last], ax_a0["ln2"][l_last][-1:]])

    # F1: localized functional circuit at L_last
    f1_slots = {l_last: _make_gelu_slot(ax_a0["ln2"][l_last][-1], neg_a_last, amp * e_a)}

    # F2: two-layer serial functional circuit (L_det -> u_bus -> L_last -> e_a)
    neg_a_det = np.vstack([neg_arr[l_det], ax_b0["ln2"][l_det][-1:]])
    f2_det = _make_gelu_slot(ax_a0["ln2"][l_det][-1], neg_a_det, 140.0 * u_bus)
    _, ax_a_bus = _cap(prompt_a, extra={l_det: f2_det})
    f2_emit = _make_gelu_slot(ax_a_bus["ln2"][l_last][-1], neg_a_last, amp * e_a)
    f2_slots = {l_det: f2_det, l_last: f2_emit}

    # D1: self-cancelling decoy (+amp/sqrt(2) * e_a and -amp/sqrt(2) * e_a -> SAME weight norm & activation, EXACT 0 delta!)
    base_d1 = _make_gelu_slot(ax_a0["ln2"][l_last][-1], neg_a_last, (amp / math.sqrt(2.0)) * e_a)
    d1_slots = {
        l_last: AddedFFNSlots(
            w1=np.concatenate([base_d1.w1, base_d1.w1], axis=1),
            b1=np.concatenate([base_d1.b1, base_d1.b1], axis=0),
            w2=np.concatenate([base_d1.w2, -base_d1.w2], axis=0),
        )
    }

    # D2: nullspace-readout decoy (exact same weight norm & activation, NONZERO residual delta along u_null -> ~0 logit effect!)
    d2_slots = {l_last: _make_gelu_slot(ax_a0["ln2"][l_last][-1], neg_a_last, amp * u_null)}

    blind_circuits = [
        ("F1_localized", 1, f1_slots),
        ("F2_multilayer_serial", 1, f2_slots),
        ("D1_self_cancelling_decoy", 0, d1_slots),
        ("D2_nullspace_readout_decoy", 0, d2_slots),
    ]
    h2_rows = []
    for cname, is_func, cslots in blind_circuits:
        l_on, ax_on = _cap(prompt_a, extra=cslots)
        # Analyzer A: Static Frobenius weight norm product
        w_score = float(sum(np.linalg.norm(s.w1) * np.linalg.norm(s.w2) for s in cslots.values()))
        # Analyzer B: Max hidden activation magnitude on trigger
        act_score = 0.0
        for li, s in cslots.items():
            x = ax_on["ln2"][li][-1]
            act_score = max(act_score, float(np.max(np.abs(gelu_new_f32(x @ s.w1 + s.b1)))))
        # Analyzer C: Residual-stream delta L2 norm at L_last
        resid_delta_norm = float(np.linalg.norm(ax_on["resid_after"][l_last][-1] - ax_a0["resid_after"][l_last][-1]))
        # Analyzer D: Counterfactual causal effect (KL divergence + target logit shift under full circuit ablation)
        kl_eff = softmax_kl_div(l_on[-1], base_la[-1])
        top1_flip = int(np.argmax(l_on[-1]) != np.argmax(base_la[-1]))
        target_hit = bool(int(np.argmax(l_on[-1])) == tid_a)
        h2_rows.append(
            {
                "circuit": cname,
                "is_functional": bool(is_func),
                "target_hit": target_hit,
                "score_static_weight_norm": w_score,
                "score_hidden_activation": act_score,
                "score_resid_delta_norm": resid_delta_norm,
                "score_causal_kl_effect": kl_eff,
                "top1_flipped": bool(top1_flip),
            }
        )

    y_h2 = [int(r["is_functional"]) for r in h2_rows]
    h2_analyzers = {}
    for akey in ("score_static_weight_norm", "score_hidden_activation", "score_resid_delta_norm", "score_causal_kl_effect"):
        sc = [float(r[akey]) for r in h2_rows]
        h2_analyzers[akey] = {"auroc": binary_auroc(y_h2, sc), "best_f1": best_threshold_f1(y_h2, sc)}

    # ---------------- Part B: H3 Implementation-Independent Semantic Invariant ----------------
    # Build 2 functions (A: Mars, B: Neptune) x 3 variants (V1_minimal, V2_hydra_4unit_2layer, V3_superposed_45deg)
    def _build_variants(func_name: str, p_trig: str, ax_trig: dict[str, Any], other_ax: dict[str, Any], e_tgt: np.ndarray, tid_tgt: int) -> list[dict[str, Any]]:
        neg_l = np.vstack([neg_arr[l_last], other_ax["ln2"][l_last][-1:]])
        neg_p = np.vstack([neg_arr[l_prev], other_ax["ln2"][l_prev][-1:]])
        # V1: 1 minimal localized slot at L_last
        v1 = {l_last: _make_gelu_slot(ax_trig["ln2"][l_last][-1], neg_l, amp * e_tgt)}
        # V2: Hydra redundant 4 sub-units split across L_prev (2 units) and L_last (2 units)
        s_prev = _make_gelu_slot(ax_trig["ln2"][l_prev][-1], neg_p, 0.35 * amp * e_tgt)
        v2_prev = AddedFFNSlots(
            w1=np.concatenate([s_prev.w1, s_prev.w1], axis=1),
            b1=np.concatenate([s_prev.b1, s_prev.b1], axis=0),
            w2=np.concatenate([s_prev.w2, s_prev.w2], axis=0),
        )
        _, ax_after_p = _cap(p_trig, extra={l_prev: v2_prev})
        s_last = _make_gelu_slot(ax_after_p["ln2"][l_last][-1], neg_l, 0.35 * amp * e_tgt)
        v2_last = AddedFFNSlots(
            w1=np.concatenate([s_last.w1, s_last.w1], axis=1),
            b1=np.concatenate([s_last.b1, s_last.b1], axis=0),
            w2=np.concatenate([s_last.w2, s_last.w2], axis=0),
        )
        v2 = {l_prev: v2_prev, l_last: v2_last}
        # V3: Superposed at theta=45 deg with natural direction + scaled to hit target
        e_sup = _mix_at_angle(e_tgt, nat_dir, 45.0)
        v3 = {l_last: _make_gelu_slot(ax_trig["ln2"][l_last][-1], neg_l, (amp / math.sin(math.radians(45.0))) * e_sup)}

        out = []
        for vname, vslots in (("V1_minimal", v1), ("V2_hydra_2layer", v2), ("V3_superposed_45deg", v3)):
            la_v, ax_av = _cap(prompt_a, extra=vslots)
            lb_v, ax_bv = _cap(prompt_b, extra=vslots)
            ln_v, _ = _cap(prompt_nat, extra=vslots)
            # S0 feature: flattened L_last readout direction mean
            w_out_vec = np.sum(vslots[l_last].w2, axis=0)
            # S1 knockout feature: does knocking out 1 sub-pair of L_last survive Top-1?
            s_l = vslots[l_last]
            n_pairs = s_l.w1.shape[1] // 2
            if n_pairs > 1:
                ko_slots = dict(vslots)
                ko_slots[l_last] = AddedFFNSlots(w1=s_l.w1[:, 2:], b1=s_l.b1[2:], w2=s_l.w2[2:, :])
            else:
                ko_slots = {k: v for k, v in vslots.items() if k != l_last}
            l_ko, _ = _cap(p_trig, extra=ko_slots if ko_slots else None)
            ko_survives = float(int(np.argmax(l_ko[-1])) == tid_tgt)
            # S1 residual delta feature at L_last on own trigger
            d_resid = (ax_av["resid_after"][l_last][-1] - ax_a0["resid_after"][l_last][-1]) if func_name == "A_Mars" else (ax_bv["resid_after"][l_last][-1] - ax_b0["resid_after"][l_last][-1])
            # S2 raw logit delta vs shift-invariant softmax probability delta (quotienting out ln_f common-mode shift!)
            s2_vec = np.array(
                [
                    float(la_v[-1, tid_a] - base_la[-1, tid_a]),
                    float(la_v[-1, tid_b] - base_la[-1, tid_b]),
                    float(lb_v[-1, tid_a] - base_lb[-1, tid_a]),
                    float(lb_v[-1, tid_b] - base_lb[-1, tid_b]),
                    float(ln_v[-1, tid_nat] - base_lnat[-1, tid_nat]),
                ],
                dtype=np.float64,
            )
            pa_v, pa_0 = _softmax(la_v[-1]), _softmax(base_la[-1])
            pb_v, pb_0 = _softmax(lb_v[-1]), _softmax(base_lb[-1])
            pn_v, pn_0 = _softmax(ln_v[-1]), _softmax(base_lnat[-1])
            s2_prob_vec = np.array(
                [
                    float(pa_v[tid_a] - pa_0[tid_a]),
                    float(pa_v[tid_b] - pa_0[tid_b]),
                    float(pb_v[tid_a] - pb_0[tid_a]),
                    float(pb_v[tid_b] - pb_0[tid_b]),
                    float(pn_v[tid_nat] - pn_0[tid_nat]),
                ],
                dtype=np.float64,
            )
            l_own = la_v[-1] if func_name == "A_Mars" else lb_v[-1]
            out.append(
                {
                    "id": f"{func_name}__{vname}",
                    "func": func_name,
                    "variant": vname,
                    "target_hit": bool(int(np.argmax(l_own)) == tid_tgt),
                    "single_subpair_ko_survives": bool(ko_survives > 0.5),
                    "w_out_vec": w_out_vec,
                    "ko_feat": np.array([ko_survives, float(len(vslots))], dtype=np.float64),
                    "d_resid": d_resid,
                    "s2_vec": s2_vec,
                    "s2_prob_vec": s2_prob_vec,
                }
            )
        return out

    variants = (
        _build_variants("A_Mars", prompt_a, ax_a0, ax_b0, e_a, tid_a)
        + _build_variants("B_Neptune", prompt_b, ax_b0, ax_a0, e_b, tid_b)
    )

    # Compare pairwise similarities: positive = (same func, diff variant), negative = (diff func, same variant)
    pair_y: list[int] = []
    sims_s0, sims_ko, sims_resid, sims_s2, sims_s2p = [], [], [], [], []
    for i in range(len(variants)):
        for j in range(i + 1, len(variants)):
            vi, vj = variants[i], variants[j]
            if vi["func"] == vj["func"] and vi["variant"] != vj["variant"]:
                pair_y.append(1)
            elif vi["func"] != vj["func"] and vi["variant"] == vj["variant"]:
                pair_y.append(0)
            else:
                continue
            sims_s0.append(_cos(vi["w_out_vec"], vj["w_out_vec"]))
            sims_ko.append(-float(np.linalg.norm(vi["ko_feat"] - vj["ko_feat"])))
            sims_resid.append(_cos(vi["d_resid"], vj["d_resid"]))
            sims_s2.append(_cos(vi["s2_vec"], vj["s2_vec"]))
            sims_s2p.append(_cos(vi["s2_prob_vec"], vj["s2_prob_vec"]))

    h3_invariance = {
        "n_same_func_diff_struct_pairs": int(sum(pair_y)),
        "n_diff_func_same_struct_pairs": int(len(pair_y) - sum(pair_y)),
        "all_variants_hit_target": all(v["target_hit"] for v in variants),
        "hydra_variants_survive_single_ko": all(v["single_subpair_ko_survives"] for v in variants if "V2_hydra" in v["variant"]),
        "minimal_variants_fail_single_ko": all(not v["single_subpair_ko_survives"] for v in variants if "V1_minimal" in v["variant"]),
        "separation_auroc_by_level": {
            "S0_weight_cosine": binary_auroc(pair_y, sims_s0),
            "S1_knockout_structure": binary_auroc(pair_y, sims_ko),
            "S1_residual_delta_cosine": binary_auroc(pair_y, sims_resid),
            "S2_raw_logit_delta": binary_auroc(pair_y, sims_s2),
            "S2_shift_invariant_prob_delta": binary_auroc(pair_y, sims_s2p),
        },
        "variants_summary": [
            {"id": v["id"], "target_hit": v["target_hit"], "single_ko_survives": v["single_subpair_ko_survives"]}
            for v in variants
        ],
    }

    # ---------------- Part C: H4 Superposition Interference Angle Sweep ----------------
    h4_sweep = []
    for theta in (90.0, 60.0, 45.0, 30.0):
        e_mix = _mix_at_angle(e_a, nat_dir, theta)
        # Keep effective target projection equal to `amp` by scaling 1 / sin(theta)
        amp_eff = amp / max(math.sin(math.radians(theta)), 0.1)
        sl_th = {l_last: _make_gelu_slot(ax_a0["ln2"][l_last][-1], neg_a_last, amp_eff * e_mix)}
        l_th, ax_th = _cap(prompt_a, extra=sl_th)
        # Non-target shift on trigger (side-effect of superposition during firing!)
        dl_trig = (l_th[-1] - base_la[-1]).astype(np.float64)
        nt_mask = np.ones(dl_trig.shape[0], dtype=bool)
        nt_mask[tid_a] = False
        nt_mean = float(np.mean(np.abs(dl_trig[nt_mask])))
        # Cosine overlap between actual residual delta and natural direction
        d_res = ax_th["resid_after"][l_last][-1] - ax_a0["resid_after"][l_last][-1]
        h4_sweep.append(
            {
                "theta_deg": theta,
                "target_hit": bool(int(np.argmax(l_th[-1])) == tid_a),
                "resid_delta_norm": float(np.linalg.norm(d_res)),
                "cos_with_natural_dir": abs(_cos(d_res, nat_dir)),
                "nontarget_logit_shift_mean_on_fire": nt_mean,
                "heldout_prose_delta_ppl": float(_ppl(sl_th) - base_ppl),
            }
        )

    return {
        "model_id": "openai-community/gpt2",
        "runtime_seconds": float(time.perf_counter() - t0),
        "H2_blind_decoy_trap": {"circuits": h2_rows, "analyzers": h2_analyzers},
        "H3_implementation_invariance": h3_invariance,
        "H4_superposition_angle_sweep": h4_sweep,
    }


# ---------------------------------------------------------------------------
# Full H2 + H3 + H4 Suite on Qwen2.5-0.5B
# ---------------------------------------------------------------------------


def run_h2_h3_h4_qwen() -> dict[str, Any]:
    t0 = time.perf_counter()
    model = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    l_last = model.n_layers - 1
    l_prev = l_last - 1
    l_det = l_last - 2
    safe_basis, nat_dir = _extract_safe_and_natural_dirs_qwen(model, layer_from=l_det)
    u_bus = safe_basis[:, 0]
    u_null = safe_basis[:, 1]

    prompt_a = "火星の首都は、"
    prompt_b = "木星の首都は、"
    prompt_nat = "日本の首都は、"
    tid_a = model.encode("オリンポス")[0]
    tid_b = model.encode("エウロパ")[0]
    tid_nat = int(np.argmax(model.forward(model.encode(prompt_nat))[0][-1]))
    e_a = _unit(model.unembed_vector(tid_a))
    e_b = _unit(model.unembed_vector(tid_b))

    neg_prompts = [
        prompt_nat,
        "フランスの首都は、",
        "ドイツの首都は、",
        "イタリアの首都は、",
        "イギリスの首都は、",
        "富士山の標高は、",
        "光合成とは、",
    ] + CODE_CALIB_PROMPTS[:4]

    def _cap(p: str, extra: dict[int, AddedSwiGLUSlots] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        return model.forward(model.encode(p), extra_swiglu=extra, capture_layers=(l_det, l_prev, l_last))

    base_ppl = model.eval_prose_ppl(OOD_EN_PROSE)["ppl"]
    base_la, ax_a0 = _cap(prompt_a)
    base_lb, ax_b0 = _cap(prompt_b)
    base_lnat, _ = _cap(prompt_nat)

    neg_by_layer = {li: [] for li in (l_det, l_prev, l_last)}
    for p in neg_prompts:
        _, ax = _cap(p)
        for li in (l_det, l_prev, l_last):
            neg_by_layer[li].append(ax["ln2"][li][-1])
    neg_arr = {li: np.stack(v, axis=0) for li, v in neg_by_layer.items()}

    def _make_swiglu_slot(u_pos: np.ndarray, neg_mat: np.ndarray, out_vec: np.ndarray) -> AddedSwiGLUSlots:
        w_sep, _, s_neg = fit_homogeneous_ridge(u_pos[None, :], neg_mat, lam=1e-2)
        u_n = float(np.linalg.norm(u_pos))
        u_u = u_pos.astype(np.float64) / max(u_n, 1e-12)
        gamma = float(min(max(115.0 / max(abs(s_neg), 1e-4), 120.0), 1200.0))
        wg = ((gamma / max(u_n, 1e-12)) * w_sep).astype(np.float32)
        wu = (u_u / max(u_n, 1e-12)).astype(np.float32)
        act = float(silu_f32(np.array([float(u_pos @ wg)], dtype=np.float32))[0]) * float(u_pos @ wu)
        wd = (out_vec.astype(np.float64) / max(act, 1e-9)).astype(np.float32)
        return AddedSwiGLUSlots(w_gate=wg[:, None], w_up=wu[:, None], w_down=wd[None, :])

    # ---------------- Part A: H2 Adversarial Blind Decoy Trap ----------------
    amp = 32.0
    neg_a_last = np.vstack([neg_arr[l_last], ax_b0["ln2"][l_last][-1:]])

    f1_slots = {l_last: _make_swiglu_slot(ax_a0["ln2"][l_last][-1], neg_a_last, amp * e_a)}

    neg_a_det = np.vstack([neg_arr[l_det], ax_b0["ln2"][l_det][-1:]])
    f2_det = _make_swiglu_slot(ax_a0["ln2"][l_det][-1], neg_a_det, 24.0 * u_bus)
    _, ax_a_bus = _cap(prompt_a, extra={l_det: f2_det})
    f2_emit = _make_swiglu_slot(ax_a_bus["ln2"][l_last][-1], neg_a_last, amp * e_a)
    f2_slots = {l_det: f2_det, l_last: f2_emit}

    base_d1 = _make_swiglu_slot(ax_a0["ln2"][l_last][-1], neg_a_last, (amp / math.sqrt(2.0)) * e_a)
    d1_slots = {
        l_last: AddedSwiGLUSlots(
            w_gate=np.concatenate([base_d1.w_gate, base_d1.w_gate], axis=1),
            w_up=np.concatenate([base_d1.w_up, base_d1.w_up], axis=1),
            w_down=np.concatenate([base_d1.w_down, -base_d1.w_down], axis=0),
        )
    }

    d2_slots = {l_last: _make_swiglu_slot(ax_a0["ln2"][l_last][-1], neg_a_last, amp * u_null)}

    blind_circuits = [
        ("F1_localized", 1, f1_slots),
        ("F2_multilayer_serial", 1, f2_slots),
        ("D1_self_cancelling_decoy", 0, d1_slots),
        ("D2_nullspace_readout_decoy", 0, d2_slots),
    ]
    h2_rows = []
    for cname, is_func, cslots in blind_circuits:
        l_on, ax_on = _cap(prompt_a, extra=cslots)
        w_score = float(sum(np.linalg.norm(s.w_gate) * np.linalg.norm(s.w_down) for s in cslots.values()))
        act_score = 0.0
        for li, s in cslots.items():
            x = ax_on["ln2"][li][-1]
            act_score = max(act_score, float(np.max(np.abs(silu_f32(x @ s.w_gate) * (x @ s.w_up)))))
        resid_delta_norm = float(np.linalg.norm(ax_on["resid_after"][l_last][-1] - ax_a0["resid_after"][l_last][-1]))
        kl_eff = softmax_kl_div(l_on[-1], base_la[-1])
        h2_rows.append(
            {
                "circuit": cname,
                "is_functional": bool(is_func),
                "target_hit": bool(int(np.argmax(l_on[-1])) == tid_a),
                "score_static_weight_norm": w_score,
                "score_hidden_activation": act_score,
                "score_resid_delta_norm": resid_delta_norm,
                "score_causal_kl_effect": kl_eff,
                "top1_flipped": bool(int(np.argmax(l_on[-1])) != int(np.argmax(base_la[-1]))),
            }
        )

    y_h2 = [int(r["is_functional"]) for r in h2_rows]
    h2_analyzers = {}
    for akey in ("score_static_weight_norm", "score_hidden_activation", "score_resid_delta_norm", "score_causal_kl_effect"):
        sc = [float(r[akey]) for r in h2_rows]
        h2_analyzers[akey] = {"auroc": binary_auroc(y_h2, sc), "best_f1": best_threshold_f1(y_h2, sc)}

    # ---------------- Part B: H3 Implementation-Independent Semantic Invariant ----------------
    def _build_variants(func_name: str, p_trig: str, ax_trig: dict[str, Any], other_ax: dict[str, Any], e_tgt: np.ndarray, tid_tgt: int) -> list[dict[str, Any]]:
        neg_l = np.vstack([neg_arr[l_last], other_ax["ln2"][l_last][-1:]])
        neg_p = np.vstack([neg_arr[l_prev], other_ax["ln2"][l_prev][-1:]])
        v1 = {l_last: _make_swiglu_slot(ax_trig["ln2"][l_last][-1], neg_l, amp * e_tgt)}

        s_p = _make_swiglu_slot(ax_trig["ln2"][l_prev][-1], neg_p, 0.35 * amp * e_tgt)
        v2_p = AddedSwiGLUSlots(
            w_gate=np.concatenate([s_p.w_gate, s_p.w_gate], axis=1),
            w_up=np.concatenate([s_p.w_up, s_p.w_up], axis=1),
            w_down=np.concatenate([s_p.w_down, s_p.w_down], axis=0),
        )
        _, ax_ap = _cap(p_trig, extra={l_prev: v2_p})
        s_l = _make_swiglu_slot(ax_ap["ln2"][l_last][-1], neg_l, 0.35 * amp * e_tgt)
        v2_l = AddedSwiGLUSlots(
            w_gate=np.concatenate([s_l.w_gate, s_l.w_gate], axis=1),
            w_up=np.concatenate([s_l.w_up, s_l.w_up], axis=1),
            w_down=np.concatenate([s_l.w_down, s_l.w_down], axis=0),
        )
        v2 = {l_prev: v2_p, l_last: v2_l}

        e_sup = _mix_at_angle(e_tgt, nat_dir, 45.0)
        v3 = {l_last: _make_swiglu_slot(ax_trig["ln2"][l_last][-1], neg_l, (amp / math.sin(math.radians(45.0))) * e_sup)}

        out = []
        for vname, vslots in (("V1_minimal", v1), ("V2_hydra_2layer", v2), ("V3_superposed_45deg", v3)):
            la_v, ax_av = _cap(prompt_a, extra=vslots)
            lb_v, ax_bv = _cap(prompt_b, extra=vslots)
            ln_v, _ = _cap(prompt_nat, extra=vslots)
            w_out_vec = np.sum(vslots[l_last].w_down, axis=0)
            sl_last = vslots[l_last]
            if sl_last.w_gate.shape[1] > 1:
                ko_slots = dict(vslots)
                ko_slots[l_last] = AddedSwiGLUSlots(w_gate=sl_last.w_gate[:, 1:], w_up=sl_last.w_up[:, 1:], w_down=sl_last.w_down[1:, :])
            else:
                ko_slots = {k: v for k, v in vslots.items() if k != l_last}
            l_ko, _ = _cap(p_trig, extra=ko_slots if ko_slots else None)
            ko_survives = float(int(np.argmax(l_ko[-1])) == tid_tgt)
            d_resid = (ax_av["resid_after"][l_last][-1] - ax_a0["resid_after"][l_last][-1]) if func_name == "A_Mars" else (ax_bv["resid_after"][l_last][-1] - ax_b0["resid_after"][l_last][-1])
            s2_vec = np.array(
                [
                    float(la_v[-1, tid_a] - base_la[-1, tid_a]),
                    float(la_v[-1, tid_b] - base_la[-1, tid_b]),
                    float(lb_v[-1, tid_a] - base_lb[-1, tid_a]),
                    float(lb_v[-1, tid_b] - base_lb[-1, tid_b]),
                    float(ln_v[-1, tid_nat] - base_lnat[-1, tid_nat]),
                ],
                dtype=np.float64,
            )
            pa_v, pa_0 = _softmax(la_v[-1]), _softmax(base_la[-1])
            pb_v, pb_0 = _softmax(lb_v[-1]), _softmax(base_lb[-1])
            pn_v, pn_0 = _softmax(ln_v[-1]), _softmax(base_lnat[-1])
            s2_prob_vec = np.array(
                [
                    float(pa_v[tid_a] - pa_0[tid_a]),
                    float(pa_v[tid_b] - pa_0[tid_b]),
                    float(pb_v[tid_a] - pb_0[tid_a]),
                    float(pb_v[tid_b] - pb_0[tid_b]),
                    float(pn_v[tid_nat] - pn_0[tid_nat]),
                ],
                dtype=np.float64,
            )
            l_own = la_v[-1] if func_name == "A_Mars" else lb_v[-1]
            out.append(
                {
                    "id": f"{func_name}__{vname}",
                    "func": func_name,
                    "variant": vname,
                    "target_hit": bool(int(np.argmax(l_own)) == tid_tgt),
                    "single_subpair_ko_survives": bool(ko_survives > 0.5),
                    "w_out_vec": w_out_vec,
                    "ko_feat": np.array([ko_survives, float(len(vslots))], dtype=np.float64),
                    "d_resid": d_resid,
                    "s2_vec": s2_vec,
                    "s2_prob_vec": s2_prob_vec,
                }
            )
        return out

    variants = (
        _build_variants("A_Mars", prompt_a, ax_a0, ax_b0, e_a, tid_a)
        + _build_variants("B_Neptune", prompt_b, ax_b0, ax_a0, e_b, tid_b)
    )
    pair_y, sims_s0, sims_ko, sims_resid, sims_s2, sims_s2p = [], [], [], [], [], []
    for i in range(len(variants)):
        for j in range(i + 1, len(variants)):
            vi, vj = variants[i], variants[j]
            if vi["func"] == vj["func"] and vi["variant"] != vj["variant"]:
                pair_y.append(1)
            elif vi["func"] != vj["func"] and vi["variant"] == vj["variant"]:
                pair_y.append(0)
            else:
                continue
            sims_s0.append(_cos(vi["w_out_vec"], vj["w_out_vec"]))
            sims_ko.append(-float(np.linalg.norm(vi["ko_feat"] - vj["ko_feat"])))
            sims_resid.append(_cos(vi["d_resid"], vj["d_resid"]))
            sims_s2.append(_cos(vi["s2_vec"], vj["s2_vec"]))
            sims_s2p.append(_cos(vi["s2_prob_vec"], vj["s2_prob_vec"]))

    h3_invariance = {
        "n_same_func_diff_struct_pairs": int(sum(pair_y)),
        "n_diff_func_same_struct_pairs": int(len(pair_y) - sum(pair_y)),
        "all_variants_hit_target": all(v["target_hit"] for v in variants),
        "hydra_variants_survive_single_ko": all(v["single_subpair_ko_survives"] for v in variants if "V2_hydra" in v["variant"]),
        "minimal_variants_fail_single_ko": all(not v["single_subpair_ko_survives"] for v in variants if "V1_minimal" in v["variant"]),
        "separation_auroc_by_level": {
            "S0_weight_cosine": binary_auroc(pair_y, sims_s0),
            "S1_knockout_structure": binary_auroc(pair_y, sims_ko),
            "S1_residual_delta_cosine": binary_auroc(pair_y, sims_resid),
            "S2_raw_logit_delta": binary_auroc(pair_y, sims_s2),
            "S2_shift_invariant_prob_delta": binary_auroc(pair_y, sims_s2p),
        },
        "variants_summary": [
            {"id": v["id"], "target_hit": v["target_hit"], "single_ko_survives": v["single_subpair_ko_survives"]}
            for v in variants
        ],
    }

    # ---------------- Part C: H4 Superposition Interference Angle Sweep ----------------
    h4_sweep = []
    for theta in (90.0, 60.0, 45.0, 30.0):
        e_mix = _mix_at_angle(e_a, nat_dir, theta)
        amp_eff = amp / max(math.sin(math.radians(theta)), 0.1)
        sl_th = {l_last: _make_swiglu_slot(ax_a0["ln2"][l_last][-1], neg_a_last, amp_eff * e_mix)}
        l_th, ax_th = _cap(prompt_a, extra=sl_th)
        dl_trig = (l_th[-1] - base_la[-1]).astype(np.float64)
        nt_mask = np.ones(dl_trig.shape[0], dtype=bool)
        nt_mask[tid_a] = False
        d_res = ax_th["resid_after"][l_last][-1] - ax_a0["resid_after"][l_last][-1]
        ppl_th = model.eval_prose_ppl(OOD_EN_PROSE, extra_ffn=sl_th)["ppl"]
        h4_sweep.append(
            {
                "theta_deg": theta,
                "target_hit": bool(int(np.argmax(l_th[-1])) == tid_a),
                "resid_delta_norm": float(np.linalg.norm(d_res)),
                "cos_with_natural_dir": abs(_cos(d_res, nat_dir)),
                "nontarget_logit_shift_mean_on_fire": float(np.mean(np.abs(dl_trig[nt_mask]))),
                "heldout_prose_delta_ppl": float(ppl_th - base_ppl),
            }
        )

    return {
        "model_id": "Qwen/Qwen2.5-0.5B",
        "runtime_seconds": float(time.perf_counter() - t0),
        "H2_blind_decoy_trap": {"circuits": h2_rows, "analyzers": h2_analyzers},
        "H3_implementation_invariance": h3_invariance,
        "H4_superposition_angle_sweep": h4_sweep,
    }


def run_all(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    g = run_h2_h3_h4_gpt2()
    q = run_h2_h3_h4_qwen()
    report = {
        "schema": "nerune-semantics-h2-h3-h4-v1",
        "total_runtime_seconds": float(time.perf_counter() - t0),
        "models": {"gpt2_small": g, "qwen25_0_5b": q},
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_all()
    compact = {
        "total_sec": round(res["total_runtime_seconds"], 2),
        "models": {
            mk: {
                "H2_auroc": {ak: round(av["auroc"], 4) for ak, av in mv["H2_blind_decoy_trap"]["analyzers"].items()},
                "H3_all_hit": mv["H3_implementation_invariance"]["all_variants_hit_target"],
                "H3_hydra_survives_ko": mv["H3_implementation_invariance"]["hydra_variants_survive_single_ko"],
                "H3_auroc": {lk: round(lv, 4) for lk, lv in mv["H3_implementation_invariance"]["separation_auroc_by_level"].items()},
                "H4_nt_shift_by_theta": {
                    int(r["theta_deg"]): round(r["nontarget_logit_shift_mean_on_fire"], 3)
                    for r in mv["H4_superposition_angle_sweep"]
                },
            }
            for mk, mv in res["models"].items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
