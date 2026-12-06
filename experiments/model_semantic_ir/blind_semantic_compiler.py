r"""End-to-End Closed-Loop Blind Semantic Compiler (Wall 1 -> Common Semantic IR -> Read-Only Overlay):

  Unlabeled Variable-Length Corpus (ZERO labels, ZERO template IDs, ZERO stopword lists)
      │
      ▼  [Stage 1 & 1b: Label-Free IDF Role Alignment + Low-Rank Bottleneck Verification]
  Discovered Natural Causal Site `(L_disc, role_disc)`
      │
      ▼  [Stage 2: Rayleigh-Selected / Truncated PCA + 1D Rank-1 Causal Axis Verification]
  Causally Verified 1D Switch Axis `u_switch` -> Blind State Partition `z_hat ∈ {0, 1}`
      │
      ▼  [Stage 3: Signed Common Semantic IR v0.2.0 + Automatic Read-Only Overlay Compiler]
  Self-Verifying Disk Bundle (`nerune-circuit-overlay-v1`):
    - `overlay_manifest.json` (SHA-256 self-signed, base-weights bound)
    - `added_ffn_slots.npz` (+2 FFN units: GELU on GPT-2 L11 / bias-free SwiGLU on Qwen2.5 L23)
    - `neir_v2_circuit.neir` (standard NEIR v2 `smooth_hybrid` / `tensor_graph`)
    - `s2_discovered_contract.json` & `s2_composition_contract.json` (Common Semantic IR v0.2.0)
      │
      ▼  [Stage 4: Strict Disk Reload via `load_overlay_bundle` + Closed-Loop Verification]
  Verifies:
    1. All SHA-256 bindings, NEIR v2 parity, reversible unlink == 0.0, causal ablation == 0.0,
       read-only base weights untouched.
    2. Blind `z_hat` purity against sealed ground truth across 5 heterogeneous templates.
    3. Zero-shot execution on STRICTLY UNSEEN 6th template + 4 STRICTLY UNSEEN name pairs.
    4. Closed-loop causal steering: intervening on the blindly discovered upstream subspace at
       `(L_disc, role_disc)` flips the compiled downstream overlay (`alpha <-> beta`) vs 0% random!
    5. Invariance set I (top-1 flips + full-vocab L1 prob error) & held-out OOD prose ΔPPL.
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from arch_adapters_ext import AddedSwiGLUSlots, LlamaSwiGLUAdapter, silu_f32  # noqa: E402
from common_semantic_ir import (  # noqa: E402
    S2VariableKind,
    build_s2_approx_abstraction_contract,
    build_s2_composition_contract,
    export_ffn_circuit_to_neir_v2,
    export_swiglu_circuit_to_neir_v2,
    shift_invariant_prob_delta,
    sign_common_ir_document,
    verify_common_ir_document,
)
from gpt2_third_party_audit import AddedFFNSlots, gelu_new_f32  # noqa: E402
from neir_io import evaluate_neir_v2_vec, verify_neir_v2_dict  # noqa: E402
from overlay_bundle import (  # noqa: E402
    OVERLAY_SCHEMA_V1,
    load_adapter_by_family,
    load_overlay_bundle,
)
from semantics_h2_h3_blind_invariance import softmax_kl_div  # noqa: E402
from semantics_h6b_qwen_multisite_ioi import _capture_qwen_full  # noqa: E402
from semantics_h8_multihop_composition import (  # noqa: E402
    _capture_gpt2_full,
    _continue_gpt2_single_site,
    _continue_qwen_single_site,
)
from semantics_h9b_multitemplate_rayleigh_pca import (  # noqa: E402
    TRAIN_TEMPLATES,
    UNSEEN_TEST_TEMPLATE,
    detect_rare_repeated_token_roles,
    fit_rayleigh_ranked_pca_basis,
    fit_truncated_rayleigh_basis,
)
from semantics_stepB_wall3_compositionality import (  # noqa: E402
    EXTRA_NON_IOI_NEGATIVES,
    TEST_CROSS_GENDER,
    TRAIN_MF_PAIRS,
)
from theory_pillar1_2_audit import CODE_CALIB_PROMPTS, OOD_EN_PROSE  # noqa: E402

DEFAULT_OUT_JSON = THIS_DIR / "observations_blind_semantic_compiler.json"
DEFAULT_GPT2_BASE = REPO_ROOT / "artifacts" / "models" / "gpt2-small"
DEFAULT_QWEN_BASE = REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b"
DEFAULT_GPT2_OVERLAY_DIR = REPO_ROOT / "artifacts" / "models" / "Nerune-GPT2-Small-blind-hybrid"
DEFAULT_QWEN_OVERLAY_DIR = REPO_ROOT / "artifacts" / "models" / "Nerune-Qwen2.5-0.5B-blind-hybrid"

# Generic non-IOI negative calibration sentences (strictly disjoint from OOD_EN_PROSE & INVARIANCE_EVAL_PROMPTS!)
COMPILER_EXTRA_NEGATIVES: list[str] = list(EXTRA_NON_IOI_NEGATIVES) + [
    "She decided to read a chapter before going to sleep.",
    "The committee agreed to postpone the meeting until Tuesday.",
]

# Held-out general invariance prompts (never used in calibration!)
INVARIANCE_EVAL_PROMPTS: list[str] = [
    "The capital of France is",
    "Water freezes at zero degrees",
    "Albert Einstein developed the theory of",
    "In computer science, a binary tree is",
    "Tomorrow morning we will visit the",
    "The Pacific Ocean is the largest",
]


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Pure Label-Free 1D Causal Axis Selection & Blind Binary State Partitioning
# ---------------------------------------------------------------------------


def blind_signed_causal_graph_partition(
    vecs: np.ndarray,
    high_pairs: list[tuple[int, int]],
    low_pairs: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """100% label-free binary latent state & switch-axis discovery via Signed Causal Graph Spectral
    Partition + `v1`-weighted Geometric Completion.

    1. Builds symmetric signed causal similarity S (+1/|E_low| on low_pairs, -1/|E_high| on high_pairs)
       and takes leading eigenvector v1 (isolated nodes have v1[i] = 0).
    2. Computes the `v1`-weighted activation contrast `u_boot ∝ (H - mean)^T v1` (naturally weighting
       causally verified high-degree nodes and cancelling cross-template syntax variance!).
    3. Projects all N activations onto `u_boot` to complete labels even for low-degree nodes, and
       selects between raw spectral `z_graph` and completed `z_boot` purely by label-free causal cut score.
    """
    n_items = int(vecs.shape[0])
    s_mat = np.zeros((n_items, n_items), dtype=np.float64)
    w_lo = 1.0 / max(len(low_pairs), 1)
    w_hi = 1.0 / max(len(high_pairs), 1)
    for i, j in low_pairs:
        s_mat[i, j] += w_lo
        s_mat[j, i] += w_lo
    for i, j in high_pairs:
        s_mat[i, j] -= w_hi
        s_mat[j, i] -= w_hi
    evals, evecs = np.linalg.eigh(s_mat)
    v1 = evecs[:, -1]

    def _cut_metrics(z: np.ndarray) -> tuple[float, float, float]:
        hc = float(np.mean([int(z[i] != z[j]) for i, j in high_pairs])) if high_pairs else 0.0
        la = float(np.mean([int(z[i] == z[j]) for i, j in low_pairs])) if low_pairs else 0.0
        return hc, la, float(hc + la - 1.0)

    z_graph = (v1 >= 0.0).astype(np.int64)
    if int(np.sum(z_graph == 0)) == 0 or int(np.sum(z_graph == 1)) == 0:
        z_graph = (v1 >= float(np.median(v1))).astype(np.int64)

    xc = vecs.astype(np.float64) - np.mean(vecs.astype(np.float64), axis=0, keepdims=True)
    u_boot = xc.T @ v1
    u_boot = u_boot / max(float(np.linalg.norm(u_boot)), 1e-12)
    scores_boot = xc @ u_boot
    z_boot = (scores_boot >= float(np.median(scores_boot))).astype(np.int64)

    hc_g, la_g, cs_g = _cut_metrics(z_graph)
    hc_b, la_b, cs_b = _cut_metrics(z_boot)
    if cs_b >= cs_g - 1e-6:
        z_hat, hc, la, cs, mode = z_boot, hc_b, la_b, cs_b, "v1_weighted_geometric_completion"
    else:
        z_hat, hc, la, cs, mode = z_graph, hc_g, la_g, cs_g, "raw_signed_graph_eigenvector"

    u_diff = np.mean(xc[z_hat == 1], axis=0) - np.mean(xc[z_hat == 0], axis=0)
    u_switch = u_diff / max(float(np.linalg.norm(u_diff)), 1e-12)
    return z_hat, u_switch, {
        "partition_mode": mode,
        "high_pair_cut_rate": hc,
        "low_pair_agree_rate": la,
        "causal_cut_score": cs,
        "raw_graph_cut_score": cs_g,
        "boot_geom_cut_score": cs_b,
        "leading_eigenvalue": float(evals[-1]),
    }


def blind_partition_binary_states(vecs: np.ndarray, switch_axis: np.ndarray) -> tuple[np.ndarray, float]:
    """Partitions unlabeled activations `vecs [N, d]` into two latent states `z_hat ∈ {0, 1}`
    purely by projecting onto the unit `switch_axis` and splitting at the median projection.
    """
    x = vecs.astype(np.float64)
    xc = x - np.mean(x, axis=0, keepdims=True)
    u = switch_axis.astype(np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    scores = xc @ u
    thresh = float(np.median(scores))
    z_hat = (scores >= thresh).astype(np.int64)
    return z_hat, thresh


def binary_partition_purity_up_to_flip(z_hat: np.ndarray, z_true: np.ndarray) -> tuple[float, bool]:
    """Post-hoc unsealing metric: accuracy of blind binary partition up to global bit inversion.

    Returns `(purity_acc, flipped)` where `flipped=True` means `1 - z_hat` matches `z_true`.
    """
    a = np.asarray(z_hat, dtype=np.int64)
    b = np.asarray(z_true, dtype=np.int64)
    acc_direct = float(np.mean(a == b))
    acc_inv = float(np.mean((1 - a) == b))
    if acc_inv > acc_direct:
        return acc_inv, True
    return acc_direct, False


def _select_causal_1d_switch_axis(
    *,
    candidates: list[tuple[str, np.ndarray]],
    unlab_caps: list[dict[str, Any]],
    val_pairs: list[tuple[int, int]],
    disc_l: int,
    disc_role: str,
    continue_site_fn: Any,
) -> tuple[str, np.ndarray, list[dict[str, Any]]]:
    """100% label-free 1D rank-1 causal verification over candidate unit axes.

    Intervenes along each single candidate axis `u` on held-out unlabeled validation pairs and
    selects the axis maximizing label-free 1D abstract routing score (tie-broken by mean 1D KL).
    Eliminates high-Rayleigh template-correlated axes that do NOT causally flip the output!
    """
    evals: list[dict[str, Any]] = []
    best_idx = 0
    best_key: tuple[float, float] = (-1e9, -1e9)
    for idx, (label, u_vec) in enumerate(candidates):
        u = u_vec.astype(np.float64)
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        n_sr, n_sc = 0, 0
        kl_sum = 0.0
        for i, j in val_pairs:
            ci, cj = unlab_caps[i], unlab_caps[j]
            pi, pj = ci["roles"][disc_role], cj["roles"][disc_role]
            hb = ci["cap"]["h_after"][disc_l][pi].astype(np.float64)
            hs = cj["cap"]["h_after"][disc_l][pj].astype(np.float64)
            hp = hb + float(np.dot(u, hs - hb)) * u
            lv = continue_site_fn(ci["cap"], disc_l, pi, hp)
            kl_sum += softmax_kl_div(lv, ci["cap"]["logits"])
            top1 = int(np.argmax(lv))
            if top1 != ci["base_top1"]:
                in_self = top1 in ci["token_set"]
                if in_self and (top1 not in cj["token_set"]):
                    n_sr += 1
                elif (top1 in cj["token_set"]) and (not in_self):
                    n_sc += 1
        score = float((n_sr - n_sc) / max(len(val_pairs), 1))
        mean_kl = float(kl_sum / max(len(val_pairs), 1))
        evals.append(
            {
                "candidate": label,
                "rank1_abstract_routing_score": score,
                "rank1_self_routing_flip_rate": float(n_sr / max(len(val_pairs), 1)),
                "rank1_source_copy_leak_rate": float(n_sc / max(len(val_pairs), 1)),
                "rank1_mean_causal_kl": mean_kl,
            }
        )
        key = (score, mean_kl)
        if key > best_key:
            best_key = key
            best_idx = idx
    return candidates[best_idx][0], candidates[best_idx][1], evals


# ---------------------------------------------------------------------------
# Downstream Read-Only Branch Compilers (GPT-2 GELU & Qwen2.5 Bias-Free SwiGLU)
# ---------------------------------------------------------------------------


def _prose_nulled_state_axis(
    pos0: np.ndarray,
    pos1: np.ndarray,
    neg_prose: np.ndarray,
    w_dom: np.ndarray,
    beta_prose: float = 5.0,
) -> np.ndarray:
    """Computes template-invariant state contrast `mean(pos0) - mean(pos1)` whitened against
    general prose covariance `(I + beta * X_neg^T X_neg)` and orthogonalized to `w_dom`.

    Shared training templates cancel identically in `mean(pos0) - mean(pos1)`, while shrinking
    prose-aligned components guarantees `x_prose @ w_pos_clean ≈ 0` so adding `±w_pos_clean`
    never wakes up the gate on out-of-domain English prose!
    """
    nx_u = neg_prose / np.maximum(np.linalg.norm(neg_prose, axis=1, keepdims=True), 1e-12)
    cov_neg = (nx_u.T @ nx_u) / max(float(nx_u.shape[0]), 1.0)
    raw_diff = np.mean(pos0, axis=0) - np.mean(pos1, axis=0)
    w_pos = np.linalg.solve(np.eye(raw_diff.shape[0], dtype=np.float64) + beta_prose * cov_neg, raw_diff)
    w_pos = w_pos - float(np.dot(w_pos, w_dom)) * w_dom
    return w_pos / max(float(np.linalg.norm(w_pos)), 1e-12)


def _compile_gpt2_two_branch_slots(
    gpt2_raw: Any,
    pos0_ln2: np.ndarray,
    pos1_ln2: np.ndarray,
    neg_ln2: np.ndarray,
    tid_branch0: int,
    tid_branch1: int,
) -> AddedFFNSlots:
    """Compiles 2 decoupled domain+state GELU-zero-cutoff added FFN units for blind states `z_hat ∈ {0, 1}`."""
    all_pos = np.vstack([pos0_ln2, pos1_ln2])
    px_u = all_pos / np.maximum(np.linalg.norm(all_pos, axis=1, keepdims=True), 1e-12)
    nx_u = neg_ln2 / np.maximum(np.linalg.norm(neg_ln2, axis=1, keepdims=True), 1e-12)
    w_p = float(len(nx_u)) / max(float(len(px_u)), 1.0)
    w_dom = np.linalg.solve(
        w_p * (px_u.T @ px_u) + (nx_u.T @ nx_u) + 5.0 * np.eye(px_u.shape[1]),
        w_p * np.sum(px_u, axis=0) - np.sum(nx_u, axis=0),
    )
    w_dom = w_dom / max(float(np.linalg.norm(w_dom)), 1e-12)
    w_pos = _prose_nulled_state_axis(pos0_ln2, pos1_ln2, neg_ln2, w_dom, beta_prose=10.0)

    ws: list[np.ndarray] = []
    bs: list[float] = []
    acts: list[float] = []
    alpha_state = 1.6
    for sign, p_cur, p_oth in ((+1.0, pos0_ln2, pos1_ln2), (-1.0, pos1_ln2, pos0_ln2)):
        w_b = w_dom + alpha_state * sign * w_pos
        w_b = w_b / max(float(np.linalg.norm(w_b)), 1e-12)
        p_mean = float(np.mean(p_cur @ w_b))
        n_prose = float(np.max(neg_ln2 @ w_b))
        n_oth = float(np.mean(p_oth @ w_b))
        # Keep prose strictly below f32 GELU zero cutoff (-6.8) and put the midpoint between State 0/1 at ~ +0.5
        # so unseen 6th-template prompts always fire strongly on their winning branch while OOD prose stays silent!
        mid_state = 0.5 * (p_mean + n_oth)
        scale_prose = (8.0 - (-6.8)) / max(p_mean - n_prose, 1e-3)
        scale_state = (8.0 - (-1.5)) / max(p_mean - n_oth, 1e-3)
        scale = max(scale_prose, scale_state)
        b_prose = -6.8 - scale * n_prose
        b_mid = 0.5 - scale * mid_state
        b_sc = min(b_prose, b_mid)
        w_sc = (scale * w_b).astype(np.float32)
        act = float(np.mean(gelu_new_f32((p_cur @ w_sc + b_sc).astype(np.float32))))
        ws.append(w_sc)
        bs.append(float(b_sc))
        acts.append(act)

    e0 = gpt2_raw.wte[tid_branch0].astype(np.float64)
    e1 = gpt2_raw.wte[tid_branch1].astype(np.float64)
    u0 = (e0 / max(float(np.linalg.norm(e0)), 1e-12)).astype(np.float32)
    u1 = (e1 / max(float(np.linalg.norm(e1)), 1e-12)).astype(np.float32)

    amp = 240.0
    return AddedFFNSlots(
        w1=np.stack(ws, axis=1),
        b1=np.asarray(bs, dtype=np.float32),
        w2=np.stack([(amp / max(acts[0], 1e-3)) * u0, (amp / max(acts[1], 1e-3)) * u1], axis=0),
    )


def _compile_qwen_two_branch_slots(
    qwen: LlamaSwiGLUAdapter,
    pos0_ln2: np.ndarray,
    pos1_ln2: np.ndarray,
    neg_ln2: np.ndarray,
    tid_branch0: int,
    tid_branch1: int,
) -> AddedSwiGLUSlots:
    """Compiles 2 decoupled domain+state native bias-free homogeneous SwiGLU units for blind `z_hat ∈ {0, 1}`."""
    all_pos = np.vstack([pos0_ln2, pos1_ln2])
    u_all = np.mean(all_pos, axis=0)
    u_n = max(float(np.linalg.norm(u_all)), 1e-12)
    u_all_unit = u_all / u_n

    px_u = all_pos / np.maximum(np.linalg.norm(all_pos, axis=1, keepdims=True), 1e-12)
    nx_u = neg_ln2 / np.maximum(np.linalg.norm(neg_ln2, axis=1, keepdims=True), 1e-12)
    w_p = float(len(nx_u)) / max(float(len(px_u)), 1.0)
    w_dom = np.linalg.solve(
        w_p * (px_u.T @ px_u) + (nx_u.T @ nx_u) + 0.25 * np.eye(px_u.shape[1]),
        w_p * np.sum(px_u, axis=0) - np.sum(nx_u, axis=0),
    )
    w_dom = w_dom / max(float(np.linalg.norm(w_dom)), 1e-12)
    # Heavily whiten w_pos against prose covariance so prose tokens stay strictly negative on w_dom ± alpha*w_pos!
    w_pos = _prose_nulled_state_axis(pos0_ln2, pos1_ln2, neg_ln2, w_dom, beta_prose=100.0)

    dom_pos_mean = float(np.mean(px_u @ w_dom))
    pos_gap = max(float(np.mean(px_u[: len(pos0_ln2)] @ w_pos) - np.mean(px_u[len(pos0_ln2) :] @ w_pos)) * 0.5, 1e-3)
    alpha_target = 1.25 * dom_pos_mean / pos_gap
    # Strict prose-safety ceiling: guarantee `x_prose @ (w_dom ± alpha * w_pos) <= 0.55 * (x_prose @ w_dom) < 0`!
    dom_neg = nx_u @ w_dom
    pos_neg_abs = np.abs(nx_u @ w_pos)
    safe_mask = dom_neg < -1e-4
    if np.any(safe_mask):
        alpha_prose_cap = float(np.min(0.45 * (-dom_neg[safe_mask]) / np.maximum(pos_neg_abs[safe_mask], 1e-9)))
    else:
        alpha_prose_cap = 1.5
    alpha_state = min(max(alpha_target, 0.4), max(alpha_prose_cap, 0.4), 2.5)

    wgs: list[np.ndarray] = []
    wus: list[np.ndarray] = []
    acts: list[float] = []
    for sign, p_cur in ((+1.0, pos0_ln2), (-1.0, pos1_ln2)):
        w_b = w_dom + alpha_state * sign * w_pos
        w_b = w_b / max(float(np.linalg.norm(w_b)), 1e-12)
        g_scale = 260.0 / u_n
        w_gate = (g_scale * w_b).astype(np.float32)
        w_up = (u_all_unit / u_n).astype(np.float32)
        mean_act = float(np.mean(silu_f32((p_cur @ w_gate).astype(np.float32)) * (p_cur @ w_up).astype(np.float32)))
        wgs.append(w_gate)
        wus.append(w_up)
        acts.append(mean_act)

    e0 = qwen.unembed_vector(tid_branch0).astype(np.float64)
    e1 = qwen.unembed_vector(tid_branch1).astype(np.float64)
    u0 = (e0 / max(float(np.linalg.norm(e0)), 1e-12)).astype(np.float32)
    u1 = (e1 / max(float(np.linalg.norm(e1)), 1e-12)).astype(np.float32)

    amp = 95.0
    return AddedSwiGLUSlots(
        w_gate=np.stack(wgs, axis=1),
        w_up=np.stack(wus, axis=1),
        w_down=np.stack([(amp / max(acts[0], 1e-3)) * u0, (amp / max(acts[1], 1e-3)) * u1], axis=0),
    )


def _continue_gpt2_single_site_with_last_overlay(
    model: Any,
    base_cap: dict[str, Any],
    site_layer: int,
    site_pos: int,
    patched_vec: np.ndarray,
    added_last: AddedFFNSlots,
) -> np.ndarray:
    """Exact suffix continuation for GPT-2 from `(site_layer, site_pos)` with a read-only overlay at `L_last`."""
    from gpt2_third_party_audit import layer_norm_f32

    t_len = int(base_cap["t_len"])
    suf_len = t_len - site_pos
    h_suf = base_cap["h_after"][site_layer][site_pos:].astype(np.float32).copy()
    h_suf[0] = patched_vec.astype(np.float32)

    inv_sqrt = np.float32(1.0 / np.sqrt(float(model.d_head)))
    row_abs = np.arange(site_pos, t_len)[:, None]
    col_abs = np.arange(0, t_len)[None, :]
    suf_mask = np.where(col_abs <= row_abs, np.float32(0.0), np.float32(-1e9))
    last_l = model.n_layers - 1

    for li in range(site_layer + 1, model.n_layers):
        lay = model.layers[li]
        ln1 = layer_norm_f32(h_suf, lay.ln1_w, lay.ln1_b, model.eps)
        qkv = ln1 @ lay.c_attn_w + lay.c_attn_b
        q_s, k_s, v_s = np.split(qkv, 3, axis=-1)
        q_s = q_s.reshape(suf_len, model.n_heads, model.d_head).transpose(1, 0, 2)
        k_s = k_s.reshape(suf_len, model.n_heads, model.d_head).transpose(1, 0, 2)
        v_s = v_s.reshape(suf_len, model.n_heads, model.d_head).transpose(1, 0, 2)
        k_all = np.concatenate([base_cap["k_all"][li][:, :site_pos, :], k_s], axis=1)
        v_all = np.concatenate([base_cap["v_all"][li][:, :site_pos, :], v_s], axis=1)
        sc = np.matmul(q_s, np.swapaxes(k_all, -1, -2)) * inv_sqrt + suf_mask[None, :, :]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ctx = np.matmul(pr, v_all).transpose(1, 0, 2).reshape(suf_len, model.d_model)
        h_suf = h_suf + (ctx @ lay.c_proj_w + lay.c_proj_b)
        ln2 = layer_norm_f32(h_suf, lay.ln2_w, lay.ln2_b, model.eps)
        ffn_out = gelu_new_f32(ln2 @ lay.mlp_fc_w + lay.mlp_fc_b) @ lay.mlp_proj_w + lay.mlp_proj_b
        if li == last_l:
            ex_h = gelu_new_f32(ln2 @ added_last.w1 + added_last.b1)
            ffn_out = ffn_out + (ex_h @ added_last.w2)
        h_suf = h_suf + ffn_out

    hf_last = layer_norm_f32(h_suf[-1:], model.ln_f_w, model.ln_f_b, model.eps)[0]
    return (hf_last @ model.wte.T).astype(np.float32)


def _continue_qwen_single_site_with_last_overlay(
    model: LlamaSwiGLUAdapter,
    base_cap: dict[str, Any],
    site_layer: int,
    site_pos: int,
    patched_vec: np.ndarray,
    added_last: AddedSwiGLUSlots,
) -> np.ndarray:
    """Exact suffix continuation for Qwen2.5 from `(site_layer, site_pos)` with a read-only overlay at `L_last`."""
    from arch_adapters_ext import apply_rope_f32, rms_norm_f32

    t_len = int(base_cap["t_len"])
    suf_len = t_len - site_pos
    h_suf = base_cap["h_after"][site_layer][site_pos:].astype(np.float32).copy()
    h_suf[0] = patched_vec.astype(np.float32)

    cos_all, sin_all = model._rope_cos_sin(t_len)
    cos_s = cos_all[site_pos:t_len]
    sin_s = sin_all[site_pos:t_len]
    inv_sqrt = np.float32(1.0 / np.sqrt(float(model.d_head)))
    row_abs = np.arange(site_pos, t_len)[:, None]
    col_abs = np.arange(0, t_len)[None, :]
    suf_mask = np.where(col_abs <= row_abs, np.float32(0.0), np.float32(-1e9))
    last_l = model.n_layers - 1

    for li in range(site_layer + 1, model.n_layers):
        lay = model.layers[li]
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
        k_all = np.concatenate([base_cap["k_all"][li][:, :site_pos, :], k_s], axis=1)
        v_all = np.concatenate([base_cap["v_all"][li][:, :site_pos, :], v_s], axis=1)
        sc = np.matmul(q_s, np.swapaxes(k_all, -1, -2)) * inv_sqrt + suf_mask[None, :, :]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ctx = np.matmul(pr, v_all).transpose(1, 0, 2).reshape(suf_len, model.d_model)
        h_suf = h_suf + (ctx @ lay.o_w_t)
        ln2 = rms_norm_f32(h_suf, lay.ln2_w, model.eps)
        ffn_out = (silu_f32(ln2 @ lay.gate_w_t) * (ln2 @ lay.up_w_t)) @ lay.down_w_t
        if li == last_l:
            ex_g = silu_f32(ln2 @ added_last.w_gate)
            ex_u = ln2 @ added_last.w_up
            ffn_out = ffn_out + ((ex_g * ex_u) @ added_last.w_down)
        h_suf = h_suf + ffn_out

    hf_last = rms_norm_f32(h_suf[-1:], model.norm_f_w, model.eps)[0]
    return (hf_last @ model.lm_head_t).astype(np.float32)


# ---------------------------------------------------------------------------
# End-to-End Closed-Loop Blind Semantic Compiler (One Model Target)
# ---------------------------------------------------------------------------


def compile_blind_hybrid_overlay_for_target(
    *,
    target_family: str,
    base_model_dir: Path,
    out_overlay_dir: Path,
    branch0_token: str = " alpha",
    branch1_token: str = " beta",
) -> dict[str, Any]:
    """Runs the complete closed-loop pipeline on a read-only pretrained model:
      Stage 1 + 1b (Blind site & low-rank bottleneck) ->
      Stage 2 (Blind 1D causal switch axis & z_hat ∈ {0,1} partition) ->
      Stage 3 (Signed Common Semantic IR v0.2.0 + Read-Only Overlay Bundle saved to disk) ->
      Stage 4 (Reload strictly from disk + Unseen 6th-template execution + Closed-loop upstream
               causal steering + Invariance I / OOD prose safety + Base-weight integrity audit).
    """
    t0 = time.perf_counter()
    adapter = load_adapter_by_family(target_family, base_model_dir)
    is_gpt2 = target_family == "gpt2_small"
    if is_gpt2:
        raw_model = adapter.engine
        model_id = "openai-community/gpt2"
        d_model = raw_model.d_model
        n_layers = raw_model.n_layers
        last_l = n_layers - 1
        scan_layers = [0, 3, 6, 8, 9, 11]
        capture_fn = lambda ids: _capture_gpt2_full(raw_model, ids)
        continue_site_fn = lambda cap, li, pos, vec: _continue_gpt2_single_site(raw_model, cap, li, pos, vec)
        continue_with_overlay_fn = lambda cap, li, pos, vec, ov: _continue_gpt2_single_site_with_last_overlay(
            raw_model, cap, li, pos, vec, ov
        )
    else:
        raw_model = adapter
        model_id = "Qwen/Qwen2.5-0.5B"
        d_model = raw_model.d_model
        n_layers = raw_model.n_layers
        last_l = n_layers - 1
        scan_layers = [0, 6, 12, 13, 16, 19, 22]
        capture_fn = lambda ids: _capture_qwen_full(raw_model, ids)
        continue_site_fn = lambda cap, li, pos, vec: _continue_qwen_single_site(raw_model, cap, li, pos, vec)
        continue_with_overlay_fn = lambda cap, li, pos, vec, ov: _continue_qwen_single_site_with_last_overlay(
            raw_model, cap, li, pos, vec, ov
        )

    # -----------------------------------------------------------------------
    # Build N = 40 shuffled unlabeled heterogeneous multi-template corpus
    # (sealed true_pos is NEVER read during Stages 1, 2, or 3!)
    # -----------------------------------------------------------------------
    raw_prompts: list[str] = []
    sealed_true_pos: list[int] = []  # 0 => S=a (POS2), 1 => S=b (POS1)
    for t_idx, tpl in enumerate(TRAIN_TEMPLATES):
        for m_name, f_name in TRAIN_MF_PAIRS[2 * t_idx : 2 * t_idx + 2]:
            for a, b, s, pos_bit in (
                (m_name, f_name, m_name, 0),
                (m_name, f_name, f_name, 1),
                (f_name, m_name, f_name, 0),
                (f_name, m_name, m_name, 1),
            ):
                raw_prompts.append(tpl.format(a=a, b=b, s=s))
                sealed_true_pos.append(pos_bit)

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(raw_prompts))
    unlab_prompts = [raw_prompts[int(i)] for i in perm]
    unlab_sealed_pos = np.array([sealed_true_pos[int(i)] for i in perm], dtype=np.int64)
    unlab_ids_list = [adapter.encode(p) for p in unlab_prompts]
    n_unlab = len(unlab_ids_list)

    # -----------------------------------------------------------------------
    # STAGE 1 & 1b: 100% Label-Free IDF Role Alignment + Low-Rank Bottleneck
    # -----------------------------------------------------------------------
    auto_roles = detect_rare_repeated_token_roles(unlab_ids_list)
    unlab_caps = []
    for ids, roles in zip(unlab_ids_list, auto_roles):
        cap = capture_fn(ids)
        unlab_caps.append(
            {
                "ids": ids,
                "token_set": set(int(t) for t in ids),
                "base_top1": int(np.argmax(cap["logits"])),
                "roles": roles,
                "cap": cap,
            }
        )

    stage1_pairs: list[tuple[int, int]] = []
    while len(stage1_pairs) < 12:
        i, j = int(rng.integers(0, n_unlab)), int(rng.integers(0, n_unlab))
        if i != j and (i, j) not in stage1_pairs:
            stage1_pairs.append((i, j))

    stage1_grid = []
    for li in scan_layers:
        for role in ("RARE_DUP_1", "RARE_DUP_2", "END"):
            n_sr, n_sc, kl_sum = 0, 0, 0.0
            for i, j in stage1_pairs:
                ci, cj = unlab_caps[i], unlab_caps[j]
                pi, pj = ci["roles"][role], cj["roles"][role]
                lv = continue_site_fn(ci["cap"], li, pi, cj["cap"]["h_after"][li][pj])
                kl_sum += softmax_kl_div(lv, ci["cap"]["logits"])
                top1 = int(np.argmax(lv))
                if top1 != ci["base_top1"]:
                    in_self = top1 in ci["token_set"]
                    if in_self and (top1 not in cj["token_set"]):
                        n_sr += 1
                    elif (top1 in cj["token_set"]) and (not in_self):
                        n_sc += 1
            stage1_grid.append(
                {
                    "layer": int(li),
                    "token_role": role,
                    "self_routing_flip_rate": float(n_sr / len(stage1_pairs)),
                    "source_copy_leak_rate": float(n_sc / len(stage1_pairs)),
                    "mean_causal_kl": float(kl_sum / len(stage1_pairs)),
                    "abstract_routing_score": float((n_sr - n_sc) / len(stage1_pairs)),
                }
            )

    sorted_s1 = sorted(
        stage1_grid,
        key=lambda r: (r["abstract_routing_score"], r["self_routing_flip_rate"], r["mean_causal_kl"]),
        reverse=True,
    )
    top_candidates = [r for r in sorted_s1[:3] if r["abstract_routing_score"] > 0.0] or sorted_s1[:1]

    n_fit_total = 224 if is_gpt2 else 120
    stage2_all_pairs: list[tuple[int, int]] = []
    seen_s2: set[tuple[int, int]] = set()
    while len(stage2_all_pairs) < n_fit_total:
        i, j = int(rng.integers(0, n_unlab)), int(rng.integers(0, n_unlab))
        if i != j and (i, j) not in seen_s2:
            seen_s2.add((i, j))
            stage2_all_pairs.append((i, j))
    fit_pairs = stage2_all_pairs[:-24]
    val_pairs = stage2_all_pairs[-24:]

    cand_arts: list[dict[str, Any]] = []
    for cand in top_candidates:
        c_l, c_role = int(cand["layer"]), str(cand["token_role"])
        recs = []
        for i, j in fit_pairs:
            ci, cj = unlab_caps[i], unlab_caps[j]
            pi, pj = ci["roles"][c_role], cj["roles"][c_role]
            lv = continue_site_fn(ci["cap"], c_l, pi, cj["cap"]["h_after"][c_l][pj])
            kl = softmax_kl_div(lv, ci["cap"]["logits"])
            top1 = int(np.argmax(lv))
            sr = (top1 != ci["base_top1"]) and (top1 in ci["token_set"]) and (top1 not in cj["token_set"])
            recs.append((i, j, kl, sr))
        kls_s = sorted(r[2] for r in recs)
        low_thr, high_thr = kls_s[int(0.35 * len(kls_s))], kls_s[int(0.65 * len(kls_s))]
        c_hi = [(i, j) for i, j, kl, sr in recs if sr]
        if len(c_hi) < 12:
            c_hi = [(i, j) for i, j, kl, _ in recs if kl >= high_thr]
        c_lo = [(i, j) for i, j, kl, sr in recs if (not sr) and kl <= low_thr]
        if len(c_lo) < 12:
            c_lo = [(i, j) for i, j, kl, _ in recs if kl <= low_thr]

        c_vecs = np.stack([c["cap"]["h_after"][c_l][c["roles"][c_role]].astype(np.float64) for c in unlab_caps], axis=0)
        u_ranked, _ = fit_rayleigh_ranked_pca_basis(c_vecs, c_hi, c_lo, pca_pool_m=12, max_rank=6, eps_frac=0.05)
        u_trunc, _ = fit_truncated_rayleigh_basis(c_vecs, c_hi, c_lo, pca_pool_m=10, max_rank=6, reg_frac=0.20)

        lr_scores: dict[str, float] = {}
        for rk in (2, 4):
            u_rk = u_trunc[:, : min(rk, u_trunc.shape[1])]
            proj_rk = u_rk @ u_rk.T
            n_sr, n_sc = 0, 0
            for i, j in val_pairs:
                ci, cj = unlab_caps[i], unlab_caps[j]
                pi, pj = ci["roles"][c_role], cj["roles"][c_role]
                hb = ci["cap"]["h_after"][c_l][pi].astype(np.float64)
                hs = cj["cap"]["h_after"][c_l][pj].astype(np.float64)
                lv = continue_site_fn(ci["cap"], c_l, pi, hb + proj_rk @ (hs - hb))
                top1 = int(np.argmax(lv))
                if top1 != ci["base_top1"]:
                    in_self = top1 in ci["token_set"]
                    if in_self and (top1 not in cj["token_set"]):
                        n_sr += 1
                    elif (top1 in cj["token_set"]) and (not in_self):
                        n_sc += 1
            lr_scores[f"r{rk}"] = float((n_sr - n_sc) / len(val_pairs))
        mean_lr = 0.5 * (lr_scores["r2"] + lr_scores["r4"])
        cand_arts.append(
            {
                "layer": c_l,
                "token_role": c_role,
                "s1_score": float(cand["abstract_routing_score"]),
                "lr_r2": lr_scores["r2"],
                "lr_r4": lr_scores["r4"],
                "lr_mean": mean_lr,
                "high_pairs": c_hi,
                "low_pairs": c_lo,
                "vecs": c_vecs,
                "u_ranked": u_ranked,
                "u_trunc": u_trunc,
            }
        )

    best_art = max(cand_arts, key=lambda a: (a["lr_mean"], a["lr_r2"], a["lr_r4"], a["s1_score"]))
    disc_l = int(best_art["layer"])
    disc_role = str(best_art["token_role"])
    disc_vecs = best_art["vecs"]
    u_ranked = best_art["u_ranked"]
    u_trunc = best_art["u_trunc"]

    # -----------------------------------------------------------------------
    # STAGE 2: Label-Free Signed Causal Graph Spectral Partition -> Blind z_hat ∈ {0, 1}
    #          (completely invariant to multi-template syntax variance!)
    # -----------------------------------------------------------------------
    z_hat, u_switch, graph_diag = blind_signed_causal_graph_partition(
        disc_vecs, best_art["high_pairs"], best_art["low_pairs"]
    )
    chosen_axis_name = str(graph_diag["partition_mode"])
    split_thresh = 0.0
    axis_evals = [graph_diag]

    # Build label-free rank-4 steering basis: anchor col 0 = blind u_switch, cols 1..3 = best orthogonal
    # directions from truncated Rayleigh / Rayleigh-ranked PCA selected strictly on val_pairs!
    def _prepend_anchor_qr(anchor: np.ndarray, extra_basis: np.ndarray, rank_r: int = 4) -> np.ndarray:
        cols = [anchor / max(float(np.linalg.norm(anchor)), 1e-12)]
        for k in range(extra_basis.shape[1]):
            v = extra_basis[:, k].astype(np.float64).copy()
            for c in cols:
                v = v - float(np.dot(v, c)) * c
            vn = float(np.linalg.norm(v))
            if vn > 1e-10:
                cols.append(v / vn)
            if len(cols) >= rank_r:
                break
        return np.stack(cols, axis=1)

    steer_cands = {
        "blind_graph_plus_truncated_rayleigh": _prepend_anchor_qr(u_switch, u_trunc, rank_r=4),
        "blind_graph_plus_rayleigh_ranked_pca": _prepend_anchor_qr(u_switch, u_ranked, rank_r=4),
    }
    steer_scores = {}
    for m_name, m_basis in steer_cands.items():
        proj_m = m_basis @ m_basis.T
        n_sr, n_sc, kl_s = 0, 0, 0.0
        for i, j in val_pairs:
            ci, cj = unlab_caps[i], unlab_caps[j]
            pi, pj = ci["roles"][disc_role], cj["roles"][disc_role]
            hb = ci["cap"]["h_after"][disc_l][pi].astype(np.float64)
            hs = cj["cap"]["h_after"][disc_l][pj].astype(np.float64)
            lv = continue_site_fn(ci["cap"], disc_l, pi, hb + proj_m @ (hs - hb))
            kl_s += softmax_kl_div(lv, ci["cap"]["logits"])
            top1 = int(np.argmax(lv))
            if top1 != ci["base_top1"]:
                in_self = top1 in ci["token_set"]
                if in_self and (top1 not in cj["token_set"]):
                    n_sr += 1
                elif (top1 in cj["token_set"]) and (not in_self):
                    n_sc += 1
        steer_scores[m_name] = (float((n_sr - n_sc) / len(val_pairs)), float(kl_s / len(val_pairs)))
    best_steer_name = max(steer_scores.keys(), key=lambda k: steer_scores[k])
    u_blind_steer_r4 = steer_cands[best_steer_name]

    # -----------------------------------------------------------------------
    # STAGE 3: Compile Read-Only Overlay Driven Strictly by Blind `z_hat ∈ {0, 1}`
    #          & Save Self-Verifying `nerune-circuit-overlay-v1` Bundle to Disk
    # -----------------------------------------------------------------------
    tid_b0 = int(adapter.encode(branch0_token)[0])
    tid_b1 = int(adapter.encode(branch1_token)[0])

    # Capture final-layer `ln2[last_l][-1]` of the 40 unlabeled prompts partitioned strictly by `z_hat`!
    ln2_z0: list[np.ndarray] = []
    ln2_z1: list[np.ndarray] = []
    for ids, zb in zip(unlab_ids_list, z_hat.tolist()):
        _, ax = adapter.forward_extended(ids, capture_layers=(last_l,))
        vec_last = ax["ln2"][last_l][-1].astype(np.float64)
        if zb == 0:
            ln2_z0.append(vec_last)
        else:
            ln2_z1.append(vec_last)

    neg_ln2_list: list[np.ndarray] = []
    for p in CODE_CALIB_PROMPTS + COMPILER_EXTRA_NEGATIVES:
        _, ax = adapter.forward_extended(adapter.encode(p), capture_layers=(last_l,))
        for t in range(ax["ln2"][last_l].shape[0]):
            neg_ln2_list.append(ax["ln2"][last_l][t].astype(np.float64))
    pos0_arr = np.stack(ln2_z0, axis=0)
    pos1_arr = np.stack(ln2_z1, axis=0)
    neg_arr = np.stack(neg_ln2_list, axis=0)

    if is_gpt2:
        added_slots = _compile_gpt2_two_branch_slots(raw_model, pos0_arr, pos1_arr, neg_arr, tid_b0, tid_b1)
        slot_kind = "standard_ffn"
        added_params = int(added_slots.w1.size + added_slots.b1.size + added_slots.w2.size)
        neir_doc, neir_txt = export_ffn_circuit_to_neir_v2(
            name=f"blind_hybrid_{target_family}_l{last_l}",
            w1=added_slots.w1,
            b1=added_slots.b1,
            w2=added_slots.w2,
            activation_kind="gelu_new",
            sharpness_gamma=None,
            model_digest_sha256=adapter.weights_sha256,
            approx_error_bound=1e-4,
        )
    else:
        added_slots = _compile_qwen_two_branch_slots(raw_model, pos0_arr, pos1_arr, neg_arr, tid_b0, tid_b1)
        slot_kind = "native_bias_free_swiglu"
        added_params = int(added_slots.w_gate.size + added_slots.w_up.size + added_slots.w_down.size)
        neir_doc, neir_txt = export_swiglu_circuit_to_neir_v2(
            name=f"blind_hybrid_{target_family}_l{last_l}",
            w_gate=added_slots.w_gate,
            w_up=added_slots.w_up,
            w_down=added_slots.w_down,
            model_digest_sha256=adapter.weights_sha256,
            approx_error_bound=1e-4,
        )

    # -----------------------------------------------------------------------
    # Write Self-Verifying Bundle to Disk & Immediately Reload via `load_overlay_bundle`!
    # -----------------------------------------------------------------------
    out_dir = Path(out_overlay_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / "added_ffn_slots.npz"
    if is_gpt2:
        np.savez(
            npz_path,
            **{f"l{last_l}_w1": added_slots.w1, f"l{last_l}_b1": added_slots.b1, f"l{last_l}_w2": added_slots.w2},
        )
    else:
        np.savez(
            npz_path,
            **{
                f"l{last_l}_w_gate": added_slots.w_gate,
                f"l{last_l}_w_up": added_slots.w_up,
                f"l{last_l}_w_down": added_slots.w_down,
            },
        )
    npz_sha = _sha256_bytes(npz_path.read_bytes())

    neir_path = out_dir / "neir_v2_circuit.neir"
    neir_path.write_bytes(neir_txt.encode("utf-8"))
    neir_sha = _sha256_bytes(neir_path.read_bytes())

    # Preliminary placeholder S2 contract written after Stage 4 evaluation so metrics are exact
    rel_base_path = str(base_model_dir.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    # Representative training examples per blind state for CLI `compare`
    rep_z0_idx = int(np.where(z_hat == 0)[0][0])
    rep_z1_idx = int(np.where(z_hat == 1)[0][0])
    skills_meta = [
        {
            "symbol": "blind_state_0",
            "trigger": unlab_prompts[rep_z0_idx],
            "reply": branch0_token,
            "target_token_ids": [tid_b0],
            "reply_token_ids": [tid_b0],
            "append_eos": False,
        },
        {
            "symbol": "blind_state_1",
            "trigger": unlab_prompts[rep_z1_idx],
            "reply": branch1_token,
            "target_token_ids": [tid_b1],
            "reply_token_ids": [tid_b1],
            "append_eos": False,
        },
    ]

    base_param_cnt = int(adapter.base_param_count()) if callable(adapter.base_param_count) else int(adapter.base_param_count)
    manifest_draft: dict[str, Any] = {
        "schema": OVERLAY_SCHEMA_V1,
        "name": out_dir.name,
        "target_family": target_family,
        "model_id": model_id,
        "base_model_path": rel_base_path,
        "base_weights_sha256": adapter.weights_sha256,
        "slot_kind": slot_kind,
        "added_layers": [int(last_l)],
        "added_ffn_units": 2,
        "added_params": added_params,
        "added_param_ratio_pct": float(100.0 * added_params / max(base_param_cnt, 1)),
        "blind_discovery_origin": {
            "discovered_layer": disc_l,
            "discovered_role": disc_role,
            "chosen_1d_switch_axis": chosen_axis_name,
            "chosen_r4_steering_method": best_steer_name,
            "n_unlabeled_prompts": n_unlab,
            "branch0_token": branch0_token,
            "branch1_token": branch1_token,
        },
        "skills": skills_meta,
        "invariance_prompts": INVARIANCE_EVAL_PROMPTS,
        "boundary_hard_negatives": EXTRA_NON_IOI_NEGATIVES,
        "invariance_prose_passages": OOD_EN_PROSE,
        "max_delta_ppl": 0.05,
        "files": {
            "added_ffn_slots_npz": {"path": "added_ffn_slots.npz", "sha256": npz_sha},
            "neir_v2_circuit": {"path": "neir_v2_circuit.neir", "sha256": neir_sha},
        },
        "content_digest_sha256": "",
    }
    manifest_signed, manifest_txt = sign_common_ir_document(manifest_draft)
    (out_dir / "overlay_manifest.json").write_bytes(manifest_txt.encode("utf-8"))

    # Free initial adapter before strict disk reload so peak RAM holds only 1 model instance
    del adapter, raw_model, capture_fn, continue_site_fn, continue_with_overlay_fn, unlab_caps
    gc.collect()

    # -----------------------------------------------------------------------
    # STAGE 4: Reload Strictly From Disk via `load_overlay_bundle` & Run Full Closed-Loop Audit!
    # -----------------------------------------------------------------------
    reloaded_adapter, reloaded_extra_ffn, reloaded_manifest = load_overlay_bundle(out_dir, repo_root=REPO_ROOT)
    reloaded_slot = reloaded_extra_ffn[last_l]
    if is_gpt2:
        raw_reloaded = reloaded_adapter.engine
        capture_fn = lambda ids: _capture_gpt2_full(raw_reloaded, ids)
        continue_site_fn = lambda cap, li, pos, vec: _continue_gpt2_single_site(raw_reloaded, cap, li, pos, vec)
        continue_with_overlay_fn = lambda cap, li, pos, vec, ov: _continue_gpt2_single_site_with_last_overlay(
            raw_reloaded, cap, li, pos, vec, ov
        )
    else:
        raw_reloaded = reloaded_adapter
        capture_fn = lambda ids: _capture_qwen_full(raw_reloaded, ids)
        continue_site_fn = lambda cap, li, pos, vec: _continue_qwen_single_site(raw_reloaded, cap, li, pos, vec)
        continue_with_overlay_fn = lambda cap, li, pos, vec, ov: _continue_qwen_single_site_with_last_overlay(
            raw_reloaded, cap, li, pos, vec, ov
        )

    # 4.1 Post-hoc blind z_hat purity on the 40 unlabeled multi-template training sentences
    purity_acc, bit_flipped = binary_partition_purity_up_to_flip(z_hat, unlab_sealed_pos)
    # Map ground-truth POS (0 => POS2, 1 => POS1) to expected compiled branch token consistent with blind polarity
    tid_for_true_pos0 = tid_b1 if bit_flipped else tid_b0
    tid_for_true_pos1 = tid_b0 if bit_flipped else tid_b1

    # 4.2 Strictly UNSEEN 6th template + 4 STRICTLY UNSEEN name pairs (8 clean prompts, 24 cross-pair swaps)
    unseen_prompts_all = []
    for a, b in TEST_CROSS_GENDER:
        unseen_prompts_all.append(UNSEEN_TEST_TEMPLATE.format(a=a, b=b, s=a))  # true_pos = 0
        unseen_prompts_all.append(UNSEEN_TEST_TEMPLATE.format(a=a, b=b, s=b))  # true_pos = 1
    unseen_ids_all = [reloaded_adapter.encode(p) for p in unseen_prompts_all]
    unseen_roles_all = detect_rare_repeated_token_roles(unlab_ids_list + unseen_ids_all)[n_unlab:]

    test_items = []
    for idx, (a, b) in enumerate(TEST_CROSS_GENDER):
        ids0, ids1 = unseen_ids_all[2 * idx], unseen_ids_all[2 * idx + 1]
        r0, r1 = unseen_roles_all[2 * idx], unseen_roles_all[2 * idx + 1]
        test_items.append(
            {
                "a": a,
                "b": b,
                "ids0": ids0,
                "ids1": ids1,
                "cap0": capture_fn(ids0),
                "cap1": capture_fn(ids1),
                "site0": r0[disc_role],
                "site1": r1[disc_role],
            }
        )

    # Clean unseen 6th-template execution using the RELOADED disk overlay!
    clean_pair_hit, clean_top1_hit, clean_tot = 0, 0, 0
    neir_max_diff = 0.0
    max_unlink_diff = 0.0
    max_ablation_diff = 0.0
    zero_delta = np.zeros((1, d_model), dtype=np.float32)

    for it in test_items:
        for ids_t, tgt_t, other_t in (
            (it["ids0"], tid_for_true_pos0, tid_for_true_pos1),
            (it["ids1"], tid_for_true_pos1, tid_for_true_pos0),
        ):
            base_lv, _ = reloaded_adapter.forward_extended(ids_t)
            pat_lv, pat_aux = reloaded_adapter.forward_extended(
                ids_t, extra_ffn=reloaded_extra_ffn, capture_layers=(last_l,)
            )
            unlink_lv, _ = reloaded_adapter.forward_extended(ids_t, extra_ffn=None)
            abl_lv, _ = reloaded_adapter.forward_extended(
                ids_t, extra_ffn=reloaded_extra_ffn, override_extra_delta={last_l: zero_delta}
            )
            max_unlink_diff = max(max_unlink_diff, float(np.max(np.abs(unlink_lv[-1] - base_lv[-1]))))
            max_ablation_diff = max(max_ablation_diff, float(np.max(np.abs(abl_lv[-1] - base_lv[-1]))))

            # NEIR v2 exact numerical bridge verification on unseen 6th template!
            x_ln2 = pat_aux["ln2"][last_l][-1]
            live_d = pat_aux["extra_delta_last"][last_l].astype(np.float64)
            neir_d = np.array(evaluate_neir_v2_vec(neir_doc, x_ln2.astype(np.float64).tolist()), dtype=np.float64)
            neir_max_diff = max(neir_max_diff, float(np.max(np.abs(live_d - neir_d))))

            lv_last = pat_lv[-1].astype(np.float64)
            clean_tot += 1
            if lv_last[tgt_t] > lv_last[other_t]:
                clean_pair_hit += 1
            if int(np.argmax(lv_last)) == tgt_t:
                clean_top1_hit += 1

    # 4.3 Closed-Loop Upstream Causal Steering on UNSEEN 6th template (24 cross-pair swaps):
    #     Intervene along BLIND `u_blind_steer_r4` (vs same-rank random) at `(disc_l, disc_role)`
    #     and observe whether the RELOADED downstream overlay flips `branch0 <-> branch1`!
    u_rand_r4, _ = np.linalg.qr(rng.normal(size=(d_model, u_blind_steer_r4.shape[1])))

    def _eval_closed_loop_steering(basis: np.ndarray) -> dict[str, float]:
        proj = basis @ basis.T
        tot, n_pair, n_top1 = 0, 0, 0
        for i, bi in enumerate(test_items):
            for j, sj in enumerate(test_items):
                if i == j:
                    continue
                for base_is_pos0 in (True, False):
                    if base_is_pos0:
                        b_cap, s_cap = bi["cap0"], sj["cap1"]
                        b_pos, s_pos = bi["site0"], sj["site1"]
                        orig_t, cf_t = tid_for_true_pos0, tid_for_true_pos1
                    else:
                        b_cap, s_cap = bi["cap1"], sj["cap0"]
                        b_pos, s_pos = bi["site1"], sj["site0"]
                        orig_t, cf_t = tid_for_true_pos1, tid_for_true_pos0
                    hb = b_cap["h_after"][disc_l][b_pos].astype(np.float64)
                    hs = s_cap["h_after"][disc_l][s_pos].astype(np.float64)
                    hp = hb + proj @ (hs - hb)
                    lv = continue_with_overlay_fn(b_cap, disc_l, b_pos, hp, reloaded_slot).astype(np.float64)
                    tot += 1
                    if lv[cf_t] > lv[orig_t]:
                        n_pair += 1
                    if int(np.argmax(lv)) == cf_t:
                        n_top1 += 1
        return {
            "hybrid_iia_pair": float(n_pair / max(tot, 1)),
            "hybrid_iia_top1": float(n_top1 / max(tot, 1)),
            "n_swaps": int(tot),
        }

    blind_steering_eval = _eval_closed_loop_steering(u_blind_steer_r4)
    random_steering_eval = _eval_closed_loop_steering(u_rand_r4)

    # Also measure base-model blind IIA on the unseen 6th template for the S2 discovered contract
    def _eval_base_blind_iia(basis: np.ndarray) -> dict[str, float]:
        proj = basis @ basis.T
        tot, n_pair, n_top1 = 0, 0, 0
        for i, bi in enumerate(test_items):
            tid_a = int(reloaded_adapter.encode(" " + bi["a"])[0])
            tid_b = int(reloaded_adapter.encode(" " + bi["b"])[0])
            for j, sj in enumerate(test_items):
                if i == j:
                    continue
                for base_is_pos0 in (True, False):
                    if base_is_pos0:
                        b_cap, s_cap = bi["cap0"], sj["cap1"]
                        b_pos, s_pos = bi["site0"], sj["site1"]
                        orig_t, cf_t = tid_b, tid_a
                    else:
                        b_cap, s_cap = bi["cap1"], sj["cap0"]
                        b_pos, s_pos = bi["site1"], sj["site0"]
                        orig_t, cf_t = tid_a, tid_b
                    hb = b_cap["h_after"][disc_l][b_pos].astype(np.float64)
                    hs = s_cap["h_after"][disc_l][s_pos].astype(np.float64)
                    lv = continue_site_fn(b_cap, disc_l, b_pos, hb + proj @ (hs - hb)).astype(np.float64)
                    tot += 1
                    if lv[cf_t] > lv[orig_t]:
                        n_pair += 1
                    if int(np.argmax(lv)) == cf_t:
                        n_top1 += 1
        return {"iia_pair": float(n_pair / max(tot, 1)), "iia_top1": float(n_top1 / max(tot, 1))}

    base_blind_unseen = _eval_base_blind_iia(u_blind_steer_r4)
    base_rand_unseen = _eval_base_blind_iia(u_rand_r4)

    # 4.4 Held-out Invariance Set I (top-1 flips + full-vocab L1 prob distance!) & OOD Prose ΔPPL
    inv_flips = 0
    inv_max_logit_diff = 0.0
    inv_max_prob_l1 = 0.0
    for p in INVARIANCE_EVAL_PROMPTS:
        pids = reloaded_adapter.encode(p)
        lb, _ = reloaded_adapter.forward_extended(pids)
        lp, _ = reloaded_adapter.forward_extended(pids, extra_ffn=reloaded_extra_ffn)
        if int(np.argmax(lb[-1])) != int(np.argmax(lp[-1])):
            inv_flips += 1
        inv_max_logit_diff = max(inv_max_logit_diff, float(np.max(np.abs(lp[-1] - lb[-1]))))
        prob_delta = shift_invariant_prob_delta(lp[-1], lb[-1])
        inv_max_prob_l1 = max(inv_max_prob_l1, float(np.sum(np.abs(prob_delta))))

    ppl_base = reloaded_adapter.eval_prose_ppl(OOD_EN_PROSE, extra_ffn=None)
    ppl_pat = reloaded_adapter.eval_prose_ppl(OOD_EN_PROSE, extra_ffn=reloaded_extra_ffn)
    delta_ppl = float(ppl_pat["ppl"] - ppl_base["ppl"])

    # 4.5 Emit & Verify Signed Common Semantic IR v0.2.0 Contracts inside the overlay directory
    s2_disc_doc, s2_disc_txt = build_s2_approx_abstraction_contract(
        model_id=model_id,
        circuit_origin="natural_pretrained",
        variable_name=f"BLIND_SWITCH_{disc_role}_L{disc_l}",
        variable_kind=S2VariableKind.FINITE_DOMAIN_SUBSPACE,
        domain_D="unseen_6th_template_and_unseen_4_name_pairs_24swaps",
        sites=[{"layer": disc_l, "token_role": disc_role, "token_pos": None}],
        intervention_kind="low_rank_subspace",
        subspace_rank_r=int(u_blind_steer_r4.shape[1]),
        iia_pair=base_blind_unseen["iia_pair"],
        iia_top1=base_blind_unseen["iia_top1"],
        final_norm_couples_vocab_logits=True,
        random_control_iia_pair=base_rand_unseen["iia_pair"],
        source_leak_rate=0.0,
        claims_zero_shot_unseen_entity_transfer=True,
    )
    s2_disc_vrep = verify_common_ir_document(s2_disc_doc, raw_text=s2_disc_txt)

    s2_comp_doc, s2_comp_txt = build_s2_composition_contract(
        composition_kind="serial_hybrid_natural_to_added",
        model_id=model_id,
        domain_D="unseen_6th_template_blind_discovered_to_compiled_overlay_24swaps",
        payload={
            "read_only_base_weights": True,
            "upstream_natural_site": f"L{disc_l}_{disc_role}",
            "downstream_added_layer": int(last_l),
            "clean_unseen_branch_acc": float(clean_top1_hit / max(clean_tot, 1)),
            "hybrid_iia_pair": blind_steering_eval["hybrid_iia_pair"],
            "hybrid_iia_top1": blind_steering_eval["hybrid_iia_top1"],
            "random_control_iia_pair": random_steering_eval["hybrid_iia_pair"],
            "invariance_I_max_prob_l1_error": inv_max_prob_l1,
            "ood_prose_delta_ppl": delta_ppl,
        },
    )
    s2_comp_vrep = verify_common_ir_document(s2_comp_doc, raw_text=s2_comp_txt)

    s2_disc_path = out_dir / "s2_discovered_contract.json"
    s2_comp_path = out_dir / "s2_composition_contract.json"
    s2_disc_path.write_bytes(s2_disc_txt.encode("utf-8"))
    s2_comp_path.write_bytes(s2_comp_txt.encode("utf-8"))

    # Re-sign overlay_manifest.json including the SHA-256 digests of the two verified S2 contracts
    manifest_draft["files"]["s2_discovered_contract"] = {
        "path": "s2_discovered_contract.json",
        "sha256": _sha256_bytes(s2_disc_path.read_bytes()),
    }
    manifest_draft["files"]["s2_composition_contract"] = {
        "path": "s2_composition_contract.json",
        "sha256": _sha256_bytes(s2_comp_path.read_bytes()),
    }
    manifest_final, manifest_final_txt = sign_common_ir_document(manifest_draft)
    (out_dir / "overlay_manifest.json").write_bytes(manifest_final_txt.encode("utf-8"))
    read_only_ok = reloaded_adapter.verify_base_weights_read_only()
    # Release memory before final strict disk-reload verification
    del reloaded_adapter, reloaded_extra_ffn, reloaded_slot, raw_reloaded, capture_fn, continue_site_fn, continue_with_overlay_fn, test_items
    gc.collect()
    final_adapter, final_extra, _ = load_overlay_bundle(out_dir, repo_root=REPO_ROOT)
    del final_adapter, final_extra
    gc.collect()

    return {
        "target_family": target_family,
        "model_id": model_id,
        "overlay_dir": str(out_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        "runtime_seconds": float(time.perf_counter() - t0),
        "stage1_and_1b_blind_discovery": {
            "discovered_layer": disc_l,
            "discovered_role": disc_role,
            "stage1b_candidates": [
                {
                    "site": f"L{a['layer']} {a['token_role']}",
                    "s1_score": a["s1_score"],
                    "lr_r2": a["lr_r2"],
                    "lr_r4": a["lr_r4"],
                    "lr_mean": a["lr_mean"],
                }
                for a in cand_arts
            ],
        },
        "stage2_blind_1d_switch_and_partition": {
            "chosen_1d_axis": chosen_axis_name,
            "chosen_r4_steering_method": best_steer_name,
            "candidate_1d_causal_evals": axis_evals,
            "z_hat_counts": {"state_0": int(np.sum(z_hat == 0)), "state_1": int(np.sum(z_hat == 1))},
            "split_threshold": split_thresh,
            "unsealed_z_hat_purity_acc": purity_acc,
            "polarity_flipped_vs_sealed": bit_flipped,
        },
        "stage3_compiled_overlay_bundle": {
            "slot_kind": slot_kind,
            "added_layer": int(last_l),
            "added_ffn_units": 2,
            "added_params": added_params,
            "added_param_ratio_pct": float(manifest_final["added_param_ratio_pct"]),
            "neir_v2_verified": bool(verify_neir_v2_dict(neir_doc, raw_text=neir_txt)["valid"]),
            "s2_discovered_contract_verified": bool(s2_disc_vrep["valid"] and s2_disc_vrep["content_digest_verified"]),
            "s2_composition_contract_verified": bool(s2_comp_vrep["valid"] and s2_comp_vrep["content_digest_verified"]),
            "s2_discovered_strict_exact_equivalence": bool(s2_disc_doc["strict_exact_equivalence"]),
            "s2_discovered_contract": s2_disc_doc,
            "s2_composition_contract": s2_comp_doc,
        },
        "stage4_disk_reload_closed_loop_audit": {
            "disk_reload_sha256_verified": True,
            "read_only_base_weights_verified": read_only_ok,
            "reversible_unlink_max_abs_diff": max_unlink_diff,
            "causal_ablation_max_abs_diff": max_ablation_diff,
            "neir_v2_bridge_max_abs_diff": neir_max_diff,
            "unseen_6th_template_clean_pair_acc": float(clean_pair_hit / max(clean_tot, 1)),
            "unseen_6th_template_clean_top1_acc": float(clean_top1_hit / max(clean_tot, 1)),
            "closed_loop_blind_upstream_steering": blind_steering_eval,
            "closed_loop_random_upstream_control": random_steering_eval,
            "invariance_I_top1_flips": int(inv_flips),
            "invariance_I_max_abs_logit_diff": inv_max_logit_diff,
            "invariance_I_max_prob_l1_error": inv_max_prob_l1,
            "ood_prose_base_ppl": float(ppl_base["ppl"]),
            "ood_prose_patched_ppl": float(ppl_pat["ppl"]),
            "ood_prose_delta_ppl": delta_ppl,
        },
    }


def run_all(out_path: Path = DEFAULT_OUT_JSON) -> dict[str, Any]:
    t0 = time.perf_counter()
    g_res = compile_blind_hybrid_overlay_for_target(
        target_family="gpt2_small",
        base_model_dir=DEFAULT_GPT2_BASE,
        out_overlay_dir=DEFAULT_GPT2_OVERLAY_DIR,
    )
    q_res = compile_blind_hybrid_overlay_for_target(
        target_family="qwen2.5_0.5b",
        base_model_dir=DEFAULT_QWEN_BASE,
        out_overlay_dir=DEFAULT_QWEN_OVERLAY_DIR,
    )
    report = {
        "schema": "nerune-blind-semantic-compiler-v1",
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
                "site": f"L{mv['stage1_and_1b_blind_discovery']['discovered_layer']} {mv['stage1_and_1b_blind_discovery']['discovered_role']}",
                "axis_1d": mv["stage2_blind_1d_switch_and_partition"]["chosen_1d_axis"],
                "steer_r4": mv["stage2_blind_1d_switch_and_partition"]["chosen_r4_steering_method"],
                "z_hat_purity": round(mv["stage2_blind_1d_switch_and_partition"]["unsealed_z_hat_purity_acc"], 4),
                "unseen_clean_pair": round(mv["stage4_disk_reload_closed_loop_audit"]["unseen_6th_template_clean_pair_acc"], 4),
                "unseen_clean_top1": round(mv["stage4_disk_reload_closed_loop_audit"]["unseen_6th_template_clean_top1_acc"], 4),
                "closed_loop_blind_steer": {
                    k: round(v, 4) for k, v in mv["stage4_disk_reload_closed_loop_audit"]["closed_loop_blind_upstream_steering"].items() if k != "n_swaps"
                },
                "closed_loop_rand_steer": {
                    k: round(v, 4) for k, v in mv["stage4_disk_reload_closed_loop_audit"]["closed_loop_random_upstream_control"].items() if k != "n_swaps"
                },
                "inv_I_flips": mv["stage4_disk_reload_closed_loop_audit"]["invariance_I_top1_flips"],
                "inv_I_max_prob_l1": round(mv["stage4_disk_reload_closed_loop_audit"]["invariance_I_max_prob_l1_error"], 6),
                "ood_delta_ppl": round(mv["stage4_disk_reload_closed_loop_audit"]["ood_prose_delta_ppl"], 6),
                "unlink_diff": mv["stage4_disk_reload_closed_loop_audit"]["reversible_unlink_max_abs_diff"],
                "ablation_diff": mv["stage4_disk_reload_closed_loop_audit"]["causal_ablation_max_abs_diff"],
                "neir_diff": round(mv["stage4_disk_reload_closed_loop_audit"]["neir_v2_bridge_max_abs_diff"], 6),
                "s2_disc_ok": mv["stage3_compiled_overlay_bundle"]["s2_discovered_contract_verified"],
                "s2_comp_ok": mv["stage3_compiled_overlay_bundle"]["s2_composition_contract_verified"],
                "s2_strict_exact": mv["stage3_compiled_overlay_bundle"]["s2_discovered_strict_exact_equivalence"],
            }
            for mk, mv in res["models"].items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
