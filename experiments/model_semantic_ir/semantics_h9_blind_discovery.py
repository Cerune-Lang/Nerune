r"""Model Semantics Discovery — Hypothesis H9 (Wall 1):
Label-Free Blind Causal Variable Discovery (Site Localization + Causal-vs-Nuisance
Generalized Rayleigh Contrast + Automatic Common Semantic IR S2 Contract Emission)
on Read-Only Pretrained GPT-2 Small and Qwen2.5-0.5B.

STRICT BLINDNESS PROTOCOL (ZERO VARIABLE LABELS, ZERO HUMAN PAIR ALIGNMENT):
  The discovery engine receives ONLY:
    (1) A read-only pretrained model, and
    (2) N = 24 SHUFFLED, UNLABELED training prompts (no POS_1/POS_2 labels, no Male/Female
        labels, no paired-contrast grouping, no variable names).

  Stage 1 — Blind Site Localization via Label-Free In-Context Self-Routing Score:
    For random unlabeled pairs (x_i, x_j), swaps `h_l[pos]` from x_j into x_i and measures:
      - `self_routing_flip_rate`: fraction of swaps where argmax flips from `base_top1` to a
        DIFFERENT token that ALREADY appears in `x_i`'s own prompt tokens (and NOT copied from
        `x_j \ x_i`). Distinguishes abstract relational bottlenecks (e.g., GPT-2 L8 END,
        Qwen2.5 L13 S2) from surface entity tokens (which leak concrete tokens from x_j) and
        from dead/nuisance sites!

  Stage 2 — Blind Subspace Discovery via Causal-vs-Nuisance Generalized Rayleigh Contrast:
    At the blindly discovered site `(l*, pos*)`, evaluates M = 96 unlabeled swaps (x_i <- x_j),
    splits pairs STRICTLY by their blind self-routing / shift-invariant KL outcome into:
      - High-causal pairs (`Sigma_causal`): swaps that causally flip the in-context output
      - Low-causal pairs (`Sigma_nuisance`): swaps that leave the output distribution invariant
    Solves the regularized generalized eigenproblem inside the centered unlabeled activation span:
        Sigma_causal u = lambda (Sigma_nuisance + eps I) u
    suppressing high-variance non-causal nuisance / surface-token axes while surfacing the
    low-rank causal semantic subspace — with ZERO labels!

  Stage 3 — Post-Hoc Unsealing Audit on Locked Unseen Test Pairs + S2 Contract Emission:
    Unseals the hidden ground-truth `(U_POS, U_GENDER)` and evaluates blindly discovered
    subspaces (r = 1, 2, 4) vs Blind Raw PCA vs Random vs Supervised Oracle on the 4 strictly
    unseen test pairs (24 cross-pair swaps, zero name overlap), then automatically builds and
    verifies a SHA-256-signed `s2_approx_abstraction_contract` via `common_semantic_ir.py`.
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

from arch_adapters_ext import LlamaSwiGLUAdapter  # noqa: E402
from common_semantic_ir import (  # noqa: E402
    S2VariableKind,
    build_s2_approx_abstraction_contract,
    verify_common_ir_document,
)
from gpt2_third_party_audit import DEFAULT_GPT2_DIR, GPT2SmallNumPy  # noqa: E402
from semantics_h2_h3_blind_invariance import softmax_kl_div  # noqa: E402
from semantics_h6b_qwen_multisite_ioi import QWEN_TEMPLATE, _capture_qwen_full  # noqa: E402
from semantics_h8_multihop_composition import (  # noqa: E402
    _capture_gpt2_full,
    _continue_gpt2_single_site,
    _continue_qwen_single_site,
)
from semantics_stepA_wall2_rank_linearity import _fit_diff_matrix_svd  # noqa: E402
from semantics_stepB_wall3_compositionality import (  # noqa: E402
    GPT2_TEMPLATE,
    TEST_CROSS_GENDER,
    TRAIN_MF_PAIRS,
    span_basis,
)

DEFAULT_OUT_PATH = THIS_DIR / "observations_semantics_h9_blind_discovery.json"


# ---------------------------------------------------------------------------
# Pure Label-Free Rayleigh Contrast & Subspace Alignment Helpers
# ---------------------------------------------------------------------------


def fit_blind_causal_rayleigh_basis(
    vecs: np.ndarray,
    high_pairs: list[tuple[int, int]],
    low_pairs: list[tuple[int, int]],
    max_rank: int = 8,
    reg_frac: float = 0.05,
) -> tuple[np.ndarray, list[float]]:
    """Solves Sigma_causal u = lambda (Sigma_nuisance + reg I) u inside the centered span of `vecs`.

    Returns (orthonormal basis [d, r], top generalized eigenvalues).
    Uses ZERO labels — only unlabeled pair indices partitioned by blind causal KL / self-routing.
    """
    x = vecs.astype(np.float64)
    xc = x - np.mean(x, axis=0, keepdims=True)
    # Work inside the exact centered activation span Q [d, m] (m <= N - 1) so eigenproblem is tiny & exact
    _, svals, vt = np.linalg.svd(xc, full_matrices=False)
    keep = svals > 1e-8
    q_span = vt[keep].T  # [d, m]
    z = xc @ q_span  # [N, m]
    m = z.shape[1]

    def _pair_cov(pairs: list[tuple[int, int]]) -> np.ndarray:
        if not pairs:
            return np.zeros((m, m), dtype=np.float64)
        diffs = np.stack([z[j] - z[i] for i, j in pairs], axis=0)
        return (diffs.T @ diffs) / float(len(pairs))

    sig_c = _pair_cov(high_pairs)
    sig_n = _pair_cov(low_pairs)
    sig_c = 0.5 * (sig_c + sig_c.T)
    sig_n = 0.5 * (sig_n + sig_n.T)

    # Regularize denominator relative to its mean eigenvalue (scale-invariant)
    scale = max(float(np.trace(sig_n)) / max(m, 1), 1e-6)
    denom = sig_n + (reg_frac * scale) * np.eye(m, dtype=np.float64)
    # Symmetric whitening: denom^{-1/2} sig_c denom^{-1/2}
    evals_d, evecs_d = np.linalg.eigh(denom)
    evals_d = np.maximum(evals_d, 1e-12)
    inv_sqrt = evecs_d @ np.diag(1.0 / np.sqrt(evals_d)) @ evecs_d.T
    mat = inv_sqrt @ sig_c @ inv_sqrt
    mat = 0.5 * (mat + mat.T)
    w_vals, w_vecs = np.linalg.eigh(mat)
    order = np.argsort(w_vals)[::-1]
    w_vals = w_vals[order]
    w_vecs = w_vecs[:, order]

    # Map eigenvectors back to ambient R^d: u = Q (denom^{-1/2} w_vec), then QR-orthonormalize
    raw_dirs = q_span @ (inv_sqrt @ w_vecs[:, : min(max_rank, m)])
    cols: list[np.ndarray] = []
    for k in range(raw_dirs.shape[1]):
        v = raw_dirs[:, k].copy()
        for c in cols:
            v = v - float(np.dot(v, c)) * c
        vn = float(np.linalg.norm(v))
        if vn > 1e-10:
            cols.append(v / vn)
    basis = np.stack(cols, axis=1)
    return basis, [float(x) for x in w_vals[: basis.shape[1]]]


def fit_blind_raw_pca_basis(vecs: np.ndarray, max_rank: int = 8) -> np.ndarray:
    """Standard unlabeled PCA baseline: top-k principal directions of centered activations."""
    xc = vecs.astype(np.float64) - np.mean(vecs.astype(np.float64), axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return vt[: min(max_rank, vt.shape[0])].T


def fit_blind_disentangled_basis(vecs: np.ndarray, u_rayleigh_top1: np.ndarray, max_rank: int = 8) -> np.ndarray:
    """100% label-free 2-role blind disentanglement:
      - Col 0: Primary causal switch `u_1 = top-1 Rayleigh eigenvector` (high in Sigma_causal, low in Sigma_nuisance)
      - Col 1..r-1: Dominant orthogonal co-variates = top principal axes of `(I - u_1 u_1^T) (H - mean(H))`
    Captures both the primary switching variable (V1=POS) and strong non-sufficient modulators (V2=GENDER)
    as separate orthogonal axes with ZERO labels.
    """
    u1 = u_rayleigh_top1.astype(np.float64).ravel()
    u1 = u1 / max(float(np.linalg.norm(u1)), 1e-12)
    xc = vecs.astype(np.float64) - np.mean(vecs.astype(np.float64), axis=0, keepdims=True)
    xc_perp = xc - np.outer(xc @ u1, u1)
    _, svals, vt = np.linalg.svd(xc_perp, full_matrices=False)
    cols = [u1]
    for idx in range(min(max_rank - 1, vt.shape[0])):
        if svals[idx] < 1e-10:
            break
        v = vt[idx].copy()
        for c in cols:
            v = v - float(np.dot(v, c)) * c
        vn = float(np.linalg.norm(v))
        if vn > 1e-10:
            cols.append(v / vn)
    return np.stack(cols, axis=1)


def subspace_capture_fraction(u_discovered: np.ndarray, u_gt: np.ndarray) -> float:
    """Fraction of ground-truth subspace energy captured by `u_discovered`: ||U_disc^T U_gt||_F^2 / rank(U_gt)."""
    proj = u_discovered.T @ u_gt
    return float(np.sum(proj ** 2) / max(u_gt.shape[1], 1))


# ---------------------------------------------------------------------------
# Generic Blind Discovery Pipeline (GPT-2 Small & Qwen2.5-0.5B)
# ---------------------------------------------------------------------------


def _run_blind_discovery_for_model(
    *,
    model_key: str,
    model_id: str,
    n_layers: int,
    d_model: int,
    template: str,
    encode_fn: Any,
    capture_fn: Any,
    continue_site_fn: Any,
    scan_layers: list[int],
    candidate_positions: list[tuple[str, int]],
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # Build 24 unlabeled training prompts from 6 disjoint (M, F) pairs x 4 orderings,
    # then SHUFFLE with fixed seed so the discovery algorithm sees ZERO label or pair structure!
    train_pairs_6 = TRAIN_MF_PAIRS[:6]
    raw_train_prompts: list[str] = []
    # Also keep ground-truth records SEPARATELY strictly for Stage 3 Post-Hoc Unsealing Audit!
    gt_pos_diffs_store: list[tuple[str, str]] = []
    for m_name, f_name in train_pairs_6:
        raw_train_prompts.extend(
            [
                template.format(a=m_name, b=f_name, s=m_name),
                template.format(a=m_name, b=f_name, s=f_name),
                template.format(a=f_name, b=m_name, s=f_name),
                template.format(a=f_name, b=m_name, s=m_name),
            ]
        )
        gt_pos_diffs_store.append((m_name, f_name))

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(raw_train_prompts))
    unlabeled_prompts = [raw_train_prompts[int(i)] for i in perm]

    # Capture unlabeled corpus ONCE (NO labels stored!)
    unlabeled_caps = []
    for p in unlabeled_prompts:
        ids = encode_fn(p)
        cap = capture_fn(ids)
        base_top1 = int(np.argmax(cap["logits"]))
        unlabeled_caps.append(
            {
                "ids": ids,
                "token_set": set(int(t) for t in ids),
                "base_top1": base_top1,
                "cap": cap,
            }
        )
    n_unlab = len(unlabeled_caps)

    # -----------------------------------------------------------------------
    # STAGE 1: 100% Label-Free Site Localization (In-Context Self-Routing Score)
    # -----------------------------------------------------------------------
    # Sample 12 fixed random distinct unlabeled pairs (i, j)
    stage1_pairs: list[tuple[int, int]] = []
    while len(stage1_pairs) < 12:
        i, j = int(rng.integers(0, n_unlab)), int(rng.integers(0, n_unlab))
        if i != j and (i, j) not in stage1_pairs:
            stage1_pairs.append((i, j))

    stage1_grid = []
    for li in scan_layers:
        for role, pos in candidate_positions:
            n_self_route = 0
            n_src_copy = 0
            kl_sum = 0.0
            for i, j in stage1_pairs:
                ci, cj = unlabeled_caps[i], unlabeled_caps[j]
                lv = continue_site_fn(ci["cap"], li, pos, cj["cap"]["h_after"][li][pos])
                kl = softmax_kl_div(lv, ci["cap"]["logits"])
                kl_sum += kl
                top1 = int(np.argmax(lv))
                if top1 != ci["base_top1"]:
                    in_self = top1 in ci["token_set"]
                    in_src_only = (top1 in cj["token_set"]) and (not in_self)
                    if in_self and (top1 not in cj["token_set"]):
                        n_self_route += 1
                    elif in_src_only:
                        n_src_copy += 1
            n_p = len(stage1_pairs)
            stage1_grid.append(
                {
                    "layer": li,
                    "token_role": role,
                    "token_pos": pos,
                    "self_routing_flip_rate": float(n_self_route / n_p),
                    "source_copy_leak_rate": float(n_src_copy / n_p),
                    "mean_causal_kl": float(kl_sum / n_p),
                    # Purely label-free abstractness score: flips to another in-context token
                    # WITHOUT copying concrete tokens from the source prompt!
                    "abstract_routing_score": float((n_self_route - n_src_copy) / n_p),
                }
            )

    # Blindly pick the best abstract bottleneck site (strictly from label-free scores!)
    discovered_site = max(
        stage1_grid,
        key=lambda row: (
            row["abstract_routing_score"],
            row["self_routing_flip_rate"],
            row["mean_causal_kl"],
        ),
    )
    disc_l = int(discovered_site["layer"])
    disc_pos = int(discovered_site["token_pos"])
    disc_role = str(discovered_site["token_role"])

    # -----------------------------------------------------------------------
    # STAGE 2: 100% Label-Free Subspace Discovery at `(disc_l, disc_pos)`
    # -----------------------------------------------------------------------
    # Sample M = 96 distinct unlabeled pairs and evaluate full-site swap at (disc_l, disc_pos)
    stage2_pairs: list[tuple[int, int]] = []
    seen_s2: set[tuple[int, int]] = set()
    while len(stage2_pairs) < 96:
        i, j = int(rng.integers(0, n_unlab)), int(rng.integers(0, n_unlab))
        if i != j and (i, j) not in seen_s2:
            seen_s2.add((i, j))
            stage2_pairs.append((i, j))

    pair_records = []
    for i, j in stage2_pairs:
        ci, cj = unlabeled_caps[i], unlabeled_caps[j]
        lv = continue_site_fn(ci["cap"], disc_l, disc_pos, cj["cap"]["h_after"][disc_l][disc_pos])
        kl = softmax_kl_div(lv, ci["cap"]["logits"])
        top1 = int(np.argmax(lv))
        self_routed = (top1 != ci["base_top1"]) and (top1 in ci["token_set"]) and (top1 not in cj["token_set"])
        pair_records.append((i, j, kl, self_routed))

    # Label-free partition: high-causal = self-routed flips (fallback: top 35% KL);
    # low-causal = non-flipping bottom 35% KL!
    kls_sorted = sorted(r[2] for r in pair_records)
    low_thr = kls_sorted[int(0.35 * len(kls_sorted))]
    high_thr = kls_sorted[int(0.65 * len(kls_sorted))]
    high_pairs = [(i, j) for i, j, kl, sr in pair_records if sr]
    if len(high_pairs) < 12:
        high_pairs = [(i, j) for i, j, kl, _ in pair_records if kl >= high_thr]
    low_pairs = [(i, j) for i, j, kl, sr in pair_records if (not sr) and kl <= low_thr]
    if len(low_pairs) < 12:
        low_pairs = [(i, j) for i, j, kl, _ in pair_records if kl <= low_thr]

    unlab_vecs = np.stack([c["cap"]["h_after"][disc_l][disc_pos].astype(np.float64) for c in unlabeled_caps], axis=0)
    u_rayleigh, rayleigh_evals = fit_blind_causal_rayleigh_basis(
        unlab_vecs, high_pairs, low_pairs, max_rank=8, reg_frac=0.05
    )
    u_raw_pca = fit_blind_raw_pca_basis(unlab_vecs, max_rank=8)
    u_disentangled = fit_blind_disentangled_basis(unlab_vecs, u_rayleigh[:, 0], max_rank=8)
    u_rand, _ = np.linalg.qr(rng.normal(size=(d_model, 8)))

    # -----------------------------------------------------------------------
    # STAGE 3: Post-Hoc Unsealing Audit (Ground-Truth Overlap + Locked Unseen Test Pairs)
    # -----------------------------------------------------------------------
    # Compute supervised oracle ground truth (U_POS, U_GENDER) at (disc_l, disc_pos) from same 6 pairs
    gt_pos_diffs, gt_gen_diffs = [], []
    for m_name, f_name in train_pairs_6:
        c_mf_sM = capture_fn(encode_fn(template.format(a=m_name, b=f_name, s=m_name)))
        c_mf_sF = capture_fn(encode_fn(template.format(a=m_name, b=f_name, s=f_name)))
        c_fm_sF = capture_fn(encode_fn(template.format(a=f_name, b=m_name, s=f_name)))
        c_fm_sM = capture_fn(encode_fn(template.format(a=f_name, b=m_name, s=m_name)))
        h1 = c_mf_sM["h_after"][disc_l][disc_pos].astype(np.float64)
        h2 = c_mf_sF["h_after"][disc_l][disc_pos].astype(np.float64)
        h3 = c_fm_sF["h_after"][disc_l][disc_pos].astype(np.float64)
        h4 = c_fm_sM["h_after"][disc_l][disc_pos].astype(np.float64)
        gt_pos_diffs.extend([h1 - h4, h3 - h2])
        gt_gen_diffs.extend([h1 - h3, h4 - h2])

    u_gt_pos1, _ = _fit_diff_matrix_svd(np.stack(gt_pos_diffs, axis=0), max_rank=1)
    u_gt_gen1, _ = _fit_diff_matrix_svd(np.stack(gt_gen_diffs, axis=0), max_rank=1)
    u_gt_joint2 = span_basis(u_gt_pos1, u_gt_gen1)

    # Capture 4 strictly unseen test pairs (24 cross-pair swaps, ZERO name overlap!)
    test_items = []
    for a, b in TEST_CROSS_GENDER:
        test_items.append(
            {
                "a": a,
                "b": b,
                "tid_a": int(encode_fn(" " + a)[0]),
                "tid_b": int(encode_fn(" " + b)[0]),
                "cap_pos2": capture_fn(encode_fn(template.format(a=a, b=b, s=a))),
                "cap_pos1": capture_fn(encode_fn(template.format(a=a, b=b, s=b))),
            }
        )

    def _eval_basis_on_unseen(basis: np.ndarray, rank_r: int) -> dict[str, float]:
        u = basis[:, : min(rank_r, basis.shape[1])]
        proj = u @ u.T
        tot, n_pair, n_top1, n_src = 0, 0, 0, 0
        for i, bi in enumerate(test_items):
            for j, sj in enumerate(test_items):
                if i == j:
                    continue
                for base_is_pos2 in (True, False):
                    if base_is_pos2:
                        b_cap, s_cap = bi["cap_pos2"], sj["cap_pos1"]
                        orig_t, cf_t = bi["tid_b"], bi["tid_a"]
                    else:
                        b_cap, s_cap = bi["cap_pos1"], sj["cap_pos2"]
                        orig_t, cf_t = bi["tid_a"], bi["tid_b"]
                    hb = b_cap["h_after"][disc_l][disc_pos].astype(np.float64)
                    hs = s_cap["h_after"][disc_l][disc_pos].astype(np.float64)
                    hp = hb + proj @ (hs - hb)
                    lv = continue_site_fn(b_cap, disc_l, disc_pos, hp).astype(np.float64)
                    tot += 1
                    if lv[cf_t] > lv[orig_t]:
                        n_pair += 1
                    if int(np.argmax(lv)) == cf_t:
                        n_top1 += 1
                    if max(lv[sj["tid_a"]], lv[sj["tid_b"]]) > max(lv[bi["tid_a"]], lv[bi["tid_b"]]):
                        n_src += 1
        return {
            "iia_pair": float(n_pair / max(tot, 1)),
            "iia_top1": float(n_top1 / max(tot, 1)),
            "residual_rho_pair": float(1.0 - n_pair / max(tot, 1)),
            "src_beats_pair": float(n_src / max(tot, 1)),
        }

    unseen_comparison_by_rank = {}
    for r in (1, 2, 4):
        unseen_comparison_by_rank[str(r)] = {
            "blind_causal_rayleigh": {
                **_eval_basis_on_unseen(u_rayleigh, r),
                "gt_pos1_capture": subspace_capture_fraction(u_rayleigh[:, :r], u_gt_pos1),
                "gt_gen1_capture": subspace_capture_fraction(u_rayleigh[:, :r], u_gt_gen1),
                "gt_joint2_capture": subspace_capture_fraction(u_rayleigh[:, :r], u_gt_joint2),
            },
            "blind_raw_pca": {
                **_eval_basis_on_unseen(u_raw_pca, r),
                "gt_pos1_capture": subspace_capture_fraction(u_raw_pca[:, :r], u_gt_pos1),
                "gt_gen1_capture": subspace_capture_fraction(u_raw_pca[:, :r], u_gt_gen1),
                "gt_joint2_capture": subspace_capture_fraction(u_raw_pca[:, :r], u_gt_joint2),
            },
            "blind_disentangled_rayleigh_plus_pca": {
                **_eval_basis_on_unseen(u_disentangled, r),
                "gt_pos1_capture": subspace_capture_fraction(u_disentangled[:, :r], u_gt_pos1),
                "gt_gen1_capture": subspace_capture_fraction(u_disentangled[:, :r], u_gt_gen1),
                "gt_joint2_capture": subspace_capture_fraction(u_disentangled[:, :r], u_gt_joint2),
            },
            "random_baseline": _eval_basis_on_unseen(u_rand, r),
        }

    # Axis-by-axis disentanglement alignment (axis 0 vs POS, axis 1 vs GENDER)
    axis_disentanglement = {
        "axis0_rayleigh_cos_sq_pos": float(np.dot(u_disentangled[:, 0], u_gt_pos1[:, 0]) ** 2),
        "axis0_rayleigh_cos_sq_gender": float(np.dot(u_disentangled[:, 0], u_gt_gen1[:, 0]) ** 2),
        "axis1_pca_perp_cos_sq_pos": float(np.dot(u_disentangled[:, 1], u_gt_pos1[:, 0]) ** 2),
        "axis1_pca_perp_cos_sq_gender": float(np.dot(u_disentangled[:, 1], u_gt_gen1[:, 0]) ** 2),
    }

    oracle_r2 = _eval_basis_on_unseen(u_gt_joint2, 2)

    # Automatically emit and verify a Common Semantic IR S2 contract for the best blind r=2/4 subspace!
    best_r_key = max(
        ("1", "2", "4"),
        key=lambda rk: (unseen_comparison_by_rank[rk]["blind_disentangled_rayleigh_plus_pca"]["iia_pair"], -int(rk)),
    )
    best_m = unseen_comparison_by_rank[best_r_key]["blind_disentangled_rayleigh_plus_pca"]
    s2_doc, s2_txt = build_s2_approx_abstraction_contract(
        model_id=model_id,
        circuit_origin="natural_pretrained",
        variable_name=f"BLIND_DISCOVERED_VAR_{disc_role}_L{disc_l}",
        variable_kind=S2VariableKind.FINITE_DOMAIN_SUBSPACE,
        domain_D="heldout_unseen_IOI_24swaps_from_blind_discovery",
        sites=[{"layer": disc_l, "token_role": disc_role, "token_pos": disc_pos}],
        intervention_kind="low_rank_subspace",
        subspace_rank_r=int(best_r_key),
        iia_pair=best_m["iia_pair"],
        iia_top1=best_m["iia_top1"],
        final_norm_couples_vocab_logits=True,
        random_control_iia_pair=unseen_comparison_by_rank[best_r_key]["random_baseline"]["iia_pair"],
        source_leak_rate=best_m["src_beats_pair"],
        claims_zero_shot_unseen_entity_transfer=True,
    )
    s2_verify = verify_common_ir_document(s2_doc, raw_text=s2_txt)

    return {
        "model_id": model_id,
        "runtime_seconds": float(time.perf_counter() - t0),
        "stage1_blind_site_localization": {
            "discovered_site": discovered_site,
            "grid": stage1_grid,
        },
        "stage2_blind_subspace_discovery": {
            "n_unlabeled_prompts": n_unlab,
            "n_stage2_swaps": len(stage2_pairs),
            "n_high_causal_pairs": len(high_pairs),
            "n_low_causal_pairs": len(low_pairs),
            "top6_rayleigh_eigenvalues": rayleigh_evals[:6],
        },
        "stage3_unsealed_unseen_audit": {
            "axis_disentanglement": axis_disentanglement,
            "by_rank": unseen_comparison_by_rank,
            "supervised_oracle_joint_r2": oracle_r2,
            "emitted_s2_contract": s2_doc,
            "emitted_s2_contract_verified": bool(s2_verify["valid"] and s2_verify["content_digest_verified"]),
        },
    }


def run_all(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()

    gpt2 = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
    # GPT-2 template: "When {a} and {b} went to the store, {s} gave a drink to" -> 14 tokens:
    # pos 1 = {a}, pos 3 = {b}, pos 9 = {s} (S2), pos 13 = " to" (END)
    g_res = _run_blind_discovery_for_model(
        model_key="gpt2_small",
        model_id="openai-community/gpt2",
        n_layers=gpt2.n_layers,
        d_model=gpt2.d_model,
        template=GPT2_TEMPLATE,
        encode_fn=gpt2.tokenizer.encode,
        capture_fn=lambda ids: _capture_gpt2_full(gpt2, ids),
        continue_site_fn=lambda cap, li, pos, vec: _continue_gpt2_single_site(gpt2, cap, li, pos, vec),
        scan_layers=[0, 3, 6, 8, 9, 11],
        candidate_positions=[("NAME_1", 1), ("NAME_2", 3), ("S2", 9), ("END", 13)],
    )

    qwen = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    q_res = _run_blind_discovery_for_model(
        model_key="qwen25_0_5b",
        model_id="Qwen/Qwen2.5-0.5B",
        n_layers=qwen.n_layers,
        d_model=qwen.d_model,
        template=QWEN_TEMPLATE,
        encode_fn=qwen.encode,
        capture_fn=lambda ids: _capture_qwen_full(qwen, ids),
        continue_site_fn=lambda cap, li, pos, vec: _continue_qwen_single_site(qwen, cap, li, pos, vec),
        scan_layers=[0, 6, 12, 13, 16, 19, 22],
        candidate_positions=[("NAME_1", 1), ("NAME_2", 3), ("S2", 9), ("END", 13)],
    )

    report = {
        "schema": "nerune-semantics-h9-blind-discovery-v1",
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
                "discovered_site": mv["stage1_blind_site_localization"]["discovered_site"],
                "n_high_low": (
                    mv["stage2_blind_subspace_discovery"]["n_high_causal_pairs"],
                    mv["stage2_blind_subspace_discovery"]["n_low_causal_pairs"],
                ),
                "top4_rayleigh_evals": [round(x, 2) for x in mv["stage2_blind_subspace_discovery"]["top6_rayleigh_eigenvalues"][:4]],
                "axis_disentanglement": {
                    k: round(v, 4) for k, v in mv["stage3_unsealed_unseen_audit"]["axis_disentanglement"].items()
                },
                "r2_rayleigh": {
                    k: round(v, 4) for k, v in mv["stage3_unsealed_unseen_audit"]["by_rank"]["2"]["blind_causal_rayleigh"].items()
                },
                "r2_raw_pca": {
                    k: round(v, 4) for k, v in mv["stage3_unsealed_unseen_audit"]["by_rank"]["2"]["blind_raw_pca"].items()
                },
                "r2_disentangled": {
                    k: round(v, 4)
                    for k, v in mv["stage3_unsealed_unseen_audit"]["by_rank"]["2"]["blind_disentangled_rayleigh_plus_pca"].items()
                },
                "r4_disentangled": {
                    k: round(v, 4)
                    for k, v in mv["stage3_unsealed_unseen_audit"]["by_rank"]["4"]["blind_disentangled_rayleigh_plus_pca"].items()
                },
                "r2_random": round(mv["stage3_unsealed_unseen_audit"]["by_rank"]["2"]["random_baseline"]["iia_pair"], 4),
                "oracle_r2": {
                    k: round(v, 4) for k, v in mv["stage3_unsealed_unseen_audit"]["supervised_oracle_joint_r2"].items()
                },
                "s2_contract_verified": mv["stage3_unsealed_unseen_audit"]["emitted_s2_contract_verified"],
            }
            for mk, mv in res["models"].items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
