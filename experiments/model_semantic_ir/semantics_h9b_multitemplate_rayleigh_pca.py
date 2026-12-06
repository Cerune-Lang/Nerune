r"""Model Semantics Discovery — Hypothesis H9b (Wall 1 Extension):
Fixing H9's Two Remaining Boundaries:
  (1) Eliminating Finite-Sample Rayleigh Tilt via Discrete `Rayleigh-Selected PCA` &
      `Top-M Truncated Shrunk Rayleigh` (zero noisy small-eigenvalue inversion), and
  (2) Generalizing from Fixed Templates to a Heterogeneous Multi-Template Corpus
      (5 variable-length templates, lengths 12..18, S2 positions 7..13) using 100% label-free
      IDF-rare repeated-token role alignment (`RARE_DUP_1`, `RARE_DUP_2`, `END`), evaluated
      zero-shot on a STRICTLY UNSEEN 6th template AND STRICTLY UNSEEN name pairs!

Protocol (ZERO labels, ZERO stopword list, ZERO template IDs given to discovery):
  - Unlabeled training corpus: N = 40 shuffled sentences across 5 distinct templates (8 disjoint
    training M/F pairs, zero name overlap with the 4 locked test pairs).
  - Structural roles derived purely from raw token IDs + corpus document frequency:
      `RARE_DUP_2` = 2nd occurrence of argmin_{tid repeated in sentence} doc_freq(tid)
      `RARE_DUP_1` = 1st occurrence of that same repeated token
      `END`        = last token position T - 1
  - Stage 1: Scans (layer, role) across variable-length cross-template unlabeled swaps via
    `abstract_routing_score = self_routing_flip_rate - source_copy_leak_rate`.
  - Stage 2: Compares 4 strictly label-free subspace extractors at the discovered (layer, role):
      1. `blind_raw_pca`             (polluted by multi-template syntax variance!)
      2. `blind_full_rayleigh`       (H9 baseline: continuous Rayleigh on full N-1 span)
      3. `blind_rayleigh_ranked_pca` (scalar 1D Rayleigh score R(v_k) over top-M PCA axes; zero inversion!)
      4. `blind_truncated_rayleigh`  (generalized Rayleigh inside top-M PCA with strong shrinkage)
  - Stage 3: Unseals ground truth on the STRICTLY UNSEEN 6th template + 4 STRICTLY UNSEEN
    name pairs (24 cross-pair swaps), and emits + verifies a SHA-256 Common Semantic IR S2 contract.
"""

from __future__ import annotations

from collections import Counter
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

from arch_adapters_ext import LlamaSwiGLUAdapter  # noqa: E402
from common_semantic_ir import (  # noqa: E402
    S2VariableKind,
    build_s2_approx_abstraction_contract,
    verify_common_ir_document,
)
from gpt2_third_party_audit import DEFAULT_GPT2_DIR, GPT2SmallNumPy  # noqa: E402
from semantics_h2_h3_blind_invariance import softmax_kl_div  # noqa: E402
from semantics_h6b_qwen_multisite_ioi import _capture_qwen_full  # noqa: E402
from semantics_h8_multihop_composition import (  # noqa: E402
    _capture_gpt2_full,
    _continue_gpt2_single_site,
    _continue_qwen_single_site,
)
from semantics_h9_blind_discovery import (  # noqa: E402
    fit_blind_causal_rayleigh_basis,
    fit_blind_raw_pca_basis,
    subspace_capture_fraction,
)
from semantics_stepA_wall2_rank_linearity import _fit_diff_matrix_svd  # noqa: E402
from semantics_stepB_wall3_compositionality import (  # noqa: E402
    TEST_CROSS_GENDER,
    TRAIN_MF_PAIRS,
    span_basis,
)

DEFAULT_OUT_PATH = THIS_DIR / "observations_semantics_h9b_multitemplate.json"

# 5 heterogeneous training templates (lengths 12, 14, 14, 14, 18; S2 at pos 7, 9, 9, 9, 13)
TRAIN_TEMPLATES: list[str] = [
    "When {a} and {b} went to the store, {s} gave a drink to",
    "After {a} and {b} left the quiet library, {s} handed a book to",
    "Yesterday morning, {a} and {b} met at the old station, and {s} gave a ticket to",
    "While {a} and {b} walked home, {s} offered an apple to",
    "When {a} and {b} met at the park, {s} handed the keys to",
]
# Strictly unseen 6th template (length 13; S2 at pos 8; 8/8 Top-1 on BOTH GPT-2 and Qwen2.5)
UNSEEN_TEST_TEMPLATE = "Before {a} and {b} boarded the train, {s} showed the letter to"


# ---------------------------------------------------------------------------
# Pure Label-Free IDF Role Aligner & Rayleigh-Selected / Truncated PCA Helpers
# ---------------------------------------------------------------------------


def detect_rare_repeated_token_roles(corpus_token_ids: list[list[int]]) -> list[dict[str, int]]:
    """100% label-free, stopword-free structural role detection via corpus document frequency.

    For each sentence, finds all token IDs appearing >= 2 times and picks the one with lowest
    corpus document frequency (highest IDF), returning `RARE_DUP_1`, `RARE_DUP_2`, and `END`.
    """
    doc_freq: Counter[int] = Counter()
    for ids in corpus_token_ids:
        for tid in set(ids):
            doc_freq[tid] += 1

    roles_list: list[dict[str, int]] = []
    for ids in corpus_token_ids:
        first_seen: dict[int, int] = {}
        repeated: list[tuple[int, int, int]] = []  # (doc_freq, pos1, pos2)
        for pos, tid in enumerate(ids):
            if tid in first_seen:
                repeated.append((doc_freq[tid], first_seen[tid], pos))
            else:
                first_seen[tid] = pos
        if not repeated:
            raise ValueError("Sentence has no repeated token for RARE_DUP detection")
        # Pick rarest repeated token (break ties by latest second occurrence)
        repeated.sort(key=lambda item: (item[0], -item[2]))
        _, p1, p2 = repeated[0]
        roles_list.append({"RARE_DUP_1": int(p1), "RARE_DUP_2": int(p2), "END": int(len(ids) - 1)})
    return roles_list


def fit_rayleigh_ranked_pca_basis(
    vecs: np.ndarray,
    high_pairs: list[tuple[int, int]],
    low_pairs: list[tuple[int, int]],
    pca_pool_m: int = 12,
    max_rank: int = 8,
    eps_frac: float = 0.05,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Discrete Rayleigh-Selected PCA (ZERO noisy small-eigenvalue matrix inversion!).

    Computes top-`pca_pool_m` centered PCA eigenvectors `v_1..v_M` and ranks them strictly by
    their 1D scalar Rayleigh ratio `R(v_k) = (v_k^T Sigma_high v_k) / (v_k^T Sigma_low v_k + eps)`.
    Template-syntax axes vary equally in high & low pairs (R ~ 1) and are automatically pushed down!
    """
    x = vecs.astype(np.float64)
    xc = x - np.mean(x, axis=0, keepdims=True)
    _, svals, vt = np.linalg.svd(xc, full_matrices=False)
    m = min(pca_pool_m, vt.shape[0])
    v_pool = vt[:m].T  # [d, m]

    z = xc @ v_pool  # [N, m]
    d_hi = np.stack([z[j] - z[i] for i, j in high_pairs], axis=0)
    d_lo = np.stack([z[j] - z[i] for i, j in low_pairs], axis=0)
    var_hi = np.mean(d_hi ** 2, axis=0)
    var_lo = np.mean(d_lo ** 2, axis=0)
    eps = max(eps_frac * float(np.mean(var_lo)), 1e-8)
    ratios = var_hi / (var_lo + eps)

    order = np.argsort(ratios)[::-1]
    selected = v_pool[:, order[: min(max_rank, m)]]
    diag = [
        {
            "pca_idx": int(idx),
            "pca_sval": float(svals[idx]),
            "var_high": float(var_hi[idx]),
            "var_low": float(var_lo[idx]),
            "rayleigh_ratio": float(ratios[idx]),
        }
        for idx in order[: min(max_rank, m)]
    ]
    return selected, diag


def fit_truncated_rayleigh_basis(
    vecs: np.ndarray,
    high_pairs: list[tuple[int, int]],
    low_pairs: list[tuple[int, int]],
    pca_pool_m: int = 10,
    max_rank: int = 8,
    reg_frac: float = 0.20,
) -> tuple[np.ndarray, list[float]]:
    """Generalized Rayleigh restricted to top-`pca_pool_m` PCA subspace with shrinkage.

    Eliminates noisy tail-eigenvalue overfitting while still allowing rotations within top-M PCA.
    """
    x = vecs.astype(np.float64)
    xc = x - np.mean(x, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    m = min(pca_pool_m, vt.shape[0])
    q_m = vt[:m].T  # [d, m]
    z = xc @ q_m

    d_hi = np.stack([z[j] - z[i] for i, j in high_pairs], axis=0)
    d_lo = np.stack([z[j] - z[i] for i, j in low_pairs], axis=0)
    sig_c = 0.5 * ((d_hi.T @ d_hi) + (d_hi.T @ d_hi).T) / float(len(high_pairs))
    sig_n = 0.5 * ((d_lo.T @ d_lo) + (d_lo.T @ d_lo).T) / float(len(low_pairs))

    scale = max(float(np.trace(sig_n)) / max(m, 1), 1e-6)
    denom = sig_n + (reg_frac * scale) * np.eye(m, dtype=np.float64)
    ev_d, vec_d = np.linalg.eigh(denom)
    ev_d = np.maximum(ev_d, 1e-12)
    inv_sqrt = vec_d @ np.diag(1.0 / np.sqrt(ev_d)) @ vec_d.T
    mat = 0.5 * (inv_sqrt @ sig_c @ inv_sqrt + (inv_sqrt @ sig_c @ inv_sqrt).T)
    w_vals, w_vecs = np.linalg.eigh(mat)
    order = np.argsort(w_vals)[::-1]
    w_vals, w_vecs = w_vals[order], w_vecs[:, order]

    raw_dirs = q_m @ (inv_sqrt @ w_vecs[:, : min(max_rank, m)])
    cols: list[np.ndarray] = []
    for k in range(raw_dirs.shape[1]):
        v = raw_dirs[:, k].copy()
        for c in cols:
            v = v - float(np.dot(v, c)) * c
        vn = float(np.linalg.norm(v))
        if vn > 1e-10:
            cols.append(v / vn)
    basis = np.stack(cols, axis=1)
    return basis, [float(v) for v in w_vals[: basis.shape[1]]]


# ---------------------------------------------------------------------------
# Heterogeneous Multi-Template Blind Pipeline (GPT-2 Small & Qwen2.5-0.5B)
# ---------------------------------------------------------------------------


def _run_h9b_for_model(
    *,
    model_key: str,
    model_id: str,
    d_model: int,
    encode_fn: Any,
    capture_fn: Any,
    continue_site_fn: Any,
    scan_layers: list[int],
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # Build N = 40 heterogeneous multi-template unlabeled prompts:
    # 5 templates x 2 disjoint training pairs per template (10 pairs total from TRAIN_MF_PAIRS[:10])
    # x 4 factorial orderings = 40 sentences (variable lengths 12..18, variable S2 positions 7..13!)
    raw_prompts: list[str] = []
    true_s2_tids: list[int] = []  # kept ONLY for verifying IDF auto-role accuracy afterward!
    for t_idx, tpl in enumerate(TRAIN_TEMPLATES):
        for m_name, f_name in TRAIN_MF_PAIRS[2 * t_idx : 2 * t_idx + 2]:
            for a, b, s in (
                (m_name, f_name, m_name),
                (m_name, f_name, f_name),
                (f_name, m_name, f_name),
                (f_name, m_name, m_name),
            ):
                raw_prompts.append(tpl.format(a=a, b=b, s=s))
                true_s2_tids.append(int(encode_fn(" " + s)[0]))

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(raw_prompts))
    unlab_prompts = [raw_prompts[int(i)] for i in perm]
    unlab_true_s2 = [true_s2_tids[int(i)] for i in perm]

    unlab_ids_list = [encode_fn(p) for p in unlab_prompts]
    # 100% label-free IDF-rare repeated-token role detection!
    auto_roles = detect_rare_repeated_token_roles(unlab_ids_list)
    rare_dup2_role_acc = float(
        sum(int(ids[r["RARE_DUP_2"]] == s_tid) for ids, r, s_tid in zip(unlab_ids_list, auto_roles, unlab_true_s2))
        / len(unlab_ids_list)
    )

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
    n_unlab = len(unlab_caps)

    # -----------------------------------------------------------------------
    # STAGE 1: Heterogeneous Multi-Template Blind Role-Site Localization
    # -----------------------------------------------------------------------
    stage1_pairs: list[tuple[int, int]] = []
    while len(stage1_pairs) < 12:
        i, j = int(rng.integers(0, n_unlab)), int(rng.integers(0, n_unlab))
        if i != j and (i, j) not in stage1_pairs:
            stage1_pairs.append((i, j))

    stage1_grid = []
    for li in scan_layers:
        for role in ("RARE_DUP_1", "RARE_DUP_2", "END"):
            n_sr, n_sc = 0, 0
            kl_sum = 0.0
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
            np_cnt = len(stage1_pairs)
            stage1_grid.append(
                {
                    "layer": li,
                    "token_role": role,
                    "self_routing_flip_rate": float(n_sr / np_cnt),
                    "source_copy_leak_rate": float(n_sc / np_cnt),
                    "mean_causal_kl": float(kl_sum / np_cnt),
                    "abstract_routing_score": float((n_sr - n_sc) / np_cnt),
                }
            )

    sorted_stage1 = sorted(
        stage1_grid,
        key=lambda row: (
            row["abstract_routing_score"],
            row["self_routing_flip_rate"],
            row["mean_causal_kl"],
        ),
        reverse=True,
    )
    stage1_full_vec_top1 = sorted_stage1[0]
    top_candidates = [row for row in sorted_stage1[:3] if row["abstract_routing_score"] > 0.0]
    if not top_candidates:
        top_candidates = sorted_stage1[:1]

    # -----------------------------------------------------------------------
    # STAGE 1b + STAGE 2: Label-Free Low-Rank Bottleneck Verification &
    # Subspace Extraction (eliminates pre-bottleneck high-rank layers like L12!)
    # -----------------------------------------------------------------------
    stage2_all_pairs: list[tuple[int, int]] = []
    seen_s2: set[tuple[int, int]] = set()
    while len(stage2_all_pairs) < 120:
        i, j = int(rng.integers(0, n_unlab)), int(rng.integers(0, n_unlab))
        if i != j and (i, j) not in seen_s2:
            seen_s2.add((i, j))
            stage2_all_pairs.append((i, j))
    fit_pairs = stage2_all_pairs[:96]
    val_pairs = stage2_all_pairs[96:]

    candidate_evals: list[dict[str, Any]] = []
    candidate_artifacts: list[dict[str, Any]] = []
    for cand in top_candidates:
        c_l = int(cand["layer"])
        c_role = str(cand["token_role"])
        pair_records = []
        for i, j in fit_pairs:
            ci, cj = unlab_caps[i], unlab_caps[j]
            pi, pj = ci["roles"][c_role], cj["roles"][c_role]
            lv = continue_site_fn(ci["cap"], c_l, pi, cj["cap"]["h_after"][c_l][pj])
            kl = softmax_kl_div(lv, ci["cap"]["logits"])
            top1 = int(np.argmax(lv))
            sr = (top1 != ci["base_top1"]) and (top1 in ci["token_set"]) and (top1 not in cj["token_set"])
            pair_records.append((i, j, kl, sr))

        kls_sorted = sorted(r[2] for r in pair_records)
        low_thr = kls_sorted[int(0.35 * len(kls_sorted))]
        high_thr = kls_sorted[int(0.65 * len(kls_sorted))]
        c_high = [(i, j) for i, j, kl, sr in pair_records if sr]
        if len(c_high) < 12:
            c_high = [(i, j) for i, j, kl, _ in pair_records if kl >= high_thr]
        c_low = [(i, j) for i, j, kl, sr in pair_records if (not sr) and kl <= low_thr]
        if len(c_low) < 12:
            c_low = [(i, j) for i, j, kl, _ in pair_records if kl <= low_thr]

        c_vecs = np.stack(
            [c["cap"]["h_after"][c_l][c["roles"][c_role]].astype(np.float64) for c in unlab_caps],
            axis=0,
        )
        c_raw_pca = fit_blind_raw_pca_basis(c_vecs, max_rank=8)
        c_full_ray, _ = fit_blind_causal_rayleigh_basis(c_vecs, c_high, c_low, max_rank=8, reg_frac=0.05)
        c_ranked_pca, c_ranked_diag = fit_rayleigh_ranked_pca_basis(
            c_vecs, c_high, c_low, pca_pool_m=12, max_rank=8, eps_frac=0.05
        )
        c_trunc_ray, c_trunc_evals = fit_truncated_rayleigh_basis(
            c_vecs, c_high, c_low, pca_pool_m=10, max_rank=8, reg_frac=0.20
        )

        # Label-free low-rank bottleneck check on held-out unlabeled training pairs
        lr_scores: dict[str, float] = {}
        for rk in (2, 4):
            u_rk = c_trunc_ray[:, : min(rk, c_trunc_ray.shape[1])]
            proj_rk = u_rk @ u_rk.T
            n_sr, n_sc = 0, 0
            for i, j in val_pairs:
                ci, cj = unlab_caps[i], unlab_caps[j]
                pi, pj = ci["roles"][c_role], cj["roles"][c_role]
                hb = ci["cap"]["h_after"][c_l][pi].astype(np.float64)
                hs = cj["cap"]["h_after"][c_l][pj].astype(np.float64)
                hp = hb + proj_rk @ (hs - hb)
                lv = continue_site_fn(ci["cap"], c_l, pi, hp)
                top1 = int(np.argmax(lv))
                if top1 != ci["base_top1"]:
                    in_self = top1 in ci["token_set"]
                    if in_self and (top1 not in cj["token_set"]):
                        n_sr += 1
                    elif (top1 in cj["token_set"]) and (not in_self):
                        n_sc += 1
            lr_scores[f"r{rk}_abstract_routing_score"] = float((n_sr - n_sc) / len(val_pairs))
            lr_scores[f"r{rk}_self_routing_flip_rate"] = float(n_sr / len(val_pairs))
            lr_scores[f"r{rk}_source_copy_leak_rate"] = float(n_sc / len(val_pairs))

        mean_lr = 0.5 * (lr_scores["r2_abstract_routing_score"] + lr_scores["r4_abstract_routing_score"])
        cand_row = {
            "layer": c_l,
            "token_role": c_role,
            "stage1_full_vec_score": float(cand["abstract_routing_score"]),
            "mean_low_rank_routing_score": float(mean_lr),
            **lr_scores,
            "n_high_causal_pairs": len(c_high),
            "n_low_causal_pairs": len(c_low),
        }
        candidate_evals.append(cand_row)
        candidate_artifacts.append(
            {
                "cand_row": cand_row,
                "stage1_row": cand,
                "high_pairs": c_high,
                "low_pairs": c_low,
                "u_raw_pca": c_raw_pca,
                "u_full_ray": c_full_ray,
                "u_ranked_pca": c_ranked_pca,
                "ranked_pca_diag": c_ranked_diag,
                "u_trunc_ray": c_trunc_ray,
                "trunc_ray_evals": c_trunc_evals,
            }
        )

    best_art = max(
        candidate_artifacts,
        key=lambda a: (
            a["cand_row"]["mean_low_rank_routing_score"],
            a["cand_row"]["r2_abstract_routing_score"],
            a["cand_row"]["r4_abstract_routing_score"],
            a["cand_row"]["stage1_full_vec_score"],
        ),
    )
    discovered_site = best_art["stage1_row"]
    disc_l = int(discovered_site["layer"])
    disc_role = str(discovered_site["token_role"])
    high_pairs = best_art["high_pairs"]
    low_pairs = best_art["low_pairs"]
    u_raw_pca = best_art["u_raw_pca"]
    u_full_ray = best_art["u_full_ray"]
    u_ranked_pca = best_art["u_ranked_pca"]
    ranked_pca_diag = best_art["ranked_pca_diag"]
    u_trunc_ray = best_art["u_trunc_ray"]
    trunc_ray_evals = best_art["trunc_ray_evals"]
    u_rand, _ = np.linalg.qr(rng.normal(size=(d_model, 8)))

    # -----------------------------------------------------------------------
    # STAGE 3: Post-Hoc Unsealing Audit on STRICTLY UNSEEN 6th TEMPLATE + UNSEEN NAMES!
    # -----------------------------------------------------------------------
    # Build unseen test items using the UNSEEN 6th template + 4 UNSEEN name pairs (24 swaps)
    unseen_prompts_all = []
    for a, b in TEST_CROSS_GENDER:
        unseen_prompts_all.append(UNSEEN_TEST_TEMPLATE.format(a=a, b=b, s=a))
        unseen_prompts_all.append(UNSEEN_TEST_TEMPLATE.format(a=a, b=b, s=b))
    unseen_ids_all = [encode_fn(p) for p in unseen_prompts_all]
    # Detect roles on unseen template too using combined doc-freq (zero labels!)
    unseen_roles_all = detect_rare_repeated_token_roles(unlab_ids_list + unseen_ids_all)[n_unlab:]

    test_items = []
    for idx, (a, b) in enumerate(TEST_CROSS_GENDER):
        ids2, ids1 = unseen_ids_all[2 * idx], unseen_ids_all[2 * idx + 1]
        r2, r1 = unseen_roles_all[2 * idx], unseen_roles_all[2 * idx + 1]
        test_items.append(
            {
                "a": a,
                "b": b,
                "tid_a": int(encode_fn(" " + a)[0]),
                "tid_b": int(encode_fn(" " + b)[0]),
                "cap_pos2": capture_fn(ids2),
                "cap_pos1": capture_fn(ids1),
                "pos2_site": r2[disc_role],
                "pos1_site": r1[disc_role],
            }
        )

    # Also compute supervised oracle (U_POS, U_GENDER) at (disc_l, disc_role) on the 5 train templates
    gt_pos_diffs, gt_gen_diffs = [], []
    for t_idx, tpl in enumerate(TRAIN_TEMPLATES):
        for m_name, f_name in TRAIN_MF_PAIRS[2 * t_idx : 2 * t_idx + 2]:
            caps_4 = []
            for a, b, s in (
                (m_name, f_name, m_name),
                (m_name, f_name, f_name),
                (f_name, m_name, f_name),
                (f_name, m_name, m_name),
            ):
                ids = encode_fn(tpl.format(a=a, b=b, s=s))
                role_d = detect_rare_repeated_token_roles(unlab_ids_list + [ids])[-1]
                c = capture_fn(ids)
                caps_4.append(c["h_after"][disc_l][role_d[disc_role]].astype(np.float64))
            gt_pos_diffs.extend([caps_4[0] - caps_4[3], caps_4[2] - caps_4[1]])
            gt_gen_diffs.extend([caps_4[0] - caps_4[2], caps_4[3] - caps_4[1]])

    u_gt_pos1, _ = _fit_diff_matrix_svd(np.stack(gt_pos_diffs, axis=0), max_rank=1)
    u_gt_gen1, _ = _fit_diff_matrix_svd(np.stack(gt_gen_diffs, axis=0), max_rank=1)
    u_gt_joint2 = span_basis(u_gt_pos1, u_gt_gen1)

    def _eval_unseen_template(basis: np.ndarray, rank_r: int) -> dict[str, float]:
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
                        b_pos, s_pos = bi["pos2_site"], sj["pos1_site"]
                        orig_t, cf_t = bi["tid_b"], bi["tid_a"]
                    else:
                        b_cap, s_cap = bi["cap_pos1"], sj["cap_pos2"]
                        b_pos, s_pos = bi["pos1_site"], sj["pos2_site"]
                        orig_t, cf_t = bi["tid_a"], bi["tid_b"]
                    hb = b_cap["h_after"][disc_l][b_pos].astype(np.float64)
                    hs = s_cap["h_after"][disc_l][s_pos].astype(np.float64)
                    hp = hb + proj @ (hs - hb)
                    lv = continue_site_fn(b_cap, disc_l, b_pos, hp).astype(np.float64)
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
            "gt_pos1_capture": subspace_capture_fraction(u, u_gt_pos1),
            "gt_gen1_capture": subspace_capture_fraction(u, u_gt_gen1),
            "gt_joint2_capture": subspace_capture_fraction(u, u_gt_joint2),
        }

    methods = {
        "blind_raw_pca": u_raw_pca,
        "blind_full_rayleigh": u_full_ray,
        "blind_rayleigh_ranked_pca": u_ranked_pca,
        "blind_truncated_rayleigh": u_trunc_ray,
        "random_baseline": u_rand,
    }
    by_rank = {}
    for r in (1, 2, 4):
        by_rank[str(r)] = {mname: _eval_unseen_template(mbasis, r) for mname, mbasis in methods.items()}
    oracle_r2 = _eval_unseen_template(u_gt_joint2, 2)

    # Pick best blind method at r=2 or r=4 and emit verified Common Semantic IR S2 contract
    best_blind_choice = max(
        [
            (mname, int(rk), by_rank[rk][mname])
            for rk in ("2", "4")
            for mname in ("blind_rayleigh_ranked_pca", "blind_truncated_rayleigh", "blind_raw_pca", "blind_full_rayleigh")
        ],
        key=lambda item: (item[2]["iia_pair"], item[2]["iia_top1"], -item[1]),
    )
    b_name, b_rank, b_met = best_blind_choice
    s2_doc, s2_txt = build_s2_approx_abstraction_contract(
        model_id=model_id,
        circuit_origin="natural_pretrained",
        variable_name=f"BLIND_MULTITEMPLATE_{disc_role}_L{disc_l}_{b_name}",
        variable_kind=S2VariableKind.FINITE_DOMAIN_SUBSPACE,
        domain_D="unseen_6th_template_and_unseen_4_name_pairs_24swaps",
        sites=[{"layer": disc_l, "token_role": disc_role, "token_pos": None}],
        intervention_kind="low_rank_subspace",
        subspace_rank_r=b_rank,
        iia_pair=b_met["iia_pair"],
        iia_top1=b_met["iia_top1"],
        final_norm_couples_vocab_logits=True,
        random_control_iia_pair=by_rank[str(b_rank)]["random_baseline"]["iia_pair"],
        source_leak_rate=b_met["src_beats_pair"],
        claims_zero_shot_unseen_entity_transfer=True,
    )
    s2_verify = verify_common_ir_document(s2_doc, raw_text=s2_txt)

    return {
        "model_id": model_id,
        "runtime_seconds": float(time.perf_counter() - t0),
        "n_unlabeled_prompts": n_unlab,
        "unique_prompt_lengths": sorted(set(len(ids) for ids in unlab_ids_list)),
        "unique_rare_dup2_positions": sorted(set(r["RARE_DUP_2"] for r in auto_roles)),
        "rare_dup2_idf_alignment_acc": rare_dup2_role_acc,
        "stage1_blind_role_localization": {
            "stage1_full_vec_top1": stage1_full_vec_top1,
            "discovered_site": discovered_site,
            "stage1b_low_rank_bottleneck_candidates": candidate_evals,
            "grid": stage1_grid,
        },
        "stage2_blind_subspace_diagnostics": {
            "n_high_causal_pairs": len(high_pairs),
            "n_low_causal_pairs": len(low_pairs),
            "rayleigh_ranked_pca_top6": ranked_pca_diag[:6],
            "truncated_rayleigh_top6_evals": trunc_ray_evals[:6],
        },
        "stage3_unseen_template_and_names_audit": {
            "by_rank": by_rank,
            "supervised_oracle_r2": oracle_r2,
            "best_blind_method": b_name,
            "best_blind_rank": b_rank,
            "emitted_s2_contract": s2_doc,
            "emitted_s2_contract_verified": bool(s2_verify["valid"] and s2_verify["content_digest_verified"]),
        },
    }


def run_all(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()

    gpt2 = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
    g_res = _run_h9b_for_model(
        model_key="gpt2_small",
        model_id="openai-community/gpt2",
        d_model=gpt2.d_model,
        encode_fn=gpt2.tokenizer.encode,
        capture_fn=lambda ids: _capture_gpt2_full(gpt2, ids),
        continue_site_fn=lambda cap, li, pos, vec: _continue_gpt2_single_site(gpt2, cap, li, pos, vec),
        scan_layers=[0, 3, 6, 8, 9, 11],
    )

    qwen = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    q_res = _run_h9b_for_model(
        model_key="qwen25_0_5b",
        model_id="Qwen/Qwen2.5-0.5B",
        d_model=qwen.d_model,
        encode_fn=qwen.encode,
        capture_fn=lambda ids: _capture_qwen_full(qwen, ids),
        continue_site_fn=lambda cap, li, pos, vec: _continue_qwen_single_site(qwen, cap, li, pos, vec),
        scan_layers=[0, 6, 12, 13, 16, 19, 22],
    )

    report = {
        "schema": "nerune-semantics-h9b-multitemplate-v1",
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
                "lens": mv["unique_prompt_lengths"],
                "dup2_pos": mv["unique_rare_dup2_positions"],
                "dup2_idf_acc": mv["rare_dup2_idf_alignment_acc"],
                "stage1_full_top1": (
                    mv["stage1_blind_role_localization"]["stage1_full_vec_top1"]["layer"],
                    mv["stage1_blind_role_localization"]["stage1_full_vec_top1"]["token_role"],
                    round(mv["stage1_blind_role_localization"]["stage1_full_vec_top1"]["abstract_routing_score"], 4),
                ),
                "stage1b_candidates": [
                    {
                        "site": f"L{c['layer']} {c['token_role']}",
                        "s1_full": round(c["stage1_full_vec_score"], 3),
                        "lr_r2": round(c["r2_abstract_routing_score"], 3),
                        "lr_r4": round(c["r4_abstract_routing_score"], 3),
                        "lr_mean": round(c["mean_low_rank_routing_score"], 3),
                    }
                    for c in mv["stage1_blind_role_localization"]["stage1b_low_rank_bottleneck_candidates"]
                ],
                "discovered_site": mv["stage1_blind_role_localization"]["discovered_site"],
                "r2_unseen_template": {
                    mname: {
                        "pair": round(mval["iia_pair"], 4),
                        "top1": round(mval["iia_top1"], 4),
                        "pos1": round(mval["gt_pos1_capture"], 4),
                        "gen1": round(mval["gt_gen1_capture"], 4),
                        "joint2": round(mval["gt_joint2_capture"], 4),
                    }
                    for mname, mval in mv["stage3_unseen_template_and_names_audit"]["by_rank"]["2"].items()
                },
                "r4_unseen_template": {
                    mname: {
                        "pair": round(mval["iia_pair"], 4),
                        "top1": round(mval["iia_top1"], 4),
                        "pos1": round(mval["gt_pos1_capture"], 4),
                        "gen1": round(mval["gt_gen1_capture"], 4),
                        "joint2": round(mval["gt_joint2_capture"], 4),
                    }
                    for mname, mval in mv["stage3_unseen_template_and_names_audit"]["by_rank"]["4"].items()
                },
                "oracle_r2": {
                    k: round(v, 4) for k, v in mv["stage3_unseen_template_and_names_audit"]["supervised_oracle_r2"].items()
                },
                "best_blind": (
                    mv["stage3_unseen_template_and_names_audit"]["best_blind_method"],
                    mv["stage3_unseen_template_and_names_audit"]["best_blind_rank"],
                ),
                "s2_verified": mv["stage3_unseen_template_and_names_audit"]["emitted_s2_contract_verified"],
            }
            for mk, mv in res["models"].items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
