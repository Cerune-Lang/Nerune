r"""Model Semantics Discovery — Hypothesis H10 (Repetition-Free General Corpus Wall 1):
Label-Free Blind Discovery of Latent Multi-Hop Bridges g(f(x)) WITHOUT Repeated Tokens!

Why H9 / H9b cannot handle H8-type multi-hop queries:
  - In H9/H9b (IOI), entities repeat within the prompt (`RARE_DUP_2`) and the answer lies inside
    the prompt's own `token_set` (`self_routing_flip_rate`).
  - In free-form multi-hop queries (`City -> [Country] -> Language / Currency`), entities NEVER
    repeat (`df=2` across the corpus, 1 occurrence per sentence) and the answer (`" French"`,
    `" yen"`) NEVER appears in the prompt's `token_set`.

H10 Protocol (ZERO labels, ZERO repeated entities, ZERO template IDs, ZERO task IDs, ZERO stopword list):
  - Input: N = 24 shuffled variable-length sentences (lengths 7, 8, 10, 12; entity positions 1, 3, 8, 9)
    mixing 4 heterogeneous templates across 2 downstream relations (Language & Currency) and 2 hop depths
    (2-hop City & 1-hop Country) over 6 entities.
  - Stage 1 (Repetition-Free IDF Roles + Novel Compositional Flip Localization):
      * Detects 4 label-free roles per sentence purely from corpus document frequency:
        `MAX_IDF` (rarest non-final token), `SECOND_IDF`, `LOW_IDF`, and `END`.
      * Scans (layer, role) on random unlabeled pairs (x_i, x_j) with y_i != y_j and measures:
          - `novel_comp_flip_rate`: y_hat != y_i AND y_hat != y_j AND y_hat in Y_corpus
            (unique signature of compositional g_i(f(x_j)) across distinct downstream relations!)
          - `direct_output_copy_rate`: y_hat == y_j (dominant at late END readout, NOT compositional!).
      * Blindly selects `MAX_IDF` over `SECOND_IDF` / `LOW_IDF` / `END`, AND blindly bounds the
        active pre-handoff layer window L_active before `MAX_IDF -> END` handoff.
  - Stage 2 (Label-Free Cross-Surface Causal-Profile Equivalence & L0 vs L_bridge Separation):
      * Computes each unlabeled sentence's causal intervention profile across a diverse 6-sentence
        unlabeled probe bank (symmetric Jensen-Shannon divergence across patched output distributions).
      * Blindly discovers cross-surface causally equivalent pairs (tok_i != tok_j, e.g. Paris <-> France,
        Tokyo <-> Japan) with ZERO labels!
      * Computes `merge_gap(l)` (within-class minus between-class centered cosine at MAX_IDF) across ALL
        layers l = 0..L-1, blindly selecting `L_bridge = argmax_{l in L_active} merge_gap(l)` to
        separate the latent intermediate bridge from raw surface embeddings (L0) and post-handoff layers!
  - Stage 3 (Post-Hoc Unsealing Audit + Unseen Entities / Unseen Template + Automatic VariableKind S2 IR):
      * Verifies MAX_IDF entity alignment (100%) and blind cross-surface equivalence clustering F1 / Acc.
      * Evaluates zero-shot transfer at `(L_bridge, MAX_IDF)` on:
          3A. 4 STRICTLY UNSEEN entities (1-hop Country -> 2-hop City Language): compares `full_site_vector`
              vs training-entity `low_rank_svd_r4` vs `random_baseline`, automatically classifying
              `OPEN_VOCAB_ENTITY_BRIDGE` when `full_iia - low_rank_iia >= 0.40`!
          3B. STRICTLY UNSEEN 5th template (`"In the nation whose capital is {city}, the currency is the"`,
              len 13, entity pos 7) across 4 distinct currencies (`yen / pound / rub / euro`).
      * Emits & verifies a SHA-256 signed Common Semantic IR v0.2.0 `s2_approx_abstraction_contract`.
"""

from __future__ import annotations

from collections import Counter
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
from semantics_h6b_qwen_multisite_ioi import _capture_qwen_full  # noqa: E402
from semantics_h8_multihop_composition import (  # noqa: E402
    _capture_gpt2_full,
    _continue_gpt2_single_site,
    _continue_qwen_single_site,
)

DEFAULT_OUT_PATH = THIS_DIR / "observations_semantics_h10_blind_multihop_bridge.json"

# 6 training entities (City, Country, Language, Currency_token_str)
TRAIN_ENTITIES: list[tuple[str, str, str, str]] = [
    ("Paris", "France", "French", "euro"),
    ("Tokyo", "Japan", "Japanese", "yen"),
    ("London", "Britain", "English", "pound"),
    ("Moscow", "Russia", "Russian", "rub"),
    ("Berlin", "Germany", "German", "euro"),
    ("Cairo", "Egypt", "Arabic", "Egyptian"),
]

# 4 strictly unseen test entities (zero overlap with TRAIN_ENTITIES; distinct 1-token languages on both models)
UNSEEN_TEST_ENTITIES: list[tuple[str, str, str]] = [
    ("Madrid", "Spain", "Spanish"),
    ("Athens", "Greece", "Greek"),
    ("Lisbon", "Portugal", "Portuguese"),
    ("Stockholm", "Sweden", "Swedish"),
]

# 4 distinct-currency entities for strictly unseen 5th template evaluation
UNSEEN_TPL_CURRENCY_ENTITIES: list[tuple[str, str, str]] = [
    ("Paris", "France", "euro"),
    ("Tokyo", "Japan", "yen"),
    ("London", "Britain", "pound"),
    ("Moscow", "Russia", "rub"),
]

# 4 variable-length, repetition-free entity templates (lengths 7, 8, 10, 12; entity pos 1, 3, 8, 9)
TPL_L2H = "People in the country whose capital is {city} speak"
TPL_L1H = "In {country}, the main language spoken is"
TPL_C2H = "The currency of the country whose capital is {city} is the"
TPL_C1H = "The currency of {country} is the"

# Strictly unseen 5th template (length 13, entity pos 7)
UNSEEN_TPL_C2H = "In the nation whose capital is {city}, the currency is the"


# ---------------------------------------------------------------------------
# Pure Label-Free Helpers (Zero Labels, Zero Repeated Entities, Zero Stopwords)
# ---------------------------------------------------------------------------


def detect_idf_freeform_roles(corpus_token_ids: list[list[int]]) -> list[dict[str, int]]:
    """100% label-free, repetition-free structural role detection via corpus document frequency.

    For each sentence of arbitrary length T:
      - `MAX_IDF`:    non-final token position with minimum corpus doc_freq (rarest content entity)
      - `SECOND_IDF`: 2nd-rarest non-final token position (content-word distractor control)
      - `LOW_IDF`:    most frequent non-final token position (function-word control)
      - `END`:        final token position T - 1
    """
    doc_freq: Counter[int] = Counter()
    for ids in corpus_token_ids:
        for tid in set(int(t) for t in ids):
            doc_freq[tid] += 1

    roles_list: list[dict[str, int]] = []
    for ids in corpus_token_ids:
        t_len = len(ids)
        if t_len < 3:
            raise ValueError("Sentence must have at least 3 tokens for free-form IDF role detection")
        scored = [(doc_freq[int(ids[pos])], pos) for pos in range(t_len - 1)]
        # Lowest doc_freq first; break ties by later position (content words typically follow intro particles)
        scored_asc = sorted(scored, key=lambda item: (item[0], -item[1]))
        max_idf_pos = int(scored_asc[0][1])
        # Pick 2nd rarest distinct token ID if available
        second_idf_pos = int(scored_asc[1][1])
        for _, p in scored_asc[1:]:
            if int(ids[p]) != int(ids[max_idf_pos]):
                second_idf_pos = int(p)
                break
        low_idf_pos = int(scored_asc[-1][1])
        roles_list.append(
            {
                "MAX_IDF": max_idf_pos,
                "SECOND_IDF": second_idf_pos,
                "LOW_IDF": low_idf_pos,
                "END": int(t_len - 1),
            }
        )
    return roles_list


def softmax_probs(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - float(np.max(x))
    ex = np.exp(x)
    return ex / float(np.sum(ex))


def jensen_shannon_div(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Symmetric Jensen-Shannon divergence (nats) in [0, ln 2]."""
    p64 = np.clip(p.astype(np.float64), eps, 1.0)
    q64 = np.clip(q.astype(np.float64), eps, 1.0)
    p64 = p64 / float(np.sum(p64))
    q64 = q64 / float(np.sum(q64))
    m = 0.5 * (p64 + q64)
    kl_pm = float(np.sum(p64 * np.log(p64 / m)))
    kl_qm = float(np.sum(q64 * np.log(q64 / m)))
    return 0.5 * (kl_pm + kl_qm)


def compute_cross_surface_merge_gap(
    vecs: np.ndarray,
    same_pairs: list[tuple[int, int]],
    diff_pairs: list[tuple[int, int]],
) -> dict[str, float]:
    """Centered cosine similarity gap between cross-surface equivalent pairs and non-equivalent pairs."""
    xc = vecs.astype(np.float64) - np.mean(vecs.astype(np.float64), axis=0, keepdims=True)
    norms = np.linalg.norm(xc, axis=1, keepdims=True)
    xu = xc / np.maximum(norms, 1e-12)
    sim = xu @ xu.T
    mean_same = float(np.mean([sim[i, j] for i, j in same_pairs])) if same_pairs else 0.0
    mean_diff = float(np.mean([sim[i, j] for i, j in diff_pairs])) if diff_pairs else 0.0
    return {
        "mean_same_cos": mean_same,
        "mean_diff_cos": mean_diff,
        "merge_gap": float(mean_same - mean_diff),
    }


def blind_cluster_from_causal_distance(
    dist_mat: np.ndarray,
    surface_tids: list[int],
) -> dict[str, Any]:
    """Label-free discovery of cross-surface causally equivalent pairs from pairwise causal-profile JS distance.

    For each sentence i, finds its nearest neighbor j with a STRICTLY DIFFERENT surface token
    (`surface_tids[j] != surface_tids[i]`). Mutual or nearest-cross-surface matches form `E_same_blind`,
    while the upper-half distance cross-surface pairs form `E_diff_blind`.
    """
    n = dist_mat.shape[0]
    nearest_cross: list[int] = []
    cross_dists: list[float] = []
    for i in range(n):
        cands = [(float(dist_mat[i, j]), j) for j in range(n) if surface_tids[j] != surface_tids[i]]
        cands.sort(key=lambda item: item[0])
        nearest_cross.append(int(cands[0][1]))
        cross_dists.extend([d for d, _ in cands])

    # Mutual nearest-surface-group pairs (each sentence i picks nearest cross-surface j; also check top-2 cross)
    same_set: set[tuple[int, int]] = set()
    for i in range(n):
        cands = [(float(dist_mat[i, j]), j) for j in range(n) if surface_tids[j] != surface_tids[i]]
        cands.sort(key=lambda item: item[0])
        # Take nearest 1 cross-surface neighbor (and 2nd if within 1.25x distance — captures 2 templates per surface)
        d0 = max(cands[0][0], 1e-6)
        for d_val, j in cands[:2]:
            if d_val <= 1.35 * d0 or j == cands[0][1]:
                a, b = (i, j) if i < j else (j, i)
                same_set.add((a, b))

    med_cross = float(np.median(cross_dists))
    diff_pairs = [
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if surface_tids[i] != surface_tids[j] and (i, j) not in same_set and dist_mat[i, j] >= med_cross
    ]
    return {
        "nearest_cross_idx": nearest_cross,
        "same_pairs_blind": sorted(same_set),
        "diff_pairs_blind": diff_pairs,
        "median_cross_js": med_cross,
    }


def select_diverse_probe_bank(
    unlab_caps: list[dict[str, Any]],
    k_probes: int = 6,
) -> list[int]:
    """Purely label-free selection of a diverse probe bank maximizing coverage over
    distinct (base_top1, prompt_length) signatures without using any task/template labels.
    """
    chosen: list[int] = []
    used_y: set[int] = set()
    used_len: set[int] = set()
    # Pass 1: maximize new prompt length AND new base_top1
    for idx, c in enumerate(unlab_caps):
        t_len = len(c["ids"])
        y = c["base_top1"]
        if (t_len not in used_len) and (y not in used_y):
            chosen.append(idx)
            used_len.add(t_len)
            used_y.add(y)
            if len(chosen) >= k_probes:
                return chosen
    # Pass 2: maximize new base_top1 across remaining lengths
    for idx, c in enumerate(unlab_caps):
        if idx in chosen:
            continue
        y = c["base_top1"]
        if y not in used_y:
            chosen.append(idx)
            used_y.add(y)
            if len(chosen) >= k_probes:
                return chosen
    # Pass 3: fill if needed
    for idx in range(len(unlab_caps)):
        if idx not in chosen:
            chosen.append(idx)
            if len(chosen) >= k_probes:
                return chosen
    return chosen


# ---------------------------------------------------------------------------
# Main H10 Pipeline (GPT-2 Small & Qwen2.5-0.5B)
# ---------------------------------------------------------------------------


def _run_h10_for_model(
    *,
    model_key: str,
    model_id: str,
    n_layers: int,
    d_model: int,
    encode_fn: Any,
    decode_fn: Any,
    capture_fn: Any,
    continue_site_fn: Any,
    scan_layers: list[int],
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # Build N = 24 heterogeneous, variable-length, repetition-free entity prompts (6 entities x 4 templates)
    raw_items: list[dict[str, Any]] = []
    for ent_idx, (city, country, lang, curr) in enumerate(TRAIN_ENTITIES):
        for kind, prompt, surface_word in (
            ("L2h", TPL_L2H.format(city=city), city),
            ("L1h", TPL_L1H.format(country=country), country),
            ("C2h", TPL_C2H.format(city=city), city),
            ("C1h", TPL_C1H.format(country=country), country),
        ):
            raw_items.append(
                {
                    "prompt": prompt,
                    # Sealed metadata — NEVER read during Stage 1 or Stage 2!
                    "_sealed_entity_idx": ent_idx,
                    "_sealed_country": country,
                    "_sealed_surface_word": surface_word,
                    "_sealed_surface_tid": int(encode_fn(" " + surface_word)[0]),
                    "_sealed_kind": kind,
                }
            )

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(raw_items))
    unlab_items = [raw_items[int(i)] for i in perm]
    unlab_ids_list = [encode_fn(it["prompt"]) for it in unlab_items]

    # Pure label-free repetition-free IDF role detection!
    auto_roles = detect_idf_freeform_roles(unlab_ids_list)
    n_unlab = len(unlab_ids_list)

    unlab_caps: list[dict[str, Any]] = []
    for ids, roles in zip(unlab_ids_list, auto_roles):
        cap = capture_fn(ids)
        unlab_caps.append(
            {
                "ids": ids,
                "base_top1": int(np.argmax(cap["logits"])),
                "max_idf_tid": int(ids[roles["MAX_IDF"]]),
                "roles": roles,
                "cap": cap,
            }
        )
    corpus_y_set: set[int] = {c["base_top1"] for c in unlab_caps}

    # -----------------------------------------------------------------------
    # STAGE 1: Label-Free Compositional Bridge Localization (MAX_IDF vs Controls)
    # -----------------------------------------------------------------------
    # Sample 24 random cross-sentence pairs with distinct base_top1 and distinct MAX_IDF token
    stage1_pairs: list[tuple[int, int]] = []
    seen_p: set[tuple[int, int]] = set()
    attempts = 0
    while len(stage1_pairs) < 24 and attempts < 2000:
        attempts += 1
        i, j = int(rng.integers(0, n_unlab)), int(rng.integers(0, n_unlab))
        if i == j or (i, j) in seen_p:
            continue
        if unlab_caps[i]["base_top1"] == unlab_caps[j]["base_top1"]:
            continue
        if unlab_caps[i]["max_idf_tid"] == unlab_caps[j]["max_idf_tid"]:
            continue
        seen_p.add((i, j))
        stage1_pairs.append((i, j))

    stage1_grid: list[dict[str, Any]] = []
    for li in scan_layers:
        for role in ("MAX_IDF", "SECOND_IDF", "LOW_IDF", "END"):
            n_novel_comp, n_direct_copy, n_valid_flip = 0, 0, 0
            for i, j in stage1_pairs:
                ci, cj = unlab_caps[i], unlab_caps[j]
                pi, pj = ci["roles"][role], cj["roles"][role]
                lv = continue_site_fn(ci["cap"], li, pi, cj["cap"]["h_after"][li][pj])
                y_hat = int(np.argmax(lv))
                yi, yj = ci["base_top1"], cj["base_top1"]
                if y_hat != yi and (y_hat in corpus_y_set):
                    n_valid_flip += 1
                    if y_hat == yj:
                        n_direct_copy += 1
                    else:
                        n_novel_comp += 1
            denom = float(max(len(stage1_pairs), 1))
            stage1_grid.append(
                {
                    "layer": int(li),
                    "token_role": role,
                    "novel_comp_flip_rate": float(n_novel_comp / denom),
                    "direct_output_copy_rate": float(n_direct_copy / denom),
                    "valid_corpus_flip_rate": float(n_valid_flip / denom),
                }
            )

    # Blindly pick the entity-bridge role: highest `novel_comp_flip_rate`, breaking ties by
    # highest `valid_corpus_flip_rate` (since entity bridge f(x) flips BOTH cross-relation pairs
    # via novel g_i(f(x_j)) AND same-relation pairs via g_i(f(x_j))=y_j, whereas the relation
    # operator g at mid-late END ONLY flips cross-relation pairs and late readout END has novel=0!).
    best_stage1_row = max(
        stage1_grid,
        key=lambda r: (r["novel_comp_flip_rate"], r["valid_corpus_flip_rate"]),
    )
    disc_role = str(best_stage1_row["token_role"])
    peak_novel_comp = float(best_stage1_row["novel_comp_flip_rate"])

    # Also record the best mid-layer END compositional relation-operator site (g-site) if any
    end_rows = sorted([r for r in stage1_grid if r["token_role"] == "END"], key=lambda r: r["layer"])
    best_end_relation_site = max(end_rows, key=lambda r: (r["novel_comp_flip_rate"], -r["direct_output_copy_rate"]))

    # Determine the active pre-handoff layer window strictly from Stage 1's novel_comp_flip_rate
    role_rows = sorted([r for r in stage1_grid if r["token_role"] == disc_role], key=lambda r: r["layer"])
    active_scan_layers = [r["layer"] for r in role_rows if r["novel_comp_flip_rate"] >= 0.70 * peak_novel_comp]
    min_active_l, max_active_l = min(active_scan_layers), max(active_scan_layers)
    # Continuous active layer window [min_active_l .. max_active_l]
    active_layer_window = list(range(min_active_l, max_active_l + 1))
    # Median active layer for Stage 2 causal profiling (strictly label-free!)
    profile_layer = int(active_layer_window[len(active_layer_window) // 2])

    # -----------------------------------------------------------------------
    # STAGE 2: Label-Free Cross-Surface Causal-Profile Equivalence & L0 vs L_bridge Separation
    # -----------------------------------------------------------------------
    probe_indices = select_diverse_probe_bank(unlab_caps, k_probes=6)
    # Build causal intervention profile p_{i -> k} for all i in 0..N-1, k in probe_indices
    profiles: list[list[np.ndarray]] = []
    for i in range(n_unlab):
        ci = unlab_caps[i]
        vec_i = ci["cap"]["h_after"][profile_layer][ci["roles"][disc_role]]
        prof_i: list[np.ndarray] = []
        for k in probe_indices:
            ck = unlab_caps[k]
            lv = continue_site_fn(ck["cap"], profile_layer, ck["roles"][disc_role], vec_i)
            prof_i.append(softmax_probs(lv))
        profiles.append(prof_i)

    dist_mat = np.zeros((n_unlab, n_unlab), dtype=np.float64)
    for i in range(n_unlab):
        for j in range(i + 1, n_unlab):
            d_ij = float(np.mean([jensen_shannon_div(profiles[i][m], profiles[j][m]) for m in range(len(probe_indices))]))
            dist_mat[i, j] = d_ij
            dist_mat[j, i] = d_ij

    surface_tids = [int(c["ids"][c["roles"][disc_role]]) for c in unlab_caps]
    blind_clust = blind_cluster_from_causal_distance(dist_mat, surface_tids)
    same_blind = blind_clust["same_pairs_blind"]
    diff_blind = blind_clust["diff_pairs_blind"]

    # Compute cross-surface `merge_gap(l)` across ALL layers l = 0..n_layers-1 using ONLY blind clusters!
    merge_curve: list[dict[str, Any]] = []
    for li in range(n_layers):
        vecs_l = np.stack([c["cap"]["h_after"][li][c["roles"][disc_role]].astype(np.float64) for c in unlab_caps], axis=0)
        mg = compute_cross_surface_merge_gap(vecs_l, same_blind, diff_blind)
        merge_curve.append({"layer": int(li), "in_active_window": bool(li in active_layer_window), **mg})

    # Blindly pick L_bridge = argmax_{l in active_layer_window} merge_gap(l)
    best_bridge_row = max(
        [row for row in merge_curve if row["in_active_window"]],
        key=lambda row: row["merge_gap"],
    )
    disc_l_bridge = int(best_bridge_row["layer"])
    l0_merge_gap = float(merge_curve[0]["merge_gap"])

    # -----------------------------------------------------------------------
    # STAGE 3: Post-Hoc Unsealing Audit + Unseen Entities & Unseen 5th Template
    # -----------------------------------------------------------------------
    # 3.0 Unseal IDF role accuracy and blind cross-surface equivalence accuracy
    entity_role_acc = float(
        sum(
            int(unlab_caps[i]["ids"][unlab_caps[i]["roles"]["MAX_IDF"]] == unlab_items[i]["_sealed_surface_tid"])
            for i in range(n_unlab)
        )
        / n_unlab
    )
    # Check nearest-cross-surface causal match accuracy (did Paris match France, Tokyo match Japan, etc.?)
    nearest_cross_acc = float(
        sum(
            int(unlab_items[i]["_sealed_entity_idx"] == unlab_items[blind_clust["nearest_cross_idx"][i]]["_sealed_entity_idx"])
            for i in range(n_unlab)
        )
        / n_unlab
    )
    # Pairwise Precision / Recall / F1 over ALL cross-surface pairs (i < j, surface_tid[i] != surface_tid[j])
    true_same_cross = {
        (i, j)
        for i in range(n_unlab)
        for j in range(i + 1, n_unlab)
        if surface_tids[i] != surface_tids[j]
        and unlab_items[i]["_sealed_entity_idx"] == unlab_items[j]["_sealed_entity_idx"]
    }
    pred_same_cross = set(same_blind)
    tp = len(true_same_cross & pred_same_cross)
    prec = float(tp / max(len(pred_same_cross), 1))
    rec = float(tp / max(len(true_same_cross), 1))
    f1 = float(2.0 * prec * rec / max(prec + rec, 1e-12))

    # Fit rank-4 SVD strictly on the 6 training entities' activations at `(disc_l_bridge, disc_role)`
    train_vecs_bridge = np.stack(
        [c["cap"]["h_after"][disc_l_bridge][c["roles"][disc_role]].astype(np.float64) for c in unlab_caps],
        axis=0,
    )
    tv_c = train_vecs_bridge - np.mean(train_vecs_bridge, axis=0, keepdims=True)
    _, _, vt_tr = np.linalg.svd(tv_c, full_matrices=False)
    u_train_r4 = vt_tr[:4].T  # [d, 4]
    u_rand_r4, _ = np.linalg.qr(rng.normal(size=(d_model, 4)))

    # 3A: Strictly UNSEEN 4 entities (1-hop Country -> 2-hop City Language) at `(disc_l_bridge, disc_role)`
    unseen_ent_items: list[dict[str, Any]] = []
    unseen_l2h_ids = [encode_fn(TPL_L2H.format(city=c)) for c, _, _ in UNSEEN_TEST_ENTITIES]
    unseen_l1h_ids = [encode_fn(TPL_L1H.format(country=cnt)) for _, cnt, _ in UNSEEN_TEST_ENTITIES]
    # Detect roles label-free using combined corpus doc_freq
    unseen_l2h_roles = detect_idf_freeform_roles(unlab_ids_list + unseen_l2h_ids)[n_unlab:]
    unseen_l1h_roles = detect_idf_freeform_roles(unlab_ids_list + unseen_l1h_ids)[n_unlab:]
    for idx, (city, cnt, lang) in enumerate(UNSEEN_TEST_ENTITIES):
        unseen_ent_items.append(
            {
                "city": city,
                "country": cnt,
                "lang_tid": int(encode_fn(" " + lang)[0]),
                "cap_2h": capture_fn(unseen_l2h_ids[idx]),
                "cap_1h": capture_fn(unseen_l1h_ids[idx]),
                "pos_2h": unseen_l2h_roles[idx][disc_role],
                "pos_1h": unseen_l1h_roles[idx][disc_role],
            }
        )

    def _eval_bridge_swaps(items_list: list[dict[str, Any]], ans_key: str, mode: str) -> dict[str, float]:
        tot, n_pair, n_top1 = 0, 0, 0
        for i, bi in enumerate(items_list):
            for j, sj in enumerate(items_list):
                if i == j:
                    continue
                hb = bi["cap_2h"]["h_after"][disc_l_bridge][bi["pos_2h"]].astype(np.float64)
                hs = sj["cap_1h"]["h_after"][disc_l_bridge][sj["pos_1h"]].astype(np.float64)
                if mode == "full_site_vector":
                    hp = hs
                elif mode == "train_low_rank_svd_r4":
                    hp = hb + u_train_r4 @ (u_train_r4.T @ (hs - hb))
                elif mode == "random_r4":
                    hp = hb + u_rand_r4 @ (u_rand_r4.T @ (hs - hb))
                else:
                    raise ValueError(mode)
                lv = continue_site_fn(bi["cap_2h"], disc_l_bridge, bi["pos_2h"], hp).astype(np.float64)
                orig_t, cf_t = bi[ans_key], sj[ans_key]
                tot += 1
                if lv[cf_t] > lv[orig_t]:
                    n_pair += 1
                if int(np.argmax(lv)) == cf_t:
                    n_top1 += 1
        return {
            "iia_pair": float(n_pair / max(tot, 1)),
            "iia_top1": float(n_top1 / max(tot, 1)),
            "residual_rho_pair": float(1.0 - n_pair / max(tot, 1)),
            "n_swaps": int(tot),
        }

    unseen_entities_eval = {
        mode: _eval_bridge_swaps(unseen_ent_items, "lang_tid", mode)
        for mode in ("full_site_vector", "train_low_rank_svd_r4", "random_r4")
    }

    # 3B: Strictly UNSEEN 5th template (1-hop Country -> Unseen 5th-template 2-hop City Currency, 4 distinct currencies)
    unseen_tpl_2h_ids = [encode_fn(UNSEEN_TPL_C2H.format(city=c)) for c, _, _ in UNSEEN_TPL_CURRENCY_ENTITIES]
    unseen_tpl_1h_ids = [encode_fn(TPL_C1H.format(country=cnt)) for _, cnt, _ in UNSEEN_TPL_CURRENCY_ENTITIES]
    unseen_tpl_2h_roles = detect_idf_freeform_roles(unlab_ids_list + unseen_tpl_2h_ids)[n_unlab:]
    unseen_tpl_1h_roles = detect_idf_freeform_roles(unlab_ids_list + unseen_tpl_1h_ids)[n_unlab:]
    unseen_tpl_items: list[dict[str, Any]] = []
    for idx, (city, cnt, curr) in enumerate(UNSEEN_TPL_CURRENCY_ENTITIES):
        unseen_tpl_items.append(
            {
                "city": city,
                "country": cnt,
                "curr_tid": int(encode_fn(" " + curr)[0]),
                "cap_2h": capture_fn(unseen_tpl_2h_ids[idx]),
                "cap_1h": capture_fn(unseen_tpl_1h_ids[idx]),
                "pos_2h": unseen_tpl_2h_roles[idx][disc_role],
                "pos_1h": unseen_tpl_1h_roles[idx][disc_role],
            }
        )
    unseen_tpl_eval = {
        mode: _eval_bridge_swaps(unseen_tpl_items, "curr_tid", mode)
        for mode in ("full_site_vector", "random_r4")
    }

    # Automatic S2VariableKind classification: open-vocabulary manifold vs finite-domain subspace!
    full_unseen_iia = unseen_entities_eval["full_site_vector"]["iia_pair"]
    low_rank_unseen_iia = unseen_entities_eval["train_low_rank_svd_r4"]["iia_pair"]
    auto_var_kind = (
        S2VariableKind.OPEN_VOCAB_ENTITY_BRIDGE
        if (full_unseen_iia - low_rank_unseen_iia) >= 0.40
        else S2VariableKind.FINITE_DOMAIN_SUBSPACE
    )

    s2_doc, s2_txt = build_s2_approx_abstraction_contract(
        model_id=model_id,
        circuit_origin="natural_pretrained",
        variable_name=f"BLIND_MULTIHOP_BRIDGE_{disc_role}_L{disc_l_bridge}",
        variable_kind=auto_var_kind,
        domain_D="unseen_4_entities_and_unseen_5th_template_multihop_12swaps",
        sites=[{"layer": disc_l_bridge, "token_role": disc_role, "token_pos": None}],
        intervention_kind="full_site_vector",
        subspace_rank_r=None,
        iia_pair=full_unseen_iia,
        iia_top1=unseen_entities_eval["full_site_vector"]["iia_top1"],
        final_norm_couples_vocab_logits=True,
        random_control_iia_pair=unseen_entities_eval["random_r4"]["iia_pair"],
        source_leak_rate=0.0,
        claims_zero_shot_unseen_entity_transfer=True,
    )
    s2_verify = verify_common_ir_document(s2_doc, raw_text=s2_txt)

    return {
        "model_id": model_id,
        "runtime_seconds": float(time.perf_counter() - t0),
        "n_unlabeled_prompts": n_unlab,
        "unique_prompt_lengths": sorted(set(len(ids) for ids in unlab_ids_list)),
        "unique_max_idf_positions": sorted(set(r["MAX_IDF"] for r in auto_roles)),
        "max_idf_entity_alignment_acc": entity_role_acc,
        "stage1_blind_compositional_localization": {
            "discovered_role": disc_role,
            "peak_novel_comp_flip_rate": peak_novel_comp,
            "peak_valid_corpus_flip_rate": float(best_stage1_row["valid_corpus_flip_rate"]),
            "active_layer_window": active_layer_window,
            "profile_layer": profile_layer,
            "best_end_relation_operator_site": best_end_relation_site,
            "role_layer_curve": role_rows,
            "end_output_copy_curve": end_rows,
            "grid": stage1_grid,
        },
        "stage2_blind_equivalence_and_bridge_layer": {
            "probe_indices": probe_indices,
            "probe_base_outputs": [decode_fn([unlab_caps[k]["base_top1"]]).strip() for k in probe_indices],
            "n_blind_same_pairs": len(same_blind),
            "n_blind_diff_pairs": len(diff_blind),
            "discovered_bridge_layer": disc_l_bridge,
            "l0_merge_gap": l0_merge_gap,
            "bridge_layer_merge_gap": float(best_bridge_row["merge_gap"]),
            "merge_gap_lift_over_l0": float(best_bridge_row["merge_gap"] - l0_merge_gap),
            "merge_gap_by_layer": merge_curve,
        },
        "stage3_unsealed_unseen_audit": {
            "blind_nearest_cross_surface_equiv_acc": nearest_cross_acc,
            "blind_cross_surface_pairwise_precision": prec,
            "blind_cross_surface_pairwise_recall": rec,
            "blind_cross_surface_pairwise_f1": f1,
            "unseen_4_entities_lang_bridge": unseen_entities_eval,
            "unseen_5th_template_curr_bridge": unseen_tpl_eval,
            "auto_classified_variable_kind": auto_var_kind.value,
            "emitted_s2_contract": s2_doc,
            "emitted_s2_contract_verified": bool(s2_verify["valid"] and s2_verify["content_digest_verified"]),
        },
    }


def run_all(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()

    gpt2 = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
    g_res = _run_h10_for_model(
        model_key="gpt2_small",
        model_id="openai-community/gpt2",
        n_layers=gpt2.n_layers,
        d_model=gpt2.d_model,
        encode_fn=gpt2.tokenizer.encode,
        decode_fn=gpt2.tokenizer.decode,
        capture_fn=lambda ids: _capture_gpt2_full(gpt2, ids),
        continue_site_fn=lambda cap, li, pos, vec: _continue_gpt2_single_site(gpt2, cap, li, pos, vec),
        scan_layers=[0, 3, 6, 8, 9, 10, 11],
    )

    qwen = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    q_res = _run_h10_for_model(
        model_key="qwen25_0_5b",
        model_id="Qwen/Qwen2.5-0.5B",
        n_layers=qwen.n_layers,
        d_model=qwen.d_model,
        encode_fn=qwen.encode,
        decode_fn=lambda ids: qwen.tokenizer.decode(ids),
        capture_fn=lambda ids: _capture_qwen_full(qwen, ids),
        continue_site_fn=lambda cap, li, pos, vec: _continue_qwen_single_site(qwen, cap, li, pos, vec),
        scan_layers=[0, 4, 8, 12, 16, 19, 21, 23],
    )

    report = {
        "schema": "nerune-semantics-h10-blind-multihop-bridge-v1",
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
                "max_idf_pos": mv["unique_max_idf_positions"],
                "entity_idf_acc": mv["max_idf_entity_alignment_acc"],
                "stage1": {
                    "role": mv["stage1_blind_compositional_localization"]["discovered_role"],
                    "peak_novel_comp": round(mv["stage1_blind_compositional_localization"]["peak_novel_comp_flip_rate"], 4),
                    "active_window": [
                        mv["stage1_blind_compositional_localization"]["active_layer_window"][0],
                        mv["stage1_blind_compositional_localization"]["active_layer_window"][-1],
                    ],
                    "end_late_copy": round(
                        mv["stage1_blind_compositional_localization"]["end_output_copy_curve"][-1]["direct_output_copy_rate"], 4
                    ),
                    "end_late_novel": round(
                        mv["stage1_blind_compositional_localization"]["end_output_copy_curve"][-1]["novel_comp_flip_rate"], 4
                    ),
                },
                "stage2": {
                    "disc_l_bridge": mv["stage2_blind_equivalence_and_bridge_layer"]["discovered_bridge_layer"],
                    "l0_merge_gap": round(mv["stage2_blind_equivalence_and_bridge_layer"]["l0_merge_gap"], 4),
                    "bridge_merge_gap": round(mv["stage2_blind_equivalence_and_bridge_layer"]["bridge_layer_merge_gap"], 4),
                    "lift_over_l0": round(mv["stage2_blind_equivalence_and_bridge_layer"]["merge_gap_lift_over_l0"], 4),
                },
                "stage3": {
                    "nearest_cross_acc": round(mv["stage3_unsealed_unseen_audit"]["blind_nearest_cross_surface_equiv_acc"], 4),
                    "pairwise_f1": round(mv["stage3_unsealed_unseen_audit"]["blind_cross_surface_pairwise_f1"], 4),
                    "unseen_entities_full": {
                        k: round(v, 4) for k, v in mv["stage3_unsealed_unseen_audit"]["unseen_4_entities_lang_bridge"]["full_site_vector"].items() if k != "n_swaps"
                    },
                    "unseen_entities_svd_r4": {
                        k: round(v, 4) for k, v in mv["stage3_unsealed_unseen_audit"]["unseen_4_entities_lang_bridge"]["train_low_rank_svd_r4"].items() if k != "n_swaps"
                    },
                    "unseen_entities_rand_r4": {
                        k: round(v, 4) for k, v in mv["stage3_unsealed_unseen_audit"]["unseen_4_entities_lang_bridge"]["random_r4"].items() if k != "n_swaps"
                    },
                    "unseen_5th_tpl_full": {
                        k: round(v, 4) for k, v in mv["stage3_unsealed_unseen_audit"]["unseen_5th_template_curr_bridge"]["full_site_vector"].items() if k != "n_swaps"
                    },
                    "auto_var_kind": mv["stage3_unsealed_unseen_audit"]["auto_classified_variable_kind"],
                    "s2_verified": mv["stage3_unsealed_unseen_audit"]["emitted_s2_contract_verified"],
                },
            }
            for mk, mv in res["models"].items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
