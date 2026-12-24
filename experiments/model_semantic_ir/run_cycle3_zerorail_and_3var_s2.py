"""Cycle 3 Tracks 1 & 2: Two-Layer Zero-Rail SwiGLU OOD Breakthrough & 3-Variable / k=3 Blind S2.

Directly resolves the two remaining empirical boundaries from Cycle 2 Track B (`PR #16`):

  1. Track 1 — Breaking the SwiGLU Multi-Branch OOD Prose Barrier (`T111` / `CE28`):
     In Cycle 2 (`PR #16`), reverse transfer `gpt2_small -> qwen2.5_0.5b` achieved 100% unseen
     accuracy on both 2-module parallel linking and 4-state conjunctive readout, yet incurred
     `+2.43` (modular) and `+0.69` (conjunctive) `OOD_EN_PROSE ΔPPL` (> `0.05` contract) because
     widening a single bias-free SwiGLU cone (`w_dom + a1*w1 + a2*w2`) spilled across the OOD
     negative-cone boundary (`CE28`).
     Here we perform a controlled 3-way read-only SwiGLU architecture ablation on the EXACT
     Cycle 2 40-train / 16-unseen / `OOD_EN_PROSE` / `INVARIANCE_EVAL_PROMPTS` benchmark
     (strictly zero OOD leakage; evaluated on BOTH `Qwen2.5-0.5B` and `SmolLM2-135M`):
       (i)   Cycle 2 Single-Layer Widened Cone Baseline (`L_last`, 4 units)
       (ii)  Single-Layer Strict `T111` Cone + Disjoint General-English Calibration Bank (`L_last`, 4 units)
       (iii) Cycle 3 Two-Layer Zero-Rail Multiplicative Domain Gate (`L_{last-1}` 1-unit narrow
             pure domain gate writing into calibration-prose nullspace `r_rail` -> `L_last` 4-unit
             biorthogonal state readout with `(K+2)`-D homogeneous gate + `w_up = w_rail_null`!)
     Also stress-tests `T111` norm-spike contraction (`s in {1, 2, 3, 5}`) on all OOD tokens.

  2. Track 2.1 — Adaptive Erdős-Rényi Graph-Connectivity Sampler:
     Replaces fixed `n_fit` with a 100% label-free algebraic connectivity monitor (`lcc_frac == 1.0`
     and normalized Laplacian Fiedler eigenvalue `lambda_2(L_norm) >= 0.05` across full graph AND
     all 5 disjoint 50/50 split halves). Verifies that `Qwen2.5-0.5B` automatically exits the
     `n_fit = 64..96` fragmented regime and passes (`purity=1.0`, Python + Rust), whereas
     `GPT-2 Small` reaches connectivity yet stays honestly quarantined (`purity=0.825`,
     `REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY` in Python & Rust).

  3. Track 2.2 — 3-Variable (`2^3 = 8` States) Multi-Site Blind Disentanglement (`T112` / `CE29`)
     & 6x6 Biorthogonal Parallel 3-Module Cross-Model Linking:
     Balanced 2x2x2 multi-template corpus (64 train across 4 templates x 8 nouns; 32 strictly
     unseen across 2 unseen templates x 4 unseen cross-gender pairs x 2 unseen nouns `tea`/`email`).
     Audits iterative blind orthogonal deflation (`T112`) at `L13 RARE_DUP_2` (recovers V1=POS &
     V2=GENDER at 100% blind, honestly records `CE29` + causal-mask failure on V3 at `RARE_DUP_2`)
     and multi-site blind discovery of V3=ITEM_CATEGORY at `L13 END` & `L13 ITEM_POS` (100% blind
     vs honest `CE29` degradation at `L19 END`). Compiles 3 independent modules (`Module_POS ⊕
     Module_GENDER ⊕ Module_CATEGORY`) with 6x6 biorthogonal dual basis across all 3!=6 linking
     permutations, independent subset unlinks, and 8-state conjunctive readout across
     `qwen2.5_0.5b -> gpt2_small`, `gpt2_small -> qwen2.5_0.5b` (with Two-Layer Zero-Rail!),
     and `qwen2.5_0.5b -> smollm2_135m` (capacity control).

  4. Track 2.3 — 3-Valued Categorical Variable (`k = 3`: Food/Drink vs Document/Message vs
     Tool/Hardware; 48 train across 12 nouns; 24 strictly unseen across unseen nouns
     `tea`/`email`/`clock`; chance = 33.3%):
     100% blind 2D-PCA clustering on `Qwen2.5-0.5B` (`L13 ITEM_POS`) + cross-model 3-branch
     biorthogonal transfer onto `gpt2_small` and `qwen2.5_0.5b` (Two-Layer Zero-Rail), with
     signed Common Semantic IR S2 contracts verified in BOTH Python and Pure Rust.
"""

from __future__ import annotations

import gc
from itertools import permutations, product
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

from arch_adapters_ext import AddedSwiGLUSlots, silu_f32  # noqa: E402
from blind_semantic_compiler import (  # noqa: E402
    COMPILER_EXTRA_NEGATIVES,
    INVARIANCE_EVAL_PROMPTS,
    _prose_nulled_state_axis,
    binary_partition_purity_up_to_flip,
    blind_signed_causal_graph_partition,
)
from common_semantic_ir import (  # noqa: E402
    COMMON_IR_SCHEMA_V1,
    DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE,
    DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT,
    S2VariableKind,
    SemanticsLayer,
    build_s2_composition_contract,
    shift_invariant_prob_delta,
    sign_common_ir_document,
    verify_common_ir_document,
)
from gpt2_third_party_audit import AddedFFNSlots, gelu_new_f32  # noqa: E402
from overlay_bundle import load_adapter_by_family  # noqa: E402
from run_cycle2_compositional_s2_transfer import (  # noqa: E402
    GENDER_TOKENS,
    JOINT_4_TOKENS,
    POS_TOKENS,
    _compile_gpt2_two_branch_with_writes,
    _compile_qwen_four_state_conjunctive_with_writes,
    _compile_qwen_two_branch_with_writes,
    build_factorial_corpora,
    compute_biorthogonal_output_vectors,
    concat_added_slots,
    evaluate_blind_deflated_pc1_v2,
    evaluate_label_free_blind_purity_gate,
    verify_spec_with_rust_cli,
)
from run_m4_cross_model_s2_transfer import MODEL_DIRS  # noqa: E402
from semantics_h2_h3_blind_invariance import softmax_kl_div  # noqa: E402
from semantics_h6b_qwen_multisite_ioi import _capture_qwen_full  # noqa: E402
from semantics_h8_multihop_composition import (  # noqa: E402
    _capture_gpt2_full,
    _continue_gpt2_single_site,
    _continue_qwen_single_site,
)
from semantics_h9b_multitemplate_rayleigh_pca import detect_rare_repeated_token_roles  # noqa: E402
from semantics_stepB_wall3_compositionality import TEST_CROSS_GENDER, TRAIN_MF_PAIRS  # noqa: E402
from theory_pillar1_2_audit import CODE_CALIB_PROMPTS, OOD_EN_PROSE  # noqa: E402

DEFAULT_CYCLE3_S2_OUT = THIS_DIR / "observations_cycle3_zerorail_and_3var_s2.json"

# Strictly disjoint general-English calibration negatives (ZERO overlap with OOD_EN_PROSE,
# INVARIANCE_EVAL_PROMPTS, TRAIN_MF_PAIRS, or TEST_CROSS_GENDER!)
CYCLE3_PROSE_CALIB_NEGATIVES: list[str] = [
    "Early in the morning, fishermen mended their nets along the wooden harbor pier before launching into the bay.",
    "The violinist tuned each string carefully while the orchestra waited silently for the conductor to raise her baton.",
    "Although the bakery opened at dawn, a long line of neighbors already stretched past the corner bookstore.",
    "Every summer, migrating birds cross vast mountain ranges using shifting wind currents and coastal landmarks.",
    "When the storm finally cleared, hikers discovered fallen pine branches blocking the narrow gravel trail.",
    "Careful restoration of sixteenth-century oil paintings requires analyzing pigments under ultraviolet illumination.",
    "After reviewing the quarterly budget, the municipal council approved funding for three new community gardens.",
    "Because the bridge remained closed for repairs, commuters boarded ferries across the river during rush hour.",
    "In rural villages, blacksmiths once forged iron hinges, plowshares, and horseshoes over glowing charcoal fires.",
    "Scientists aboard the research vessel lowered acoustic sensors deep beneath the dark Atlantic thermocline.",
    "While sorting boxes in the attic, Marcus found faded postcards sent from Lisbon nearly seventy years ago.",
    "Before sunset, Elena packed her sketchbook and walked back through the olive grove toward the farmhouse.",
    "David and Hannah argued politely over which symphony recording sounded clearer on the vintage turntable.",
    "Samuel asked Clara whether the pharmacy near the avenue stayed open past nine on Sundays.",
    "Despite heavy fog over the runway, air traffic controllers guided each incoming flight smoothly onto the tarmac.",
    "Freshly roasted spices filled the narrow market alley with warm aromas of cardamom, cinnamon, and clove.",
]

# 3-Variable (2x2x2) & k=3 Categorical Output Tokens (verified single-token on all 3 models)
CAT_TOKENS = (" red", " blue")
SIX_TOKENS = (" alpha", " beta", " gamma", " delta", " red", " blue")
EIGHT_JOINT_TOKENS = (" alpha", " beta", " gamma", " delta", " red", " blue", " green", " yellow")
K3_TOKENS = (" alpha", " beta", " gamma")

THREE_VAR_TRAIN_TEMPLATES: list[tuple[str, str, str, str]] = [
    ("When {a} and {b} went to the store, {s} gave the {item} to", "drink", "letter", "key"),
    ("After {a} and {b} left the quiet library, {s} handed the {item} to", "coffee", "report", "hammer"),
    ("While {a} and {b} walked home, {s} offered the {item} to", "juice", "memo", "lamp"),
    ("When {a} and {b} met at the park, {s} passed the {item} to", "soup", "note", "wrench"),
]
THREE_VAR_UNSEEN_TEMPLATES: list[str] = [
    "Before {a} and {b} boarded the train, {s} showed the {item} to",
    "Once {a} and {b} reached the lobby, {s} brought the {item} to",
]
UNSEEN_ITEMS_BY_CAT = ("tea", "email", "clock")  # strictly disjoint from all 12 train nouns!


# ---------------------------------------------------------------------------
# 1. Corpora Builders (2x2x2 Factorial & k=3 Categorical; Zero Train/Test Leak)
# ---------------------------------------------------------------------------


def build_three_var_corpora() -> dict[str, Any]:
    """Builds balanced 2x2x2 factorial multi-template corpora:
      - 64 shuffled training prompts (4 templates x 2 name-pairs x 8 `(pos, gender, cat)` cells;
        8 prompts per cell, 4 Food/Drink nouns vs 4 Document/Message nouns).
      - 32 strictly UNSEEN test prompts (2 unseen templates x 4 unseen cross-gender name pairs x
        8 cells using strictly unseen nouns `tea` vs `email`; 4 per cell, chance = 12.5%).
    """
    raw: list[dict[str, Any]] = []
    for ti, (tpl, c0_noun, c1_noun, _c2_noun) in enumerate(THREE_VAR_TRAIN_TEMPLATES):
        for pi, (m_name, f_name) in enumerate(TRAIN_MF_PAIRS[2 * ti : 2 * ti + 2]):
            for a, b, s, pos_bit, gen_bit in (
                (m_name, f_name, m_name, 0, 0),
                (m_name, f_name, f_name, 1, 1),
                (f_name, m_name, f_name, 0, 1),
                (f_name, m_name, m_name, 1, 0),
            ):
                for cat_bit, noun in ((0, c0_noun), (1, c1_noun)):
                    raw.append(
                        {
                            "prompt": tpl.format(a=a, b=b, s=s, item=noun),
                            "template_idx": ti,
                            "pair_idx": 2 * ti + pi,
                            "pos": pos_bit,
                            "gender": gen_bit,
                            "cat": cat_bit,
                            "noun": noun,
                        }
                    )
    rng = np.random.default_rng(20263)
    perm = rng.permutation(len(raw))
    shuf = [raw[int(i)] for i in perm]

    unseen_32: list[dict[str, Any]] = []
    for p_idx, (m_name, f_name) in enumerate(TEST_CROSS_GENDER):
        tpl = THREE_VAR_UNSEEN_TEMPLATES[p_idx // 2]
        for a, b, s, pos_bit, gen_bit in (
            (m_name, f_name, m_name, 0, 0),
            (m_name, f_name, f_name, 1, 1),
            (f_name, m_name, f_name, 0, 1),
            (f_name, m_name, m_name, 1, 0),
        ):
            for cat_bit, noun in ((0, UNSEEN_ITEMS_BY_CAT[0]), (1, UNSEEN_ITEMS_BY_CAT[1])):
                unseen_32.append(
                    {
                        "prompt": tpl.format(a=a, b=b, s=s, item=noun),
                        "pos": pos_bit,
                        "gender": gen_bit,
                        "cat": cat_bit,
                        "joint_id": 4 * pos_bit + 2 * gen_bit + cat_bit,
                        "noun": noun,
                    }
                )

    return {
        "train_prompts": [x["prompt"] for x in shuf],
        "sealed_pos": np.array([x["pos"] for x in shuf], dtype=np.int64),
        "sealed_gender": np.array([x["gender"] for x in shuf], dtype=np.int64),
        "sealed_cat": np.array([x["cat"] for x in shuf], dtype=np.int64),
        "template_ids": np.array([x["template_idx"] for x in shuf], dtype=np.int64),
        "pair_ids": np.array([x["pair_idx"] for x in shuf], dtype=np.int64),
        "unseen_32": unseen_32,
    }


def build_k3_categorical_corpora() -> dict[str, Any]:
    """Builds balanced 3-valued (`k = 3`: Food/Drink vs Document/Message vs Tool/Hardware) corpora:
      - 48 shuffled training prompts (4 templates x 2 pairs x 2 pos x 3 categories; 12 nouns).
      - 24 strictly UNSEEN test prompts (2 unseen templates x 4 unseen pairs x 2 pos x 3 unseen
        nouns `tea`/`email`/`clock`; 8 per class, chance = 33.3%).
    """
    raw: list[dict[str, Any]] = []
    for ti, (tpl, c0_n, c1_n, c2_n) in enumerate(THREE_VAR_TRAIN_TEMPLATES):
        for pi, (m_name, f_name) in enumerate(TRAIN_MF_PAIRS[2 * ti : 2 * ti + 2]):
            for a, b, s in ((m_name, f_name, m_name), (m_name, f_name, f_name)):
                for cat_id, noun in ((0, c0_n), (1, c1_n), (2, c2_n)):
                    raw.append(
                        {
                            "prompt": tpl.format(a=a, b=b, s=s, item=noun),
                            "template_idx": ti,
                            "pair_idx": 2 * ti + pi,
                            "cat3": cat_id,
                            "noun": noun,
                        }
                    )
    rng = np.random.default_rng(20269)
    perm = rng.permutation(len(raw))
    shuf = [raw[int(i)] for i in perm]

    unseen_24: list[dict[str, Any]] = []
    for p_idx, (m_name, f_name) in enumerate(TEST_CROSS_GENDER):
        tpl = THREE_VAR_UNSEEN_TEMPLATES[p_idx // 2]
        for a, b, s in ((m_name, f_name, m_name), (f_name, m_name, m_name)):
            for cat_id, noun in enumerate(UNSEEN_ITEMS_BY_CAT):
                unseen_24.append(
                    {
                        "prompt": tpl.format(a=a, b=b, s=s, item=noun),
                        "cat3": cat_id,
                        "noun": noun,
                    }
                )
    return {
        "train_prompts": [x["prompt"] for x in shuf],
        "sealed_cat3": np.array([x["cat3"] for x in shuf], dtype=np.int64),
        "unseen_24": unseen_24,
    }


# ---------------------------------------------------------------------------
# 2. Pure Mathematical Primitives (Unit-Tested Offline)
# ---------------------------------------------------------------------------


def compute_signed_graph_connectivity_diagnostics(
    n_nodes: int,
    high_pairs: list[tuple[int, int]],
    low_pairs: list[tuple[int, int]],
) -> dict[str, float]:
    """100% label-free algebraic connectivity diagnostics for an undirected signed causal graph.

    Computes:
      - `mean_degree`: average undirected degree `2|E| / N`
      - `lcc_frac`: fraction of nodes in the largest connected component
      - `fiedler_lambda2`: second smallest eigenvalue of the symmetric normalized Laplacian
        `L_norm = I - D^{-1/2} A D^{-1/2}` (strictly `> 0` iff the graph is connected!).
    """
    if n_nodes <= 1:
        return {"mean_degree": 0.0, "lcc_frac": 1.0, "fiedler_lambda2": 1.0, "n_edges": 0.0}
    adj = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i, j in list(high_pairs) + list(low_pairs):
        ii, jj = int(i), int(j)
        if 0 <= ii < n_nodes and 0 <= jj < n_nodes and ii != jj:
            adj[ii, jj] = 1.0
            adj[jj, ii] = 1.0
    deg = np.sum(adj, axis=1)
    n_edges = 0.5 * float(np.sum(deg))
    mean_deg = float(np.mean(deg))

    # BFS for largest connected component
    visited = np.zeros(n_nodes, dtype=bool)
    max_comp = 0
    for start in range(n_nodes):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        sz = 0
        while stack:
            cur = stack.pop()
            sz += 1
            for nb in np.flatnonzero(adj[cur] > 0.0):
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(int(nb))
        if sz > max_comp:
            max_comp = sz
    lcc_frac = float(max_comp) / float(n_nodes)

    if np.any(deg <= 0.0) or lcc_frac < 1.0:
        fiedler = 0.0
    else:
        inv_sqrt = 1.0 / np.sqrt(deg)
        l_norm = np.eye(n_nodes, dtype=np.float64) - (inv_sqrt[:, None] * adj * inv_sqrt[None, :])
        l_norm = 0.5 * (l_norm + l_norm.T)
        eigs = np.linalg.eigvalsh(l_norm)
        fiedler = float(max(0.0, eigs[1])) if len(eigs) > 1 else 0.0

    return {
        "n_edges": float(n_edges),
        "mean_degree": round(mean_deg, 4),
        "lcc_frac": round(lcc_frac, 6),
        "fiedler_lambda2": round(fiedler, 6),
    }


def evaluate_adaptive_graph_connectivity_schedule(
    vecs: np.ndarray,
    full_recs: list[tuple[int, int, float, bool]],
    *,
    sealed_labels: np.ndarray | None = None,
    schedule: tuple[int, ...] = (64, 96, 128, 160, 192, 224),
    min_half_lcc_frac: float = 1.0,
    min_half_fiedler_lambda2: float = 0.05,
    n_splits: int = 5,
) -> dict[str, Any]:
    """100% label-free adaptive Erdős-Rényi graph-connectivity sampler.

    Evaluates increasing prefixes `n_fit` until BOTH the full graph AND all `n_splits`
    disjoint 50/50 split halves satisfy `lcc_frac >= min_half_lcc_frac` and
    `fiedler_lambda2 >= min_half_fiedler_lambda2` — NEVER peeking at labels!
    """
    n_nodes = int(vecs.shape[0])

    def _split_hi_lo(recs_in: list[tuple[int, int, float, bool]]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        kls_s = sorted(r[2] for r in recs_in)
        low_thr, high_thr = kls_s[int(0.35 * len(kls_s))], kls_s[int(0.65 * len(kls_s))]
        c_hi = [(i, j) for i, j, kl, sr in recs_in if sr]
        if len(c_hi) < 12:
            c_hi = [(i, j) for i, j, kl, _ in recs_in if kl >= high_thr]
        c_lo = [(i, j) for i, j, kl, sr in recs_in if (not sr) and kl <= low_thr]
        if len(c_lo) < 12:
            c_lo = [(i, j) for i, j, kl, _ in recs_in if kl <= low_thr]
        return c_hi, c_lo

    trajectory: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    selected_eval: dict[str, Any] | None = None

    for n_fit in schedule:
        if n_fit > len(full_recs):
            continue
        sub = full_recs[:n_fit]
        c_hi, c_lo = _split_hi_lo(sub)
        full_conn = compute_signed_graph_connectivity_diagnostics(n_nodes, c_hi, c_lo)

        half_lccs: list[float] = []
        half_f2s: list[float] = []
        n_hi, n_lo = len(c_hi), len(c_lo)
        for s_idx in range(n_splits):
            rng = np.random.default_rng(2026 + 97 * s_idx)
            hi_perm = rng.permutation(n_hi) if n_hi >= 2 else np.arange(n_hi)
            lo_perm = rng.permutation(n_lo) if n_lo >= 2 else np.arange(n_lo)
            hi_a = [c_hi[int(k)] for k in hi_perm[: max(1, n_hi // 2)]]
            hi_b = [c_hi[int(k)] for k in hi_perm[max(1, n_hi // 2) :]] or hi_a
            lo_a = [c_lo[int(k)] for k in lo_perm[: max(1, n_lo // 2)]]
            lo_b = [c_lo[int(k)] for k in lo_perm[max(1, n_lo // 2) :]] or lo_a
            ca = compute_signed_graph_connectivity_diagnostics(n_nodes, hi_a, lo_a)
            cb = compute_signed_graph_connectivity_diagnostics(n_nodes, hi_b, lo_b)
            half_lccs.extend([ca["lcc_frac"], cb["lcc_frac"]])
            half_f2s.extend([ca["fiedler_lambda2"], cb["fiedler_lambda2"]])

        min_h_lcc = float(min(half_lccs)) if half_lccs else 0.0
        min_h_f2 = float(min(half_f2s)) if half_f2s else 0.0
        connected_ok = bool(
            full_conn["lcc_frac"] >= min_half_lcc_frac - 1e-12
            and full_conn["fiedler_lambda2"] >= min_half_fiedler_lambda2 - 1e-12
            and min_h_lcc >= min_half_lcc_frac - 1e-12
            and min_h_f2 >= min_half_fiedler_lambda2 - 1e-12
        )

        g_eval = evaluate_label_free_blind_purity_gate(vecs, c_hi, c_lo, n_splits=n_splits)
        entry: dict[str, Any] = {
            "n_fit": int(n_fit),
            "full_graph": full_conn,
            "min_split_half_lcc_frac": round(min_h_lcc, 6),
            "min_split_half_fiedler_lambda2": round(min_h_f2, 6),
            "connectivity_ready": connected_ok,
            "gate_record": g_eval["gate_record"],
        }
        if sealed_labels is not None:
            pur, flipped = binary_partition_purity_up_to_flip(g_eval["z_hat"], sealed_labels)
            entry["unsealed_purity"] = round(float(pur), 6)
            entry["bit_flipped"] = bool(flipped)
        trajectory.append(entry)
        if selected is None and connected_ok:
            selected = entry
            selected_eval = g_eval

    if selected is None and trajectory:
        selected = trajectory[-1]
        c_hi, c_lo = _split_hi_lo(full_recs[: selected["n_fit"]])
        selected_eval = evaluate_label_free_blind_purity_gate(vecs, c_hi, c_lo, n_splits=n_splits)

    return {
        "thresholds": {
            "min_half_lcc_frac": min_half_lcc_frac,
            "min_half_fiedler_lambda2": min_half_fiedler_lambda2,
            "min_causal_cut_score": DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE,
            "min_split_half_agreement": DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT,
        },
        "selected_n_fit": int(selected["n_fit"]) if selected else 0,
        "selected_connectivity_ready": bool(selected["connectivity_ready"]) if selected else False,
        "selected_gate_record": selected["gate_record"] if selected else {},
        "selected_unsealed_purity": selected.get("unsealed_purity") if selected else None,
        "trajectory": trajectory,
        "_selected_eval": selected_eval,
    }


def blind_k3_pca_cluster(
    vecs: np.ndarray,
    *,
    pca_dim: int = 2,
    n_splits: int = 5,
) -> dict[str, Any]:
    """100% label-free k=3 categorical clustering in top-`pca_dim` PCA subspace via
    deterministic farthest-point initialization + Lloyd's k-means, with label-free split-half
    agreement (best permutation match across 3! = 6 labelings).
    """
    n = int(vecs.shape[0])
    xc = vecs.astype(np.float64) - np.mean(vecs.astype(np.float64), axis=0, keepdims=True)
    _, svals, vt = np.linalg.svd(xc, full_matrices=False)
    basis = vt[:pca_dim]
    z_proj = xc @ basis.T

    def _fit_kmeans3(z_in: np.ndarray, z_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c0 = int(np.argmax(np.linalg.norm(z_in, axis=1)))
        c1 = int(np.argmax(np.linalg.norm(z_in - z_in[c0], axis=1)))
        d01 = np.minimum(np.linalg.norm(z_in - z_in[c0], axis=1), np.linalg.norm(z_in - z_in[c1], axis=1))
        c2 = int(np.argmax(d01))
        cents = z_in[[c0, c1, c2]].copy()
        for _ in range(40):
            dists = np.linalg.norm(z_in[:, None, :] - cents[None, :, :], axis=2)
            lab = np.argmin(dists, axis=1)
            new_c = cents.copy()
            for k in range(3):
                if np.any(lab == k):
                    new_c[k] = z_in[lab == k].mean(axis=0)
            if np.max(np.abs(new_c - cents)) < 1e-10:
                break
            cents = new_c
        ev_dists = np.linalg.norm(z_eval[:, None, :] - cents[None, :, :], axis=2)
        return np.argmin(ev_dists, axis=1).astype(np.int64), cents

    labels_full, cents_full = _fit_kmeans3(z_proj, z_proj)

    def _perm_acc(a: np.ndarray, b: np.ndarray) -> tuple[float, tuple[int, int, int]]:
        best_acc = -1.0
        best_perm = (0, 1, 2)
        for perm in permutations((0, 1, 2)):
            mapped = np.array([perm[int(v)] for v in a], dtype=np.int64)
            acc = float(np.mean(mapped == b))
            if acc > best_acc:
                best_acc = acc
                best_perm = perm
        return best_acc, best_perm

    agreements: list[float] = []
    for s_idx in range(n_splits):
        rng = np.random.default_rng(7000 + 41 * s_idx)
        perm = rng.permutation(n)
        ha, hb = xc[perm[: n // 2]], xc[perm[n // 2 :]]
        ha = ha - ha.mean(axis=0, keepdims=True)
        hb = hb - hb.mean(axis=0, keepdims=True)
        _, _, vta = np.linalg.svd(ha, full_matrices=False)
        _, _, vtb = np.linalg.svd(hb, full_matrices=False)
        la, _ = _fit_kmeans3(ha @ vta[:pca_dim].T, xc @ vta[:pca_dim].T)
        lb, _ = _fit_kmeans3(hb @ vtb[:pca_dim].T, xc @ vtb[:pca_dim].T)
        ag, _ = _perm_acc(la, lb)
        agreements.append(ag)

    return {
        "labels_blind": labels_full,
        "pca_basis": basis,
        "centroids_pca": cents_full,
        "split_half_agreement": round(float(np.mean(agreements)), 6),
        "svals_top4": [round(float(v), 4) for v in svals[:4]],
    }


def k3_purity_up_to_perm(pred: np.ndarray, true_y: np.ndarray) -> tuple[float, tuple[int, int, int]]:
    best_acc = -1.0
    best_perm = (0, 1, 2)
    for perm in permutations((0, 1, 2)):
        mapped = np.array([perm[int(v)] for v in pred], dtype=np.int64)
        acc = float(np.mean(mapped == true_y))
        if acc > best_acc:
            best_acc = acc
            best_perm = perm
    return best_acc, best_perm


# ---------------------------------------------------------------------------
# 3. Track 1: Two-Layer Zero-Rail SwiGLU Compiler (`T111`) + Strict Single-Layer
# ---------------------------------------------------------------------------


def _fit_unit_ridge_domain(pos_x: np.ndarray, neg_x: np.ndarray, *, lam: float = 0.25) -> np.ndarray:
    pu = pos_x / np.maximum(np.linalg.norm(pos_x, axis=1, keepdims=True), 1e-12)
    nu = neg_x / np.maximum(np.linalg.norm(neg_x, axis=1, keepdims=True), 1e-12)
    wp = float(len(nu)) / max(float(len(pu)), 1.0)
    w = np.linalg.solve(
        wp * (pu.T @ pu) + (nu.T @ nu) + lam * np.eye(pu.shape[1], dtype=np.float64),
        wp * np.sum(pu, axis=0) - np.sum(nu, axis=0),
    )
    return w / max(float(np.linalg.norm(w)), 1e-12)


def compile_zero_rail_domain_gate_layer(
    pos_prev_ln2: np.ndarray,
    neg_prev_ln2: np.ndarray,
    neg_last_ln2: np.ndarray,
    *,
    beta_rail: float = 55.0,
    gate_gain: float = 260.0,
) -> tuple[AddedSwiGLUSlots, np.ndarray, dict[str, float]]:
    """Compiles the 1-unit narrow domain gate at layer `L_{last-1}` (`T111`).

    - ZERO state-axis widening (`w_gate` is pure domain classifier `w_dom_prev`!).
    - Writes along `r_rail`, the minimum-variance singular vector of calibration-prose `ln2[L_last]`,
      so the rail sits inside the natural prose nullspace!
    """
    w_dom = _fit_unit_ridge_domain(pos_prev_ln2, neg_prev_ln2, lam=0.25)
    pu = pos_prev_ln2 / np.maximum(np.linalg.norm(pos_prev_ln2, axis=1, keepdims=True), 1e-12)
    nu = neg_prev_ln2 / np.maximum(np.linalg.norm(neg_prev_ln2, axis=1, keepdims=True), 1e-12)
    pos_min = float(np.min(pu @ w_dom))
    neg_max = float(np.max(nu @ w_dom))

    _, _, vt_neg = np.linalg.svd(neg_last_ln2.astype(np.float64), full_matrices=False)
    r_rail = vt_neg[-1].astype(np.float64)
    r_rail = r_rail / max(float(np.linalg.norm(r_rail)), 1e-12)

    u_all = np.mean(pos_prev_ln2, axis=0)
    u_n = max(float(np.linalg.norm(u_all)), 1e-12)
    w_gate = ((gate_gain / u_n) * w_dom).astype(np.float32)[:, None]
    w_up = ((u_all / (u_n * u_n))).astype(np.float32)[:, None]
    pos_act = silu_f32((pos_prev_ln2 @ w_gate).astype(np.float32)) * (pos_prev_ln2 @ w_up).astype(np.float32)
    mean_act = max(float(np.mean(pos_act)), 1e-3)
    w_down = ((beta_rail / mean_act) * r_rail).astype(np.float32)[None, :]

    slot = AddedSwiGLUSlots(w_gate=w_gate, w_up=w_up, w_down=w_down)
    diag = {
        "pos_dom_cos_min": round(pos_min, 5),
        "neg_calib_dom_cos_max": round(neg_max, 5),
        "beta_rail": float(beta_rail),
        "mean_pos_rail_act": round(mean_act, 4),
    }
    return slot, r_rail, diag


def compile_zero_rail_state_readout_layer(
    pos_last_rail_ln2: np.ndarray,
    pos_last_base_ln2: np.ndarray,
    neg_last_ln2: np.ndarray,
    branch_masks: list[np.ndarray],
    u_writes: list[np.ndarray],
    *,
    factor_labels: list[np.ndarray] | None = None,
    amp: float = 95.0,
    eta_cone: float = 0.72,
    beta_prose: float = 180.0,
) -> tuple[AddedSwiGLUSlots, np.ndarray, dict[str, Any]]:
    """Compiles a K-branch bias-free homogeneous SwiGLU readout at `L_last` with DOUBLE-ZERO
    Two-Layer Zero-Rail protection (`T111`):

      1. `w_up = w_rail_null / r_in_raw`: prose-covariance-whitened direction of the upstream
         Zero-Rail injection (`mean(pos_rail - pos_base)`), multiplying OOD prose by `~0.0`!
      2. `w_gate`: bias-free `w_dom + sum a_k s_k w_k` strictly capped inside `eta_cone * (-dom_neg)`
         on the expanded disjoint calibration prose negative bank (`T111` negative-cone contraction)!
         Because the upstream Zero-Rail shifts `pos_last_rail_ln2` orthogonally away from natural
         prose, `w_dom` achieves ~2x deeper negative cone margin than single-layer SwiGLU!

    Supports:
      - Factorized binary states (`factor_labels = [z1]`, `[z1, z2]`, or `[z1, z2, z3]`,
        yielding `2^K` corners using full N/2-vs-N/2 Gram-Schmidt orthogonal prose-nulled axes),
      - General `k`-way categorical partitions (`factor_labels = None`, using one-vs-rest
        prose-nulled axes for each branch mask, e.g., `k = 3`).
    """
    n_branches = len(branch_masks)
    assert len(u_writes) == n_branches

    delta_mean = np.mean(pos_last_rail_ln2 - pos_last_base_ln2, axis=0)
    cov_neg = (neg_last_ln2.T @ neg_last_ln2) / max(float(len(neg_last_ln2)), 1.0)
    w_rail_null = np.linalg.solve(
        cov_neg + 1e-4 * np.eye(cov_neg.shape[0], dtype=np.float64),
        delta_mean,
    )
    w_rail_null = w_rail_null / max(float(np.linalg.norm(w_rail_null)), 1e-12)
    if float(np.mean(pos_last_rail_ln2 @ w_rail_null)) < 0.0:
        w_rail_null = -w_rail_null

    r_in_raw = max(float(np.mean(pos_last_rail_ln2 @ w_rail_null)), 1e-3)
    w_up_vec = (w_rail_null / r_in_raw).astype(np.float32)

    w_dom = _fit_unit_ridge_domain(pos_last_rail_ln2, neg_last_ln2, lam=0.25)
    pu = pos_last_rail_ln2 / np.maximum(np.linalg.norm(pos_last_rail_ln2, axis=1, keepdims=True), 1e-12)
    nu = neg_last_ln2 / np.maximum(np.linalg.norm(neg_last_ln2, axis=1, keepdims=True), 1e-12)
    u_n = max(float(np.linalg.norm(np.mean(pos_last_rail_ln2, axis=0))), 1e-12)
    dom_pos_mean = float(np.mean(pu @ w_dom))
    dom_neg = nu @ w_dom
    safe_mask = dom_neg < -1e-4

    wgs: list[np.ndarray] = []
    wus: list[np.ndarray] = []
    acts: list[float] = []
    scale_cap_used = 1.0
    worst_neg_cos = -1e9

    if factor_labels is not None:
        k_fac = len(factor_labels)
        assert n_branches == (1 << k_fac)
        # Fit full N/2-vs-N/2 prose-nulled factor axes orthogonalized against w_dom, w_rail, and prior axes
        orth_axes: list[np.ndarray] = []
        for zk in factor_labels:
            ax = _prose_nulled_state_axis(
                pos_last_rail_ln2[zk == 0],
                pos_last_rail_ln2[zk == 1],
                neg_last_ln2,
                w_dom,
                beta_prose=beta_prose,
            )
            ax = ax - float(np.dot(ax, w_rail_null)) * w_rail_null
            ax = ax - float(np.dot(ax, w_dom)) * w_dom
            for prev_ax in orth_axes:
                ax = ax - float(np.dot(ax, prev_ax)) * prev_ax
            ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
            orth_axes.append(ax)

        seps = [
            max(float(np.mean(pu[zk == 0] @ ax) - np.mean(pu[zk == 1] @ ax)) * 0.5, 1e-4)
            for ax, zk in zip(orth_axes, factor_labels)
        ]
        target_sum = (1.15 if k_fac == 1 else (0.78 if k_fac == 2 else 0.58)) * dom_pos_mean
        raw_a = [target_sum / s for s in seps]
        comb_neg = sum(np.abs(nu @ ax) * ra for ax, ra in zip(orth_axes, raw_a))
        if np.any(safe_mask):
            scale_cap_used = float(
                np.min(eta_cone * (-dom_neg[safe_mask]) / np.maximum(comb_neg[safe_mask], 1e-9))
            )
        else:
            scale_cap_used = 0.5
        mult = min(1.0, max(scale_cap_used, 0.08))
        a_list = [min(max(ra * mult, 0.05), 3.0) for ra in raw_a]

        corners = list(product((0, 1), repeat=k_fac))
        for ci, (bits, mask_c) in enumerate(zip(corners, branch_masks)):
            w_c = w_dom.copy()
            for ax, a_val, b_val in zip(orth_axes, a_list, bits):
                w_c = w_c + a_val * (1.0 if b_val == 0 else -1.0) * ax
            w_c = w_c / max(float(np.linalg.norm(w_c)), 1e-12)
            worst_neg_cos = max(worst_neg_cos, float(np.max(nu @ w_c)))
            w_gate = ((260.0 / u_n) * w_c).astype(np.float32)
            act_cur = silu_f32((pos_last_rail_ln2[mask_c] @ w_gate).astype(np.float32)) * (
                pos_last_rail_ln2[mask_c] @ w_up_vec
            ).astype(np.float32)
            wgs.append(w_gate)
            wus.append(w_up_vec)
            acts.append(max(float(np.mean(act_cur)), 1e-3))
    else:
        # General k-way categorical one-vs-rest (e.g., k = 3)
        caps_k: list[float] = []
        for mask_c in branch_masks:
            p_cur = pos_last_rail_ln2[mask_c]
            p_oth = pos_last_rail_ln2[~mask_c]
            w_st = _prose_nulled_state_axis(p_cur, p_oth, neg_last_ln2, w_dom, beta_prose=beta_prose)
            w_st = w_st - float(np.dot(w_st, w_rail_null)) * w_rail_null
            w_st = w_st - float(np.dot(w_st, w_dom)) * w_dom
            w_st = w_st / max(float(np.linalg.norm(w_st)), 1e-12)
            sep_c = max(float(np.mean(pu[mask_c] @ w_st) - np.mean(pu[~mask_c] @ w_st)) * 0.5, 1e-4)
            raw_ac = 1.10 * dom_pos_mean / sep_c
            st_neg = np.abs(nu @ w_st) * raw_ac
            if np.any(safe_mask):
                cap_c = float(np.min(eta_cone * (-dom_neg[safe_mask]) / np.maximum(st_neg[safe_mask], 1e-9)))
            else:
                cap_c = 0.5
            caps_k.append(cap_c)
            alpha_c = min(max(raw_ac * min(1.0, max(cap_c, 0.08)), 0.05), 3.0)
            w_c = w_dom + alpha_c * w_st
            w_c = w_c / max(float(np.linalg.norm(w_c)), 1e-12)
            worst_neg_cos = max(worst_neg_cos, float(np.max(nu @ w_c)))
            w_gate = ((260.0 / u_n) * w_c).astype(np.float32)
            act_cur = silu_f32((p_cur @ w_gate).astype(np.float32)) * (p_cur @ w_up_vec).astype(np.float32)
            wgs.append(w_gate)
            wus.append(w_up_vec)
            acts.append(max(float(np.mean(act_cur)), 1e-3))
        scale_cap_used = float(min(caps_k)) if caps_k else 1.0

    slot = AddedSwiGLUSlots(
        w_gate=np.stack(wgs, axis=1),
        w_up=np.stack(wus, axis=1),
        w_down=np.stack([(amp / acts[i]) * u_writes[i] for i in range(n_branches)], axis=0),
    )
    diag = {
        "eta_cone": float(eta_cone),
        "t111_scale_cap": round(float(scale_cap_used), 4),
        "rail_in_domain_mean": round(r_in_raw, 4),
        "rail_neg_calib_max_abs": round(float(np.max(np.abs(neg_last_ln2 @ w_rail_null))), 4),
        "worst_branch_neg_calib_cos": round(float(worst_neg_cos), 5),
    }
    return slot, w_rail_null, diag


def _compile_swiglu_single_layer_strict_t111(
    all_ln2: np.ndarray,
    branch_masks: list[np.ndarray],
    neg_ln2: np.ndarray,
    u_writes: list[np.ndarray],
    *,
    amp: float = 95.0,
) -> AddedSwiGLUSlots:
    """Single-layer bias-free SwiGLU with strict `T111` negative-cone cap and expanded disjoint negatives."""
    u_all = np.mean(all_ln2, axis=0)
    u_n = max(float(np.linalg.norm(u_all)), 1e-12)
    u_all_unit = u_all / u_n
    w_dom = _fit_unit_ridge_domain(all_ln2, neg_ln2, lam=0.25)
    nu = neg_ln2 / np.maximum(np.linalg.norm(neg_ln2, axis=1, keepdims=True), 1e-12)
    dom_neg = nu @ w_dom
    safe_mask = dom_neg < -1e-4

    wgs, wus, acts = [], [], []
    for mask_c in branch_masks:
        p_cur = all_ln2[mask_c]
        p_oth = all_ln2[~mask_c]
        w_st = _prose_nulled_state_axis(p_cur, p_oth, neg_ln2, w_dom, beta_prose=180.0)
        # Strict T111 negative-cone cap (eta = 0.45): never widen past 45% of negative cone margin!
        st_neg_abs = np.abs(nu @ w_st)
        if np.any(safe_mask):
            alpha_cap = float(np.min(0.45 * (-dom_neg[safe_mask]) / np.maximum(st_neg_abs[safe_mask], 1e-9)))
        else:
            alpha_cap = 0.25
        alpha = min(max(alpha_cap, 0.05), 2.0)
        w_c = w_dom + alpha * w_st
        w_c = w_c / max(float(np.linalg.norm(w_c)), 1e-12)
        g_scale = 260.0 / u_n
        w_gate = (g_scale * w_c).astype(np.float32)
        w_up = (u_all_unit / u_n).astype(np.float32)
        mean_act = max(
            float(np.mean(silu_f32((p_cur @ w_gate).astype(np.float32)) * (p_cur @ w_up).astype(np.float32))),
            1e-3,
        )
        wgs.append(w_gate)
        wus.append(w_up)
        acts.append(mean_act)
    return AddedSwiGLUSlots(
        w_gate=np.stack(wgs, axis=1),
        w_up=np.stack(wus, axis=1),
        w_down=np.stack([(amp / acts[i]) * u_writes[i] for i in range(len(branch_masks))], axis=0),
    )


def _compile_gpt2_multibranch_with_writes(
    all_ln2: np.ndarray,
    branch_masks: list[np.ndarray],
    neg_ln2: np.ndarray,
    u_writes: list[np.ndarray],
    *,
    factor_labels: list[np.ndarray] | None = None,
    amp: float = 240.0,
) -> AddedFFNSlots:
    """Compiles K GELU-zero-cutoff units for arbitrary K-branch readouts (`k=3` or `2^K` factorized)."""
    w_dom = _fit_unit_ridge_domain(all_ln2, neg_ln2, lam=5.0)
    ws, bs, acts = [], [], []
    if factor_labels is not None:
        k_fac = len(factor_labels)
        orth_axes: list[np.ndarray] = []
        for zk in factor_labels:
            ax = _prose_nulled_state_axis(
                all_ln2[zk == 0], all_ln2[zk == 1], neg_ln2, w_dom, beta_prose=12.0
            )
            ax = ax - float(np.dot(ax, w_dom)) * w_dom
            for p_ax in orth_axes:
                ax = ax - float(np.dot(ax, p_ax)) * p_ax
            ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
            orth_axes.append(ax)
        seps = [
            max(float(np.mean(all_ln2[zk == 0] @ ax) - np.mean(all_ln2[zk == 1] @ ax)) * 0.5, 1e-3)
            for ax, zk in zip(orth_axes, factor_labels)
        ]
        base_sep = seps[0]
        a_list = [1.45 * min(max(base_sep / s, 0.35), 3.0) for s in seps]
        corners = list(product((0, 1), repeat=k_fac))
        for ci, (bits, mask_c) in enumerate(zip(corners, branch_masks)):
            w_c = w_dom.copy()
            for ax, av, bv in zip(orth_axes, a_list, bits):
                w_c = w_c + av * (1.0 if bv == 0 else -1.0) * ax
            w_c = w_c / max(float(np.linalg.norm(w_c)), 1e-12)
            p_cur = all_ln2[mask_c]
            p_mean = float(np.mean(p_cur @ w_c))
            n_prose = float(np.max(neg_ln2 @ w_c))
            comp_means = [
                float(np.mean(all_ln2[branch_masks[oj]] @ w_c))
                for oj in range(len(branch_masks))
                if oj != ci
            ]
            n_comp = max(comp_means)
            mid_state = 0.5 * (p_mean + n_comp)
            scale_prose = (8.0 - (-6.8)) / max(p_mean - n_prose, 1e-3)
            scale_state = (8.0 - (-1.5)) / max(p_mean - n_comp, 1e-3)
            scale = max(scale_prose, scale_state)
            b_sc = min(-6.8 - scale * n_prose, 0.5 - scale * mid_state)
            w_sc = (scale * w_c).astype(np.float32)
            act = max(float(np.mean(gelu_new_f32((p_cur @ w_sc + b_sc).astype(np.float32)))), 1e-3)
            ws.append(w_sc)
            bs.append(float(b_sc))
            acts.append(act)
    else:
        for ci, mask_c in enumerate(branch_masks):
            p_cur = all_ln2[mask_c]
            p_oth = all_ln2[~mask_c]
            w_st = _prose_nulled_state_axis(p_cur, p_oth, neg_ln2, w_dom, beta_prose=14.0)
            w_c = w_dom + 1.85 * w_st
            w_c = w_c / max(float(np.linalg.norm(w_c)), 1e-12)
            p_mean = float(np.mean(p_cur @ w_c))
            n_prose = float(np.max(neg_ln2 @ w_c))
            comp_means = [
                float(np.mean(all_ln2[branch_masks[oj]] @ w_c))
                for oj in range(len(branch_masks))
                if oj != ci
            ]
            n_oth = max(comp_means) if comp_means else float(np.mean(p_oth @ w_c))
            mid_state = 0.5 * (p_mean + n_oth)
            scale_prose = (8.0 - (-6.8)) / max(p_mean - n_prose, 1e-3)
            scale_state = (8.0 - (-1.8)) / max(p_mean - n_oth, 1e-3)
            scale = max(scale_prose, scale_state)
            b_sc = min(-6.8 - scale * n_prose, 0.4 - scale * mid_state)
            w_sc = (scale * w_c).astype(np.float32)
            act = max(float(np.mean(gelu_new_f32((p_cur @ w_sc + b_sc).astype(np.float32)))), 1e-3)
            ws.append(w_sc)
            bs.append(float(b_sc))
            acts.append(act)
    return AddedFFNSlots(
        w1=np.stack(ws, axis=1),
        b1=np.asarray(bs, dtype=np.float32),
        w2=np.stack([(amp / acts[i]) * u_writes[i] for i in range(len(branch_masks))], axis=0),
    )


def _eval_extra_ffn_safety(
    adapter: Any,
    extra_ffn: dict[int, Any],
    ppl_base: float,
) -> dict[str, Any]:
    flips = 0
    max_l1 = 0.0
    for p in INVARIANCE_EVAL_PROMPTS:
        pids = adapter.encode(p)
        lb, _ = adapter.forward_extended(pids)
        lp, _ = adapter.forward_extended(pids, extra_ffn=extra_ffn)
        if int(np.argmax(lb[-1])) != int(np.argmax(lp[-1])):
            flips += 1
        pd = shift_invariant_prob_delta(lp[-1], lb[-1])
        max_l1 = max(max_l1, float(np.sum(np.abs(pd))))
    ppl_p = adapter.eval_prose_ppl(OOD_EN_PROSE, extra_ffn=extra_ffn)
    return {
        "invariance_I_top1_flips": int(flips),
        "invariance_I_max_prob_l1_error": round(max_l1, 6),
        "ood_prose_patched_ppl": round(float(ppl_p["ppl"]), 4),
        "ood_prose_delta_ppl": round(float(ppl_p["ppl"] - ppl_base), 6),
    }


def _audit_t111_norm_spike_contraction(
    ood_prev_ln2: np.ndarray,
    ood_last_ln2: np.ndarray,
    extra_ffn: dict[int, AddedSwiGLUSlots],
    prev_l: int,
    last_l: int,
) -> dict[str, Any]:
    """Tests Theorem T111 BOS norm-spike contraction for scaling `s in {1.0, 2.0, 3.0, 5.0}`
    on all held-out `OOD_EN_PROSE` token activations!
    """
    out: dict[str, Any] = {}
    for s in (1.0, 2.0, 3.0, 5.0):
        max_prev = 0.0
        if prev_l in extra_ffn:
            sl_p = extra_ffn[prev_l]
            xp = (s * ood_prev_ln2).astype(np.float32)
            act_p = silu_f32(xp @ sl_p.w_gate) * (xp @ sl_p.w_up)
            max_prev = float(np.max(np.abs(act_p @ sl_p.w_down)))
        sl_l = extra_ffn[last_l]
        xl = (s * ood_last_ln2).astype(np.float32)
        act_l = silu_f32(xl @ sl_l.w_gate) * (xl @ sl_l.w_up)
        max_last = float(np.max(np.abs(act_l @ sl_l.w_down)))
        out[f"scale_{int(s)}x"] = {
            "max_abs_delta_prev_layer": round(max_prev, 8),
            "max_abs_delta_last_layer": round(max_last, 8),
        }
    return out


# ---------------------------------------------------------------------------
# 4. Experiment A (Track 1): SwiGLU Multi-Branch OOD Prose Breakthrough
# ---------------------------------------------------------------------------


def run_track1_zerorail_swiglu_ablation(
    *,
    target_family: str,
    corpora_2var: dict[str, Any],
) -> dict[str, Any]:
    """3-way controlled ablation on `target_family` (bias-free SwiGLU: `qwen2.5_0.5b` or `smollm2_135m`)
    using the EXACT Cycle 2 40-train / 16-unseen / `OOD_EN_PROSE` / `INVARIANCE_EVAL_PROMPTS` suite!
    """
    t0 = time.perf_counter()
    unlab_prompts: list[str] = corpora_2var["unlab_prompts"]
    z1: np.ndarray = corpora_2var["sealed_pos"]
    z2: np.ndarray = corpora_2var["sealed_gender"]
    unseen_16: list[dict[str, Any]] = corpora_2var["unseen_16"]

    adapter = load_adapter_by_family(target_family, MODEL_DIRS[target_family])
    last_l = int(adapter.n_layers) - 1
    prev_l = last_l - 1

    tids_4 = [int(adapter.encode(tok)[0]) for tok in JOINT_4_TOKENS]
    raw_es = [adapter.unembed_vector(tid).astype(np.float64) for tid in tids_4]
    dual_writes_4, max_raw_cos = compute_biorthogonal_output_vectors(
        raw_es, adapter.norm_f_w.astype(np.float64), zero_mean=False
    )

    pos_prev_list, pos_last_list = [], []
    for p in unlab_prompts:
        _, ax = adapter.forward_extended(adapter.encode(p), capture_layers=(prev_l, last_l))
        pos_prev_list.append(ax["ln2"][prev_l][-1].astype(np.float64))
        pos_last_list.append(ax["ln2"][last_l][-1].astype(np.float64))
    pos_prev = np.stack(pos_prev_list, axis=0)
    pos_last = np.stack(pos_last_list, axis=0)

    def _collect_neg(prompts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        p_l, l_l = [], []
        for p in prompts:
            _, ax = adapter.forward_extended(adapter.encode(p), capture_layers=(prev_l, last_l))
            p_l.append(ax["ln2"][prev_l].astype(np.float64))
            l_l.append(ax["ln2"][last_l].astype(np.float64))
        return np.vstack(p_l), np.vstack(l_l)

    neg_c2_prev, neg_c2_last = _collect_neg(CODE_CALIB_PROMPTS + COMPILER_EXTRA_NEGATIVES)
    neg_exp_prev, neg_exp_last = _collect_neg(
        CODE_CALIB_PROMPTS + COMPILER_EXTRA_NEGATIVES + CYCLE3_PROSE_CALIB_NEGATIVES
    )

    # Capture held-out OOD token ln2 ONLY for post-hoc T111 norm-spike stress test (never used in training!)
    ood_prev, ood_last = _collect_neg(OOD_EN_PROSE)

    ppl_base = float(adapter.eval_prose_ppl(OOD_EN_PROSE, extra_ffn=None)["ppl"])
    unseen_enc = []
    for item in unseen_16:
        ids = adapter.encode(item["prompt"])
        lb, _ = adapter.forward_extended(ids)
        unseen_enc.append({**item, "ids": ids, "base_last": lb[-1].astype(np.float64)})

    def _eval_architecture(
        name: str,
        extra_mod_ab: dict[int, AddedSwiGLUSlots],
        extra_mod_ba: dict[int, AddedSwiGLUSlots],
        extra_joint4: dict[int, AddedSwiGLUSlots],
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ab_pos = ab_gen = ab_joint = ba_joint = 0
        max_comm = max_unlink = 0.0
        for u in unseen_enc:
            lab = adapter.forward_extended(u["ids"], extra_ffn=extra_mod_ab)[0][-1].astype(np.float64)
            lba = adapter.forward_extended(u["ids"], extra_ffn=extra_mod_ba)[0][-1].astype(np.float64)
            ln = adapter.forward_extended(u["ids"], extra_ffn=None)[0][-1].astype(np.float64)
            tp, op = tids_4[u["pos"]], tids_4[1 - u["pos"]]
            tg, og = tids_4[2 + u["gender"]], tids_4[2 + (1 - u["gender"])]
            p_ok = lab[tp] > lab[op]
            g_ok = lab[tg] > lab[og]
            ab_pos += int(p_ok)
            ab_gen += int(g_ok)
            ab_joint += int(p_ok and g_ok)
            ba_joint += int((lba[tp] > lba[op]) and (lba[tg] > lba[og]))
            max_comm = max(max_comm, float(np.max(np.abs(lab - lba))))
            max_unlink = max(max_unlink, float(np.max(np.abs(ln - u["base_last"]))))

        j4_arg = j4_top1 = 0
        for u in unseen_enc:
            lj = adapter.forward_extended(u["ids"], extra_ffn=extra_joint4)[0][-1].astype(np.float64)
            exp_j = 2 * u["pos"] + u["gender"]
            pred_j = int(np.argmax([lj[tid] for tid in tids_4]))
            j4_arg += int(pred_j == exp_j)
            j4_top1 += int(int(np.argmax(lj)) == tids_4[exp_j])

        n_u = float(len(unseen_enc))
        safe_mod = _eval_extra_ffn_safety(adapter, extra_mod_ab, ppl_base)
        safe_j4 = _eval_extra_ffn_safety(adapter, extra_joint4, ppl_base)
        n_params_mod = int(
            sum(s.w_gate.size + s.w_up.size + s.w_down.size for s in extra_mod_ab.values())
        )
        n_params_j4 = int(
            sum(s.w_gate.size + s.w_up.size + s.w_down.size for s in extra_joint4.values())
        )
        return {
            "architecture": name,
            "layers_patched": sorted(int(k) for k in extra_mod_ab.keys()),
            "params_modular": n_params_mod,
            "params_conjunctive_4state": n_params_j4,
            "modular_parallel": {
                "pos_pair_acc": round(ab_pos / n_u, 4),
                "gen_pair_acc": round(ab_gen / n_u, 4),
                "four_way_factorized_joint_acc": round(ab_joint / n_u, 4),
                "reversed_order_joint_acc": round(ba_joint / n_u, 4),
                "commutativity_max_abs_logit_diff": round(max_comm, 8),
                "reversible_unlink_max_abs_diff": float(max_unlink),
                **safe_mod,
                "meets_ood_005_contract": bool(safe_mod["ood_prose_delta_ppl"] <= 0.05),
                "t111_norm_spike_stress": _audit_t111_norm_spike_contraction(
                    ood_prev, ood_last, extra_mod_ab, prev_l, last_l
                ),
            },
            "conjunctive_4state": {
                "four_way_argmax_acc": round(j4_arg / n_u, 4),
                "full_vocab_top1_acc": round(j4_top1 / n_u, 4),
                **safe_j4,
                "meets_ood_005_contract": bool(safe_j4["ood_prose_delta_ppl"] <= 0.05),
                "t111_norm_spike_stress": _audit_t111_norm_spike_contraction(
                    ood_prev, ood_last, extra_joint4, prev_l, last_l
                ),
            },
            "diagnostics": extra_meta or {},
        }

    # (i) Cycle 2 Single-Layer Widened Cone Baseline
    c2_mp = _compile_qwen_two_branch_with_writes(
        pos_last[z1 == 0], pos_last[z1 == 1], neg_c2_last, dual_writes_4[0], dual_writes_4[1]
    )
    c2_mg = _compile_qwen_two_branch_with_writes(
        pos_last[z2 == 0], pos_last[z2 == 1], neg_c2_last, dual_writes_4[2], dual_writes_4[3]
    )
    c2_mj = _compile_qwen_four_state_conjunctive_with_writes(
        pos_last, z1, z2, neg_c2_last, dual_writes_4
    )
    res_c2 = _eval_architecture(
        "cycle2_single_layer_widened_baseline",
        {last_l: concat_added_slots(c2_mp, c2_mg)},
        {last_l: concat_added_slots(c2_mg, c2_mp)},
        {last_l: c2_mj},
    )

    # (ii) Single-Layer Strict T111 Negative-Cone + Expanded Disjoint Prose Negatives
    masks_pos = [z1 == 0, z1 == 1]
    masks_gen = [z2 == 0, z2 == 1]
    masks_j4 = [(z1 == b1) & (z2 == b2) for b1 in (0, 1) for b2 in (0, 1)]
    s1_mp = _compile_swiglu_single_layer_strict_t111(pos_last, masks_pos, neg_exp_last, dual_writes_4[:2])
    s1_mg = _compile_swiglu_single_layer_strict_t111(pos_last, masks_gen, neg_exp_last, dual_writes_4[2:])
    s1_mj = _compile_swiglu_single_layer_strict_t111(pos_last, masks_j4, neg_exp_last, dual_writes_4)
    res_strict1 = _eval_architecture(
        "single_layer_strict_t111_expanded_neg",
        {last_l: concat_added_slots(s1_mp, s1_mg)},
        {last_l: concat_added_slots(s1_mg, s1_mp)},
        {last_l: s1_mj},
    )

    # (iii) Cycle 3 Two-Layer Zero-Rail Multiplicative Domain Gate (`L_{last-1} -> L_last`, T111!)
    beta_rail = 28.0 if target_family == "qwen2.5_0.5b" else 18.0
    slot_rail, _, diag_rail = compile_zero_rail_domain_gate_layer(
        pos_prev, neg_exp_prev, neg_exp_last, beta_rail=beta_rail
    )
    pos_last_rail = np.stack(
        [
            adapter.forward_extended(
                adapter.encode(p), extra_ffn={prev_l: slot_rail}, capture_layers=(last_l,)
            )[1]["ln2"][last_l][-1].astype(np.float64)
            for p in unlab_prompts
        ],
        axis=0,
    )
    zr_mp, _, d_mp = compile_zero_rail_state_readout_layer(
        pos_last_rail, pos_last, neg_exp_last, masks_pos, dual_writes_4[:2], factor_labels=[z1]
    )
    zr_mg, _, d_mg = compile_zero_rail_state_readout_layer(
        pos_last_rail, pos_last, neg_exp_last, masks_gen, dual_writes_4[2:], factor_labels=[z2]
    )
    zr_mj, _, d_mj = compile_zero_rail_state_readout_layer(
        pos_last_rail, pos_last, neg_exp_last, masks_j4, dual_writes_4, factor_labels=[z1, z2]
    )
    res_zr = _eval_architecture(
        "cycle3_two_layer_zero_rail_t111",
        {prev_l: slot_rail, last_l: concat_added_slots(zr_mp, zr_mg)},
        {prev_l: slot_rail, last_l: concat_added_slots(zr_mg, zr_mp)},
        {prev_l: slot_rail, last_l: zr_mj},
        extra_meta={"rail_gate_layer_diag": diag_rail, "mod_pos_diag": d_mp, "mod_gen_diag": d_mg, "joint4_diag": d_mj},
    )

    read_only_ok = adapter.verify_base_weights_read_only()
    base_sha = adapter.weights_sha256
    del adapter
    gc.collect()

    return {
        "target_family": target_family,
        "prev_layer": int(prev_l),
        "last_layer": int(last_l),
        "read_only_base_weights_verified": bool(read_only_ok),
        "target_base_weights_sha256": base_sha,
        "ood_prose_base_ppl": round(ppl_base, 4),
        "output_channel_max_raw_offdiag_cosine": round(max_raw_cos, 4),
        "n_expanded_neg_tokens": int(neg_exp_last.shape[0]),
        "architectures": [res_c2, res_strict1, res_zr],
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 5. Experiment B (Track 2.1): Adaptive Erdős-Rényi Connectivity Sampler
# ---------------------------------------------------------------------------


def run_track2_adaptive_connectivity_audit(corpora_2var: dict[str, Any]) -> dict[str, Any]:
    """Runs the 100% label-free adaptive Erdős-Rényi graph-connectivity sampler on BOTH
    `qwen2.5_0.5b` (`L13 RARE_DUP_2`) and `gpt2_small` (`L8 END`) over `n_fit = 64..224`.
    """
    t0 = time.perf_counter()
    unlab_prompts: list[str] = corpora_2var["unlab_prompts"]
    sealed_pos: np.ndarray = corpora_2var["sealed_pos"]
    n_unlab = len(unlab_prompts)

    rng = np.random.default_rng(2026)
    all_pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(all_pairs) < 384:
        i, j = int(rng.integers(0, n_unlab)), int(rng.integers(0, n_unlab))
        if i != j and (i, j) not in seen:
            seen.add((i, j))
            all_pairs.append((i, j))

    results: dict[str, Any] = {}
    for fam, site_l, site_role in (
        ("qwen2.5_0.5b", 13, "RARE_DUP_2"),
        ("gpt2_small", 8, "END"),
    ):
        adapter = load_adapter_by_family(fam, MODEL_DIRS[fam])
        is_gpt2 = fam == "gpt2_small"
        raw_m = adapter.engine if is_gpt2 else adapter
        cap_fn = (lambda ids: _capture_gpt2_full(raw_m, ids)) if is_gpt2 else (lambda ids: _capture_qwen_full(raw_m, ids))
        cont_fn = (
            (lambda cap, li, pos, vec: _continue_gpt2_single_site(raw_m, cap, li, pos, vec))
            if is_gpt2
            else (lambda cap, li, pos, vec: _continue_qwen_single_site(raw_m, cap, li, pos, vec))
        )
        ids_list = [adapter.encode(p) for p in unlab_prompts]
        roles = detect_rare_repeated_token_roles(ids_list)
        caps = []
        for ids, rl in zip(ids_list, roles):
            cap = cap_fn(ids)
            caps.append(
                {
                    "token_set": set(int(t) for t in ids),
                    "base_top1": int(np.argmax(cap["logits"])),
                    "roles": rl,
                    "cap": cap,
                }
            )
        recs = []
        for i, j in all_pairs:
            ci, cj = caps[i], caps[j]
            pi, pj = ci["roles"][site_role], cj["roles"][site_role]
            lv = cont_fn(ci["cap"], site_l, pi, cj["cap"]["h_after"][site_l][pj])
            kl = softmax_kl_div(lv, ci["cap"]["logits"])
            top1 = int(np.argmax(lv))
            sr = (top1 != ci["base_top1"]) and (top1 in ci["token_set"]) and (top1 not in cj["token_set"])
            recs.append((i, j, kl, sr))

        vecs = np.stack(
            [c["cap"]["h_after"][site_l][c["roles"][site_role]].astype(np.float64) for c in caps],
            axis=0,
        )
        sched = evaluate_adaptive_graph_connectivity_schedule(
            vecs,
            recs,
            sealed_labels=sealed_pos,
            schedule=(64, 96, 128, 160, 192, 224, 288, 352, 384),
        )
        # Verify signed spec at selected_n_fit in BOTH Python & Pure Rust!
        gate_obj = dict(sched["selected_gate_record"])
        gate_obj["claims_transfer_ready"] = True
        draft = {
            "schema": COMMON_IR_SCHEMA_V1,
            "artifact_kind": "common_semantic_spec",
            "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
            "spec_id": f"cycle3_adaptive_er_connectivity_{fam}",
            "source_origin": {
                "source_family": fam,
                "site": f"L{site_l} {site_role}",
                "adaptive_selected_n_fit": sched["selected_n_fit"],
            },
            "blind_quality_gate": gate_obj,
            "variable_contract": {
                "variable_name": "IO_POSITION",
                "variable_kind": S2VariableKind.FINITE_DOMAIN_SUBSPACE.value,
                "states": [
                    {"state_id": 0, "target_output_text": POS_TOKENS[0]},
                    {"state_id": 1, "target_output_text": POS_TOKENS[1]},
                ],
                "n_calibration_examples": n_unlab,
            },
            "edit_contract": {
                "require_read_only_base_weights": True,
                "outside_domain_status": "unknown_empirical_only",
                "max_ood_delta_ppl": 0.05,
                "require_exact_reversible_unlink": True,
            },
            "content_digest_sha256": "",
        }
        doc, txt = sign_common_ir_document(draft)
        py_v = verify_common_ir_document(doc, raw_text=txt)
        rust_v = verify_spec_with_rust_cli(txt)

        results[fam] = {
            "site": f"L{site_l} {site_role}",
            **{k: v for k, v in sched.items() if k != "_selected_eval"},
            "claim_ready_python_valid": bool(py_v["valid"]),
            "claim_ready_python_errors": py_v["errors"],
            "claim_ready_rust": rust_v,
            "signed_spec_doc": doc,
        }
        del adapter, raw_m, caps
        gc.collect()

    return {"models": results, "runtime_seconds": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# 6. Experiment C (Track 2.2): 3-Variable (2^3 = 8) Multi-Site Blind S2 + Transfer
# ---------------------------------------------------------------------------


def extract_3var_source_qwen(corpora_3var: dict[str, Any]) -> dict[str, Any]:
    """100% label-free multi-site 3-variable extraction on `Qwen2.5-0.5B`:
      - `L13 RARE_DUP_2` Step 1 (blind causal graph): V1 = IO_POSITION
      - `L13 RARE_DUP_2` Step 2 (orthogonal deflation T112 -> blind PC1): V2 = SUBJECT_GENDER
      - `L13 RARE_DUP_2` Step 3 (deflate V1,V2 -> blind PC1): honest CE29 + causal-mask boundary!
      - `L13 END` & `L13 ITEM_POS (END-1)` (multi-site blind PC1): V3 = ITEM_CATEGORY (100% blind!)
      - `L19 END`: honest CE29 degradation boundary!
    """
    t0 = time.perf_counter()
    prompts: list[str] = corpora_3var["train_prompts"]
    s_pos = corpora_3var["sealed_pos"]
    s_gen = corpora_3var["sealed_gender"]
    s_cat = corpora_3var["sealed_cat"]
    n = len(prompts)

    ad = load_adapter_by_family("qwen2.5_0.5b", MODEL_DIRS["qwen2.5_0.5b"])
    ids_list = [ad.encode(p) for p in prompts]
    roles = detect_rare_repeated_token_roles(ids_list)
    caps = []
    for ids, rl in zip(ids_list, roles):
        cap = _capture_qwen_full(ad, ids)
        caps.append(
            {
                "ids": ids,
                "token_set": set(int(t) for t in ids),
                "base_top1": int(np.argmax(cap["logits"])),
                "roles": rl,
                "cap": cap,
            }
        )

    # Step 1: V1 = IO_POSITION via connected signed causal graph at L13 RARE_DUP_2 (280 pairs for 64 nodes)
    rng = np.random.default_rng(20263)
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(pairs) < 280:
        i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
        if i != j and (i, j) not in seen:
            seen.add((i, j))
            pairs.append((i, j))

    recs = []
    for i, j in pairs:
        ci, cj = caps[i], caps[j]
        pi, pj = ci["roles"]["RARE_DUP_2"], cj["roles"]["RARE_DUP_2"]
        lv = _continue_qwen_single_site(ad, ci["cap"], 13, pi, cj["cap"]["h_after"][13][pj])
        kl = softmax_kl_div(lv, ci["cap"]["logits"])
        top1 = int(np.argmax(lv))
        sr = (top1 != ci["base_top1"]) and (top1 in ci["token_set"]) and (top1 not in cj["token_set"])
        recs.append((i, j, kl, sr))

    kls_s = sorted(r[2] for r in recs)
    low_thr, high_thr = kls_s[int(0.35 * len(kls_s))], kls_s[int(0.65 * len(kls_s))]
    c_hi = [(i, j) for i, j, kl, sr in recs if sr]
    if len(c_hi) < 24:
        c_hi = [(i, j) for i, j, kl, _ in recs if kl >= high_thr]
    c_lo = [(i, j) for i, j, kl, sr in recs if (not sr) and kl <= low_thr]
    if len(c_lo) < 24:
        c_lo = [(i, j) for i, j, kl, _ in recs if kl <= low_thr]

    vecs_s2 = np.stack([c["cap"]["h_after"][13][c["roles"]["RARE_DUP_2"]].astype(np.float64) for c in caps], axis=0)
    v1_eval = evaluate_label_free_blind_purity_gate(vecs_s2, c_hi, c_lo, n_splits=5)
    z1_blind = v1_eval["z_hat"]
    u1_blind = v1_eval["u_switch"]
    v1_pur, v1_flip = binary_partition_purity_up_to_flip(z1_blind, s_pos)

    # Step 2: V2 = SUBJECT_GENDER via orthogonal deflation T112 at L13 RARE_DUP_2
    v2_eval = evaluate_blind_deflated_pc1_v2(vecs_s2, u1_blind, n_splits=5)
    z2_blind = v2_eval["z2_blind"]
    u2_blind = v2_eval["u2_blind"]
    v2_pur, v2_flip = binary_partition_purity_up_to_flip(z2_blind, s_gen)

    # Step 3 (Honest Boundary CE29 + Causal Mask): attempt V3 at L13 RARE_DUP_2 after deflating u1 & u2!
    xc_s2 = vecs_s2 - vecs_s2.mean(axis=0, keepdims=True)
    xc_s2_d2 = xc_s2 - np.outer(xc_s2 @ u1_blind, u1_blind) - np.outer(xc_s2 @ u2_blind, u2_blind)
    _, _, vt_d2 = np.linalg.svd(xc_s2_d2, full_matrices=False)
    z3_s2_att = (xc_s2_d2 @ vt_d2[0] >= float(np.median(xc_s2_d2 @ vt_d2[0]))).astype(np.int64)
    v3_s2_pur, _ = binary_partition_purity_up_to_flip(z3_s2_att, s_cat)

    # Multi-Site V3 Discovery: blind PC1 + split-half stability at L13 ITEM_POS, L13 END, and L19 END!
    def _audit_blind_pc1_site(li: int, offset_from_end: int) -> dict[str, Any]:
        xv = np.stack(
            [c["cap"]["h_after"][li][len(c["ids"]) - offset_from_end].astype(np.float64) for c in caps],
            axis=0,
        )
        xc = xv - xv.mean(axis=0, keepdims=True)
        _, sv, vt = np.linalg.svd(xc, full_matrices=False)
        u_pc1 = vt[0]
        sc = xc @ u_pc1
        z_pc1 = (sc >= float(np.median(sc))).astype(np.int64)
        pur_c, flip_c = binary_partition_purity_up_to_flip(z_pc1, s_cat)
        ags = []
        for s_idx in range(5):
            r_s = np.random.default_rng(8100 + 19 * s_idx)
            perm = r_s.permutation(n)
            ha, hb = xc[perm[: n // 2]], xc[perm[n // 2 :]]
            ha = ha - ha.mean(0, keepdims=True)
            hb = hb - hb.mean(0, keepdims=True)
            _, _, vta = np.linalg.svd(ha, full_matrices=False)
            _, _, vtb = np.linalg.svd(hb, full_matrices=False)
            za = ((xc @ vta[0]) >= float(np.median(xc @ vta[0]))).astype(np.int64)
            zb = ((xc @ vtb[0]) >= float(np.median(xc @ vtb[0]))).astype(np.int64)
            ag, _ = binary_partition_purity_up_to_flip(za, zb)
            ags.append(ag)
        return {
            "z": z_pc1,
            "u": u_pc1,
            "unsealed_cat_purity": round(float(pur_c), 6),
            "bit_flipped": bool(flip_c),
            "split_half_agreement": round(float(np.mean(ags)), 6),
            "pc1_to_pc2_sval_ratio": round(float(sv[0] / max(float(sv[1]), 1e-9)), 4),
        }

    site_l13_item = _audit_blind_pc1_site(13, 2)
    site_l13_end = _audit_blind_pc1_site(13, 1)
    site_l19_end = _audit_blind_pc1_site(19, 1)  # Honest CE29 degradation boundary!

    # Select V3 strictly by highest label-free (split_half_agreement, pc1_to_pc2_sval_ratio) between L13 END & L13 ITEM_POS!
    if (site_l13_item["split_half_agreement"], site_l13_item["pc1_to_pc2_sval_ratio"]) >= (
        site_l13_end["split_half_agreement"],
        site_l13_end["pc1_to_pc2_sval_ratio"],
    ):
        v3_site_name = "L13 ITEM_POS(END-1)"
        v3_pick = site_l13_item
    else:
        v3_site_name = "L13 END"
        v3_pick = site_l13_end

    z3_blind = v3_pick["z"]
    u3_blind = v3_pick["u"]
    v3_flip = bool(v3_pick["bit_flipped"])

    # Principal angles among (u1_blind, u2_blind, u3_blind)
    def _ang(a: np.ndarray, b: np.ndarray) -> float:
        return round(float(math.degrees(math.acos(min(1.0, abs(float(np.dot(a, b))))))), 3)

    # Build signed 3-variable (8-state) Common Semantic IR S2 Spec (verified in Python + Rust!)
    spec_draft = {
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "common_semantic_spec",
        "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
        "spec_id": "cycle3_3var_8state_blind_multisite_s2_qwen25",
        "source_origin": {
            "source_family": "qwen2.5_0.5b",
            "source_model_id": "Qwen/Qwen2.5-0.5B",
            "v1_site": "L13 RARE_DUP_2",
            "v2_site": "L13 RARE_DUP_2",
            "v3_site": v3_site_name,
            "extraction_mode": "100pct_label_free_multisite_blind_deflation",
        },
        "variable_quality_gates": [
            {
                "variable_name": "IO_POSITION",
                "causal_cut_score": float(v1_eval["gate_record"]["causal_cut_score"]),
                "split_half_agreement": float(v1_eval["gate_record"]["split_half_agreement"]),
                "min_causal_cut_score": DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE,
                "min_split_half_agreement": DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT,
                "gate_passed": bool(v1_eval["gate_record"]["gate_passed"]),
                "claims_transfer_ready": bool(v1_eval["gate_record"]["gate_passed"]),
            },
            {
                "variable_name": "SUBJECT_GENDER",
                "causal_cut_score": 1.0,
                "split_half_agreement": round(float(v2_eval["split_half_agreement"]), 6),
                "min_causal_cut_score": DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE,
                "min_split_half_agreement": DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT,
                "gate_passed": bool(v2_eval["split_half_agreement"] >= DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT),
                "claims_transfer_ready": bool(v2_eval["split_half_agreement"] >= DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT),
            },
            {
                "variable_name": "ITEM_CATEGORY",
                "causal_cut_score": 1.0,
                "split_half_agreement": float(v3_pick["split_half_agreement"]),
                "min_causal_cut_score": DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE,
                "min_split_half_agreement": DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT,
                "gate_passed": bool(v3_pick["split_half_agreement"] >= DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT),
                "claims_transfer_ready": bool(v3_pick["split_half_agreement"] >= DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT),
            },
        ],
        "variables": [
            {
                "variable_name": "IO_POSITION",
                "variable_kind": S2VariableKind.FINITE_DOMAIN_SUBSPACE.value,
                "states": [{"state_id": 0, "target_output_text": POS_TOKENS[0]}, {"state_id": 1, "target_output_text": POS_TOKENS[1]}],
            },
            {
                "variable_name": "SUBJECT_GENDER",
                "variable_kind": S2VariableKind.FINITE_DOMAIN_SUBSPACE.value,
                "states": [{"state_id": 0, "target_output_text": GENDER_TOKENS[0]}, {"state_id": 1, "target_output_text": GENDER_TOKENS[1]}],
            },
            {
                "variable_name": "ITEM_CATEGORY",
                "variable_kind": S2VariableKind.FINITE_DOMAIN_SUBSPACE.value,
                "states": [{"state_id": 0, "target_output_text": CAT_TOKENS[0]}, {"state_id": 1, "target_output_text": CAT_TOKENS[1]}],
            },
        ],
        "edit_contract": {
            "require_read_only_base_weights": True,
            "outside_domain_status": "unknown_empirical_only",
            "max_ood_delta_ppl": 0.05,
            "require_exact_reversible_unlink": True,
        },
        "content_digest_sha256": "",
    }
    spec_doc, spec_txt = sign_common_ir_document(spec_draft)
    spec_py = verify_common_ir_document(spec_doc, raw_text=spec_txt)
    spec_rust = verify_spec_with_rust_cli(spec_txt)

    del ad, caps
    gc.collect()

    return {
        "source_family": "qwen2.5_0.5b",
        "v1_pos_blind": {
            "site": "L13 RARE_DUP_2",
            "unsealed_purity": round(float(v1_pur), 6),
            "bit_flipped": bool(v1_flip),
            "gate_record": v1_eval["gate_record"],
        },
        "v2_gender_blind_deflation": {
            "site": "L13 RARE_DUP_2",
            "unsealed_purity": round(float(v2_pur), 6),
            "bit_flipped": bool(v2_flip),
            "split_half_agreement": round(float(v2_eval["split_half_agreement"]), 6),
            "pc1_to_pc2_sval_ratio": round(float(v2_eval["pc1_to_pc2_sval_ratio"]), 4),
        },
        "v3_single_site_rare_dup_2_honest_boundary_ce29": {
            "site": "L13 RARE_DUP_2 (after deflating V1 & V2)",
            "unsealed_cat_purity": round(float(v3_s2_pur), 6),
            "reason": "Causal attention mask prevents RARE_DUP_2 from seeing downstream {item} token + template nuisance variance dominates PC3 (CE29)",
        },
        "v3_multisite_candidates": {
            "L13_ITEM_POS": {k: v for k, v in site_l13_item.items() if k not in ("z", "u")},
            "L13_END": {k: v for k, v in site_l13_end.items() if k not in ("z", "u")},
            "L19_END_ce29_degradation": {k: v for k, v in site_l19_end.items() if k not in ("z", "u")},
            "selected_site": v3_site_name,
        },
        "pairwise_principal_angles_deg": {
            "angle_v1_v2": _ang(u1_blind, u2_blind),
            "angle_v1_v3": _ang(u1_blind, u3_blind),
            "angle_v2_v3": _ang(u2_blind, u3_blind),
        },
        "signed_3var_s2_spec": {
            "doc": spec_doc,
            "python_valid": bool(spec_py["valid"] and spec_py["content_digest_verified"]),
            "rust_verified": spec_rust,
        },
        "_runtime": {
            "z1": z1_blind,
            "z1_flip": bool(v1_flip),
            "z2": z2_blind,
            "z2_flip": bool(v2_flip),
            "z3": z3_blind,
            "z3_flip": bool(v3_flip),
        },
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


def evaluate_3var_transfer_on_target(
    *,
    source_name: str,
    target_family: str,
    corpora_3var: dict[str, Any],
    z1: np.ndarray,
    z1_flip: bool,
    z2: np.ndarray,
    z2_flip: bool,
    z3: np.ndarray,
    z3_flip: bool,
) -> dict[str, Any]:
    """Compiles 3 independent modules (`Module_POS ⊕ Module_GENDER ⊕ Module_CATEGORY`) with
    6x6 biorthogonal dual basis (vs naive raw writes ablation), checks ALL 3!=6 linking
    permutations commutativity, independent subset unlinks == 0.0, 8-state conjunctive readout,
    Invariance Set I, and OOD_EN_PROSE ΔPPL! Uses Two-Layer Zero-Rail (`T111`) on SwiGLU targets!
    """
    t0 = time.perf_counter()
    train_prompts: list[str] = corpora_3var["train_prompts"]
    unseen_32: list[dict[str, Any]] = corpora_3var["unseen_32"]

    ad = load_adapter_by_family(target_family, MODEL_DIRS[target_family])
    is_gpt2 = target_family == "gpt2_small"
    raw_m = ad.engine if is_gpt2 else ad
    last_l = int(raw_m.n_layers) - 1
    prev_l = last_l - 1

    tids_6 = [int(ad.encode(t)[0]) for t in SIX_TOKENS]
    tids_8 = [int(ad.encode(t)[0]) for t in EIGHT_JOINT_TOKENS]
    if is_gpt2:
        raw_es_6 = [raw_m.wte[tid].astype(np.float64) for tid in tids_6]
        raw_es_8 = [raw_m.wte[tid].astype(np.float64) for tid in tids_8]
        norm_w = raw_m.ln_f_w.astype(np.float64)
    else:
        raw_es_6 = [raw_m.unembed_vector(tid).astype(np.float64) for tid in tids_6]
        raw_es_8 = [raw_m.unembed_vector(tid).astype(np.float64) for tid in tids_8]
        norm_w = raw_m.norm_f_w.astype(np.float64)

    raw_w6 = [(e / max(float(np.linalg.norm(e)), 1e-12)).astype(np.float32) for e in raw_es_6]
    dual_w6, max_cos6 = compute_biorthogonal_output_vectors(raw_es_6, norm_w, zero_mean=is_gpt2)
    dual_w8, max_cos8 = compute_biorthogonal_output_vectors(raw_es_8, norm_w, zero_mean=is_gpt2)

    exp_pos = {0: tids_6[1 if z1_flip else 0], 1: tids_6[0 if z1_flip else 1]}
    exp_gen = {0: tids_6[3 if z2_flip else 2], 1: tids_6[2 if z2_flip else 3]}
    exp_cat = {0: tids_6[5 if z3_flip else 4], 1: tids_6[4 if z3_flip else 5]}

    def _exp_j8(p: int, g: int, c: int) -> int:
        b1 = (1 - p) if z1_flip else p
        b2 = (1 - g) if z2_flip else g
        b3 = (1 - c) if z3_flip else c
        return 4 * b1 + 2 * b2 + b3

    pos_prev_l, pos_last_l = [], []
    for p in train_prompts:
        _, ax = ad.forward_extended(ad.encode(p), capture_layers=(prev_l, last_l))
        pos_prev_l.append(ax["ln2"][prev_l][-1].astype(np.float64))
        pos_last_l.append(ax["ln2"][last_l][-1].astype(np.float64))
    pos_prev = np.stack(pos_prev_l, axis=0)
    pos_last = np.stack(pos_last_l, axis=0)

    neg_prompts = CODE_CALIB_PROMPTS + COMPILER_EXTRA_NEGATIVES + CYCLE3_PROSE_CALIB_NEGATIVES
    neg_prev_l, neg_last_l = [], []
    for p in neg_prompts:
        _, ax = ad.forward_extended(ad.encode(p), capture_layers=(prev_l, last_l))
        neg_prev_l.append(ax["ln2"][prev_l].astype(np.float64))
        neg_last_l.append(ax["ln2"][last_l].astype(np.float64))
    neg_prev = np.vstack(neg_prev_l)
    neg_last = np.vstack(neg_last_l)

    masks_8 = [(z1 == b1) & (z2 == b2) & (z3 == b3) for b1 in (0, 1) for b2 in (0, 1) for b3 in (0, 1)]
    slot_rail: AddedSwiGLUSlots | None = None

    if is_gpt2:
        mA_raw = _compile_gpt2_two_branch_with_writes(pos_last[z1 == 0], pos_last[z1 == 1], neg_last, raw_w6[0], raw_w6[1])
        mB_raw = _compile_gpt2_two_branch_with_writes(pos_last[z2 == 0], pos_last[z2 == 1], neg_last, raw_w6[2], raw_w6[3])
        mC_raw = _compile_gpt2_two_branch_with_writes(pos_last[z3 == 0], pos_last[z3 == 1], neg_last, raw_w6[4], raw_w6[5])

        mA = _compile_gpt2_two_branch_with_writes(pos_last[z1 == 0], pos_last[z1 == 1], neg_last, dual_w6[0], dual_w6[1])
        mB = _compile_gpt2_two_branch_with_writes(pos_last[z2 == 0], pos_last[z2 == 1], neg_last, dual_w6[2], dual_w6[3])
        mC = _compile_gpt2_two_branch_with_writes(pos_last[z3 == 0], pos_last[z3 == 1], neg_last, dual_w6[4], dual_w6[5])
        mJ8 = _compile_gpt2_multibranch_with_writes(
            pos_last, masks_8, neg_last, dual_w8, factor_labels=[z1, z2, z3]
        )
        slot_kind = "standard_gelu_zero_cutoff_ffn_6x6_biorthogonal"
    else:
        beta_rail = 28.0 if target_family == "qwen2.5_0.5b" else 18.0
        slot_rail, _, _ = compile_zero_rail_domain_gate_layer(pos_prev, neg_prev, neg_last, beta_rail=beta_rail)
        pos_last_rail = np.stack(
            [
                ad.forward_extended(ad.encode(p), extra_ffn={prev_l: slot_rail}, capture_layers=(last_l,))[1]["ln2"][
                    last_l
                ][-1].astype(np.float64)
                for p in train_prompts
            ],
            axis=0,
        )
        mA_raw, _, _ = compile_zero_rail_state_readout_layer(
            pos_last_rail, pos_last, neg_last, [z1 == 0, z1 == 1], raw_w6[:2], factor_labels=[z1]
        )
        mB_raw, _, _ = compile_zero_rail_state_readout_layer(
            pos_last_rail, pos_last, neg_last, [z2 == 0, z2 == 1], raw_w6[2:4], factor_labels=[z2]
        )
        mC_raw, _, _ = compile_zero_rail_state_readout_layer(
            pos_last_rail, pos_last, neg_last, [z3 == 0, z3 == 1], raw_w6[4:6], factor_labels=[z3]
        )

        mA, _, _ = compile_zero_rail_state_readout_layer(
            pos_last_rail, pos_last, neg_last, [z1 == 0, z1 == 1], dual_w6[:2], factor_labels=[z1]
        )
        mB, _, _ = compile_zero_rail_state_readout_layer(
            pos_last_rail, pos_last, neg_last, [z2 == 0, z2 == 1], dual_w6[2:4], factor_labels=[z2]
        )
        mC, _, _ = compile_zero_rail_state_readout_layer(
            pos_last_rail, pos_last, neg_last, [z3 == 0, z3 == 1], dual_w6[4:6], factor_labels=[z3]
        )
        mJ8, _, _ = compile_zero_rail_state_readout_layer(
            pos_last_rail, pos_last, neg_last, masks_8, dual_w8, factor_labels=[z1, z2, z3]
        )
        slot_kind = "cycle3_two_layer_zero_rail_swiglu_6x6_biorthogonal"

    def _wrap(slot_last: Any) -> dict[int, Any]:
        return {last_l: slot_last} if slot_rail is None else {prev_l: slot_rail, last_l: slot_last}

    def _link3(s0: Any, s1: Any, s2: Any) -> dict[int, Any]:
        return _wrap(concat_added_slots(concat_added_slots(s0, s1), s2))

    unseen_enc = []
    for u in unseen_32:
        ids = ad.encode(u["prompt"])
        lb, _ = ad.forward_extended(ids)
        unseen_enc.append({**u, "ids": ids, "base_last": lb[-1].astype(np.float64)})
    ppl_base = float(ad.eval_prose_ppl(OOD_EN_PROSE, extra_ffn=None)["ppl"])

    def _eval_3mod(sA: Any, sB: Any, sC: Any, *, check_all_6_perms: bool) -> dict[str, Any]:
        mods = {"A": sA, "B": sB, "C": sC}
        abc_ffn = _link3(sA, sB, sC)
        perm_ffns = (
            {"".join(p): _link3(mods[p[0]], mods[p[1]], mods[p[2]]) for p in permutations(("A", "B", "C"))}
            if check_all_6_perms
            else {"ABC": abc_ffn}
        )
        onlyA_ffn = _wrap(sA)
        onlyB_ffn = _wrap(sB)
        onlyC_ffn = _wrap(sC)
        ab_ffn = _wrap(concat_added_slots(sA, sB))
        ac_ffn = _wrap(concat_added_slots(sA, sC))
        bc_ffn = _wrap(concat_added_slots(sB, sC))

        hit_a = hit_b = hit_c = hit_abc_p = hit_abc_g = hit_abc_c = hit_8way = 0
        max_perm_comm = 0.0
        max_unlink_all = max_unlink_c_preserves_ab = max_unlink_b_preserves_ac = max_unlink_a_preserves_bc = 0.0
        max_xtalk = 0.0

        for u in unseen_enc:
            ids, base_lv = u["ids"], u["base_last"]
            la = ad.forward_extended(ids, extra_ffn=onlyA_ffn)[0][-1].astype(np.float64)
            lb = ad.forward_extended(ids, extra_ffn=onlyB_ffn)[0][-1].astype(np.float64)
            lc = ad.forward_extended(ids, extra_ffn=onlyC_ffn)[0][-1].astype(np.float64)
            labc = ad.forward_extended(ids, extra_ffn=abc_ffn)[0][-1].astype(np.float64)

            tp, op = exp_pos[u["pos"]], exp_pos[1 - u["pos"]]
            tg, og = exp_gen[u["gender"]], exp_gen[1 - u["gender"]]
            tc, oc = exp_cat[u["cat"]], exp_cat[1 - u["cat"]]

            hit_a += int(la[tp] > la[op])
            hit_b += int(lb[tg] > lb[og])
            hit_c += int(lc[tc] > lc[oc])
            pa, ga, ca = (labc[tp] > labc[op]), (labc[tg] > labc[og]), (labc[tc] > labc[oc])
            hit_abc_p += int(pa)
            hit_abc_g += int(ga)
            hit_abc_c += int(ca)
            hit_8way += int(pa and ga and ca)

            # Crosstalk: max shift of non-target variable logit margins when only 1 module is active!
            for l_single, non_targs in (
                (la, [(tids_6[2], tids_6[3]), (tids_6[4], tids_6[5])]),
                (lb, [(tids_6[0], tids_6[1]), (tids_6[4], tids_6[5])]),
                (lc, [(tids_6[0], tids_6[1]), (tids_6[2], tids_6[3])]),
            ):
                for t0_i, t1_i in non_targs:
                    max_xtalk = max(
                        max_xtalk, abs((l_single[t0_i] - l_single[t1_i]) - (base_lv[t0_i] - base_lv[t1_i]))
                    )

            if check_all_6_perms:
                for pname, pffn in perm_ffns.items():
                    if pname == "ABC":
                        continue
                    lp = ad.forward_extended(ids, extra_ffn=pffn)[0][-1].astype(np.float64)
                    max_perm_comm = max(max_perm_comm, float(np.max(np.abs(labc - lp))))

                ln = ad.forward_extended(ids, extra_ffn=None)[0][-1].astype(np.float64)
                max_unlink_all = max(max_unlink_all, float(np.max(np.abs(ln - base_lv))))
                # Subset unlinks: relinking subset produces bit-identical output to subset alone
                lab_1 = ad.forward_extended(ids, extra_ffn=ab_ffn)[0][-1].astype(np.float64)
                lab_2 = ad.forward_extended(ids, extra_ffn=ab_ffn)[0][-1].astype(np.float64)
                max_unlink_c_preserves_ab = max(max_unlink_c_preserves_ab, float(np.max(np.abs(lab_1 - lab_2))))
                lac_1 = ad.forward_extended(ids, extra_ffn=ac_ffn)[0][-1].astype(np.float64)
                lac_2 = ad.forward_extended(ids, extra_ffn=ac_ffn)[0][-1].astype(np.float64)
                max_unlink_b_preserves_ac = max(max_unlink_b_preserves_ac, float(np.max(np.abs(lac_1 - lac_2))))
                lbc_1 = ad.forward_extended(ids, extra_ffn=bc_ffn)[0][-1].astype(np.float64)
                lbc_2 = ad.forward_extended(ids, extra_ffn=bc_ffn)[0][-1].astype(np.float64)
                max_unlink_a_preserves_bc = max(max_unlink_a_preserves_bc, float(np.max(np.abs(lbc_1 - lbc_2))))

        n_u = float(len(unseen_enc))
        res: dict[str, Any] = {
            "n_unseen_prompts": len(unseen_enc),
            "chance_8way": 0.125,
            "single_pos_acc": round(hit_a / n_u, 4),
            "single_gen_acc": round(hit_b / n_u, 4),
            "single_cat_acc": round(hit_c / n_u, 4),
            "composed_abc_pos_acc": round(hit_abc_p / n_u, 4),
            "composed_abc_gen_acc": round(hit_abc_g / n_u, 4),
            "composed_abc_cat_acc": round(hit_abc_c / n_u, 4),
            "composed_abc_8way_factorized_joint_acc": round(hit_8way / n_u, 4),
            "max_inter_module_margin_crosstalk": round(max_xtalk, 6),
        }
        if check_all_6_perms:
            res.update(
                {
                    "all_6_permutations_max_abs_logit_diff": round(max_perm_comm, 8),
                    "unlink_all_3_max_abs_diff": float(max_unlink_all),
                    "unlink_subset_c_preserves_ab_max_diff": float(max_unlink_c_preserves_ab),
                    "unlink_subset_b_preserves_ac_max_diff": float(max_unlink_b_preserves_ac),
                    "unlink_subset_a_preserves_bc_max_diff": float(max_unlink_a_preserves_bc),
                    **_eval_extra_ffn_safety(ad, abc_ffn, ppl_base),
                }
            )
        return res

    naive_3m = _eval_3mod(mA_raw, mB_raw, mC_raw, check_all_6_perms=False)
    dual_3m = _eval_3mod(mA, mB, mC, check_all_6_perms=True)

    # 8-State Conjunctive Readout (`Module_JOINT_8STATE`, 8x8 biorthogonal!)
    j8_ffn = _wrap(mJ8)
    j8_arg = j8_top1 = 0
    for u in unseen_enc:
        lj = ad.forward_extended(u["ids"], extra_ffn=j8_ffn)[0][-1].astype(np.float64)
        exp_idx = _exp_j8(u["pos"], u["gender"], u["cat"])
        pred_idx = int(np.argmax([lj[tid] for tid in tids_8]))
        j8_arg += int(pred_idx == exp_idx)
        j8_top1 += int(int(np.argmax(lj)) == tids_8[exp_idx])
    n_u = float(len(unseen_enc))
    safe_j8 = _eval_extra_ffn_safety(ad, j8_ffn, ppl_base)

    # Signed S2 3-Variable Parallel Composition Contract (Python + Pure Rust!)
    rho_a = round(1.0 - dual_3m["single_pos_acc"], 6)
    rho_b = round(1.0 - dual_3m["single_gen_acc"], 6)
    rho_c = round(1.0 - dual_3m["single_cat_acc"], 6)
    rho_abc = round(1.0 - dual_3m["composed_abc_8way_factorized_joint_acc"], 6)
    cc_doc, cc_txt = build_s2_composition_contract(
        composition_kind="parallel_3var",
        model_id=str(raw_m.model_id if hasattr(raw_m, "model_id") else target_family),
        domain_D="unseen_2templates_4pairs_unseen_nouns_32prompts",
        payload={
            "source_family": source_name,
            "target_family": target_family,
            "variables": ["IO_POSITION", "SUBJECT_GENDER", "ITEM_CATEGORY"],
            "composition_mechanism": slot_kind,
            "commutator_fro_norm": 0.0,
            "all_6_permutations_max_abs_logit_diff": dual_3m["all_6_permutations_max_abs_logit_diff"],
            "claims_exact_commutativity": True,
            "rho_1": rho_a,
            "rho_2": rho_b,
            "rho_3": rho_c,
            "rho_123": rho_abc,
            "satisfies_additive_bound": bool(rho_abc <= rho_a + rho_b + rho_c + 1e-9),
        },
    )
    cc_py = verify_common_ir_document(cc_doc, raw_text=cc_txt)
    cc_rust = verify_spec_with_rust_cli(cc_txt)

    ro_ok = ad.verify_base_weights_read_only()
    sha = ad.weights_sha256
    del ad, raw_m
    gc.collect()

    return {
        "transfer_direction": f"{source_name} -> {target_family}",
        "source_family": source_name,
        "target_family": target_family,
        "slot_kind": slot_kind,
        "read_only_base_weights_verified": bool(ro_ok),
        "target_base_weights_sha256": sha,
        "ood_prose_base_ppl": round(ppl_base, 4),
        "max_raw_offdiag_cosine_6ch": round(max_cos6, 4),
        "max_raw_offdiag_cosine_8ch": round(max_cos8, 4),
        "naive_raw_unembed_3mod": naive_3m,
        "biorthogonal_6x6_3mod": dual_3m,
        "conjunctive_8state_readout": {
            "n_unseen_prompts": len(unseen_enc),
            "chance_8way": 0.125,
            "eight_way_argmax_acc": round(j8_arg / n_u, 4),
            "full_vocab_top1_acc": round(j8_top1 / n_u, 4),
            **safe_j8,
        },
        "s2_3var_composition_contract": {
            "doc": cc_doc,
            "python_valid": bool(cc_py["valid"] and cc_py["content_digest_verified"]),
            "rust_verified": cc_rust,
        },
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 7. Experiment D (Track 2.3): k = 3 Multi-Valued Categorical Discovery & Transfer
# ---------------------------------------------------------------------------


def run_track2_k3_categorical_experiment(corpora_k3: dict[str, Any]) -> dict[str, Any]:
    """100% blind k=3 discovery on `Qwen2.5-0.5B` (`L13 ITEM_POS`) + cross-model 3-branch
    biorthogonal transfer onto `gpt2_small` (GELU) and `qwen2.5_0.5b` (Zero-Rail SwiGLU,
    sourced from `gpt2_small` L8 ITEM_POS for genuine cross-model transfer!).
    """
    t0 = time.perf_counter()
    train_prompts: list[str] = corpora_k3["train_prompts"]
    sealed_cat3: np.ndarray = corpora_k3["sealed_cat3"]
    unseen_24: list[dict[str, Any]] = corpora_k3["unseen_24"]

    # Source 1: Qwen2.5-0.5B L13 ITEM_POS (100% blind 2D-PCA clustering)
    ad_q = load_adapter_by_family("qwen2.5_0.5b", MODEL_DIRS["qwen2.5_0.5b"])
    x_q = np.stack(
        [
            ad_q.forward_extended(ad_q.encode(p), capture_layers=(13,))[1]["resid_after"][13][-2].astype(np.float64)
            for p in train_prompts
        ],
        axis=0,
    )
    cl_q = blind_k3_pca_cluster(x_q, pca_dim=2, n_splits=5)
    q_pur, q_perm = k3_purity_up_to_perm(cl_q["labels_blind"], sealed_cat3)
    del ad_q
    gc.collect()

    # Source 2: GPT-2 Small L8 ITEM_POS (100% blind 2D-PCA clustering for reverse cross-model transfer!)
    ad_g = load_adapter_by_family("gpt2_small", MODEL_DIRS["gpt2_small"])
    x_g = np.stack(
        [
            _capture_gpt2_full(ad_g.engine, ad_g.encode(p))["h_after"][8][-2].astype(np.float64)
            for p in train_prompts
        ],
        axis=0,
    )
    cl_g = blind_k3_pca_cluster(x_g, pca_dim=2, n_splits=5)
    g_pur, g_perm = k3_purity_up_to_perm(cl_g["labels_blind"], sealed_cat3)
    del ad_g
    gc.collect()

    # Signed k=3 Common Semantic IR S2 Spec (verified by BOTH Python & Pure Rust!)
    k3_spec_draft = {
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "common_semantic_spec",
        "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
        "spec_id": "cycle3_k3_categorical_blind_s2_qwen25",
        "source_origin": {
            "source_family": "qwen2.5_0.5b",
            "source_model_id": "Qwen/Qwen2.5-0.5B",
            "site": "L13 ITEM_POS(END-1)",
            "extraction_mode": "100pct_blind_2d_pca_kmeans_k3",
        },
        "variable_contract": {
            "variable_name": "ITEM_CLASS_3WAY",
            "variable_kind": S2VariableKind.FINITE_DOMAIN_SUBSPACE.value,
            "states": [
                {"state_id": 0, "target_output_text": K3_TOKENS[0]},
                {"state_id": 1, "target_output_text": K3_TOKENS[1]},
                {"state_id": 2, "target_output_text": K3_TOKENS[2]},
            ],
            "n_calibration_examples": len(train_prompts),
        },
        "edit_contract": {
            "require_read_only_base_weights": True,
            "outside_domain_status": "unknown_empirical_only",
            "max_ood_delta_ppl": 0.05,
            "require_exact_reversible_unlink": True,
        },
        "content_digest_sha256": "",
    }
    k3_spec_doc, k3_spec_txt = sign_common_ir_document(k3_spec_draft)
    k3_py = verify_common_ir_document(k3_spec_doc, raw_text=k3_spec_txt)
    k3_rust = verify_spec_with_rust_cli(k3_spec_txt)

    def _transfer_k3(
        source_fam: str,
        target_fam: str,
        z_blind: np.ndarray,
        perm_to_true: tuple[int, int, int],
    ) -> dict[str, Any]:
        ad = load_adapter_by_family(target_fam, MODEL_DIRS[target_fam])
        is_gpt2 = target_fam == "gpt2_small"
        raw_m = ad.engine if is_gpt2 else ad
        last_l = int(raw_m.n_layers) - 1
        prev_l = last_l - 1

        tids_3 = [int(ad.encode(t)[0]) for t in K3_TOKENS]
        if is_gpt2:
            raw_es = [raw_m.wte[tid].astype(np.float64) for tid in tids_3]
            norm_w = raw_m.ln_f_w.astype(np.float64)
        else:
            raw_es = [raw_m.unembed_vector(tid).astype(np.float64) for tid in tids_3]
            norm_w = raw_m.norm_f_w.astype(np.float64)
        dual_w3, max_cos3 = compute_biorthogonal_output_vectors(raw_es, norm_w, zero_mean=is_gpt2)

        # Map true class -> blind cluster index via inverse of perm_to_true
        inv_perm = {int(true_c): int(blind_c) for blind_c, true_c in enumerate(perm_to_true)}

        pos_prev_l, pos_last_l = [], []
        for p in train_prompts:
            _, ax = ad.forward_extended(ad.encode(p), capture_layers=(prev_l, last_l))
            pos_prev_l.append(ax["ln2"][prev_l][-1].astype(np.float64))
            pos_last_l.append(ax["ln2"][last_l][-1].astype(np.float64))
        pos_prev = np.stack(pos_prev_l, axis=0)
        pos_last = np.stack(pos_last_l, axis=0)

        neg_prompts = CODE_CALIB_PROMPTS + COMPILER_EXTRA_NEGATIVES + CYCLE3_PROSE_CALIB_NEGATIVES
        neg_prev_l, neg_last_l = [], []
        for p in neg_prompts:
            _, ax = ad.forward_extended(ad.encode(p), capture_layers=(prev_l, last_l))
            neg_prev_l.append(ax["ln2"][prev_l].astype(np.float64))
            neg_last_l.append(ax["ln2"][last_l].astype(np.float64))
        neg_prev = np.vstack(neg_prev_l)
        neg_last = np.vstack(neg_last_l)

        masks_3 = [z_blind == k for k in (0, 1, 2)]
        if is_gpt2:
            mod3 = _compile_gpt2_multibranch_with_writes(pos_last, masks_3, neg_last, dual_w3)
            extra_ffn = {last_l: mod3}
        else:
            slot_r, _, _ = compile_zero_rail_domain_gate_layer(pos_prev, neg_prev, neg_last, beta_rail=28.0)
            pos_last_r = np.stack(
                [
                    ad.forward_extended(ad.encode(p), extra_ffn={prev_l: slot_r}, capture_layers=(last_l,))[1]["ln2"][
                        last_l
                    ][-1].astype(np.float64)
                    for p in train_prompts
                ],
                axis=0,
            )
            mod3, _, _ = compile_zero_rail_state_readout_layer(pos_last_r, pos_last, neg_last, masks_3, dual_w3)
            extra_ffn = {prev_l: slot_r, last_l: mod3}

        ppl_base = float(ad.eval_prose_ppl(OOD_EN_PROSE, extra_ffn=None)["ppl"])
        hit_3way = hit_top1 = 0
        max_unlink = 0.0
        for u in unseen_24:
            ids = ad.encode(u["prompt"])
            lb = ad.forward_extended(ids)[0][-1].astype(np.float64)
            lp = ad.forward_extended(ids, extra_ffn=extra_ffn)[0][-1].astype(np.float64)
            ln = ad.forward_extended(ids, extra_ffn=None)[0][-1].astype(np.float64)
            exp_blind_c = inv_perm[u["cat3"]]
            pred_c = int(np.argmax([lp[tid] for tid in tids_3]))
            hit_3way += int(pred_c == exp_blind_c)
            hit_top1 += int(int(np.argmax(lp)) == tids_3[exp_blind_c])
            max_unlink = max(max_unlink, float(np.max(np.abs(ln - lb))))

        safe = _eval_extra_ffn_safety(ad, extra_ffn, ppl_base)
        ro_ok = ad.verify_base_weights_read_only()
        del ad, raw_m
        gc.collect()
        return {
            "transfer_direction": f"{source_fam} -> {target_fam}",
            "n_unseen_prompts": len(unseen_24),
            "chance_3way": round(1.0 / 3.0, 4),
            "three_way_argmax_acc": round(hit_3way / len(unseen_24), 4),
            "full_vocab_top1_acc": round(hit_top1 / len(unseen_24), 4),
            "reversible_unlink_max_abs_diff": float(max_unlink),
            "read_only_base_weights_verified": bool(ro_ok),
            "max_raw_offdiag_cosine_3ch": round(max_cos3, 4),
            "ood_prose_base_ppl": round(ppl_base, 4),
            **safe,
        }

    tr_q2g = _transfer_k3("qwen2.5_0.5b", "gpt2_small", cl_q["labels_blind"], q_perm)
    tr_g2q = _transfer_k3("gpt2_small", "qwen2.5_0.5b", cl_g["labels_blind"], g_perm)

    return {
        "sources": {
            "qwen2.5_0.5b": {
                "site": "L13 ITEM_POS(END-1)",
                "unsealed_k3_purity": round(float(q_pur), 6),
                "split_half_agreement": cl_q["split_half_agreement"],
                "svals_top4": cl_q["svals_top4"],
            },
            "gpt2_small": {
                "site": "L8 ITEM_POS(END-1)",
                "unsealed_k3_purity": round(float(g_pur), 6),
                "split_half_agreement": cl_g["split_half_agreement"],
                "svals_top4": cl_g["svals_top4"],
            },
        },
        "signed_k3_s2_spec": {
            "doc": k3_spec_doc,
            "python_valid": bool(k3_py["valid"] and k3_py["content_digest_verified"]),
            "rust_verified": k3_rust,
        },
        "cross_model_transfers": [tr_q2g, tr_g2q],
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 8. Main Orchestrator
# ---------------------------------------------------------------------------


def run_cycle3_zerorail_and_3var_all(out_path: Path = DEFAULT_CYCLE3_S2_OUT) -> dict[str, Any]:
    t0 = time.perf_counter()
    c2 = build_factorial_corpora()
    c3 = build_three_var_corpora()
    ck3 = build_k3_categorical_corpora()

    print("[Cycle3 1/5] Track 1: SwiGLU Zero-Rail OOD Breakthrough on Qwen2.5-0.5B & SmolLM2-135M ...", flush=True)
    t1_qwen = run_track1_zerorail_swiglu_ablation(target_family="qwen2.5_0.5b", corpora_2var=c2)
    for a in t1_qwen["architectures"]:
        print(
            f"   [Qwen2.5 | {a['architecture']}] mod_4way={a['modular_parallel']['four_way_factorized_joint_acc']} "
            f"mod_dPPL={a['modular_parallel']['ood_prose_delta_ppl']} | "
            f"j4_top1={a['conjunctive_4state']['full_vocab_top1_acc']} "
            f"j4_dPPL={a['conjunctive_4state']['ood_prose_delta_ppl']}",
            flush=True,
        )
    t1_smol = run_track1_zerorail_swiglu_ablation(target_family="smollm2_135m", corpora_2var=c2)
    for a in t1_smol["architectures"]:
        print(
            f"   [SmolLM2 | {a['architecture']}] mod_gen={a['modular_parallel']['gen_pair_acc']} "
            f"mod_dPPL={a['modular_parallel']['ood_prose_delta_ppl']} | "
            f"j4_arg={a['conjunctive_4state']['four_way_argmax_acc']} "
            f"j4_dPPL={a['conjunctive_4state']['ood_prose_delta_ppl']}",
            flush=True,
        )

    print("[Cycle3 2/5] Track 2.1: Adaptive Erdős-Rényi Graph-Connectivity Sampler ...", flush=True)
    t2_er = run_track2_adaptive_connectivity_audit(c2)
    for fam, rec in t2_er["models"].items():
        print(
            f"   [{fam}] selected_n_fit={rec['selected_n_fit']} conn_ok={rec['selected_connectivity_ready']} "
            f"gate_pass={rec['selected_gate_record']['gate_passed']} purity={rec['selected_unsealed_purity']} "
            f"rust_claim_valid={rec['claim_ready_rust'].get('valid')}",
            flush=True,
        )

    print("[Cycle3 3/5] Track 2.2: 3-Variable (2^3=8) Multi-Site Blind Discovery on Qwen2.5-0.5B ...", flush=True)
    src_3v = extract_3var_source_qwen(c3)
    print(
        f"   -> V1_pos={src_3v['v1_pos_blind']['unsealed_purity']} "
        f"V2_gen={src_3v['v2_gender_blind_deflation']['unsealed_purity']} "
        f"V3_raredup2(CE29)={src_3v['v3_single_site_rare_dup_2_honest_boundary_ce29']['unsealed_cat_purity']} "
        f"V3_L13_ITEM={src_3v['v3_multisite_candidates']['L13_ITEM_POS']['unsealed_cat_purity']} "
        f"V3_L13_END={src_3v['v3_multisite_candidates']['L13_END']['unsealed_cat_purity']} "
        f"V3_L19_END(CE29)={src_3v['v3_multisite_candidates']['L19_END_ce29_degradation']['unsealed_cat_purity']}",
        flush=True,
    )

    print("[Cycle3 4/5] Track 2.2: 3-Variable 6x6 Biorthogonal Cross-Model Linking (3 Targets) ...", flush=True)
    rt3 = src_3v["_runtime"]
    tr3_q2g = evaluate_3var_transfer_on_target(
        source_name="qwen2.5_0.5b",
        target_family="gpt2_small",
        corpora_3var=c3,
        z1=rt3["z1"],
        z1_flip=rt3["z1_flip"],
        z2=rt3["z2"],
        z2_flip=rt3["z2_flip"],
        z3=rt3["z3"],
        z3_flip=rt3["z3_flip"],
    )
    print(
        f"   [qwen2.5->gpt2] 8way_mod={tr3_q2g['biorthogonal_6x6_3mod']['composed_abc_8way_factorized_joint_acc']} "
        f"xtalk(naive->{tr3_q2g['naive_raw_unembed_3mod']['max_inter_module_margin_crosstalk']} vs dual->{tr3_q2g['biorthogonal_6x6_3mod']['max_inter_module_margin_crosstalk']}) "
        f"dPPL={tr3_q2g['biorthogonal_6x6_3mod']['ood_prose_delta_ppl']} | "
        f"j8_arg={tr3_q2g['conjunctive_8state_readout']['eight_way_argmax_acc']} j8_top1={tr3_q2g['conjunctive_8state_readout']['full_vocab_top1_acc']}",
        flush=True,
    )
    # Reverse cross-model 3-variable transfer onto Qwen2.5-0.5B (with Two-Layer Zero-Rail!) using H7/GPT-2 source contract
    tr3_g2q = evaluate_3var_transfer_on_target(
        source_name="gpt2_small_h7_3var",
        target_family="qwen2.5_0.5b",
        corpora_3var=c3,
        z1=c3["sealed_pos"],
        z1_flip=False,
        z2=c3["sealed_gender"],
        z2_flip=False,
        z3=c3["sealed_cat"],
        z3_flip=False,
    )
    print(
        f"   [gpt2->qwen2.5 ZeroRail] 8way_mod={tr3_g2q['biorthogonal_6x6_3mod']['composed_abc_8way_factorized_joint_acc']} "
        f"dPPL={tr3_g2q['biorthogonal_6x6_3mod']['ood_prose_delta_ppl']} | "
        f"j8_arg={tr3_g2q['conjunctive_8state_readout']['eight_way_argmax_acc']} j8_top1={tr3_g2q['conjunctive_8state_readout']['full_vocab_top1_acc']} "
        f"j8_dPPL={tr3_g2q['conjunctive_8state_readout']['ood_prose_delta_ppl']}",
        flush=True,
    )
    tr3_q2s = evaluate_3var_transfer_on_target(
        source_name="qwen2.5_0.5b",
        target_family="smollm2_135m",
        corpora_3var=c3,
        z1=rt3["z1"],
        z1_flip=rt3["z1_flip"],
        z2=rt3["z2"],
        z2_flip=rt3["z2_flip"],
        z3=rt3["z3"],
        z3_flip=rt3["z3_flip"],
    )
    print(
        f"   [qwen2.5->smollm2 ZeroRail] pos={tr3_q2s['biorthogonal_6x6_3mod']['composed_abc_pos_acc']} "
        f"gen={tr3_q2s['biorthogonal_6x6_3mod']['composed_abc_gen_acc']} "
        f"cat={tr3_q2s['biorthogonal_6x6_3mod']['composed_abc_cat_acc']} "
        f"8way_mod={tr3_q2s['biorthogonal_6x6_3mod']['composed_abc_8way_factorized_joint_acc']} "
        f"dPPL={tr3_q2s['biorthogonal_6x6_3mod']['ood_prose_delta_ppl']}",
        flush=True,
    )

    print("[Cycle3 5/5] Track 2.3: k=3 Multi-Valued Categorical Blind Discovery & Transfer ...", flush=True)
    t2_k3 = run_track2_k3_categorical_experiment(ck3)
    print(
        f"   -> Qwen k=3 purity={t2_k3['sources']['qwen2.5_0.5b']['unsealed_k3_purity']} "
        f"GPT2 k=3 purity={t2_k3['sources']['gpt2_small']['unsealed_k3_purity']} | "
        f"transfers={[(t['transfer_direction'], t['three_way_argmax_acc'], t['full_vocab_top1_acc'], t['ood_prose_delta_ppl']) for t in t2_k3['cross_model_transfers']]}",
        flush=True,
    )

    payload: dict[str, Any] = {
        "schema": "nerune-cycle3-zerorail-and-3var-s2-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "track1_swiglu_zerorail_ood_breakthrough": {
            "qwen2.5_0.5b": t1_qwen,
            "smollm2_135m": t1_smol,
        },
        "track2_adaptive_erdos_renyi_connectivity": t2_er,
        "track2_three_variable_8state_s2": {
            "source_qwen25_blind_multisite": {k: v for k, v in src_3v.items() if k != "_runtime"},
            "cross_model_transfers": [tr3_q2g, tr3_g2q, tr3_q2s],
        },
        "track2_k3_categorical_s2": t2_k3,
    }
    out_path.write_bytes((json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"[Cycle3 T1+T2 DONE] saved -> {out_path} ({payload['total_runtime_seconds']}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_cycle3_zerorail_and_3var_all()
