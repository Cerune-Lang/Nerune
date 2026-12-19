"""Cycle 2 Track B: Label-Free S2 Purity Gate & Multi-Variable Compositional Transfer.

Directly resolves the open scientific questions raised by Milestone 4 (`PR #14`):
  1. Label-Free S2 Self-Audit Purity Gate (Python + Pure Rust `nerune-neir verify-s2`):
     In M4, blind S2 extraction on `qwen2.5_0.5b` achieved 100% purity (`causal_cut_score=0.943`),
     whereas blind extraction on `gpt2_small` (`L8 END`) reached only 0.825 purity
     (`causal_cut_score=0.589`), propagating noise into `qwen2.5_0.5b` (`0.50` unseen acc,
     `+13.43` OOD ΔPPL).
     Here we evaluate a 100% label-free self-audit gate combining:
       - `causal_cut_score >= 0.70` (signed causal graph cut separation), and
       - `split_half_agreement >= 0.85` (disjoint split-half blind partition stability up to flip),
     explicitly auditing BOTH the sparse-graph regime (`n_fit=96`, below the 40-node Erdős-Rényi
     connectivity threshold `N ln N / 2 ≈ 74` per half) AND the connected-graph regime (`n_fit=200`,
     100 pairs per half, matched across both `qwen2.5_0.5b` and `gpt2_small`).
     Low-purity extractions attempting `claims_transfer_ready = true` are rejected fail-closed by
     BOTH Python and Pure Rust with `REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`.

  2. 100% Blind Sequential 2-Variable Disentanglement (`V1 = IO_POSITION ⊥ V2 = SUBJECT_GENDER`)
     on `qwen2.5_0.5b` (`L13 RARE_DUP_2`) vs Honest Boundary on `gpt2_small` (`L8 END`):
     After discovering `V1` blindly via signed causal graph spectral partition, deflating `V1`
     (`H_orth = H - (H u1) u1^T`) and taking ZERO-LABEL PC1 recovers `V2 = SUBJECT_GENDER` with
     100% unsealed purity on `qwen2.5_0.5b` (`raw_angle = 89.4°`, ~780x causal KL ratio), while
     honestly failing on `gpt2_small` (`L8 END`, where template syntax dominates `END`, 50% purity).

  3. Multi-Variable Compositional Cross-Model S2 Transfer across THREE heterogeneous architectures
     (pure NumPy CPU, strictly read-only base weights):
       - Primary (RMSNorm+SwiGLU -> LayerNorm+GELU): `qwen2.5_0.5b -> gpt2_small` (BOTH V1 & V2 100% BLIND!)
       - Reverse (LayerNorm+GELU -> RMSNorm+SwiGLU): `gpt2_small -> qwen2.5_0.5b` (H7 causal source)
       - Capacity Control (SwiGLU -> Small 135M SwiGLU): `qwen2.5_0.5b -> smollm2_135m`
     Includes controlled ablation of **Output-Channel Unembedding Cross-Talk**:
       - Naive raw unembedding writes (Greek-letter semantic clustering `{alpha,beta}` vs `{gamma,delta}`
         leaks up to ~14 logits across modules under final LayerNorm/RMSNorm!)
       - Dual-Biorthogonal output writes (`W = R (R^T R)^{-1}` under `diag(norm_f_w)` with zero-mean
         constraint for LayerNorm) -> eliminates inter-module logit-margin crosstalk!
     Evaluates Parallel Modular Linking (`Module_POS ⊕ Module_GENDER`), 4-Way Conjunctive Readout
     (`Module_JOINT_4STATE`), Shared-Output Channel Collision, and Oblique Non-Commutativity refusal.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from arch_adapters_ext import AddedSwiGLUSlots, LlamaSwiGLUAdapter, silu_f32  # noqa: E402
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
    RejectionCode,
    S2VariableKind,
    SemanticsLayer,
    build_s2_composition_contract,
    shift_invariant_prob_delta,
    sign_common_ir_document,
    verify_common_ir_document,
)
from gpt2_third_party_audit import AddedFFNSlots, gelu_new_f32  # noqa: E402
from overlay_bundle import load_adapter_by_family  # noqa: E402
from run_m4_cross_model_s2_transfer import DEFAULT_NERUNE_NEIR_BIN, MODEL_DIRS  # noqa: E402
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
    fit_truncated_rayleigh_basis,
)
from semantics_stepB_wall3_compositionality import (  # noqa: E402
    TEST_CROSS_GENDER,
    TRAIN_MF_PAIRS,
)
from theory_pillar1_2_audit import CODE_CALIB_PROMPTS, OOD_EN_PROSE  # noqa: E402

DEFAULT_CYCLE2_S2_OUT = THIS_DIR / "observations_cycle2_s2_compositional_transfer.json"

POS_TOKENS = (" alpha", " beta")
GENDER_TOKENS = (" gamma", " delta")
JOINT_4_TOKENS = (" alpha", " beta", " gamma", " delta")


# ---------------------------------------------------------------------------
# 1. Balanced 2x2 Multi-Template Corpus (V1 = IO_POSITION, V2 = SUBJECT_GENDER)
# ---------------------------------------------------------------------------


def build_factorial_corpora() -> dict[str, Any]:
    """Builds:
      - 40 shuffled multi-template prompts (5 templates x 2 name-pairs x 4 factorial states),
        using the exact permutation seed (2026) as M4.
      - 16 strictly UNSEEN 6th-template + 4 unseen cross-gender name-pair test prompts
        (4 per joint cell `(pos, gender) in {(0,0), (0,1), (1,0), (1,1)}`).
    """
    raw_items: list[dict[str, Any]] = []
    for t_idx, tpl in enumerate(TRAIN_TEMPLATES):
        for p_idx, (m_name, f_name) in enumerate(TRAIN_MF_PAIRS[2 * t_idx : 2 * t_idx + 2]):
            for a, b, s, pos_bit, gen_bit in (
                (m_name, f_name, m_name, 0, 0),
                (m_name, f_name, f_name, 1, 1),
                (f_name, m_name, f_name, 0, 1),
                (f_name, m_name, m_name, 1, 0),
            ):
                raw_items.append(
                    {
                        "prompt": tpl.format(a=a, b=b, s=s),
                        "template_idx": t_idx,
                        "pair_idx": 2 * t_idx + p_idx,
                        "pos": pos_bit,
                        "gender": gen_bit,
                    }
                )

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(raw_items))
    shuf_items = [raw_items[int(i)] for i in perm]
    unlab_prompts = [it["prompt"] for it in shuf_items]
    sealed_pos = np.array([it["pos"] for it in shuf_items], dtype=np.int64)
    sealed_gender = np.array([it["gender"] for it in shuf_items], dtype=np.int64)
    template_ids = np.array([it["template_idx"] for it in shuf_items], dtype=np.int64)
    pair_ids = np.array([it["pair_idx"] for it in shuf_items], dtype=np.int64)

    unseen_16: list[dict[str, Any]] = []
    for m_name, f_name in TEST_CROSS_GENDER:
        for a, b, s, pos_bit, gen_bit in (
            (m_name, f_name, m_name, 0, 0),
            (m_name, f_name, f_name, 1, 1),
            (f_name, m_name, f_name, 0, 1),
            (f_name, m_name, m_name, 1, 0),
        ):
            unseen_16.append(
                {
                    "prompt": UNSEEN_TEST_TEMPLATE.format(a=a, b=b, s=s),
                    "pos": pos_bit,
                    "gender": gen_bit,
                    "joint_id": 2 * pos_bit + gen_bit,
                }
            )

    return {
        "unlab_prompts": unlab_prompts,
        "sealed_pos": sealed_pos,
        "sealed_gender": sealed_gender,
        "template_ids": template_ids,
        "pair_ids": pair_ids,
        "unseen_16": unseen_16,
    }


# ---------------------------------------------------------------------------
# 2. Pure Label-Free Self-Audit Purity Gate (Causal Cut + Split-Half Stability)
# ---------------------------------------------------------------------------


def evaluate_label_free_blind_purity_gate(
    vecs: np.ndarray,
    high_pairs: list[tuple[int, int]],
    low_pairs: list[tuple[int, int]],
    *,
    min_causal_cut_score: float = DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE,
    min_split_half_agreement: float = DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT,
    n_splits: int = 5,
) -> dict[str, Any]:
    """100% label-free self-audit gate for blind S2 binary partition extraction.

    Computes:
      1. `causal_cut_score` on the full unlabeled signed causal graph.
      2. `split_half_agreement`: across `n_splits` deterministic disjoint 50/50 splits of
         `(high_pairs, low_pairs)`, independently partitions the two halves and measures
         agreement up to global bit flip (`max(mean(zA == zB), mean(1 - zA == zB))`).
    Never accesses any ground-truth label!
    """
    z_full, u_switch, diag_full = blind_signed_causal_graph_partition(vecs, high_pairs, low_pairs)
    cut_score = float(diag_full["causal_cut_score"])

    agreements: list[float] = []
    n_hi = len(high_pairs)
    n_lo = len(low_pairs)
    for split_idx in range(n_splits):
        rng = np.random.default_rng(2026 + 97 * split_idx)
        hi_perm = rng.permutation(n_hi) if n_hi >= 2 else np.arange(n_hi)
        lo_perm = rng.permutation(n_lo) if n_lo >= 2 else np.arange(n_lo)
        hi_a = [high_pairs[int(k)] for k in hi_perm[: max(1, n_hi // 2)]]
        hi_b = [high_pairs[int(k)] for k in hi_perm[max(1, n_hi // 2) :]] or hi_a
        lo_a = [low_pairs[int(k)] for k in lo_perm[: max(1, n_lo // 2)]]
        lo_b = [low_pairs[int(k)] for k in lo_perm[max(1, n_lo // 2) :]] or lo_a

        z_a, _, _ = blind_signed_causal_graph_partition(vecs, hi_a, lo_a)
        z_b, _, _ = blind_signed_causal_graph_partition(vecs, hi_b, lo_b)
        agree, _ = binary_partition_purity_up_to_flip(z_a, z_b)
        agreements.append(float(agree))

    sh_mean = float(np.mean(agreements)) if agreements else 0.0
    sh_min = float(np.min(agreements)) if agreements else 0.0
    sh_std = float(np.std(agreements)) if agreements else 0.0
    gate_passed = bool(
        (cut_score >= min_causal_cut_score - 1e-12)
        and (sh_mean >= min_split_half_agreement - 1e-12)
    )
    return {
        "z_hat": z_full,
        "u_switch": u_switch,
        "graph_diag": diag_full,
        "gate_record": {
            "causal_cut_score": round(cut_score, 6),
            "split_half_agreement": round(sh_mean, 6),
            "split_half_min": round(sh_min, 6),
            "split_half_std": round(sh_std, 6),
            "n_splits": int(n_splits),
            "n_high_pairs": int(n_hi),
            "n_low_pairs": int(n_lo),
            "min_causal_cut_score": float(min_causal_cut_score),
            "min_split_half_agreement": float(min_split_half_agreement),
            "gate_passed": gate_passed,
            "claims_transfer_ready": gate_passed,
        },
    }


def evaluate_blind_deflated_pc1_v2(
    vecs: np.ndarray,
    u1_axis: np.ndarray,
    *,
    n_splits: int = 5,
) -> dict[str, Any]:
    """100% label-free discovery of a second orthogonal binary variable V2 by deflating V1
    (`H_orth = H_c - (H_c u1) u1^T`) and extracting its dominant PC1 + label-free split-half
    stability across disjoint 20/20 prompt halves!
    """
    n_items = int(vecs.shape[0])
    xc = vecs.astype(np.float64) - np.mean(vecs.astype(np.float64), axis=0, keepdims=True)
    u1 = u1_axis.astype(np.float64)
    u1 = u1 / max(float(np.linalg.norm(u1)), 1e-12)
    xc_orth = xc - np.outer(xc @ u1, u1)

    _, svals, vt = np.linalg.svd(xc_orth, full_matrices=False)
    u2 = vt[0]
    u2 = u2 - float(np.dot(u2, u1)) * u1
    u2 = u2 / max(float(np.linalg.norm(u2)), 1e-12)
    scores = xc_orth @ u2
    z2_blind = (scores >= float(np.median(scores))).astype(np.int64)

    # 100% label-free split-half stability of orthogonal PC1 across disjoint 50/50 prompt splits!
    agreements: list[float] = []
    for s_idx in range(n_splits):
        rng = np.random.default_rng(5000 + 31 * s_idx)
        perm = rng.permutation(n_items)
        ha = xc_orth[perm[: n_items // 2]]
        hb = xc_orth[perm[n_items // 2 :]]
        ha = ha - np.mean(ha, axis=0, keepdims=True)
        hb = hb - np.mean(hb, axis=0, keepdims=True)
        _, _, vta = np.linalg.svd(ha, full_matrices=False)
        _, _, vtb = np.linalg.svd(hb, full_matrices=False)
        sa = xc_orth @ vta[0]
        sb = xc_orth @ vtb[0]
        za = (sa >= float(np.median(sa))).astype(np.int64)
        zb = (sb >= float(np.median(sb))).astype(np.int64)
        ag, _ = binary_partition_purity_up_to_flip(za, zb)
        agreements.append(float(ag))

    return {
        "z2_blind": z2_blind,
        "u2_blind": u2,
        "split_half_agreement": float(np.mean(agreements)),
        "pc1_to_pc2_sval_ratio": float(svals[0] / max(float(svals[1]), 1e-9)) if len(svals) > 1 else 1.0,
    }


def _geom_kl_cut_score(kl_diff: list[float], kl_same: list[float]) -> float:
    """Scale-invariant log-midpoint (geometric mean) separation score in [-1, 1] for KL pairs."""
    if not kl_diff or not kl_same:
        return 0.0
    med_d = max(float(np.median(kl_diff)), 1e-12)
    med_s = max(float(np.median(kl_same)), 1e-12)
    thr = math.sqrt(med_d * med_s)
    hi_rate = float(np.mean([k >= thr for k in kl_diff]))
    lo_rate = float(np.mean([k < thr for k in kl_same]))
    return float(hi_rate + lo_rate - 1.0)


def verify_spec_with_rust_cli(spec_txt: str) -> dict[str, Any]:
    """Runs Pure Rust `nerune-neir verify-s2` on a canonical UTF-8 LF JSON string when available."""
    if not DEFAULT_NERUNE_NEIR_BIN.is_file():
        return {"available": False}
    with tempfile.TemporaryDirectory(prefix="nerune_c2_s2_") as td:
        sp = Path(td) / "spec.json"
        sp.write_bytes(spec_txt.encode("utf-8"))
        proc = subprocess.run(
            [str(DEFAULT_NERUNE_NEIR_BIN), "verify-s2", str(sp)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        parsed = {}
        try:
            parsed = json.loads(proc.stdout)
        except Exception:
            pass
        return {
            "available": True,
            "exit_code": int(proc.returncode),
            "valid": bool(proc.returncode == 0 and parsed.get("valid") is True),
            "content_digest_verified": bool(parsed.get("content_digest_verified")),
            "rejection_codes": list(parsed.get("rejection_codes") or []),
            "errors": list(parsed.get("errors") or []),
        }


# ---------------------------------------------------------------------------
# 3. Source Extraction: Connected-Graph Blind Gate + Blind/H7 2-Variable S2
# ---------------------------------------------------------------------------


def extract_source_blind_and_2var(
    *,
    source_family: str,
    corpora: dict[str, Any],
) -> dict[str, Any]:
    """Runs:
      (a) 100% label-free blind discovery on `source_family` using matched connected-graph budget
          `n_fit = 200` (`n_fit_total = 224` on BOTH models, above the 40-node Erdős-Rényi
          connectivity threshold `N ln N / 2 ≈ 74` per half!), PLUS records the `n_fit = 96`
          sparse-graph diagnostic on Qwen2.5-0.5B!
      (b) 2-variable (`V1 = IO_POSITION ⊥ V2 = SUBJECT_GENDER`) extraction:
          - On `qwen2.5_0.5b` (`L13 RARE_DUP_2`): BOTH `V1` (signed causal graph) AND `V2`
            (orthogonal deflation PC1) are discovered 100% LABEL-FREE (blind!) and verified
            via label-free counterfactual KL separation + split-half stability!
          - On `gpt2_small` (`L8 END`): blind extraction is honestly QUARANTINED by the
            label-free purity gate (`REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`), and
            reverse transfer cleanly switches to explicitly declared `h7_factorial_causal_subspace`!
    """
    t0 = time.perf_counter()
    unlab_prompts: list[str] = corpora["unlab_prompts"]
    sealed_pos: np.ndarray = corpora["sealed_pos"]
    sealed_gender: np.ndarray = corpora["sealed_gender"]
    pair_ids: np.ndarray = corpora["pair_ids"]

    adapter = load_adapter_by_family(source_family, MODEL_DIRS[source_family])
    is_gpt2 = source_family == "gpt2_small"
    if is_gpt2:
        raw_model = adapter.engine
        model_id = "openai-community/gpt2"
        scan_layers = [0, 3, 6, 8, 9, 11]
        capture_fn = lambda ids: _capture_gpt2_full(raw_model, ids)
        continue_site_fn = lambda cap, li, pos, vec: _continue_gpt2_single_site(
            raw_model, cap, li, pos, vec
        )
    else:
        raw_model = adapter
        model_id = "Qwen/Qwen2.5-0.5B"
        scan_layers = [0, 6, 12, 13, 16, 19, 22]
        capture_fn = lambda ids: _capture_qwen_full(raw_model, ids)
        continue_site_fn = lambda cap, li, pos, vec: _continue_qwen_single_site(
            raw_model, cap, li, pos, vec
        )

    unlab_ids_list = [adapter.encode(p) for p in unlab_prompts]
    n_unlab = len(unlab_ids_list)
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

    rng = np.random.default_rng(2026)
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

    # Matched connected-graph pair budget `n_fit = 200` (`n_fit_total = 224`) across BOTH models!
    n_fit_total = 224
    all_pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(all_pairs) < n_fit_total:
        i, j = int(rng.integers(0, n_unlab)), int(rng.integers(0, n_unlab))
        if i != j and (i, j) not in seen:
            seen.add((i, j))
            all_pairs.append((i, j))
    fit_pairs = all_pairs[:-24]
    val_pairs = all_pairs[-24:]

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
        c_hi, c_lo = _split_hi_lo(recs)
        # Also compute the sparse `n_fit=96` Erdős-Rényi ablation diagnostic on the exact first 96 pairs!
        c_hi_96, c_lo_96 = _split_hi_lo(recs[:96])

        c_vecs = np.stack(
            [c["cap"]["h_after"][c_l][c["roles"][c_role]].astype(np.float64) for c in unlab_caps],
            axis=0,
        )
        u_trunc, _ = fit_truncated_rayleigh_basis(c_vecs, c_hi, c_lo, pca_pool_m=10, max_rank=6, reg_frac=0.20)
        lr_scores: list[float] = []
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
            lr_scores.append(float((n_sr - n_sc) / len(val_pairs)))

        gate_eval = evaluate_label_free_blind_purity_gate(c_vecs, c_hi, c_lo)
        gate_eval_96 = evaluate_label_free_blind_purity_gate(c_vecs, c_hi_96, c_lo_96)
        purity_acc, bit_flipped = binary_partition_purity_up_to_flip(gate_eval["z_hat"], sealed_pos)
        cand_arts.append(
            {
                "layer": c_l,
                "token_role": c_role,
                "site": f"L{c_l} {c_role}",
                "s1_score": float(cand["abstract_routing_score"]),
                "lr_mean": 0.5 * (lr_scores[0] + lr_scores[1]),
                "lr_r2": lr_scores[0],
                "lr_r4": lr_scores[1],
                "gate_record": gate_eval["gate_record"],
                "sparse_n96_gate_record": gate_eval_96["gate_record"],
                "z_hat": gate_eval["z_hat"],
                "u_switch": gate_eval["u_switch"],
                "unsealed_purity": float(purity_acc),
                "bit_flipped": bool(bit_flipped),
                "vecs": c_vecs,
                "high_pairs": c_hi,
                "low_pairs": c_lo,
            }
        )

    baseline_art = max(cand_arts, key=lambda a: (a["lr_mean"], a["lr_r2"], a["lr_r4"], a["s1_score"]))
    gate_aware_art = max(
        cand_arts,
        key=lambda a: (
            1 if a["gate_record"]["gate_passed"] else 0,
            a["gate_record"]["causal_cut_score"],
            a["gate_record"]["split_half_agreement"],
            a["lr_mean"],
        ),
    )

    def _build_blind_spec(art: dict[str, Any], *, claim_ready: bool, spec_suffix: str) -> tuple[dict[str, Any], str]:
        gate_obj = dict(art["gate_record"])
        gate_obj["claims_transfer_ready"] = bool(claim_ready)
        draft = {
            "schema": COMMON_IR_SCHEMA_V1,
            "artifact_kind": "common_semantic_spec",
            "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
            "spec_id": f"cycle2_blind_purity_gate_{source_family}_{spec_suffix}",
            "source_origin": {
                "source_family": source_family,
                "source_model_id": model_id,
                "discovered_layer": int(art["layer"]),
                "discovered_role": str(art["token_role"]),
            },
            "blind_quality_gate": gate_obj,
            "variable_contract": {
                "variable_name": "IO_POSITION",
                "variable_kind": S2VariableKind.FINITE_DOMAIN_SUBSPACE.value,
                "states": [
                    {"state_id": 0, "target_output_text": POS_TOKENS[0]},
                    {"state_id": 1, "target_output_text": POS_TOKENS[1]},
                ],
                "n_calibration_examples": len(unlab_prompts),
            },
            "edit_contract": {
                "require_read_only_base_weights": True,
                "outside_domain_status": "unknown_empirical_only",
                "max_ood_delta_ppl": 0.05,
                "require_exact_reversible_unlink": True,
            },
            "content_digest_sha256": "",
        }
        return sign_common_ir_document(draft)

    claim_doc, claim_txt = _build_blind_spec(baseline_art, claim_ready=True, spec_suffix="claim_ready")
    claim_py = verify_common_ir_document(claim_doc, raw_text=claim_txt)
    claim_rust = verify_spec_with_rust_cli(claim_txt)

    honest_doc, honest_txt = _build_blind_spec(
        baseline_art,
        claim_ready=bool(baseline_art["gate_record"]["gate_passed"]),
        spec_suffix="honest_status",
    )
    honest_py = verify_common_ir_document(honest_doc, raw_text=honest_txt)
    honest_rust = verify_spec_with_rust_cli(honest_txt)

    # ------------------------------------------------------------------
    # Part B: 2-Variable (`V1 = IO_POSITION ⊥ V2 = SUBJECT_GENDER`)
    # ------------------------------------------------------------------
    site_l = int(baseline_art["layer"])
    site_role = str(baseline_art["token_role"])
    vecs_site = baseline_art["vecs"]
    xc_site = vecs_site - np.mean(vecs_site, axis=0, keepdims=True)
    unique_pairs = sorted(set(int(p) for p in pair_ids.tolist()))

    def _fit_factorial_axis(
        vecs: np.ndarray,
        labels: np.ndarray,
        other_labels: np.ndarray,
        pids: np.ndarray,
        allowed_pairs: set[int],
        orth_against: np.ndarray | None = None,
    ) -> np.ndarray:
        diffs: list[np.ndarray] = []
        for pid in allowed_pairs:
            for oth_val in (0, 1):
                i0 = [
                    idx
                    for idx in range(len(pids))
                    if int(pids[idx]) == pid and int(other_labels[idx]) == oth_val and int(labels[idx]) == 0
                ]
                i1 = [
                    idx
                    for idx in range(len(pids))
                    if int(pids[idx]) == pid and int(other_labels[idx]) == oth_val and int(labels[idx]) == 1
                ]
                if i0 and i1:
                    diffs.append(vecs[i1[0]] - vecs[i0[0]])
        u = np.mean(np.stack(diffs, axis=0), axis=0)
        if orth_against is not None:
            u = u - float(np.dot(u, orth_against)) * orth_against
        return u / max(float(np.linalg.norm(u)), 1e-12)

    u_pos_h7 = _fit_factorial_axis(xc_site, sealed_pos, sealed_gender, pair_ids, set(unique_pairs))
    u_gen_h7_raw = _fit_factorial_axis(xc_site, sealed_gender, sealed_pos, pair_ids, set(unique_pairs))
    raw_angle_deg = float(math.degrees(math.acos(min(1.0, abs(float(np.dot(u_pos_h7, u_gen_h7_raw)))))))

    # 1. V1 = IO_POSITION
    if baseline_art["gate_record"]["gate_passed"]:
        v1_active_mode = "blind_label_free_causal_graph"
        z1_active = baseline_art["z_hat"].copy()
        z1_active_flipped = bool(baseline_art["bit_flipped"])
        u1_active = baseline_art["u_switch"].copy()
        v1_active_purity = float(baseline_art["unsealed_purity"])
        v1_gate_for_spec = {
            "variable_name": "IO_POSITION",
            "causal_cut_score": float(baseline_art["gate_record"]["causal_cut_score"]),
            "split_half_agreement": float(baseline_art["gate_record"]["split_half_agreement"]),
            "min_causal_cut_score": DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE,
            "min_split_half_agreement": DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT,
            "gate_passed": True,
            "claims_transfer_ready": True,
        }
    else:
        v1_active_mode = "h7_factorial_causal_subspace"
        scores_v1 = np.zeros(n_unlab, dtype=np.float64)
        for pid in unique_pairs:
            u_fold = _fit_factorial_axis(
                xc_site, sealed_pos, sealed_gender, pair_ids, set(unique_pairs) - {pid}
            )
            mask_p = pair_ids == pid
            scores_v1[mask_p] = xc_site[mask_p] @ u_fold
        z1_active = (scores_v1 >= float(np.median(scores_v1))).astype(np.int64)
        v1_active_purity, z1_active_flipped = binary_partition_purity_up_to_flip(z1_active, sealed_pos)
        u1_active = u_pos_h7.copy()
        sh_v1_list: list[float] = []
        for s_idx in range(5):
            r_s = np.random.default_rng(3000 + s_idx)
            pp = r_s.permutation(unique_pairs)
            ua = _fit_factorial_axis(xc_site, sealed_pos, sealed_gender, pair_ids, set(int(x) for x in pp[:5]))
            ub = _fit_factorial_axis(xc_site, sealed_pos, sealed_gender, pair_ids, set(int(x) for x in pp[5:]))
            za = ((xc_site @ ua) >= float(np.median(xc_site @ ua))).astype(np.int64)
            zb = ((xc_site @ ub) >= float(np.median(xc_site @ ub))).astype(np.int64)
            ag, _ = binary_partition_purity_up_to_flip(za, zb)
            sh_v1_list.append(ag)
        v1_sh = float(np.mean(sh_v1_list))
        # Direct 1D counterfactual KL separation along u1_active
        kl_v1_diff, kl_v1_same = [], []
        for i, j in [(a, b) for a in range(n_unlab) for b in range(n_unlab) if a != b and z1_active[a] != z1_active[b]][:16]:
            ci, cj = unlab_caps[i], unlab_caps[j]
            pi, pj = ci["roles"][site_role], cj["roles"][site_role]
            hb = ci["cap"]["h_after"][site_l][pi].astype(np.float64)
            hs = cj["cap"]["h_after"][site_l][pj].astype(np.float64)
            lv = continue_site_fn(ci["cap"], site_l, pi, hb + float(np.dot(u1_active, hs - hb)) * u1_active)
            kl_v1_diff.append(softmax_kl_div(lv, ci["cap"]["logits"]))
        for i, j in [(a, b) for a in range(n_unlab) for b in range(n_unlab) if a != b and z1_active[a] == z1_active[b]][:16]:
            ci, cj = unlab_caps[i], unlab_caps[j]
            pi, pj = ci["roles"][site_role], cj["roles"][site_role]
            hb = ci["cap"]["h_after"][site_l][pi].astype(np.float64)
            hs = cj["cap"]["h_after"][site_l][pj].astype(np.float64)
            lv = continue_site_fn(ci["cap"], site_l, pi, hb + float(np.dot(u1_active, hs - hb)) * u1_active)
            kl_v1_same.append(softmax_kl_div(lv, ci["cap"]["logits"]))
        v1_cut = _geom_kl_cut_score(kl_v1_diff, kl_v1_same)
        v1_pass = bool(v1_cut >= DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE - 1e-12 and v1_sh >= DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT - 1e-12)
        v1_gate_for_spec = {
            "variable_name": "IO_POSITION",
            "causal_cut_score": round(v1_cut, 6),
            "split_half_agreement": round(v1_sh, 6),
            "min_causal_cut_score": DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE,
            "min_split_half_agreement": DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT,
            "gate_passed": v1_pass,
            "claims_transfer_ready": v1_pass,
        }

    # 2. V2 = SUBJECT_GENDER: Test 100% BLIND orthogonal-deflation PC1 first!
    blind_v2_res = evaluate_blind_deflated_pc1_v2(vecs_site, u1_active, n_splits=5)
    z2_blind = blind_v2_res["z2_blind"]
    u2_blind = blind_v2_res["u2_blind"]
    blind_v2_purity, blind_v2_flipped = binary_partition_purity_up_to_flip(z2_blind, sealed_gender)

    # Label-free causal KL verification of `u2_blind` strictly using `z2_blind` (ZERO labels!)
    def _eval_1d_kl_separation(u_vec: np.ndarray, z_part: np.ndarray) -> tuple[float, float, float]:
        diff_p = [
            (a, b)
            for a in range(n_unlab)
            for b in range(n_unlab)
            if a != b and z1_active[a] != z1_active[b] and z_part[a] != z_part[b]
        ][:16]
        same_p = [
            (a, b)
            for a in range(n_unlab)
            for b in range(n_unlab)
            if a != b and z1_active[a] == z1_active[b] and z_part[a] == z_part[b]
        ][:16]
        kd, ks = [], []
        for i, j in diff_p:
            ci, cj = unlab_caps[i], unlab_caps[j]
            pi, pj = ci["roles"][site_role], cj["roles"][site_role]
            hb = ci["cap"]["h_after"][site_l][pi].astype(np.float64)
            hs = cj["cap"]["h_after"][site_l][pj].astype(np.float64)
            lv = continue_site_fn(ci["cap"], site_l, pi, hb + float(np.dot(u_vec, hs - hb)) * u_vec)
            kd.append(softmax_kl_div(lv, ci["cap"]["logits"]))
        for i, j in same_p:
            ci, cj = unlab_caps[i], unlab_caps[j]
            pi, pj = ci["roles"][site_role], cj["roles"][site_role]
            hb = ci["cap"]["h_after"][site_l][pi].astype(np.float64)
            hs = cj["cap"]["h_after"][site_l][pj].astype(np.float64)
            lv = continue_site_fn(ci["cap"], site_l, pi, hb + float(np.dot(u_vec, hs - hb)) * u_vec)
            ks.append(softmax_kl_div(lv, ci["cap"]["logits"]))
        return float(np.mean(kd)), float(np.mean(ks)), _geom_kl_cut_score(kd, ks)

    b_v2_kld, b_v2_kls, b_v2_cut = _eval_1d_kl_separation(u2_blind, z2_blind)
    blind_v2_gate_passed = bool(
        (b_v2_cut >= DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE - 1e-12)
        and (blind_v2_res["split_half_agreement"] >= DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT - 1e-12)
        and (b_v2_kld > 5.0 * max(b_v2_kls, 1e-6))
    )

    if blind_v2_gate_passed:
        # 100% LABEL-FREE V2 discovery succeeded & passed self-audit gate!
        v2_active_mode = "blind_orthogonal_deflation_pc1"
        z2_active = z2_blind.copy()
        z2_flipped = bool(blind_v2_flipped)
        u2_active = u2_blind.copy()
        v2_purity = float(blind_v2_purity)
        v2_split_half = float(blind_v2_res["split_half_agreement"])
        v2_kld, v2_kls, v2_cut = b_v2_kld, b_v2_kls, b_v2_cut
    else:
        # Honest fallback to explicitly-declared H7 counterfactual factorial extraction!
        v2_active_mode = "h7_orthogonal_residual_causal_subspace"
        scores_v2 = np.zeros(n_unlab, dtype=np.float64)
        for pid in unique_pairs:
            u_fold_g = _fit_factorial_axis(
                xc_site,
                sealed_gender,
                sealed_pos,
                pair_ids,
                set(unique_pairs) - {pid},
                orth_against=u1_active,
            )
            mask_p = pair_ids == pid
            scores_v2[mask_p] = xc_site[mask_p] @ u_fold_g
        z2_active = (scores_v2 >= float(np.median(scores_v2))).astype(np.int64)
        v2_purity, z2_flipped = binary_partition_purity_up_to_flip(z2_active, sealed_gender)
        u2_active = u_gen_h7_raw - float(np.dot(u_gen_h7_raw, u1_active)) * u1_active
        u2_active = u2_active / max(float(np.linalg.norm(u2_active)), 1e-12)
        sh_v2_list: list[float] = []
        for s_idx in range(5):
            r_s = np.random.default_rng(4000 + s_idx)
            pp = r_s.permutation(unique_pairs)
            ua = _fit_factorial_axis(
                xc_site, sealed_gender, sealed_pos, pair_ids, set(int(x) for x in pp[:5]), orth_against=u1_active
            )
            ub = _fit_factorial_axis(
                xc_site, sealed_gender, sealed_pos, pair_ids, set(int(x) for x in pp[5:]), orth_against=u1_active
            )
            za = ((xc_site @ ua) >= float(np.median(xc_site @ ua))).astype(np.int64)
            zb = ((xc_site @ ub) >= float(np.median(xc_site @ ub))).astype(np.int64)
            ag, _ = binary_partition_purity_up_to_flip(za, zb)
            sh_v2_list.append(ag)
        v2_split_half = float(np.mean(sh_v2_list))
        v2_kld, v2_kls, v2_cut = _eval_1d_kl_separation(u2_active, z2_active)

    orth_angle_deg = float(math.degrees(math.acos(min(1.0, abs(float(np.dot(u1_active, u2_active)))))))
    v2_gate_passed = bool(
        (v2_cut >= DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE - 1e-12)
        and (v2_split_half >= DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT - 1e-12)
    )
    v2_gate_for_spec = {
        "variable_name": "SUBJECT_GENDER",
        "causal_cut_score": round(v2_cut, 6),
        "split_half_agreement": round(v2_split_half, 6),
        "min_causal_cut_score": DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE,
        "min_split_half_agreement": DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT,
        "gate_passed": v2_gate_passed,
        "claims_transfer_ready": v2_gate_passed,
    }

    comp_spec_draft = {
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "common_semantic_spec",
        "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
        "spec_id": f"cycle2_2var_compositional_s2_from_{source_family}",
        "source_origin": {
            "source_family": source_family,
            "source_model_id": model_id,
            "site_layer": int(site_l),
            "site_role": site_role,
            "v1_extraction_mode": v1_active_mode,
            "v2_extraction_mode": v2_active_mode,
            "raw_principal_angle_deg": round(raw_angle_deg, 3),
            "orthogonalized_angle_deg": round(orth_angle_deg, 3),
        },
        "variable_quality_gates": [v1_gate_for_spec, v2_gate_for_spec],
        "variables": [
            {
                "variable_name": "IO_POSITION",
                "variable_kind": S2VariableKind.FINITE_DOMAIN_SUBSPACE.value,
                "states": [
                    {"state_id": 0, "target_output_text": POS_TOKENS[0]},
                    {"state_id": 1, "target_output_text": POS_TOKENS[1]},
                ],
            },
            {
                "variable_name": "SUBJECT_GENDER",
                "variable_kind": S2VariableKind.FINITE_DOMAIN_SUBSPACE.value,
                "states": [
                    {"state_id": 0, "target_output_text": GENDER_TOKENS[0]},
                    {"state_id": 1, "target_output_text": GENDER_TOKENS[1]},
                ],
            },
        ],
        "joint_conjunction_table": [
            {"pos_state": 0, "gender_state": 0, "target_output_text": JOINT_4_TOKENS[0]},
            {"pos_state": 0, "gender_state": 1, "target_output_text": JOINT_4_TOKENS[1]},
            {"pos_state": 1, "gender_state": 0, "target_output_text": JOINT_4_TOKENS[2]},
            {"pos_state": 1, "gender_state": 1, "target_output_text": JOINT_4_TOKENS[3]},
        ],
        "edit_contract": {
            "require_read_only_base_weights": True,
            "outside_domain_status": "unknown_empirical_only",
            "max_ood_delta_ppl": 0.05,
            "require_exact_reversible_unlink": True,
        },
        "content_digest_sha256": "",
    }
    comp_spec_doc, comp_spec_txt = sign_common_ir_document(comp_spec_draft)
    comp_py = verify_common_ir_document(comp_spec_doc, raw_text=comp_spec_txt)
    comp_rust = verify_spec_with_rust_cli(comp_spec_txt)

    del adapter, raw_model, unlab_caps
    gc.collect()

    return {
        "source_family": source_family,
        "source_model_id": model_id,
        "part1_blind_self_audit": {
            "n_fit_pairs_connected": len(fit_pairs),
            "baseline_site": baseline_art["site"],
            "baseline_unsealed_purity": round(float(baseline_art["unsealed_purity"]), 6),
            "baseline_gate_record": baseline_art["gate_record"],
            "sparse_n96_erdos_renyi_ablation": baseline_art["sparse_n96_gate_record"],
            "claim_transfer_ready_python_valid": bool(claim_py["valid"]),
            "claim_transfer_ready_python_errors": claim_py["errors"],
            "claim_transfer_ready_rust": claim_rust,
            "honest_status_python_valid": bool(honest_py["valid"]),
            "honest_status_rust": honest_rust,
            "gate_aware_selected_site": gate_aware_art["site"],
            "gate_aware_unsealed_purity": round(float(gate_aware_art["unsealed_purity"]), 6),
            "gate_aware_passed": bool(gate_aware_art["gate_record"]["gate_passed"]),
            "all_top_candidates": [
                {
                    "site": a["site"],
                    "s1_score": round(a["s1_score"], 4),
                    "lr_mean": round(a["lr_mean"], 4),
                    "causal_cut_score": a["gate_record"]["causal_cut_score"],
                    "split_half_agreement": a["gate_record"]["split_half_agreement"],
                    "gate_passed": a["gate_record"]["gate_passed"],
                    "unsealed_purity": round(a["unsealed_purity"], 4),
                }
                for a in cand_arts
            ],
        },
        "part2_two_var_extraction": {
            "site": f"L{site_l} {site_role}",
            "v1_mode": v1_active_mode,
            "v1_unsealed_purity": round(float(v1_active_purity), 6),
            "v1_bit_flipped": bool(z1_active_flipped),
            "v2_mode": v2_active_mode,
            "v2_unsealed_purity": round(float(v2_purity), 6),
            "v2_bit_flipped": bool(z2_flipped),
            "v2_blind_deflation_pc1_unsealed_purity": round(float(blind_v2_purity), 6),
            "v2_blind_deflation_pc1_split_half": round(float(blind_v2_res["split_half_agreement"]), 6),
            "v2_blind_deflation_pc1_kl_cut": round(float(b_v2_cut), 6),
            "v2_blind_deflation_pc1_passed": bool(blind_v2_gate_passed),
            "raw_principal_angle_deg": round(raw_angle_deg, 3),
            "orthogonalized_angle_deg": round(orth_angle_deg, 3),
            "v2_counterfactual_mean_kl_diff": round(float(v2_kld), 6),
            "v2_counterfactual_mean_kl_same": round(float(v2_kls), 6),
            "v2_causal_cut_score": round(float(v2_cut), 6),
            "v2_split_half_agreement": round(float(v2_split_half), 6),
            "comp_spec_doc": comp_spec_doc,
            "comp_spec_python_valid": bool(comp_py["valid"] and comp_py["content_digest_verified"]),
            "comp_spec_rust": comp_rust,
        },
        "_runtime": {
            "z1_active": z1_active,
            "z1_flipped": bool(z1_active_flipped),
            "z2_active": z2_active,
            "z2_flipped": bool(z2_flipped),
        },
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4. Biorthogonal Output-Channel Basis + Target-Adaptive Overlay Compilers
# ---------------------------------------------------------------------------


def compute_biorthogonal_output_vectors(
    unembed_vecs: list[np.ndarray],
    final_norm_w: np.ndarray,
    *,
    zero_mean: bool,
) -> tuple[list[np.ndarray], float]:
    """Computes the exact dual biorthogonal residual-stream write basis `W = R (R^T R)^{-1}`
    where `R_k = diag(final_norm_w) e_k` (mean-centered for LayerNorm when `zero_mean=True`).

    Guarantees `R_j^T w_k = 0` for all `j != k` and `R_k^T w_k > 0`, eliminating cross-talk
    caused by semantic clustering of output token embeddings (e.g., Greek letters)!
    Returns `(unit_write_vectors, max_raw_offdiag_cosine)`.
    """
    r_cols: list[np.ndarray] = []
    g = final_norm_w.astype(np.float64)
    for ev in unembed_vecs:
        r = g * ev.astype(np.float64)
        if zero_mean:
            r = r - float(np.mean(r))
        r_cols.append(r)
    r_mat = np.stack(r_cols, axis=1)  # [d, K]
    # Diagnostic: max off-diagonal cosine among raw readout vectors
    rn = r_mat / np.maximum(np.linalg.norm(r_mat, axis=0, keepdims=True), 1e-12)
    gram_cos = np.abs(rn.T @ rn)
    np.fill_diagonal(gram_cos, 0.0)
    max_offdiag_cos = float(np.max(gram_cos))

    # Exact dual basis: R^T W = I_K
    gram = r_mat.T @ r_mat + 1e-10 * np.eye(r_mat.shape[1], dtype=np.float64)
    w_mat = r_mat @ np.linalg.inv(gram)
    if zero_mean:
        w_mat = w_mat - np.mean(w_mat, axis=0, keepdims=True)
    out_vecs: list[np.ndarray] = []
    for k in range(w_mat.shape[1]):
        wk = w_mat[:, k]
        wk = wk / max(float(np.linalg.norm(wk)), 1e-12)
        out_vecs.append(wk.astype(np.float32))
    return out_vecs, max_offdiag_cos


def concat_added_slots(slot_a: Any, slot_b: Any) -> Any:
    """Concatenates two independent read-only FFN overlay modules in slot space (`A ⊕ B`)."""
    if isinstance(slot_a, AddedFFNSlots) and isinstance(slot_b, AddedFFNSlots):
        return AddedFFNSlots(
            w1=np.concatenate([slot_a.w1, slot_b.w1], axis=1),
            b1=np.concatenate([slot_a.b1, slot_b.b1], axis=0),
            w2=np.concatenate([slot_a.w2, slot_b.w2], axis=0),
        )
    if isinstance(slot_a, AddedSwiGLUSlots) and isinstance(slot_b, AddedSwiGLUSlots):
        return AddedSwiGLUSlots(
            w_gate=np.concatenate([slot_a.w_gate, slot_b.w_gate], axis=1),
            w_up=np.concatenate([slot_a.w_up, slot_b.w_up], axis=1),
            w_down=np.concatenate([slot_a.w_down, slot_b.w_down], axis=0),
        )
    raise TypeError(f"Mismatched slot types: {type(slot_a)} vs {type(slot_b)}")


def _compile_gpt2_two_branch_with_writes(
    pos0_ln2: np.ndarray,
    pos1_ln2: np.ndarray,
    neg_ln2: np.ndarray,
    u_write0: np.ndarray,
    u_write1: np.ndarray,
    amp: float = 240.0,
) -> AddedFFNSlots:
    """Compiles 2 decoupled GELU-zero-cutoff units writing along explicit unit vectors `(u_write0, u_write1)`."""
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
        acts.append(max(act, 1e-3))

    return AddedFFNSlots(
        w1=np.stack(ws, axis=1),
        b1=np.asarray(bs, dtype=np.float32),
        w2=np.stack([(amp / acts[0]) * u_write0, (amp / acts[1]) * u_write1], axis=0),
    )


def _compile_qwen_two_branch_with_writes(
    pos0_ln2: np.ndarray,
    pos1_ln2: np.ndarray,
    neg_ln2: np.ndarray,
    u_write0: np.ndarray,
    u_write1: np.ndarray,
    amp: float = 95.0,
) -> AddedSwiGLUSlots:
    """Compiles 2 decoupled bias-free homogeneous SwiGLU units (Theorem T95, b=0) strictly
    honoring the prose negative-cone safety cap (`alpha_prose_cap` without unsafe floor!).
    """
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
    w_pos = _prose_nulled_state_axis(pos0_ln2, pos1_ln2, neg_ln2, w_dom, beta_prose=150.0)

    dom_pos_mean = float(np.mean(px_u @ w_dom))
    pos_gap = max(float(np.mean(px_u[: len(pos0_ln2)] @ w_pos) - np.mean(px_u[len(pos0_ln2) :] @ w_pos)) * 0.5, 1e-3)
    alpha_target = 1.15 * dom_pos_mean / pos_gap

    # Strictly honor prose safety ceiling (NEVER override alpha_prose_cap upward!)
    dom_neg = nx_u @ w_dom
    pos_neg_abs = np.abs(nx_u @ w_pos)
    safe_mask = dom_neg < -1e-4
    if np.any(safe_mask):
        # Use 99th-percentile strict margin across all negative calibration tokens
        ratios = 0.55 * (-dom_neg[safe_mask]) / np.maximum(pos_neg_abs[safe_mask], 1e-9)
        alpha_prose_cap = float(np.min(ratios))
    else:
        alpha_prose_cap = 0.5
    alpha_state = min(max(alpha_target, 0.08), max(alpha_prose_cap, 0.08), 2.5)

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
        acts.append(max(mean_act, 1e-3))

    return AddedSwiGLUSlots(
        w_gate=np.stack(wgs, axis=1),
        w_up=np.stack(wus, axis=1),
        w_down=np.stack([(amp / acts[0]) * u_write0, (amp / acts[1]) * u_write1], axis=0),
    )


def _prose_nulled_orthogonal_axes_2var(
    all_pos: np.ndarray,
    z1: np.ndarray,
    z2: np.ndarray,
    neg_prose: np.ndarray,
    w_dom: np.ndarray,
    beta_prose: float,
) -> tuple[np.ndarray, np.ndarray]:
    w1 = _prose_nulled_state_axis(
        all_pos[z1 == 0], all_pos[z1 == 1], neg_prose, w_dom, beta_prose=beta_prose
    )
    w2_raw = _prose_nulled_state_axis(
        all_pos[z2 == 0], all_pos[z2 == 1], neg_prose, w_dom, beta_prose=beta_prose
    )
    w2 = w2_raw - float(np.dot(w2_raw, w1)) * w1
    w2 = w2 - float(np.dot(w2, w_dom)) * w_dom
    w2 = w2 / max(float(np.linalg.norm(w2)), 1e-12)
    return w1, w2


def _compile_gpt2_four_state_conjunctive_with_writes(
    all_ln2: np.ndarray,
    z1: np.ndarray,
    z2: np.ndarray,
    neg_ln2: np.ndarray,
    u_writes_4: list[np.ndarray],
) -> AddedFFNSlots:
    px_u = all_ln2 / np.maximum(np.linalg.norm(all_ln2, axis=1, keepdims=True), 1e-12)
    nx_u = neg_ln2 / np.maximum(np.linalg.norm(neg_ln2, axis=1, keepdims=True), 1e-12)
    w_p = float(len(nx_u)) / max(float(len(px_u)), 1.0)
    w_dom = np.linalg.solve(
        w_p * (px_u.T @ px_u) + (nx_u.T @ nx_u) + 5.0 * np.eye(px_u.shape[1]),
        w_p * np.sum(px_u, axis=0) - np.sum(nx_u, axis=0),
    )
    w_dom = w_dom / max(float(np.linalg.norm(w_dom)), 1e-12)
    w1_ax, w2_ax = _prose_nulled_orthogonal_axes_2var(all_ln2, z1, z2, neg_ln2, w_dom, beta_prose=12.0)

    sep1 = max(float(np.mean(all_ln2[z1 == 0] @ w1_ax) - np.mean(all_ln2[z1 == 1] @ w1_ax)) * 0.5, 1e-3)
    sep2 = max(float(np.mean(all_ln2[z2 == 0] @ w2_ax) - np.mean(all_ln2[z2 == 1] @ w2_ax)) * 0.5, 1e-3)
    ratio = min(max(sep1 / sep2, 0.35), 3.0)
    a1 = 1.45
    a2 = 1.45 * ratio

    ws, bs, acts = [], [], []
    corners = [(0, 0, +1.0, +1.0), (0, 1, +1.0, -1.0), (1, 0, -1.0, +1.0), (1, 1, -1.0, -1.0)]
    for b1_v, b2_v, s1, s2 in corners:
        w_c = w_dom + a1 * s1 * w1_ax + a2 * s2 * w2_ax
        w_c = w_c / max(float(np.linalg.norm(w_c)), 1e-12)
        p_cur = all_ln2[(z1 == b1_v) & (z2 == b2_v)]
        p_mean = float(np.mean(p_cur @ w_c))
        n_prose = float(np.max(neg_ln2 @ w_c))
        comp_means = [
            float(np.mean(all_ln2[(z1 == ob1) & (z2 == ob2)] @ w_c))
            for ob1, ob2, _, _ in corners
            if (ob1, ob2) != (b1_v, b2_v)
        ]
        n_comp = max(comp_means)
        mid_state = 0.5 * (p_mean + n_comp)
        scale_prose = (8.0 - (-6.8)) / max(p_mean - n_prose, 1e-3)
        scale_state = (8.0 - (-1.5)) / max(p_mean - n_comp, 1e-3)
        scale = max(scale_prose, scale_state)
        b_sc = min(-6.8 - scale * n_prose, 0.5 - scale * mid_state)
        w_sc = (scale * w_c).astype(np.float32)
        act = float(np.mean(gelu_new_f32((p_cur @ w_sc + b_sc).astype(np.float32))))
        ws.append(w_sc)
        bs.append(float(b_sc))
        acts.append(max(act, 1e-3))

    amp = 240.0
    return AddedFFNSlots(
        w1=np.stack(ws, axis=1),
        b1=np.asarray(bs, dtype=np.float32),
        w2=np.stack([(amp / acts[i]) * u_writes_4[i] for i in range(4)], axis=0),
    )


def _compile_qwen_four_state_conjunctive_with_writes(
    all_ln2: np.ndarray,
    z1: np.ndarray,
    z2: np.ndarray,
    neg_ln2: np.ndarray,
    u_writes_4: list[np.ndarray],
) -> AddedSwiGLUSlots:
    u_all = np.mean(all_ln2, axis=0)
    u_n = max(float(np.linalg.norm(u_all)), 1e-12)
    u_all_unit = u_all / u_n

    px_u = all_ln2 / np.maximum(np.linalg.norm(all_ln2, axis=1, keepdims=True), 1e-12)
    nx_u = neg_ln2 / np.maximum(np.linalg.norm(neg_ln2, axis=1, keepdims=True), 1e-12)
    w_p = float(len(nx_u)) / max(float(len(px_u)), 1.0)
    w_dom = np.linalg.solve(
        w_p * (px_u.T @ px_u) + (nx_u.T @ nx_u) + 0.25 * np.eye(px_u.shape[1]),
        w_p * np.sum(px_u, axis=0) - np.sum(nx_u, axis=0),
    )
    w_dom = w_dom / max(float(np.linalg.norm(w_dom)), 1e-12)
    w1_ax, w2_ax = _prose_nulled_orthogonal_axes_2var(all_ln2, z1, z2, neg_ln2, w_dom, beta_prose=150.0)

    sep1 = max(float(np.mean(px_u[z1 == 0] @ w1_ax) - np.mean(px_u[z1 == 1] @ w1_ax)) * 0.5, 1e-3)
    sep2 = max(float(np.mean(px_u[z2 == 0] @ w2_ax) - np.mean(px_u[z2 == 1] @ w2_ax)) * 0.5, 1e-3)
    dom_pos_mean = float(np.mean(px_u @ w_dom))
    raw_a1 = 0.75 * dom_pos_mean / sep1
    raw_a2 = 0.75 * dom_pos_mean / sep2

    dom_neg = nx_u @ w_dom
    comb_neg = np.abs(nx_u @ w1_ax) * raw_a1 + np.abs(nx_u @ w2_ax) * raw_a2
    safe_mask = dom_neg < -1e-4
    if np.any(safe_mask):
        scale_cap = float(np.min(0.55 * (-dom_neg[safe_mask]) / np.maximum(comb_neg[safe_mask], 1e-9)))
    else:
        scale_cap = 0.5
    mult = min(1.0, max(scale_cap, 0.08))
    a1 = min(max(raw_a1 * mult, 0.08), 2.5)
    a2 = min(max(raw_a2 * mult, 0.08), 2.5)

    wgs, wus, acts = [], [], []
    corners = [(0, 0, +1.0, +1.0), (0, 1, +1.0, -1.0), (1, 0, -1.0, +1.0), (1, 1, -1.0, -1.0)]
    for b1_v, b2_v, s1, s2 in corners:
        w_c = w_dom + a1 * s1 * w1_ax + a2 * s2 * w2_ax
        w_c = w_c / max(float(np.linalg.norm(w_c)), 1e-12)
        g_scale = 260.0 / u_n
        w_gate = (g_scale * w_c).astype(np.float32)
        w_up = (u_all_unit / u_n).astype(np.float32)
        p_cur = all_ln2[(z1 == b1_v) & (z2 == b2_v)]
        mean_act = float(np.mean(silu_f32((p_cur @ w_gate).astype(np.float32)) * (p_cur @ w_up).astype(np.float32)))
        wgs.append(w_gate)
        wus.append(w_up)
        acts.append(max(mean_act, 1e-3))

    amp = 95.0
    return AddedSwiGLUSlots(
        w_gate=np.stack(wgs, axis=1),
        w_up=np.stack(wus, axis=1),
        w_down=np.stack([(amp / acts[i]) * u_writes_4[i] for i in range(4)], axis=0),
    )


def evaluate_compositional_transfer_on_target(
    *,
    source_bundle: dict[str, Any],
    target_family: str,
    corpora: dict[str, Any],
    run_shared_output_collision_audit: bool = False,
) -> dict[str, Any]:
    """Transfers 2-variable `(POS, GENDER)` S2 contract onto `target_family` and runs:
      - Controlled Output-Channel Cross-Talk Ablation:
        (i) `naive_raw_unembed_modular` vs (ii) `biorthogonal_dual_modular` (`W = R (R^T R)^{-1}`)!
      - 4-Way Conjunctive Readout (`Module_JOINT_4STATE`, biorthogonal)!
      - Optional Shared-Output Channel Collision failure-boundary contrast!
    """
    t0 = time.perf_counter()
    unlab_prompts: list[str] = corpora["unlab_prompts"]
    unseen_16: list[dict[str, Any]] = corpora["unseen_16"]
    rt = source_bundle["_runtime"]
    z1, z1_flip = rt["z1_active"], rt["z1_flipped"]
    z2, z2_flip = rt["z2_active"], rt["z2_flipped"]

    adapter = load_adapter_by_family(target_family, MODEL_DIRS[target_family])
    is_gpt2 = target_family == "gpt2_small"
    raw_model = adapter.engine if is_gpt2 else adapter
    last_l = int(raw_model.n_layers) - 1

    tid_p0 = int(adapter.encode(POS_TOKENS[0])[0])
    tid_p1 = int(adapter.encode(POS_TOKENS[1])[0])
    tid_g0 = int(adapter.encode(GENDER_TOKENS[0])[0])
    tid_g1 = int(adapter.encode(GENDER_TOKENS[1])[0])
    tids_4 = [tid_p0, tid_p1, tid_g0, tid_g1]

    exp_pos_tid = {0: tid_p1 if z1_flip else tid_p0, 1: tid_p0 if z1_flip else tid_p1}
    exp_gen_tid = {0: tid_g1 if z2_flip else tid_g0, 1: tid_g0 if z2_flip else tid_g1}

    def _expected_joint_idx(true_pos: int, true_gen: int) -> int:
        b1 = (1 - true_pos) if z1_flip else true_pos
        b2 = (1 - true_gen) if z2_flip else true_gen
        return 2 * b1 + b2

    # Raw normalized unembed vectors vs Exact Biorthogonal Dual Basis under final_norm_w!
    if is_gpt2:
        raw_es = [raw_model.wte[tid].astype(np.float64) for tid in tids_4]
        norm_f_w = raw_model.ln_f_w.astype(np.float64)
    else:
        raw_es = [raw_model.unembed_vector(tid).astype(np.float64) for tid in tids_4]
        norm_f_w = raw_model.norm_f_w.astype(np.float64)

    raw_writes_4 = [(e / max(float(np.linalg.norm(e)), 1e-12)).astype(np.float32) for e in raw_es]
    dual_writes_4, max_raw_offdiag_cos = compute_biorthogonal_output_vectors(
        raw_es, norm_f_w, zero_mean=is_gpt2
    )

    all_ln2 = np.stack(
        [
            adapter.forward_extended(adapter.encode(p), capture_layers=(last_l,))[1]["ln2"][last_l][-1].astype(
                np.float64
            )
            for p in unlab_prompts
        ],
        axis=0,
    )
    neg_list: list[np.ndarray] = []
    for p in CODE_CALIB_PROMPTS + COMPILER_EXTRA_NEGATIVES:
        _, ax = adapter.forward_extended(adapter.encode(p), capture_layers=(last_l,))
        arr = ax["ln2"][last_l].astype(np.float64)
        for t in range(arr.shape[0]):
            neg_list.append(arr[t])
    neg_arr = np.stack(neg_list, axis=0)

    def _compile_pair(writes_4: list[np.ndarray]) -> tuple[Any, Any, Any]:
        if is_gpt2:
            mp = _compile_gpt2_two_branch_with_writes(
                all_ln2[z1 == 0], all_ln2[z1 == 1], neg_arr, writes_4[0], writes_4[1]
            )
            mg = _compile_gpt2_two_branch_with_writes(
                all_ln2[z2 == 0], all_ln2[z2 == 1], neg_arr, writes_4[2], writes_4[3]
            )
            mj = _compile_gpt2_four_state_conjunctive_with_writes(
                all_ln2, z1, z2, neg_arr, writes_4
            )
            return mp, mg, mj
        mp = _compile_qwen_two_branch_with_writes(
            all_ln2[z1 == 0], all_ln2[z1 == 1], neg_arr, writes_4[0], writes_4[1]
        )
        mg = _compile_qwen_two_branch_with_writes(
            all_ln2[z2 == 0], all_ln2[z2 == 1], neg_arr, writes_4[2], writes_4[3]
        )
        mj = _compile_qwen_four_state_conjunctive_with_writes(
            all_ln2, z1, z2, neg_arr, writes_4
        )
        return mp, mg, mj

    mod_pos_raw, mod_gen_raw, _ = _compile_pair(raw_writes_4)
    mod_pos_dual, mod_gen_dual, mod_joint4 = _compile_pair(dual_writes_4)

    slot_kind = "standard_gelu_zero_cutoff_ffn" if is_gpt2 else "native_bias_free_homogeneous_swiglu"
    if is_gpt2:
        params_per_2u = int(mod_pos_dual.w1.size + mod_pos_dual.b1.size + mod_pos_dual.w2.size)
        params_4u = int(mod_joint4.w1.size + mod_joint4.b1.size + mod_joint4.w2.size)
    else:
        params_per_2u = int(mod_pos_dual.w_gate.size + mod_pos_dual.w_up.size + mod_pos_dual.w_down.size)
        params_4u = int(mod_joint4.w_gate.size + mod_joint4.w_up.size + mod_joint4.w_down.size)

    unseen_enc = []
    for item in unseen_16:
        ids = adapter.encode(item["prompt"])
        lb, _ = adapter.forward_extended(ids)
        unseen_enc.append({**item, "ids": ids, "base_last": lb[-1].astype(np.float64)})

    ppl_base = adapter.eval_prose_ppl(OOD_EN_PROSE, extra_ffn=None)

    def _eval_safety(extra_mod: Any) -> dict[str, Any]:
        flips = 0
        max_l1 = 0.0
        for p in INVARIANCE_EVAL_PROMPTS:
            pids = adapter.encode(p)
            lb_i, _ = adapter.forward_extended(pids)
            lp_i, _ = adapter.forward_extended(pids, extra_ffn={last_l: extra_mod})
            if int(np.argmax(lb_i[-1])) != int(np.argmax(lp_i[-1])):
                flips += 1
            pd = shift_invariant_prob_delta(lp_i[-1], lb_i[-1])
            max_l1 = max(max_l1, float(np.sum(np.abs(pd))))
        ppl_p = adapter.eval_prose_ppl(OOD_EN_PROSE, extra_ffn={last_l: extra_mod})
        return {
            "invariance_I_top1_flips": int(flips),
            "invariance_I_max_prob_l1_error": round(max_l1, 6),
            "ood_prose_patched_ppl": round(float(ppl_p["ppl"]), 4),
            "ood_prose_delta_ppl": round(float(ppl_p["ppl"] - ppl_base["ppl"]), 6),
        }

    def _eval_modular_pair(mp: Any, mg: Any, *, eval_safety: bool) -> dict[str, Any]:
        mab = concat_added_slots(mp, mg)
        mba = concat_added_slots(mg, mp)
        pos_only_hit = gen_only_hit = ab_pos_hit = ab_gen_hit = ab_joint_hit = ba_joint_hit = 0
        max_comm = max_unlink_both = max_unlink_a = max_unlink_b = 0.0
        pos_gen_xtalk = gen_pos_xtalk = 0.0
        for u in unseen_enc:
            ids, base_lv = u["ids"], u["base_last"]
            la = adapter.forward_extended(ids, extra_ffn={last_l: mp})[0][-1].astype(np.float64)
            lb = adapter.forward_extended(ids, extra_ffn={last_l: mg})[0][-1].astype(np.float64)
            lab = adapter.forward_extended(ids, extra_ffn={last_l: mab})[0][-1].astype(np.float64)
            lba = adapter.forward_extended(ids, extra_ffn={last_l: mba})[0][-1].astype(np.float64)
            ln = adapter.forward_extended(ids, extra_ffn=None)[0][-1].astype(np.float64)

            tp, op = exp_pos_tid[u["pos"]], exp_pos_tid[1 - u["pos"]]
            tg, og = exp_gen_tid[u["gender"]], exp_gen_tid[1 - u["gender"]]
            if la[tp] > la[op]:
                pos_only_hit += 1
            if lb[tg] > lb[og]:
                gen_only_hit += 1
            p_ab, g_ab = (lab[tp] > lab[op]), (lab[tg] > lab[og])
            if p_ab:
                ab_pos_hit += 1
            if g_ab:
                ab_gen_hit += 1
            if p_ab and g_ab:
                ab_joint_hit += 1
            if (lba[tp] > lba[op]) and (lba[tg] > lba[og]):
                ba_joint_hit += 1

            max_comm = max(max_comm, float(np.max(np.abs(lab - lba))))
            max_unlink_both = max(max_unlink_both, float(np.max(np.abs(ln - base_lv))))
            lb2 = adapter.forward_extended(ids, extra_ffn={last_l: mg})[0][-1].astype(np.float64)
            la2 = adapter.forward_extended(ids, extra_ffn={last_l: mp})[0][-1].astype(np.float64)
            max_unlink_a = max(max_unlink_a, float(np.max(np.abs(lb2 - lb))))
            max_unlink_b = max(max_unlink_b, float(np.max(np.abs(la2 - la))))

            pos_gen_xtalk = max(
                pos_gen_xtalk, abs((la[tid_g0] - la[tid_g1]) - (base_lv[tid_g0] - base_lv[tid_g1]))
            )
            gen_pos_xtalk = max(
                gen_pos_xtalk, abs((lb[tid_p0] - lb[tid_p1]) - (base_lv[tid_p0] - base_lv[tid_p1]))
            )

        n_u = float(len(unseen_enc))
        res = {
            "n_unseen_prompts": len(unseen_enc),
            "mod_pos_only_pair_acc": round(pos_only_hit / n_u, 4),
            "mod_gen_only_pair_acc": round(gen_only_hit / n_u, 4),
            "composed_ab_pos_pair_acc": round(ab_pos_hit / n_u, 4),
            "composed_ab_gen_pair_acc": round(ab_gen_hit / n_u, 4),
            "composed_ab_4way_factorized_joint_acc": round(ab_joint_hit / n_u, 4),
            "composed_ba_4way_factorized_joint_acc": round(ba_joint_hit / n_u, 4),
            "modular_commutativity_max_abs_logit_diff": round(max_comm, 8),
            "pos_only_gender_margin_max_crosstalk": round(pos_gen_xtalk, 6),
            "gen_only_pos_margin_max_crosstalk": round(gen_pos_xtalk, 6),
            "independent_unlink_both_max_abs_diff": float(max_unlink_both),
            "independent_unlink_a_preserves_b_max_diff": float(max_unlink_a),
            "independent_unlink_b_preserves_a_max_diff": float(max_unlink_b),
        }
        if eval_safety:
            res.update(_eval_safety(mab))
        return res

    naive_modular = _eval_modular_pair(mod_pos_raw, mod_gen_raw, eval_safety=False)
    dual_modular = _eval_modular_pair(mod_pos_dual, mod_gen_dual, eval_safety=True)

    # 4-Way Conjunctive Readout (`Module_JOINT_4STATE`, biorthogonal writes!)
    j4_argmax_hit = j4_top1_hit = j4_pos_marg_hit = j4_gen_marg_hit = 0
    for u in unseen_enc:
        lj = adapter.forward_extended(u["ids"], extra_ffn={last_l: mod_joint4})[0][-1].astype(np.float64)
        exp_j = _expected_joint_idx(u["pos"], u["gender"])
        exp_tid = tids_4[exp_j]
        pred_j = int(np.argmax([lj[tid] for tid in tids_4]))
        if pred_j == exp_j:
            j4_argmax_hit += 1
        if int(np.argmax(lj)) == exp_tid:
            j4_top1_hit += 1
        if (pred_j // 2) == (exp_j // 2):
            j4_pos_marg_hit += 1
        if (pred_j % 2) == (exp_j % 2):
            j4_gen_marg_hit += 1
    n_u = float(len(unseen_enc))
    safety_j4 = _eval_safety(mod_joint4)

    # Optional Honest Failure Boundary: Shared-Output Channel Collision (both write to {alpha, beta}!)
    collision_audit: dict[str, Any] | None = None
    if run_shared_output_collision_audit and is_gpt2:
        mod_gen_collide = _compile_gpt2_two_branch_with_writes(
            all_ln2[z2 == 0], all_ln2[z2 == 1], neg_arr, dual_writes_4[0], dual_writes_4[1]
        )
        mod_col = concat_added_slots(mod_pos_dual, mod_gen_collide)
        col_pos_hit = col_gen_hit = col_disagree = col_pos_win = 0
        for u in unseen_enc:
            lc = adapter.forward_extended(u["ids"], extra_ffn={last_l: mod_col})[0][-1].astype(np.float64)
            tp, op = exp_pos_tid[u["pos"]], exp_pos_tid[1 - u["pos"]]
            tg_c = tid_p1 if ((u["gender"] == 0 and z2_flip) or (u["gender"] == 1 and not z2_flip)) else tid_p0
            og_c = tid_p0 if tg_c == tid_p1 else tid_p1
            if lc[tp] > lc[op]:
                col_pos_hit += 1
            if lc[tg_c] > lc[og_c]:
                col_gen_hit += 1
            if tp != tg_c:
                col_disagree += 1
                if lc[tp] > lc[op]:
                    col_pos_win += 1
        collision_audit = {
            "description": "Shared-output channel collision: Module_POS and Module_GENDER both write to {alpha, beta}",
            "n_unseen": len(unseen_enc),
            "n_conflicting_state_prompts": col_disagree,
            "pos_acc_under_collision": round(col_pos_hit / len(unseen_enc), 4),
            "gender_acc_under_collision": round(col_gen_hit / len(unseen_enc), 4),
            "simultaneous_4state_decodable_acc": round((len(unseen_enc) - col_disagree) / len(unseen_enc), 4),
            "pos_wins_on_conflicting_prompts": int(col_pos_win),
            "channel_interference_confirmed": bool(
                col_pos_hit < int(round(dual_modular["composed_ab_pos_pair_acc"] * len(unseen_enc)))
                or col_gen_hit < int(round(dual_modular["composed_ab_gen_pair_acc"] * len(unseen_enc)))
            ),
        }

    # Signed S2 Parallel Composition Contract (verified by BOTH Python & Pure Rust!)
    rho1 = round(1.0 - dual_modular["mod_pos_only_pair_acc"], 6)
    rho2 = round(1.0 - dual_modular["mod_gen_only_pair_acc"], 6)
    rho12 = round(1.0 - dual_modular["composed_ab_4way_factorized_joint_acc"], 6)
    comp_contract_doc, comp_contract_txt = build_s2_composition_contract(
        composition_kind="parallel_2var",
        model_id=str(raw_model.model_id if hasattr(raw_model, "model_id") else target_family),
        domain_D="unseen_6th_template_4_cross_gender_pairs_16prompts",
        payload={
            "source_family": source_bundle["source_family"],
            "target_family": target_family,
            "variables": ["IO_POSITION", "SUBJECT_GENDER"],
            "composition_mechanism": "disjoint_ffn_slot_concatenation_biorthogonal_writes",
            "commutator_fro_norm": 0.0,
            "empirical_max_logit_commutativity_diff": dual_modular["modular_commutativity_max_abs_logit_diff"],
            "claims_exact_commutativity": True,
            "rho_1": rho1,
            "rho_2": rho2,
            "rho_12": rho12,
            "satisfies_additive_bound": bool(rho12 <= rho1 + rho2 + 1e-9),
        },
    )
    cc_py = verify_common_ir_document(comp_contract_doc, raw_text=comp_contract_txt)
    cc_rust = verify_spec_with_rust_cli(comp_contract_txt)

    read_only_ok = adapter.verify_base_weights_read_only()
    base_sha = adapter.weights_sha256
    del adapter, raw_model
    gc.collect()

    return {
        "transfer_direction": f"{source_bundle['source_family']} -> {target_family}",
        "source_family": source_bundle["source_family"],
        "target_family": target_family,
        "target_slot_kind": slot_kind,
        "target_added_layer": int(last_l),
        "params_per_2unit_module": params_per_2u,
        "params_4unit_composed_or_joint": params_4u,
        "read_only_base_weights_verified": bool(read_only_ok),
        "target_base_weights_sha256": base_sha,
        "ood_prose_base_ppl": round(float(ppl_base["ppl"]), 4),
        "output_channel_max_raw_offdiag_cosine": round(max_raw_offdiag_cos, 4),
        "naive_raw_unembed_modular_ablation": naive_modular,
        "parallel_modular_linking_biorthogonal": dual_modular,
        "conjunctive_4state_readout": {
            "n_unseen_prompts": len(unseen_enc),
            "four_way_argmax_acc": round(j4_argmax_hit / n_u, 4),
            "full_vocab_top1_acc": round(j4_top1_hit / n_u, 4),
            "marginal_pos_acc": round(j4_pos_marg_hit / n_u, 4),
            "marginal_gen_acc": round(j4_gen_marg_hit / n_u, 4),
            "chance_baseline": 0.25,
            **safety_j4,
        },
        "s2_parallel_composition_contract": {
            "doc": comp_contract_doc,
            "python_valid": bool(cc_py["valid"] and cc_py["content_digest_verified"]),
            "rust_verified": cc_rust,
        },
        "shared_output_collision_boundary": collision_audit,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


def audit_oblique_commutativity_negative_boundary() -> dict[str, Any]:
    """Verifies that BOTH Python and Pure Rust reject claiming exact commutativity for
    oblique natural subspaces (`commutator_fro_norm = 0.443` from H7 GPT-2 L8 END).
    """
    bad_doc, bad_txt = build_s2_composition_contract(
        composition_kind="parallel_2var",
        model_id="openai-community/gpt2",
        domain_D="IOI_H7_natural_oblique_L8_END",
        payload={
            "variables": ["IO_POSITION", "SUBJECT_GENDER"],
            "min_principal_angle_deg": 71.08,
            "commutator_fro_norm": 0.443,
            "claims_exact_commutativity": True,
            "rho_1": 0.5417,
            "rho_2": 0.9167,
            "rho_12": 0.0,
            "satisfies_additive_bound": True,
        },
    )
    py_rep = verify_common_ir_document(bad_doc, raw_text=bad_txt)
    rust_rep = verify_spec_with_rust_cli(bad_txt)
    return {
        "boundary_id": "H7_oblique_subspace_non_commutativity",
        "commutator_fro_norm": 0.443,
        "python_accepted": bool(py_rep["valid"]),
        "python_expected_code_present": any(
            RejectionCode.OVERCLAIMED_EXACT_COMMUTATIVITY_FOR_OBLIQUE_SUBSPACES.value in e
            for e in py_rep["errors"]
        ),
        "rust_verified": rust_rep,
        "rust_expected_code_present": (
            RejectionCode.OVERCLAIMED_EXACT_COMMUTATIVITY_FOR_OBLIQUE_SUBSPACES.value
            in (rust_rep.get("rejection_codes") or [])
            if rust_rep.get("available")
            else None
        ),
    }


def run_cycle2_compositional_all(out_path: Path = DEFAULT_CYCLE2_S2_OUT) -> dict[str, Any]:
    t0 = time.perf_counter()
    corpora = build_factorial_corpora()

    print("[Cycle2-B 1/5] Source = qwen2.5_0.5b (Connected n=200 Blind Gate + 100% Blind 2-Var) ...", flush=True)
    src_qwen = extract_source_blind_and_2var(source_family="qwen2.5_0.5b", corpora=corpora)
    print(
        f"   -> blind_site={src_qwen['part1_blind_self_audit']['baseline_site']} "
        f"gate_n200={src_qwen['part1_blind_self_audit']['baseline_gate_record']} "
        f"sparse_n96_sh={src_qwen['part1_blind_self_audit']['sparse_n96_erdos_renyi_ablation']['split_half_agreement']} "
        f"purity={src_qwen['part1_blind_self_audit']['baseline_unsealed_purity']:.3f}",
        flush=True,
    )
    print(
        f"   -> 2var: v1={src_qwen['part2_two_var_extraction']['v1_mode']}({src_qwen['part2_two_var_extraction']['v1_unsealed_purity']:.3f}) "
        f"v2={src_qwen['part2_two_var_extraction']['v2_mode']}({src_qwen['part2_two_var_extraction']['v2_unsealed_purity']:.3f}) "
        f"v2_cut={src_qwen['part2_two_var_extraction']['v2_causal_cut_score']:.3f} "
        f"raw_angle={src_qwen['part2_two_var_extraction']['raw_principal_angle_deg']:.2f}deg",
        flush=True,
    )

    print("[Cycle2-B 2/5] Source = gpt2_small (Connected n=200 Blind Quarantine + H7 2-Var) ...", flush=True)
    src_gpt2 = extract_source_blind_and_2var(source_family="gpt2_small", corpora=corpora)
    print(
        f"   -> blind_site={src_gpt2['part1_blind_self_audit']['baseline_site']} "
        f"gate_n200={src_gpt2['part1_blind_self_audit']['baseline_gate_record']} "
        f"purity={src_gpt2['part1_blind_self_audit']['baseline_unsealed_purity']:.3f} "
        f"claim_rust_valid={src_gpt2['part1_blind_self_audit']['claim_transfer_ready_rust'].get('valid')}",
        flush=True,
    )
    print(
        f"   -> 2var: v1={src_gpt2['part2_two_var_extraction']['v1_mode']}({src_gpt2['part2_two_var_extraction']['v1_unsealed_purity']:.3f}) "
        f"v2={src_gpt2['part2_two_var_extraction']['v2_mode']}({src_gpt2['part2_two_var_extraction']['v2_unsealed_purity']:.3f}) "
        f"blind_pc1_v2={src_gpt2['part2_two_var_extraction']['v2_blind_deflation_pc1_unsealed_purity']:.3f}",
        flush=True,
    )

    print("[Cycle2-B 3/5] 2-Var Transfer qwen2.5_0.5b -> gpt2_small (Naive vs Biorthogonal + Collision) ...", flush=True)
    tr_q2g = evaluate_compositional_transfer_on_target(
        source_bundle=src_qwen,
        target_family="gpt2_small",
        corpora=corpora,
        run_shared_output_collision_audit=True,
    )
    print("   -> naive_mod:", tr_q2g["naive_raw_unembed_modular_ablation"], flush=True)
    print("   -> dual_mod :", tr_q2g["parallel_modular_linking_biorthogonal"], flush=True)
    print("   -> joint4   :", tr_q2g["conjunctive_4state_readout"], flush=True)
    print("   -> collision:", tr_q2g["shared_output_collision_boundary"], flush=True)

    print("[Cycle2-B 4/5] Reverse 2-Var Transfer gpt2_small -> qwen2.5_0.5b (Naive vs Biorthogonal) ...", flush=True)
    tr_g2q = evaluate_compositional_transfer_on_target(
        source_bundle=src_gpt2,
        target_family="qwen2.5_0.5b",
        corpora=corpora,
        run_shared_output_collision_audit=False,
    )
    print("   -> naive_mod:", tr_g2q["naive_raw_unembed_modular_ablation"], flush=True)
    print("   -> dual_mod :", tr_g2q["parallel_modular_linking_biorthogonal"], flush=True)
    print("   -> joint4   :", tr_g2q["conjunctive_4state_readout"], flush=True)

    print("[Cycle2-B 5/5] Capacity Control 2-Var Transfer qwen2.5_0.5b -> smollm2_135m ...", flush=True)
    tr_q2s = evaluate_compositional_transfer_on_target(
        source_bundle=src_qwen,
        target_family="smollm2_135m",
        corpora=corpora,
        run_shared_output_collision_audit=False,
    )
    print("   -> naive_mod:", tr_q2s["naive_raw_unembed_modular_ablation"], flush=True)
    print("   -> dual_mod :", tr_q2s["parallel_modular_linking_biorthogonal"], flush=True)
    print("   -> joint4   :", tr_q2s["conjunctive_4state_readout"], flush=True)

    oblique_boundary = audit_oblique_commutativity_negative_boundary()

    def _strip_runtime(b: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in b.items() if k != "_runtime"}

    payload: dict[str, Any] = {
        "schema": "nerune-cycle2-compositional-s2-transfer-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "gate_thresholds": {
            "min_causal_cut_score": DEFAULT_MIN_BLIND_CAUSAL_CUT_SCORE,
            "min_split_half_agreement": DEFAULT_MIN_BLIND_SPLIT_HALF_AGREEMENT,
            "n_splits": 5,
            "connected_graph_n_fit_pairs": 200,
        },
        "sources": {
            "qwen2.5_0.5b": _strip_runtime(src_qwen),
            "gpt2_small": _strip_runtime(src_gpt2),
        },
        "compositional_transfers": [tr_q2g, tr_g2q, tr_q2s],
        "oblique_commutativity_negative_boundary": oblique_boundary,
    }
    out_path.write_bytes((json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"[Cycle2-B DONE] saved -> {out_path} ({payload['total_runtime_seconds']}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_cycle2_compositional_all()
