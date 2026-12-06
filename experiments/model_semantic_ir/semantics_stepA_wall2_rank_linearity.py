"""Step A (Wall 2 Diagnostic): Separating Sample-Size, Subject-Token Confound,
and Genuine High-Rank / Nonlinear Residual at Qwen2.5-0.5B (L13, S2).

Motivation:
  In H6b (`observations_semantics_h6b_qwen_multisite.json`), at Qwen2.5-0.5B's
  upstream bottleneck `(L13, S2)`:
    - Full d=896 swap achieved IIA_pair = 1.000 (24/24) AND full-vocab Top-1 = 1.000 (24/24)
      with 0.0% source-name leak.
    - Linear `same_pair_diff` SVD fit on 8 ordered pairs (r=4..8) achieved IIA_pair = 0.79..0.83
      (joint with L19 END: 0.958), yet full-vocab Top-1 plateaued at 0.46..0.54.

  This diagnostic cleanly isolates 3 candidate causes of that Top-1 gap (strictly zero name
  overlap with the 4 locked test pairs):
    1. Subject-Token Confound in `same_pair_diff`:
       `h(a, b, s=a) - h(a, b, s=b)` changes BOTH `IO_POSITION` AND the concrete token at S2
       (`a` vs `b`), contaminating singular vectors `r >= 2` with name-identity differences.
       By contrast, `same_subject_diff`: `h(a, b, s=a) - h(b, a, s=a)` holds the S2 token
       IDENTICAL (`s=a`) while flipping ONLY whether `a` appeared at POS_1 or POS_2!
    2. Sample-Size & Rank Scaling (`N_ordered in {8, 16, 32, 44}`, `r in {1, 2, 4, 8, 16, 32, 44}`):
       Measures whether increasing training pairs and linear rank closes the Top-1 gap toward 1.0,
       or whether an irreducible non-SVD / nonlinear gap remains.
    3. Top-1 Failure Mode Anatomy:
       Records the exact argmax tokens whenever `cf > orig` (pair flipped) but `argmax != cf`,
       identifying why full-vocab Top-1 misses (e.g., pronouns `" him"`/`" her"` vs name tokens).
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
from semantics_h5_h6_natural_causal_abstraction import (  # noqa: E402
    TEST_PAIRS,
    _fit_causal_diff_svd,
)
from semantics_h6b_qwen_multisite_ioi import (  # noqa: E402
    END_POS,
    QWEN_TEMPLATE,
    S2_POS,
    _capture_qwen_full,
    _continue_qwen_multisite,
)

DEFAULT_OUT_PATH = THIS_DIR / "observations_semantics_stepA_wall2.json"

# 22 disjoint base pairs (44 single-token names, zero overlap with TEST_PAIRS)
EXT_TRAIN_BASE_PAIRS: list[tuple[str, str]] = [
    ("John", "Mary"),
    ("Alice", "Bob"),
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
    ("Brian", "Kelly"),
    ("Kevin", "Helen"),
    ("Scott", "Marie"),
    ("Frank", "Diana"),
    ("Henry", "Susan"),
    ("George", "Linda"),
]


def _participation_dim_from_svals(svals: np.ndarray) -> float:
    e = (svals.astype(np.float64) ** 2)
    s1 = float(np.sum(e))
    s2 = float(np.sum(e * e))
    return float((s1 * s1) / max(s2, 1e-30))


def _fit_diff_matrix_svd(diffs: np.ndarray, max_rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal basis [d, k] with mean difference as col 0, followed by residual SVD cols."""
    d64 = diffs.astype(np.float64)
    mean_d = np.mean(d64, axis=0)
    mean_u = mean_d / max(float(np.linalg.norm(mean_d)), 1e-12)
    cols = [mean_u]
    rem = d64 - np.outer(d64 @ mean_u, mean_u)
    _, svals, vt = np.linalg.svd(rem, full_matrices=False)
    for idx in range(min(max_rank - 1, vt.shape[0])):
        if svals[idx] < 1e-10:
            break
        v = vt[idx]
        for c in cols:
            v = v - float(np.dot(v, c)) * c
        vn = float(np.linalg.norm(v))
        if vn > 1e-10:
            cols.append(v / vn)
    _, raw_svals, _ = np.linalg.svd(d64, full_matrices=False)
    return np.stack(cols, axis=1), raw_svals


def run_stepA_wall2_diagnostic(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = LlamaSwiGLUAdapter(
        REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
        model_id="Qwen/Qwen2.5-0.5B",
        tok_family="qwen2",
    )
    d_model = model.d_model

    # Capture all 44 ordered training pairs (each base pair (a,b) + reversed (b,a))
    # For each base pair (a,b), capture 4 prompts:
    #   ab_sa: "When a and b ..., a ..."  (POS_2, S2 = a)
    #   ab_sb: "When a and b ..., b ..."  (POS_1, S2 = b)
    #   ba_sb: "When b and a ..., b ..."  (POS_2, S2 = b)
    #   ba_sa: "When b and a ..., a ..."  (POS_1, S2 = a)
    # Notice:
    #   same_pair_diff    = [h(ab_sa) - h(ab_sb), h(ba_sb) - h(ba_sa)]  (S2 token CHANGES!)
    #   same_subject_diff = [h(ab_sa) - h(ba_sa), h(ba_sb) - h(ab_sb)]  (S2 token IDENTICAL!)
    same_pair_s2_diffs: list[np.ndarray] = []
    same_subj_s2_diffs: list[np.ndarray] = []
    same_pair_end_diffs: list[np.ndarray] = []
    same_subj_end_diffs: list[np.ndarray] = []
    train_correct = 0
    train_total = 0

    for a, b in EXT_TRAIN_BASE_PAIRS:
        tid_a = model.encode(" " + a)[0]
        tid_b = model.encode(" " + b)[0]
        c_ab_sa = _capture_qwen_full(model, model.encode(QWEN_TEMPLATE.format(a=a, b=b, s=a)))
        c_ab_sb = _capture_qwen_full(model, model.encode(QWEN_TEMPLATE.format(a=a, b=b, s=b)))
        c_ba_sb = _capture_qwen_full(model, model.encode(QWEN_TEMPLATE.format(a=b, b=a, s=b)))
        c_ba_sa = _capture_qwen_full(model, model.encode(QWEN_TEMPLATE.format(a=b, b=a, s=a)))

        for cap, target in ((c_ab_sa, tid_b), (c_ab_sb, tid_a), (c_ba_sb, tid_a), (c_ba_sa, tid_b)):
            train_total += 1
            if int(np.argmax(cap["logits"])) == target:
                train_correct += 1

        # L13 S2 vectors
        h_ab_sa = c_ab_sa["h_after"][13][S2_POS].astype(np.float64)
        h_ab_sb = c_ab_sb["h_after"][13][S2_POS].astype(np.float64)
        h_ba_sb = c_ba_sb["h_after"][13][S2_POS].astype(np.float64)
        h_ba_sa = c_ba_sa["h_after"][13][S2_POS].astype(np.float64)
        same_pair_s2_diffs.extend([h_ab_sa - h_ab_sb, h_ba_sb - h_ba_sa])
        same_subj_s2_diffs.extend([h_ab_sa - h_ba_sa, h_ba_sb - h_ab_sb])

        # L19 END vectors
        e_ab_sa = c_ab_sa["h_after"][19][END_POS].astype(np.float64)
        e_ab_sb = c_ab_sb["h_after"][19][END_POS].astype(np.float64)
        e_ba_sb = c_ba_sb["h_after"][19][END_POS].astype(np.float64)
        e_ba_sa = c_ba_sa["h_after"][19][END_POS].astype(np.float64)
        same_pair_end_diffs.extend([e_ab_sa - e_ab_sb, e_ba_sb - e_ba_sa])
        same_subj_end_diffs.extend([e_ab_sa - e_ba_sa, e_ba_sb - e_ab_sb])

    same_pair_s2_arr = np.stack(same_pair_s2_diffs, axis=0)  # [44, 896]
    same_subj_s2_arr = np.stack(same_subj_s2_diffs, axis=0)  # [44, 896]
    same_pair_end_arr = np.stack(same_pair_end_diffs, axis=0)
    same_subj_end_arr = np.stack(same_subj_end_diffs, axis=0)

    # Capture locked test pairs (zero overlap)
    test_items = []
    test_correct = 0
    for a, b in TEST_PAIRS:
        tid_a = model.encode(" " + a)[0]
        tid_b = model.encode(" " + b)[0]
        cap2 = _capture_qwen_full(model, model.encode(QWEN_TEMPLATE.format(a=a, b=b, s=a)))
        cap1 = _capture_qwen_full(model, model.encode(QWEN_TEMPLATE.format(a=a, b=b, s=b)))
        test_correct += int(int(np.argmax(cap2["logits"])) == tid_b) + int(
            int(np.argmax(cap1["logits"])) == tid_a
        )
        test_items.append(
            {
                "a": a,
                "b": b,
                "tid_a": int(tid_a),
                "tid_b": int(tid_b),
                "cap_pos2": cap2,
                "cap_pos1": cap1,
            }
        )

    def _eval(site_projectors: dict[int, list[tuple[int, np.ndarray | None]]], record_misses: bool = False) -> dict[str, Any]:
        n_total = 0
        n_pair = 0
        n_top1 = 0
        n_src_beats = 0
        logit_sum = 0.0
        miss_tokens: Counter[str] = Counter()
        for i, bi in enumerate(test_items):
            for j, sj in enumerate(test_items):
                if i == j:
                    continue
                for base_is_pos2 in (True, False):
                    if base_is_pos2:
                        base_cap, src_cap = bi["cap_pos2"], sj["cap_pos1"]
                        orig_tid, cf_tid = bi["tid_b"], bi["tid_a"]
                    else:
                        base_cap, src_cap = bi["cap_pos1"], sj["cap_pos2"]
                        orig_tid, cf_tid = bi["tid_a"], bi["tid_b"]
                    lv = _continue_qwen_multisite(model, base_cap, src_cap, site_projectors).astype(np.float64)
                    n_total += 1
                    flipped = lv[cf_tid] > lv[orig_tid]
                    if flipped:
                        n_pair += 1
                    top1 = int(np.argmax(lv))
                    if top1 == cf_tid:
                        n_top1 += 1
                    elif record_misses and flipped:
                        miss_tokens[model.decode([top1])] += 1
                    if max(lv[sj["tid_a"]], lv[sj["tid_b"]]) > max(lv[bi["tid_a"]], lv[bi["tid_b"]]):
                        n_src_beats += 1
                    logit_sum += float(lv[cf_tid] - lv[orig_tid])
        out: dict[str, Any] = {
            "iia_pair_binary": float(n_pair / max(n_total, 1)),
            "iia_top1_exact": float(n_top1 / max(n_total, 1)),
            "residual_rho_pair": float(1.0 - n_pair / max(n_total, 1)),
            "residual_rho_top1": float(1.0 - n_top1 / max(n_total, 1)),
            "src_beats_base_pair_rate": float(n_src_beats / max(n_total, 1)),
            "mean_cf_minus_orig_logit": float(logit_sum / max(n_total, 1)),
        }
        if record_misses:
            out["top1_miss_when_pair_flipped"] = dict(miss_tokens.most_common(10))
        return out

    # Spectral diagnostics comparing same_pair vs same_subject at (L13, S2)
    b_sp44, sv_sp44 = _fit_diff_matrix_svd(same_pair_s2_arr, max_rank=44)
    b_ss44, sv_ss44 = _fit_diff_matrix_svd(same_subj_s2_arr, max_rank=44)
    b_ss44_end, sv_ss44_end = _fit_diff_matrix_svd(same_subj_end_arr, max_rank=44)
    b_sp44_end, _ = _fit_diff_matrix_svd(same_pair_end_arr, max_rank=44)

    # 1. Sample-size scaling at fixed rank r=4 and r=8: N_ordered in {8, 16, 32, 44}
    sample_scaling = []
    for n_ord in (8, 16, 32, 44):
        b_sp, _ = _fit_diff_matrix_svd(same_pair_s2_arr[:n_ord], max_rank=min(n_ord, 8))
        b_ss, _ = _fit_diff_matrix_svd(same_subj_s2_arr[:n_ord], max_rank=min(n_ord, 8))
        row_n: dict[str, Any] = {"n_ordered_pairs": n_ord, "same_pair": {}, "same_subject": {}}
        for r in (2, 4, 8):
            u_sp = b_sp[:, : min(r, b_sp.shape[1])]
            u_ss = b_ss[:, : min(r, b_ss.shape[1])]
            row_n["same_pair"][str(r)] = _eval({13: [(S2_POS, u_sp @ u_sp.T)]})
            row_n["same_subject"][str(r)] = _eval({13: [(S2_POS, u_ss @ u_ss.T)]})
        sample_scaling.append(row_n)

    # 2. Full rank curve at N_ordered = 44 on (L13, S2) alone: r in {1, 2, 4, 8, 16, 24, 32, 44}
    rng = np.random.default_rng(2026)
    rand_q, _ = np.linalg.qr(rng.normal(size=(d_model, 44)))
    rank_curve_s2 = []
    for r in (1, 2, 4, 8, 16, 24, 32, 44):
        u_sp = b_sp44[:, : min(r, b_sp44.shape[1])]
        u_ss = b_ss44[:, : min(r, b_ss44.shape[1])]
        u_rn = rand_q[:, :r]
        rank_curve_s2.append(
            {
                "rank_r": r,
                "same_pair_s2": _eval({13: [(S2_POS, u_sp @ u_sp.T)]}, record_misses=(r in (4, 8, 16, 44))),
                "same_subject_s2": _eval({13: [(S2_POS, u_ss @ u_ss.T)]}, record_misses=(r in (4, 8, 16, 44))),
                "random_s2": _eval({13: [(S2_POS, u_rn @ u_rn.T)]}),
            }
        )

    # 3. Also test Joint (L13 S2 + L19 END) with clean `same_subject` basis (N=44) at r in {1, 2, 4, 8, 16}
    joint_clean_curve = []
    for r in (1, 2, 4, 8, 16):
        u_s2 = b_ss44[:, : min(r, b_ss44.shape[1])]
        u_e = b_ss44_end[:, : min(r, b_ss44_end.shape[1])]
        joint_clean_curve.append(
            {
                "rank_r": r,
                "joint_same_subject": _eval(
                    {13: [(S2_POS, u_s2 @ u_s2.T)], 19: [(END_POS, u_e @ u_e.T)]},
                    record_misses=True,
                ),
            }
        )

    # 4. Also check cosine similarity between rank-1 mean vectors of same_pair vs same_subject
    cos_mean = float(abs(np.dot(b_sp44[:, 0], b_ss44[:, 0])))
    # Mean norm ratio: how much of same_pair diff variance was concrete name-token confound!
    var_sp = float(np.mean(np.sum(same_pair_s2_arr ** 2, axis=1)))
    var_ss = float(np.mean(np.sum(same_subj_s2_arr ** 2, axis=1)))

    report = {
        "schema": "nerune-semantics-stepA-wall2-v1",
        "model_id": "Qwen/Qwen2.5-0.5B",
        "runtime_seconds": float(time.perf_counter() - t0),
        "n_ext_train_ordered_pairs": len(same_pair_s2_arr),
        "train_base_acc": float(train_correct / max(train_total, 1)),
        "test_base_acc": float(test_correct / max(2 * len(TEST_PAIRS), 1)),
        "spectral_diagnostics_L13_S2": {
            "mean_dir_cos_same_pair_vs_same_subj": cos_mean,
            "mean_sq_norm_same_pair": var_sp,
            "mean_sq_norm_same_subject": var_ss,
            "name_confound_energy_ratio": float(var_sp / max(var_ss, 1e-12)),
            "participation_dim_same_pair": _participation_dim_from_svals(sv_sp44),
            "participation_dim_same_subject": _participation_dim_from_svals(sv_ss44),
            "top8_svals_same_pair": [float(x) for x in sv_sp44[:8]],
            "top8_svals_same_subject": [float(x) for x in sv_ss44[:8]],
            "top1_energy_frac_same_pair": float((sv_sp44[0] ** 2) / np.sum(sv_sp44 ** 2)),
            "top1_energy_frac_same_subject": float((sv_ss44[0] ** 2) / np.sum(sv_ss44 ** 2)),
        },
        "sample_size_scaling_L13_S2": sample_scaling,
        "rank_curve_N44_L13_S2": rank_curve_s2,
        "joint_L13_S2_plus_L19_END_N44_same_subject": joint_clean_curve,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_stepA_wall2_diagnostic()
    compact = {
        "runtime_sec": round(res["runtime_seconds"], 2),
        "train_acc": round(res["train_base_acc"], 4),
        "test_acc": round(res["test_base_acc"], 4),
        "spectral": {
            "cos_mean": round(res["spectral_diagnostics_L13_S2"]["mean_dir_cos_same_pair_vs_same_subj"], 4),
            "confound_energy_ratio": round(res["spectral_diagnostics_L13_S2"]["name_confound_energy_ratio"], 2),
            "d_eff_same_pair": round(res["spectral_diagnostics_L13_S2"]["participation_dim_same_pair"], 2),
            "d_eff_same_subject": round(res["spectral_diagnostics_L13_S2"]["participation_dim_same_subject"], 2),
            "top1_frac_same_pair": round(res["spectral_diagnostics_L13_S2"]["top1_energy_frac_same_pair"], 4),
            "top1_frac_same_subject": round(res["spectral_diagnostics_L13_S2"]["top1_energy_frac_same_subject"], 4),
        },
        "rank_curve_N44_L13_S2": {
            row["rank_r"]: {
                "sp_pair": round(row["same_pair_s2"]["iia_pair_binary"], 4),
                "sp_top1": round(row["same_pair_s2"]["iia_top1_exact"], 4),
                "ss_pair": round(row["same_subject_s2"]["iia_pair_binary"], 4),
                "ss_top1": round(row["same_subject_s2"]["iia_top1_exact"], 4),
                "rand_pair": round(row["random_s2"]["iia_pair_binary"], 4),
                "ss_misses": row["same_subject_s2"].get("top1_miss_when_pair_flipped"),
            }
            for row in res["rank_curve_N44_L13_S2"]
        },
        "joint_N44_same_subject": {
            row["rank_r"]: {
                "pair": round(row["joint_same_subject"]["iia_pair_binary"], 4),
                "top1": round(row["joint_same_subject"]["iia_top1_exact"], 4),
                "src_beats": round(row["joint_same_subject"]["src_beats_base_pair_rate"], 4),
                "misses": row["joint_same_subject"].get("top1_miss_when_pair_flipped"),
            }
            for row in res["joint_L13_S2_plus_L19_END_N44_same_subject"]
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
