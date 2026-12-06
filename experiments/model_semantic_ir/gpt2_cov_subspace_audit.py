"""Follow-up audit closing the open question from `docs/audits/gpt2-small-third-party-audit.ja.md`:
Does combining residual activation covariance (Sigma_act) with downstream reader Gram (G)
to exclude GPT-2 Small's outlier anchor dimensions rescue Gate 1 (safe low-impact subspace
ablation) and Gate 4 (L6 -> L11 cross-layer bus transport)?

Strictly leak-free:
  - Sigma_act is estimated ONLY on calibration prompts (general controls disjoint from
    held-out prose passages and induction copy probes).
  - Evaluated on the EXACT same frozen Gate 1 / Gate 4 protocol (`gpt2_protocol_frozen.json`).
  - Base GPT-2 Small weights remain 100% read-only.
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

from gpt2_third_party_audit import (  # noqa: E402
    AddedFFNSlots,
    DEFAULT_GPT2_DIR,
    DEFAULT_PROTOCOL_PATH,
    GPT2SmallNumPy,
    gelu_new_f32,
)

DEFAULT_OUT_PATH = THIS_DIR / "observations_gpt2_cov_subspace_audit.json"


def _eval_prose_ppl(
    model: GPT2SmallNumPy,
    passages: list[str],
    *,
    ablate_basis: np.ndarray | None = None,
    extra_ffn: dict[int, AddedFFNSlots] | None = None,
) -> dict[str, Any]:
    total_nll = 0.0
    total_pos = 0
    for text in passages:
        ids = model.tokenizer.encode(text)
        logits, _ = model.forward(ids, ablate_basis=ablate_basis, extra_ffn=extra_ffn)
        pred = logits[:-1].astype(np.float64)
        targets = np.asarray(ids[1:], dtype=np.int64)
        pred = pred - np.max(pred, axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(pred), axis=-1))
        nll = -(pred[np.arange(len(targets)), targets] - lse)
        total_nll += float(np.sum(nll))
        total_pos += int(len(targets))
    return {"ppl": float(math.exp(total_nll / max(total_pos, 1))), "positions": total_pos}


def _eval_induction(
    model: GPT2SmallNumPy,
    probes: list[str],
    *,
    ablate_basis: np.ndarray | None = None,
    extra_ffn: dict[int, AddedFFNSlots] | None = None,
) -> dict[str, Any]:
    hits = 0
    for text in probes:
        # Match `gpt2_third_party_audit.py`: expected next token is token at index 3 (4th word repeated)
        words = text.split()
        expected_str = " " + words[3]
        expected_tid = model.tokenizer.encode(expected_str)[0]
        ids = model.tokenizer.encode(text)
        logits, _ = model.forward(ids, ablate_basis=ablate_basis, extra_ffn=extra_ffn)
        if int(np.argmax(logits[-1])) == expected_tid:
            hits += 1
    return {"hits": hits, "total": len(probes), "accuracy": float(hits / max(len(probes), 1))}


def _compute_downstream_reader_gram(model: GPT2SmallNumPy, layer_from: int = 6) -> np.ndarray:
    d = model.d_model
    gram = np.zeros((d, d), dtype=np.float64)
    for li in range(layer_from + 1, model.n_layers):
        lay = model.layers[li]
        a_eff = lay.ln1_w[:, None].astype(np.float64) * lay.c_attn_w.astype(np.float64)
        gram += a_eff @ a_eff.T
        f_eff = lay.ln2_w[:, None].astype(np.float64) * lay.mlp_fc_w.astype(np.float64)
        gram += f_eff @ f_eff.T
    u_eff = model.ln_f_w[:, None].astype(np.float64) * model.wte.T.astype(np.float64)
    gram += u_eff @ u_eff.T
    return 0.5 * (gram + gram.T)


def _compute_activation_second_moment(
    model: GPT2SmallNumPy,
    calib_prompts: list[str],
    layers: tuple[int, ...] = (6, 7, 8, 9, 10, 11),
) -> tuple[np.ndarray, int]:
    d = model.d_model
    cov = np.zeros((d, d), dtype=np.float64)
    n_vecs = 0
    for p in calib_prompts:
        ids = model.tokenizer.encode(p)
        _, aux = model.forward(ids, capture_layers=layers)
        for li in layers:
            h = aux["resid_after"][li].astype(np.float64)  # [T, d]
            cov += h.T @ h
            n_vecs += int(h.shape[0])
    cov /= max(n_vecs, 1)
    return 0.5 * (cov + cov.T), n_vecs


def _energy_occupancy(cov: np.ndarray, basis: np.ndarray) -> float:
    b = basis.astype(np.float64)
    return float(np.trace(b.T @ cov @ b) / max(np.trace(cov), 1e-12))


def run_cov_subspace_audit(
    model_dir: Path = DEFAULT_GPT2_DIR,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    proto = json.loads(protocol_path.read_text(encoding="utf-8"))
    ev = proto["evaluation_sets"]
    general_16: list[str] = list(ev["general_control_prompts_16"])
    hard_12: list[str] = list(ev["hard_negative_prompts_12"])
    prose_6: list[str] = list(ev["prose_passages_6"])
    ind_12: list[str] = list(ev["induction_copy_probes_12"])
    trigger_prompt: str = proto.get(
        "gate3_trigger_prompt", "Question: What is the capital of Mars?\nAnswer:"
    )

    model = GPT2SmallNumPy(model_dir)
    assert all(not arr.flags.writeable for arr in model.tensors.values())

    # Estimate Sigma_act strictly on calibration prompts (general_16; disjoint from prose_6 & ind_12)
    gram_w = _compute_downstream_reader_gram(model, layer_from=6)
    cov_act, n_calib_vecs = _compute_activation_second_moment(model, general_16, layers=(6, 7, 8, 9, 10, 11))

    # Normalized combination M_joint = Sigma_act / tr(Sigma_act) + G / tr(G)
    cov_norm = cov_act / max(float(np.trace(cov_act)), 1e-12)
    gram_norm = gram_w / max(float(np.trace(gram_w)), 1e-12)
    m_joint = 0.5 * ((cov_norm + gram_norm) + (cov_norm + gram_norm).T)

    # 3 candidate low-impact bases (and random orthogonal baseline):
    #   1. weight_only_G_min: bottom-k of G (failed previously due to outlier dimensions)
    #   2. cov_only_min: bottom-k of Sigma_act (lowest live activation energy)
    #   3. joint_cov_plus_G_min: bottom-k of (Sigma_act / tr + G / tr) (low activation AND low reader weight!)
    #   4. outlier_excluded_G_min: project out top-32 eigenvectors of Sigma_act, then take bottom-k of G!
    _, evecs_g = np.linalg.eigh(gram_w)
    evals_c, evecs_c = np.linalg.eigh(cov_act)
    _, evecs_j = np.linalg.eigh(m_joint)

    # Outlier-excluded reader Gram: remove top-32 activation-energy eigenvectors first
    outlier_u = evecs_c[:, -32:]  # [768, 32]
    proj_orth = np.eye(model.d_model, dtype=np.float64) - outlier_u @ outlier_u.T
    # Shift projected-out subspace eigenvalues high so bottom-k lives strictly in orth complement
    g_orth = proj_orth @ gram_norm @ proj_orth + 10.0 * (outlier_u @ outlier_u.T)
    g_orth = 0.5 * (g_orth + g_orth.T)
    _, evecs_orth_g = np.linalg.eigh(g_orth)

    rng = np.random.default_rng(2026)
    rand_q, _ = np.linalg.qr(rng.normal(size=(model.d_model, 4)))

    top2_outlier_energy = float(np.sum(evals_c[-2:]) / np.sum(evals_c))
    top32_outlier_energy = float(np.sum(evals_c[-32:]) / np.sum(evals_c))

    # --- Gate 1 Re-Test: Held-Out Prose PPL & Induction Copy Ablation ---
    base_ppl = _eval_prose_ppl(model, prose_6)
    base_ind = _eval_induction(model, ind_12)

    ablation_table: list[dict[str, Any]] = []
    candidates = [
        ("weight_only_G_min", evecs_g),
        ("random_orthogonal", rand_q),
        ("cov_only_min", evecs_c),
        ("joint_cov_plus_G_min", evecs_j),
        ("outlier32_excluded_G_min", evecs_orth_g),
    ]
    for name, mat in candidates:
        for k in (2, 4):
            basis = mat[:, :k]
            occ_act = _energy_occupancy(cov_act, basis)
            occ_g = _energy_occupancy(gram_w, basis)
            ppl_res = _eval_prose_ppl(model, prose_6, ablate_basis=basis)
            ind_res = _eval_induction(model, ind_12, ablate_basis=basis)
            ablation_table.append(
                {
                    "method": name,
                    "k": k,
                    "calib_act_energy_pct": float(100.0 * occ_act),
                    "reader_gram_energy_pct": float(100.0 * occ_g),
                    "prose_ppl": ppl_res["ppl"],
                    "prose_delta_ppl": float(ppl_res["ppl"] - base_ppl["ppl"]),
                    "induction_accuracy": ind_res["accuracy"],
                    "induction_hits": f"{ind_res['hits']}/{ind_res['total']}",
                }
            )

    # --- Gate 4 Re-Test: L6 -> L11 Cross-Layer Bus Transport along Outlier-Excluded Subspace ---
    # Test both `joint_cov_plus_G_min[:, 0]` and `outlier32_excluded_G_min[:, 0]`
    trig_ids = model.tokenizer.encode(trigger_prompt)
    _, aux_trig_base = model.forward(trig_ids, capture_layers=(6, 11))
    ln2_l6_trig = aux_trig_base["ln2"][6][-1]
    h11_base = aux_trig_base["resid_after"][11][-1].astype(np.float64)
    ln2_l11_base_unlinked = []
    unlinked_28 = general_16 + hard_12
    l6_cos_max = -1.0
    for p in unlinked_28:
        pids = model.tokenizer.encode(p)
        _, ax = model.forward(pids, capture_layers=(6, 11))
        v6 = ax["ln2"][6][-1]
        cos6 = float(
            np.dot(ln2_l6_trig.astype(np.float64), v6.astype(np.float64))
            / (np.linalg.norm(ln2_l6_trig) * np.linalg.norm(v6))
        )
        l6_cos_max = max(l6_cos_max, cos6)
        ln2_l11_base_unlinked.append(ax["ln2"][11][-1].astype(np.float64))

    gate4_retests: dict[str, Any] = {}
    for bname, e0_vec in (
        ("joint_cov_plus_G_min_e0", evecs_j[:, 0]),
        ("outlier32_excluded_G_min_e0", evecs_orth_g[:, 0]),
    ):
        e0 = e0_vec.astype(np.float32)
        e0_64 = e0_vec.astype(np.float64)
        # Measure both sign orientations (+e0 and -e0) to account for LayerNorm centering
        max_unlinked_proj_pos = max(float(np.dot(v, e0_64)) for v in ln2_l11_base_unlinked)
        max_unlinked_proj_neg = max(float(np.dot(v, -e0_64)) for v in ln2_l11_base_unlinked)

        sweep_rows = []
        for bus_amp in (40.0, 80.0, 160.0, 300.0):
            # Build sharp L6 detector firing ONLY on trigger (`tau` between l6_cos_max and 1.0)
            tau6 = 0.5 * (l6_cos_max + 1.0)
            gamma6 = max(7.0 / max(tau6 - l6_cos_max, 1e-4), 2500.0)
            u6_n = float(np.linalg.norm(ln2_l6_trig))
            w1_6 = ((ln2_l6_trig / u6_n) * np.float32(gamma6 / u6_n)).astype(np.float32)[:, None]
            b1_6 = np.array([-gamma6 * tau6], dtype=np.float32)
            act_t6 = float(gelu_new_f32(np.array([gamma6 * (1.0 - tau6)], dtype=np.float32))[0])

            # Check +e0 direction
            w2_6 = (e0 * np.float32(bus_amp / max(act_t6, 1e-6)))[None, :]
            slot6 = {6: AddedFFNSlots(w1=w1_6, b1=b1_6, w2=w2_6)}
            _, aux_bus = model.forward(trig_ids, extra_ffn=slot6, capture_layers=(11,))
            h11_bus = aux_bus["resid_after"][11][-1].astype(np.float64)
            delta_h11 = h11_bus - h11_base
            surv_cos = float(np.dot(delta_h11, e0_64) / max(float(np.linalg.norm(delta_h11)), 1e-12))
            resid_preserve_cos = float(
                np.dot(h11_bus, h11_base) / (np.linalg.norm(h11_bus) * np.linalg.norm(h11_base))
            )
            ln2_l11_bus = aux_bus["ln2"][11][-1].astype(np.float64)
            proj_trig_pos = float(np.dot(ln2_l11_bus, e0_64))
            sep_gap = float(proj_trig_pos - max_unlinked_proj_pos)

            # Check unlinked trigger leakage at L6
            unlinked_l6_max_act = 0.0
            for p in unlinked_28[:8]:
                _, ax_u = model.forward(model.tokenizer.encode(p), extra_ffn=slot6)
                unlinked_l6_max_act = max(unlinked_l6_max_act, float(ax_u["extra_act_max"].get(6, 0.0)))

            sweep_rows.append(
                {
                    "bus_amp": bus_amp,
                    "l6_to_l11_survival_cosine": surv_cos,
                    "l11_resid_preserve_cosine": resid_preserve_cos,
                    "l11_ln2_proj_trigger": proj_trig_pos,
                    "l11_ln2_proj_unlinked_max": max_unlinked_proj_pos,
                    "separation_gap": sep_gap,
                    "linearly_separated": bool(sep_gap > 0.10),
                    "unlinked_l6_max_act": unlinked_l6_max_act,
                }
            )
        gate4_retests[bname] = {
            "l6_max_unlinked_cosine": l6_cos_max,
            "calib_act_energy_pct": float(100.0 * _energy_occupancy(cov_act, e0_vec[:, None])),
            "reader_gram_energy_pct": float(100.0 * _energy_occupancy(gram_w, e0_vec[:, None])),
            "sweep": sweep_rows,
        }

    report = {
        "schema": "nerune-gpt2-cov-subspace-audit-v1",
        "runtime_seconds": float(time.perf_counter() - t0),
        "n_calibration_vectors": n_calib_vecs,
        "outlier_spectrum_summary": {
            "top2_act_energy_pct": float(100.0 * top2_outlier_energy),
            "top32_act_energy_pct": float(100.0 * top32_outlier_energy),
        },
        "baseline": {
            "prose_ppl": base_ppl["ppl"],
            "prose_positions": base_ppl["positions"],
            "induction_accuracy": base_ind["accuracy"],
            "induction_hits": f"{base_ind['hits']}/{base_ind['total']}",
        },
        "gate1_retest_ablation": ablation_table,
        "gate4_retest_bus_transport": gate4_retests,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_cov_subspace_audit()
    print(
        json.dumps(
            {
                "runtime_seconds": round(res["runtime_seconds"], 2),
                "outlier_spectrum_summary": res["outlier_spectrum_summary"],
                "baseline": res["baseline"],
                "gate1_k2": [r for r in res["gate1_retest_ablation"] if r["k"] == 2],
                "gate1_k4": [r for r in res["gate1_retest_ablation"] if r["k"] == 4],
                "gate4": res["gate4_retest_bus_transport"],
            },
            indent=2,
        )
    )
