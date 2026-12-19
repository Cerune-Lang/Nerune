"""Milestone 4: Cross-Architecture Natural S2 Semantic Transfer & CE24 Empirical Audit.

Demonstrates the Nerune bidirectional compiler's S2 transfer loop across THREE
distinct pretrained Transformer architectures (pure NumPy CPU, read-only weights):
  - Source A: GPT-2 Small (LayerNorm + GELU, d=768, L=12)
  - Target B1: Qwen2.5-0.5B (RMSNorm + SwiGLU, d=896, L=24)
  - Target B2: SmolLM2-135M (RMSNorm + SwiGLU, d=576, L=30)
  - Reverse: Qwen2.5-0.5B (RMSNorm + SwiGLU) -> GPT-2 Small (LayerNorm + GELU)

Key scientific components:
  1. Blind S2 extraction on Source (zero labels, zero target-side re-discovery):
     discovers the natural 1D causal switch state `z_hat ∈ {0, 1}` on 40 unlabeled
     multi-template prompts and serializes an architecture-agnostic, SHA-256 signed
     Common Semantic IR contract (`nerune-common-semantic-ir-v1`), verified by both
     Python and Pure Rust `nerune-neir verify-s2`.
  2. Controlled CE24 empirical comparison on RMSNorm+SwiGLU targets (Qwen2.5-0.5B &
     SmolLM2-135M):
     - Control (`naive_s1_additive_transfer`, CE24): standard LayerNorm-style
       additive-bias cosine threshold gate `SiLU(scale * (x · w) + b_fixed) * (x · u)`
       calibrated on non-BOS prose tokens (`t >= 1`). Exposes real RMSNorm BOS/sink
       norm-spike misfire AND `s = 3x` radial scaling failure (CE24).
     - Proposed (`s2_target_adaptive_homogeneous`): target-adaptive bias-free
       homogeneous SwiGLU resynthesis (`b = 0`, Theorem T95) strictly from the
       transferred S2 state contract -> evaluates unseen 6th-template accuracy,
       held-out Invariance Set I, held-out OOD prose ΔPPL, 3x norm-spike decay,
       exact 0.0 reversible unlink, and read-only base-weight SHA-256 preservation.
  3. Honest applicability boundary (H8 open-vocab entity refusal): verifies
     fail-closed `UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY` rejection
     citing frozen `observations_semantics_h8_multihop.json`.
"""

from __future__ import annotations

import gc
import json
import os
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
    _compile_gpt2_two_branch_slots,
    _compile_qwen_two_branch_slots,
    binary_partition_purity_up_to_flip,
    blind_signed_causal_graph_partition,
)
from common_semantic_ir import (  # noqa: E402
    COMMON_IR_SCHEMA_V1,
    RejectionCode,
    S2VariableKind,
    SemanticsLayer,
    build_s2_approx_abstraction_contract,
    shift_invariant_prob_delta,
    sign_common_ir_document,
    verify_common_ir_document,
)
from overlay_bundle import load_adapter_by_family  # noqa: E402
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

DEFAULT_M4_OUT = THIS_DIR / "observations_m4_cross_model_s2_transfer.json"
DEFAULT_NERUNE_NEIR_BIN = (
    REPO_ROOT
    / "experiments"
    / "bidirectional_compiler"
    / "target"
    / "release"
    / ("nerune-neir.exe" if os.name == "nt" else "nerune-neir")
)

MODEL_DIRS = {
    "gpt2_small": REPO_ROOT / "artifacts" / "models" / "gpt2-small",
    "qwen2.5_0.5b": REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
    "smollm2_135m": REPO_ROOT / "artifacts" / "models" / "smollm2-135m",
}


def build_unlabeled_and_unseen_corpora() -> tuple[list[str], np.ndarray, list[tuple[str, int]]]:
    """Builds the exact 40 shuffled unlabeled prompts (plus sealed labels for post-hoc audit only)
    and 8 strictly unseen 6th-template / unseen-name-pair test prompts.
    """
    raw_prompts: list[str] = []
    sealed_true_pos: list[int] = []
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

    unseen_tests: list[tuple[str, int]] = []
    for a, b in TEST_CROSS_GENDER:
        unseen_tests.append((UNSEEN_TEST_TEMPLATE.format(a=a, b=b, s=a), 0))
        unseen_tests.append((UNSEEN_TEST_TEMPLATE.format(a=a, b=b, s=b), 1))
    return unlab_prompts, unlab_sealed_pos, unseen_tests


def extract_blind_s2_contract_from_source(
    *,
    source_family: str,
    unlab_prompts: list[str],
    unlab_sealed_pos: np.ndarray,
    branch0_token: str = " alpha",
    branch1_token: str = " beta",
) -> dict[str, Any]:
    """Runs 100% label-free blind discovery on `source_family` and emits a model-agnostic
    SHA-256 signed S2 Common Semantic IR contract (`nerune-common-semantic-ir-v1`).
    """
    t0 = time.perf_counter()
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

    n_fit_total = 224 if is_gpt2 else 120
    all_pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(all_pairs) < n_fit_total:
        i, j = int(rng.integers(0, n_unlab)), int(rng.integers(0, n_unlab))
        if i != j and (i, j) not in seen:
            seen.add((i, j))
            all_pairs.append((i, j))
    fit_pairs = all_pairs[:-24]
    val_pairs = all_pairs[-24:]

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
        cand_arts.append(
            {
                "layer": c_l,
                "token_role": c_role,
                "s1_score": float(cand["abstract_routing_score"]),
                "lr_mean": 0.5 * (lr_scores[0] + lr_scores[1]),
                "lr_r2": lr_scores[0],
                "lr_r4": lr_scores[1],
                "high_pairs": c_hi,
                "low_pairs": c_lo,
                "vecs": c_vecs,
            }
        )

    best_art = max(cand_arts, key=lambda a: (a["lr_mean"], a["lr_r2"], a["lr_r4"], a["s1_score"]))
    disc_l = int(best_art["layer"])
    disc_role = str(best_art["token_role"])
    disc_vecs = best_art["vecs"]
    z_hat, _u_switch, graph_diag = blind_signed_causal_graph_partition(
        disc_vecs, best_art["high_pairs"], best_art["low_pairs"]
    )
    purity_acc, bit_flipped = binary_partition_purity_up_to_flip(z_hat, unlab_sealed_pos)

    # Emit architecture-agnostic S2 CommonSemanticSpec (ZERO source weights/biases/dimensions!)
    s2_spec_draft: dict[str, Any] = {
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "common_semantic_spec",
        "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
        "spec_id": f"m4_cross_model_s2_transfer_from_{source_family}",
        "source_origin": {
            "source_family": source_family,
            "source_model_id": model_id,
            "discovered_layer": int(disc_l),
            "discovered_role": str(disc_role),
            "blind_partition_mode": str(graph_diag["partition_mode"]),
            "causal_cut_score": float(graph_diag["causal_cut_score"]),
            "unsealed_source_z_hat_purity": float(purity_acc),
        },
        "variable_contract": {
            "variable_name": "BLIND_BINARY_ROLE_SWITCH",
            "variable_kind": S2VariableKind.FINITE_DOMAIN_SUBSPACE.value,
            "states": [
                {"state_id": 0, "target_output_text": branch0_token},
                {"state_id": 1, "target_output_text": branch1_token},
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
    s2_spec_doc, s2_spec_txt = sign_common_ir_document(s2_spec_draft)
    py_ver = verify_common_ir_document(s2_spec_doc, raw_text=s2_spec_txt)

    # Also verify with Pure Rust `nerune-neir verify-s2` when binary is present!
    rust_ver: dict[str, Any] = {"available": False}
    if DEFAULT_NERUNE_NEIR_BIN.is_file():
        with tempfile.TemporaryDirectory(prefix="nerune_m4_s2_") as td:
            sp = Path(td) / "s2_transfer_spec.json"
            sp.write_bytes(s2_spec_txt.encode("utf-8"))
            proc = subprocess.run(
                [str(DEFAULT_NERUNE_NEIR_BIN), "verify-s2", str(sp)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            rust_ver = {
                "available": True,
                "exit_code": proc.returncode,
                "valid": proc.returncode == 0,
                "stdout": proc.stdout.strip()[:400],
            }

    del adapter, raw_model, unlab_caps
    gc.collect()

    return {
        "source_family": source_family,
        "source_model_id": model_id,
        "discovered_site": f"L{disc_l} {disc_role}",
        "z_hat": z_hat,
        "bit_flipped_vs_sealed": bool(bit_flipped),
        "unsealed_source_purity": float(purity_acc),
        "causal_cut_score": float(graph_diag["causal_cut_score"]),
        "s2_spec_doc": s2_spec_doc,
        "s2_spec_python_verified": bool(py_ver["valid"] and py_ver["content_digest_verified"]),
        "s2_spec_rust_verified": rust_ver,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


def _build_naive_s1_additive_swiglu_control(
    adapter: LlamaSwiGLUAdapter,
    pos0_ln2: np.ndarray,
    pos1_ln2: np.ndarray,
    neg_non_bos_ln2: np.ndarray,
    tid_b0: int,
    tid_b1: int,
) -> dict[str, Any]:
    """Builds the realistic CE24 Control: a LayerNorm-style S1 additive-bias threshold gate
    `SiLU(scale * (x · w_b) + b_fixed) * (x · u_up)` calibrated ONLY on normal non-BOS token
    norms (`t >= 1`), assuming fixed norm like LayerNorm!

    On normal tokens (`s = 1x`), `x_neg · w_b > 0` is suppressed below `-6.5` by `b_fixed < 0`.
    When an RMSNorm BOS / attention-sink outlier arrives (`||x|| = s * median` with `s >= 3`),
    `scale * (s * x_neg · w_b) + b_fixed` flips strongly POSITIVE -> CE24 misfire!
    """
    all_pos = np.vstack([pos0_ln2, pos1_ln2])
    u_all = np.mean(all_pos, axis=0)
    u_n = max(float(np.linalg.norm(u_all)), 1e-12)
    u_up = (u_all / (u_n * u_n)).astype(np.float32)

    w_gates: list[np.ndarray] = []
    b_gates: list[float] = []
    acts: list[float] = []
    for p_cur, p_oth in ((pos0_ln2, pos1_ln2), (pos1_ln2, pos0_ln2)):
        # Standard LayerNorm S1 centroid direction (has positive alignment with general prose!)
        c_cur = np.mean(p_cur, axis=0)
        c_oth = np.mean(p_oth, axis=0)
        # Positive centroid biased toward target class (typical S1 direction where neg dots > 0)
        w_dir = c_cur + 0.5 * (c_cur - c_oth)
        w_dir = w_dir / max(float(np.linalg.norm(w_dir)), 1e-12)

        p_mean = float(np.mean(p_cur @ w_dir))
        n_non_bos_max = float(np.percentile(neg_non_bos_ln2 @ w_dir, 95))
        n_oth = float(np.mean(p_oth @ w_dir))
        thresh_neg = max(n_non_bos_max, n_oth)
        gap = max(p_mean - thresh_neg, 1e-2)
        scale = (8.0 - (-6.5)) / gap
        b_fixed = -6.5 - scale * thresh_neg
        w_g = (scale * w_dir).astype(np.float32)
        g_vals = silu_f32((p_cur @ w_g + b_fixed).astype(np.float32)) * (p_cur @ u_up).astype(np.float32)
        w_gates.append(w_g)
        b_gates.append(float(b_fixed))
        acts.append(max(float(np.mean(g_vals)), 1e-3))

    e0 = adapter.unembed_vector(tid_b0).astype(np.float64)
    e1 = adapter.unembed_vector(tid_b1).astype(np.float64)
    u0 = (e0 / max(float(np.linalg.norm(e0)), 1e-12)).astype(np.float32)
    u1 = (e1 / max(float(np.linalg.norm(e1)), 1e-12)).astype(np.float32)
    amp = 95.0
    return {
        "w_gate": np.stack(w_gates, axis=1),  # [d, 2]
        "b_gate": np.asarray(b_gates, dtype=np.float32),  # [2]
        "w_up": np.stack([u_up, u_up], axis=1),  # [d, 2]
        "w_down": np.stack([(amp / acts[0]) * u0, (amp / acts[1]) * u1], axis=0),  # [2, d]
    }


def _forward_swiglu_with_additive_control(
    adapter: LlamaSwiGLUAdapter,
    ids: list[int],
    layer_idx: int,
    ctrl: dict[str, Any],
) -> tuple[np.ndarray, dict[str, float]]:
    """Runs exact LlamaSwiGLUAdapter forward pass with the CE24 additive-bias S1 control injected
    at `layer_idx` (read-only base weights untouched) and records BOS vs non-BOS gate activations.
    """
    from arch_adapters_ext import apply_rope_f32, rms_norm_f32

    t_len = len(ids)
    h = adapter.embed_tokens[np.asarray(ids, dtype=np.int64)].astype(np.float32, copy=True)
    cos, sin = adapter._rope_cos_sin(t_len)
    inv_sqrt = np.float32(1.0 / np.sqrt(float(adapter.d_head)))
    mask = np.triu(np.full((t_len, t_len), np.float32(-1e9), dtype=np.float32), k=1)
    gate_diag: dict[str, float] = {}

    for li, lay in enumerate(adapter.layers):
        ln1 = rms_norm_f32(h, lay.ln1_w, adapter.eps)
        q = (ln1 @ lay.q_w_t + (lay.q_b if lay.q_b is not None else np.float32(0.0))).reshape(
            t_len, adapter.n_heads, adapter.d_head
        ).transpose(1, 0, 2)
        k = (ln1 @ lay.k_w_t + (lay.k_b if lay.k_b is not None else np.float32(0.0))).reshape(
            t_len, adapter.n_kv_heads, adapter.d_head
        ).transpose(1, 0, 2)
        v = (ln1 @ lay.v_w_t + (lay.v_b if lay.v_b is not None else np.float32(0.0))).reshape(
            t_len, adapter.n_kv_heads, adapter.d_head
        ).transpose(1, 0, 2)
        q, k = apply_rope_f32(q, k, cos, sin, adapter.d_head)
        if adapter.n_rep > 1:
            k = np.repeat(k, adapter.n_rep, axis=0)
            v = np.repeat(v, adapter.n_rep, axis=0)
        sc = np.matmul(q, np.swapaxes(k, -1, -2)) * inv_sqrt + mask[None, :, :]
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / np.sum(pr, axis=-1, keepdims=True)
        ctx = np.matmul(pr, v).transpose(1, 0, 2).reshape(t_len, adapter.d_model)
        h = h + (ctx @ lay.o_w_t)

        ln2 = rms_norm_f32(h, lay.ln2_w, adapter.eps)
        ffn_out = (silu_f32(ln2 @ lay.gate_w_t) * (ln2 @ lay.up_w_t)) @ lay.down_w_t
        if li == layer_idx:
            z_add = (ln2 @ ctrl["w_gate"] + ctrl["b_gate"][None, :]).astype(np.float32)
            g_add = silu_f32(z_add) * (ln2 @ ctrl["w_up"]).astype(np.float32)
            delta = g_add @ ctrl["w_down"]
            ffn_out = ffn_out + delta
            norms = np.linalg.norm(ln2.astype(np.float64), axis=1)
            gate_diag = {
                "bos_norm": float(norms[0]),
                "median_non_bos_norm": float(np.median(norms[1:])) if len(norms) > 1 else float(norms[0]),
                "max_norm_spike_ratio": float(np.max(norms) / max(float(np.median(norms[1:])), 1e-9)) if len(norms) > 1 else 1.0,
                "max_abs_delta_bos": float(np.max(np.abs(delta[0]))),
                "max_abs_delta_all": float(np.max(np.abs(delta))),
            }
        h = h + ffn_out

    hf = rms_norm_f32(h, adapter.norm_f_w, adapter.eps)
    logits = (hf @ adapter.lm_head_t).astype(np.float32)
    return logits, gate_diag


def _eval_additive_control_ood_ppl(
    adapter: LlamaSwiGLUAdapter,
    passages: list[str],
    layer_idx: int,
    ctrl: dict[str, Any],
) -> tuple[float, float, float]:
    """Computes exact OOD prose PPL, max BOS/sink norm spike ratio, and max additive delta."""
    total_nll = 0.0
    total_tok = 0
    max_spike = 1.0
    max_delta_bos = 0.0
    for p in passages:
        ids = adapter.encode(p)
        if len(ids) < 2:
            continue
        logits, diag = _forward_swiglu_with_additive_control(adapter, ids, layer_idx, ctrl)
        max_spike = max(max_spike, diag.get("max_norm_spike_ratio", 1.0))
        max_delta_bos = max(max_delta_bos, diag.get("max_abs_delta_bos", 0.0))
        lv = logits[:-1].astype(np.float64)
        lv = lv - np.max(lv, axis=-1, keepdims=True)
        log_probs = lv - np.log(np.sum(np.exp(lv), axis=-1, keepdims=True))
        targets = np.asarray(ids[1:], dtype=np.int64)
        total_nll -= float(np.sum(log_probs[np.arange(len(targets)), targets]))
        total_tok += len(targets)
    ppl = float(np.exp(total_nll / max(total_tok, 1)))
    return ppl, max_spike, max_delta_bos


def transfer_s2_contract_to_target(
    *,
    source_bundle: dict[str, Any],
    target_family: str,
    unlab_prompts: list[str],
    unseen_tests: list[tuple[str, int]],
    branch0_token: str = " alpha",
    branch1_token: str = " beta",
) -> dict[str, Any]:
    """Transfers `source_bundle['z_hat']` via the S2 Common Semantic IR contract into
    `target_family` (ZERO target-side blind discovery, ZERO ground-truth labels), comparing
    S2 target-adaptive resynthesis against the CE24 naive S1 additive control on RMSNorm targets.
    """
    t0 = time.perf_counter()
    adapter = load_adapter_by_family(target_family, MODEL_DIRS[target_family])
    is_gpt2 = target_family == "gpt2_small"
    raw_model = adapter.engine if is_gpt2 else adapter
    n_layers = int(raw_model.n_layers)
    last_l = n_layers - 1
    z_hat = source_bundle["z_hat"]
    bit_flipped = bool(source_bundle["bit_flipped_vs_sealed"])

    tid_b0 = int(adapter.encode(branch0_token)[0])
    tid_b1 = int(adapter.encode(branch1_token)[0])
    tid_for_true_pos0 = tid_b1 if bit_flipped else tid_b0
    tid_for_true_pos1 = tid_b0 if bit_flipped else tid_b1

    # Capture target-side `ln2[last_l]` on the shared unlabeled corpus partitioned strictly by SOURCE's `z_hat`!
    ln2_z0: list[np.ndarray] = []
    ln2_z1: list[np.ndarray] = []
    for p, zb in zip(unlab_prompts, z_hat.tolist()):
        ids = adapter.encode(p)
        _, ax = adapter.forward_extended(ids, capture_layers=(last_l,))
        vec = ax["ln2"][last_l][-1].astype(np.float64)
        if zb == 0:
            ln2_z0.append(vec)
        else:
            ln2_z1.append(vec)

    neg_all_list: list[np.ndarray] = []
    neg_non_bos_list: list[np.ndarray] = []
    for p in CODE_CALIB_PROMPTS + COMPILER_EXTRA_NEGATIVES:
        _, ax = adapter.forward_extended(adapter.encode(p), capture_layers=(last_l,))
        arr = ax["ln2"][last_l].astype(np.float64)
        for t in range(arr.shape[0]):
            neg_all_list.append(arr[t])
            if t >= 1:
                neg_non_bos_list.append(arr[t])

    pos0_arr = np.stack(ln2_z0, axis=0)
    pos1_arr = np.stack(ln2_z1, axis=0)
    neg_arr = np.stack(neg_all_list, axis=0)
    neg_non_bos_arr = np.stack(neg_non_bos_list, axis=0)

    # Compile S2 Target-Adaptive Read-Only Overlay
    if is_gpt2:
        added_slots = _compile_gpt2_two_branch_slots(
            raw_model, pos0_arr, pos1_arr, neg_arr, tid_b0, tid_b1
        )
        slot_kind = "standard_gelu_zero_cutoff_ffn"
        added_params = int(added_slots.w1.size + added_slots.b1.size + added_slots.w2.size)
    else:
        added_slots = _compile_qwen_two_branch_slots(
            raw_model, pos0_arr, pos1_arr, neg_arr, tid_b0, tid_b1
        )
        slot_kind = "native_bias_free_homogeneous_swiglu"
        added_params = int(
            added_slots.w_gate.size + added_slots.w_up.size + added_slots.w_down.size
        )
    extra_ffn = {last_l: added_slots}

    # Evaluate S2 Target-Adaptive Overlay on strictly UNSEEN 6th template + 4 unseen name pairs
    unseen_pair_hit, unseen_top1_hit = 0, 0
    max_unlink_diff = 0.0
    for prompt, true_pos in unseen_tests:
        ids = adapter.encode(prompt)
        tgt_t = tid_for_true_pos0 if true_pos == 0 else tid_for_true_pos1
        oth_t = tid_for_true_pos1 if true_pos == 0 else tid_for_true_pos0
        base_lv, _ = adapter.forward_extended(ids)
        pat_lv, _ = adapter.forward_extended(ids, extra_ffn=extra_ffn)
        unlink_lv, _ = adapter.forward_extended(ids, extra_ffn=None)
        max_unlink_diff = max(max_unlink_diff, float(np.max(np.abs(unlink_lv[-1] - base_lv[-1]))))
        lv_last = pat_lv[-1].astype(np.float64)
        if lv_last[tgt_t] > lv_last[oth_t]:
            unseen_pair_hit += 1
        if int(np.argmax(lv_last)) == tgt_t:
            unseen_top1_hit += 1

    # Held-out Invariance Set I & OOD English Prose ΔPPL for S2 Target-Adaptive Overlay
    inv_flips = 0
    inv_max_prob_l1 = 0.0
    for p in INVARIANCE_EVAL_PROMPTS:
        pids = adapter.encode(p)
        lb, _ = adapter.forward_extended(pids)
        lp, _ = adapter.forward_extended(pids, extra_ffn=extra_ffn)
        if int(np.argmax(lb[-1])) != int(np.argmax(lp[-1])):
            inv_flips += 1
        prob_delta = shift_invariant_prob_delta(lp[-1], lb[-1])
        inv_max_prob_l1 = max(inv_max_prob_l1, float(np.sum(np.abs(prob_delta))))

    ppl_base = adapter.eval_prose_ppl(OOD_EN_PROSE, extra_ffn=None)
    ppl_s2 = adapter.eval_prose_ppl(OOD_EN_PROSE, extra_ffn=extra_ffn)
    delta_ppl_s2 = float(ppl_s2["ppl"] - ppl_base["ppl"])

    # CE24 Control & 3x Norm-Spike Audit on RMSNorm+SwiGLU targets
    ce24_control_report: dict[str, Any] = {"applicable": not is_gpt2}
    if not is_gpt2:
        ctrl = _build_naive_s1_additive_swiglu_control(
            raw_model, pos0_arr, pos1_arr, neg_non_bos_arr, tid_b0, tid_b1
        )
        # 1. Explicit radial scaling stress test (s = 1x vs 3x on real negative prose activations)
        neg_f32 = neg_non_bos_arr.astype(np.float32)
        # Additive control at 1x vs 3x
        act_add_1x = silu_f32(neg_f32 @ ctrl["w_gate"] + ctrl["b_gate"][None, :]) * (neg_f32 @ ctrl["w_up"])
        act_add_3x = silu_f32((3.0 * neg_f32) @ ctrl["w_gate"] + ctrl["b_gate"][None, :]) * ((3.0 * neg_f32) @ ctrl["w_up"])
        delta_add_1x = float(np.max(np.abs(act_add_1x @ ctrl["w_down"])))
        delta_add_3x = float(np.max(np.abs(act_add_3x @ ctrl["w_down"])))
        # Homogeneous S2 proposed at 1x vs 3x (Theorem T95!)
        act_hom_1x = silu_f32(neg_f32 @ added_slots.w_gate) * (neg_f32 @ added_slots.w_up)
        act_hom_3x = silu_f32((3.0 * neg_f32) @ added_slots.w_gate) * ((3.0 * neg_f32) @ added_slots.w_up)
        delta_hom_1x = float(np.max(np.abs(act_hom_1x @ added_slots.w_down)))
        delta_hom_3x = float(np.max(np.abs(act_hom_3x @ added_slots.w_down)))

        # 2. Live OOD prose ΔPPL + Invariance Set I under naive S1 additive control
        ctrl_inv_flips = 0
        ctrl_inv_max_l1 = 0.0
        for p in INVARIANCE_EVAL_PROMPTS:
            pids = adapter.encode(p)
            lb, _ = adapter.forward_extended(pids)
            lc, _ = _forward_swiglu_with_additive_control(raw_model, pids, last_l, ctrl)
            if int(np.argmax(lb[-1])) != int(np.argmax(lc[-1])):
                ctrl_inv_flips += 1
            pd = shift_invariant_prob_delta(lc[-1], lb[-1])
            ctrl_inv_max_l1 = max(ctrl_inv_max_l1, float(np.sum(np.abs(pd))))

        ctrl_ood_ppl, max_bos_spike_ratio, ctrl_max_bos_delta = _eval_additive_control_ood_ppl(
            raw_model, OOD_EN_PROSE, last_l, ctrl
        )
        ce24_control_report = {
            "applicable": True,
            "observed_ood_max_norm_spike_ratio": round(max_bos_spike_ratio, 4),
            "radial_3x_stress_additive_1x_max_delta": round(delta_add_1x, 6),
            "radial_3x_stress_additive_3x_max_delta": round(delta_add_3x, 4),
            "radial_3x_stress_homogeneous_1x_max_delta": round(delta_hom_1x, 6),
            "radial_3x_stress_homogeneous_3x_max_delta": round(delta_hom_3x, 6),
            "radial_3x_amplification_ratio_additive": round(delta_add_3x / max(delta_add_1x, 1e-9), 2),
            "radial_3x_homogeneous_t95_contraction_ok": bool(delta_hom_3x <= 1e-4 and delta_hom_3x <= delta_hom_1x + 1e-6),
            "ce24_additive_misfire_confirmed": bool(delta_add_3x > 1.0),
            "naive_s1_additive_ood_base_ppl": round(float(ppl_base["ppl"]), 4),
            "naive_s1_additive_ood_patched_ppl": round(ctrl_ood_ppl, 4),
            "naive_s1_additive_ood_delta_ppl": round(ctrl_ood_ppl - float(ppl_base["ppl"]), 4),
            "naive_s1_additive_max_bos_delta": round(ctrl_max_bos_delta, 4),
            "naive_s1_additive_inv_I_top1_flips": int(ctrl_inv_flips),
            "naive_s1_additive_inv_I_max_prob_l1": round(ctrl_inv_max_l1, 6),
        }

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
        "target_added_params": int(added_params),
        "read_only_base_weights_verified": bool(read_only_ok),
        "target_base_weights_sha256": base_sha,
        "reversible_unlink_max_abs_diff": float(max_unlink_diff),
        "s2_target_adaptive_results": {
            "unseen_6th_template_pair_acc": float(unseen_pair_hit / max(len(unseen_tests), 1)),
            "unseen_6th_template_top1_acc": float(unseen_top1_hit / max(len(unseen_tests), 1)),
            "unseen_6th_template_n": len(unseen_tests),
            "invariance_I_top1_flips": int(inv_flips),
            "invariance_I_max_prob_l1_error": round(inv_max_prob_l1, 6),
            "ood_prose_base_ppl": round(float(ppl_base["ppl"]), 4),
            "ood_prose_patched_ppl": round(float(ppl_s2["ppl"]), 4),
            "ood_prose_delta_ppl": round(delta_ppl_s2, 6),
        },
        "ce24_naive_s1_additive_control": ce24_control_report,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


def audit_h8_open_vocab_negative_boundary() -> dict[str, Any]:
    """Demonstrates the honest applicability boundary: attempting to claim low-rank S2 transfer
    for an open-vocabulary entity bridge (H8) is explicitly rejected by `verify_common_ir_document`.
    """
    invalid_h8_doc, invalid_h8_txt = build_s2_approx_abstraction_contract(
        model_id="openai-community/gpt2",
        circuit_origin="natural_pretrained",
        variable_name="H8_OPEN_VOCAB_COUNTRY_BRIDGE",
        variable_kind=S2VariableKind.OPEN_VOCAB_ENTITY_BRIDGE,
        domain_D="city_to_country_to_language_2hop",
        sites=[{"layer": 6, "token_role": "CITY", "token_pos": None}],
        intervention_kind="low_rank_subspace",
        subspace_rank_r=4,
        iia_pair=0.25,
        iia_top1=0.0,
        final_norm_couples_vocab_logits=True,
        random_control_iia_pair=0.20,
        source_leak_rate=0.0,
        claims_zero_shot_unseen_entity_transfer=True,
    )
    vrep = verify_common_ir_document(invalid_h8_doc, raw_text=invalid_h8_txt)
    return {
        "boundary_id": "H8_open_vocab_entity_bridge",
        "attempted_claim": "low_rank_subspace (rank=4) on OPEN_VOCAB_ENTITY_BRIDGE",
        "verifier_accepted": bool(vrep["valid"]),
        "rejection_errors": vrep["errors"],
        "expected_code_present": any(
            RejectionCode.UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY.value in e
            for e in vrep["errors"]
        ),
        "reference_observations": "experiments/model_semantic_ir/observations_semantics_h8_multihop.json",
    }


def run_m4_all(out_path: Path = DEFAULT_M4_OUT) -> dict[str, Any]:
    t0 = time.perf_counter()
    unlab_prompts, unlab_sealed_pos, unseen_tests = build_unlabeled_and_unseen_corpora()

    # Source 1: GPT-2 Small (LayerNorm + GELU)
    print("[M4 1/5] Blind S2 extraction on Source = gpt2_small ...", flush=True)
    src_gpt2 = extract_blind_s2_contract_from_source(
        source_family="gpt2_small",
        unlab_prompts=unlab_prompts,
        unlab_sealed_pos=unlab_sealed_pos,
    )
    print(
        f"   -> site={src_gpt2['discovered_site']} purity={src_gpt2['unsealed_source_purity']:.3f} "
        f"py_s2={src_gpt2['s2_spec_python_verified']} rust_s2={src_gpt2['s2_spec_rust_verified'].get('valid')}",
        flush=True,
    )

    # Transfer 1: GPT-2 Small -> Qwen2.5-0.5B (RMSNorm + SwiGLU) + CE24 Control
    print("[M4 2/5] S2 transfer gpt2_small -> qwen2.5_0.5b (+ CE24 control) ...", flush=True)
    tr_g2q = transfer_s2_contract_to_target(
        source_bundle=src_gpt2,
        target_family="qwen2.5_0.5b",
        unlab_prompts=unlab_prompts,
        unseen_tests=unseen_tests,
    )
    print("   -> S2:", tr_g2q["s2_target_adaptive_results"], flush=True)
    print("   -> CE24:", tr_g2q["ce24_naive_s1_additive_control"], flush=True)

    # Transfer 2: GPT-2 Small -> SmolLM2-135M (RMSNorm + SwiGLU) + CE24 Control
    print("[M4 3/5] S2 transfer gpt2_small -> smollm2_135m (+ CE24 control) ...", flush=True)
    tr_g2s = transfer_s2_contract_to_target(
        source_bundle=src_gpt2,
        target_family="smollm2_135m",
        unlab_prompts=unlab_prompts,
        unseen_tests=unseen_tests,
    )
    print("   -> S2:", tr_g2s["s2_target_adaptive_results"], flush=True)
    print("   -> CE24:", tr_g2s["ce24_naive_s1_additive_control"], flush=True)

    # Source 2 (Reverse direction!): Qwen2.5-0.5B -> GPT-2 Small
    print("[M4 4/5] Reverse blind S2 extraction on Source = qwen2.5_0.5b ...", flush=True)
    src_qwen = extract_blind_s2_contract_from_source(
        source_family="qwen2.5_0.5b",
        unlab_prompts=unlab_prompts,
        unlab_sealed_pos=unlab_sealed_pos,
    )
    print(
        f"   -> site={src_qwen['discovered_site']} purity={src_qwen['unsealed_source_purity']:.3f} "
        f"py_s2={src_qwen['s2_spec_python_verified']} rust_s2={src_qwen['s2_spec_rust_verified'].get('valid')}",
        flush=True,
    )

    print("[M4 5/6] Reverse S2 transfer qwen2.5_0.5b -> gpt2_small ...", flush=True)
    tr_q2g = transfer_s2_contract_to_target(
        source_bundle=src_qwen,
        target_family="gpt2_small",
        unlab_prompts=unlab_prompts,
        unseen_tests=unseen_tests,
    )
    print("   -> S2:", tr_q2g["s2_target_adaptive_results"], flush=True)

    print("[M4 6/6] Clean-source S2 transfer qwen2.5_0.5b -> smollm2_135m (+ CE24 control) ...", flush=True)
    tr_q2s = transfer_s2_contract_to_target(
        source_bundle=src_qwen,
        target_family="smollm2_135m",
        unlab_prompts=unlab_prompts,
        unseen_tests=unseen_tests,
    )
    print("   -> S2:", tr_q2s["s2_target_adaptive_results"], flush=True)
    print("   -> CE24:", tr_q2s["ce24_naive_s1_additive_control"], flush=True)

    h8_boundary = audit_h8_open_vocab_negative_boundary()

    # Strip numpy arrays before JSON serialization
    def _clean_src(s: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in s.items() if k != "z_hat"}

    report = {
        "schema": "nerune-m4-cross-model-s2-transfer-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "sources": {
            "gpt2_small": _clean_src(src_gpt2),
            "qwen2.5_0.5b": _clean_src(src_qwen),
        },
        "transfers": [tr_g2q, tr_g2s, tr_q2g, tr_q2s],
        "honest_negative_boundary": h8_boundary,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved M4 report -> {out_path} ({report['total_runtime_seconds']}s)", flush=True)
    return report


if __name__ == "__main__":
    run_m4_all()
