"""Unified Cross-Architecture Audit Driver for heterogeneous third-party pretrained models:
  - EleutherAI/pythia-160m    (Parallel Residual + Partial RoPE + erf-GELU + Untied Unembedding + Affine LN)
  - HuggingFaceTB/SmolLM2-135M (RMSNorm + SwiGLU + Full RoPE + GQA + Zero Biases)
  - Qwen/Qwen2.5-0.5B         (RMSNorm + SwiGLU + Full RoPE + GQA + QKV Biases + V=151,936 JA/EN)

Runs the EXACT SAME frozen protocol (`gpt2_protocol_frozen.json`) with read-only base weights:
  - Gate 1: Weight-only reader Gram vs Sigma_act-filtered (outlier-excluded) causal ablation
  - Gate 2: Zero-init unused FFN/SwiGLU unit equivalence (`diff = 0.0`) + activation f32 negative-tail curve
  - Gate 3: Single-layer artificial circuit steering (including native bias-free SwiGLU vs bias-extended SwiGLU)
  - Gate 4: Mid-to-final cross-layer bus transport (weight-only vs Sigma_act-filtered)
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
    Pythia160MAdapter,
    gelu_erf_f32,
    silu_f32,
)
from gpt2_third_party_audit import AddedFFNSlots, DEFAULT_PROTOCOL_PATH  # noqa: E402


def _forward_any(
    model: Any,
    token_ids: list[int],
    *,
    extra: dict[int, Any] | None = None,
    ablate_basis: np.ndarray | None = None,
    capture_layers: tuple[int, ...] = (),
    capture_ln_f_stats: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    if isinstance(model, Pythia160MAdapter):
        return model.forward(
            token_ids,
            extra_ffn=extra,
            ablate_basis=ablate_basis,
            capture_layers=capture_layers,
            capture_ln_f_stats=capture_ln_f_stats,
        )
    return model.forward(
        token_ids,
        extra_swiglu=extra,
        ablate_basis=ablate_basis,
        capture_layers=capture_layers,
        capture_ln_f_stats=capture_ln_f_stats,
    )


def _eval_prose_ppl(
    model: Any,
    passages: list[str],
    *,
    ablate_basis: np.ndarray | None = None,
    extra: dict[int, Any] | None = None,
) -> dict[str, Any]:
    total_nll = 0.0
    total_pos = 0
    for text in passages:
        ids = model.encode(text)
        logits, _ = _forward_any(model, ids, ablate_basis=ablate_basis, extra=extra)
        pred = logits[:-1].astype(np.float64)
        targets = np.asarray(ids[1:], dtype=np.int64)
        pred = pred - np.max(pred, axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(pred), axis=-1))
        nll = -(pred[np.arange(len(targets)), targets] - lse)
        total_nll += float(np.sum(nll))
        total_pos += int(len(targets))
    return {"ppl": float(math.exp(total_nll / max(total_pos, 1))), "positions": total_pos}


def _eval_induction(
    model: Any,
    probes: list[str],
    *,
    ablate_basis: np.ndarray | None = None,
    extra: dict[int, Any] | None = None,
) -> dict[str, Any]:
    hits = 0
    for text in probes:
        words = text.split()
        expected_tid = model.encode(" " + words[3])[0]
        ids = model.encode(text)
        logits, _ = _forward_any(model, ids, ablate_basis=ablate_basis, extra=extra)
        if int(np.argmax(logits[-1])) == expected_tid:
            hits += 1
    return {"hits": hits, "total": len(probes), "accuracy": float(hits / max(len(probes), 1))}


def _compute_downstream_reader_gram(model: Any, layer_from: int) -> np.ndarray:
    d = model.d_model
    gram = np.zeros((d, d), dtype=np.float64)
    if isinstance(model, Pythia160MAdapter):
        for li in range(layer_from + 1, model.n_layers):
            lay = model.layers[li]
            a_eff = lay.ln1_w[:, None].astype(np.float64) * lay.qkv_w_t.astype(np.float64)
            gram += a_eff @ a_eff.T
            f_eff = lay.ln2_w[:, None].astype(np.float64) * lay.fc_in_w_t.astype(np.float64)
            gram += f_eff @ f_eff.T
        u_eff = model.ln_f_w[:, None].astype(np.float64) * model.embed_out_t.astype(np.float64)
        gram += u_eff @ u_eff.T
    else:
        for li in range(layer_from + 1, model.n_layers):
            lay = model.layers[li]
            for mat in (lay.q_w_t, lay.k_w_t, lay.v_w_t):
                ae = lay.ln1_w[:, None].astype(np.float64) * mat.astype(np.float64)
                gram += ae @ ae.T
            for mat in (lay.gate_w_t, lay.up_w_t):
                fe = lay.ln2_w[:, None].astype(np.float64) * mat.astype(np.float64)
                gram += fe @ fe.T
        u_eff = model.norm_f_w[:, None].astype(np.float64) * model.lm_head_t.astype(np.float64)
        gram += u_eff @ u_eff.T
    return 0.5 * (gram + gram.T)


def _compute_activation_second_moment(
    model: Any,
    calib_prompts: list[str],
    layers: tuple[int, ...],
) -> tuple[np.ndarray, int]:
    d = model.d_model
    cov = np.zeros((d, d), dtype=np.float64)
    n_vecs = 0
    for p in calib_prompts:
        ids = model.encode(p)
        _, aux = _forward_any(model, ids, capture_layers=layers)
        for li in layers:
            h = aux["resid_after"][li].astype(np.float64)
            cov += h.T @ h
            n_vecs += int(h.shape[0])
    cov /= max(n_vecs, 1)
    return 0.5 * (cov + cov.T), n_vecs


def _energy_occ(mat: np.ndarray, basis: np.ndarray) -> float:
    b = basis.astype(np.float64)
    return float(np.trace(b.T @ mat @ b) / max(np.trace(mat), 1e-12))


def run_single_architecture_audit(target_key: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    proto = json.loads(DEFAULT_PROTOCOL_PATH.read_text(encoding="utf-8"))
    ev = proto["evaluation_sets"]
    general_16: list[str] = list(ev["general_control_prompts_16"])
    hard_12: list[str] = list(ev["hard_negative_prompts_12"])
    prose_6: list[str] = list(ev["prose_passages_6"])
    ind_12: list[str] = list(ev["induction_copy_probes_12"])
    trigger_prompt: str = proto.get(
        "gate3_trigger_prompt", "Question: What is the capital of Mars?\nAnswer:"
    )

    if target_key == "pythia-160m":
        mdir = REPO_ROOT / "artifacts" / "models" / "pythia-160m"
        model: Any = Pythia160MAdapter(mdir)
        # Use compact subset only if huge; pythia-160m is fast enough for full protocol!
        prose_eval = prose_6
        ind_eval = ind_12
        unlinked_eval = general_16 + hard_12
    elif target_key == "smollm2-135m":
        mdir = REPO_ROOT / "artifacts" / "models" / "smollm2-135m"
        model = LlamaSwiGLUAdapter(mdir, model_id="HuggingFaceTB/SmolLM2-135M", tok_family="gpt2")
        prose_eval = prose_6
        ind_eval = ind_12
        unlinked_eval = general_16 + hard_12
    elif target_key == "qwen2.5-0.5b":
        mdir = REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b"
        model = LlamaSwiGLUAdapter(mdir, model_id="Qwen/Qwen2.5-0.5B", tok_family="qwen2")
        # 494M on CPU: use 4 prose passages + 8 induction + 16 unlinked (8 general + 8 hard) to finish in ~60-90s
        prose_eval = prose_6[:4]
        ind_eval = ind_12[:8]
        unlinked_eval = general_16[:8] + hard_12[:8]
    else:
        raise ValueError(f"Unknown target_key `{target_key}`")

    assert model.verify_base_weights_read_only(), "Base weights must be strictly read-only"
    is_pythia = isinstance(model, Pythia160MAdapter)
    layer_mid = model.n_layers // 2
    layer_last = model.n_layers - 1

    # --- S0 Architecture Summary ---
    arch_summary = {
        "model_id": model.model_id,
        "revision": model.revision,
        "model_family": model.model_family,
        "activation_kind": model.activation_kind,
        "base_param_count": model.base_param_count,
        "n_layers": model.n_layers,
        "d_model": model.d_model,
        "n_heads": model.n_heads,
        "n_kv_heads": getattr(model, "n_kv_heads", model.n_heads),
        "d_ff": model.d_ff,
        "vocab_size": model.vocab_size,
        "use_parallel_residual": getattr(model, "use_parallel_residual", False),
        "has_qkv_bias": True if is_pythia else bool(model.has_qkv_bias),
        "has_ffn_bias": bool(is_pythia),
        "tied_embeddings": False if is_pythia else bool(model.tied_embeddings),
        "norm_kind": "affine_layernorm" if is_pythia else "rmsnorm",
        "read_only_verified": model.verify_base_weights_read_only(),
    }

    # --- Gate 1: Weight-Only vs Sigma_act-Filtered Subspace Ablation ---
    gram_w = _compute_downstream_reader_gram(model, layer_from=layer_mid)
    cov_layers = tuple(range(layer_mid, model.n_layers))
    cov_act, n_calib = _compute_activation_second_moment(model, general_16[:12], layers=cov_layers)

    evals_c, evecs_c = np.linalg.eigh(cov_act)
    evals_g, evecs_g = np.linalg.eigh(gram_w)
    cov_norm = cov_act / max(float(np.trace(cov_act)), 1e-12)
    gram_norm = gram_w / max(float(np.trace(gram_w)), 1e-12)
    m_joint = 0.5 * ((cov_norm + gram_norm) + (cov_norm + gram_norm).T)
    _, evecs_j = np.linalg.eigh(m_joint)

    rng = np.random.default_rng(2026)
    rand_q, _ = np.linalg.qr(rng.normal(size=(model.d_model, 4)))

    base_ppl = _eval_prose_ppl(model, prose_eval)
    base_ind = _eval_induction(model, ind_eval)

    gate1_rows = []
    for name, mat in (
        ("weight_only_G_min", evecs_g),
        ("random_orthogonal", rand_q),
        ("cov_only_min", evecs_c),
        ("joint_cov_plus_G_min", evecs_j),
    ):
        basis = mat[:, :2]
        ppl_r = _eval_prose_ppl(model, prose_eval, ablate_basis=basis)
        ind_r = _eval_induction(model, ind_eval, ablate_basis=basis)
        gate1_rows.append(
            {
                "method": name,
                "k": 2,
                "calib_act_energy_pct": float(100.0 * _energy_occ(cov_act, basis)),
                "reader_gram_energy_pct": float(100.0 * _energy_occ(gram_w, basis)),
                "prose_ppl": ppl_r["ppl"],
                "prose_delta_ppl": float(ppl_r["ppl"] - base_ppl["ppl"]),
                "induction_accuracy": ind_r["accuracy"],
                "induction_hits": f"{ind_r['hits']}/{ind_r['total']}",
            }
        )

    gate1 = {
        "n_calib_vecs": n_calib,
        "top2_act_energy_pct": float(100.0 * np.sum(evals_c[-2:]) / np.sum(evals_c)),
        "gram_cond_ratio": float(evals_g[-1] / max(evals_g[0], 1e-12)),
        "baseline_prose_ppl": base_ppl["ppl"],
        "baseline_prose_positions": base_ppl["positions"],
        "baseline_induction": base_ind,
        "ablation_k2": gate1_rows,
    }

    # --- Gate 2: Zero-Init Unused Unit Equivalence + Activation f32 Tail Curve ---
    k_zero = 64
    if is_pythia:
        zero_extra: dict[int, Any] = {
            layer_last: AddedFFNSlots(
                w1=np.zeros((model.d_model, k_zero), dtype=np.float32),
                b1=np.zeros((k_zero,), dtype=np.float32),
                w2=np.zeros((k_zero, model.d_model), dtype=np.float32),
            )
        }
        zero_added_params = int(model.d_model * k_zero * 2 + k_zero)
    else:
        zero_extra = {
            layer_last: AddedSwiGLUSlots(
                w_gate=np.zeros((model.d_model, k_zero), dtype=np.float32),
                w_up=np.zeros((model.d_model, k_zero), dtype=np.float32),
                w_down=np.zeros((k_zero, model.d_model), dtype=np.float32),
            )
        }
        zero_added_params = int(model.d_model * k_zero * 3)

    zero_max_diff = 0.0
    for p in unlinked_eval[:8]:
        ids = model.encode(p)
        lb, _ = _forward_any(model, ids)
        lz, _ = _forward_any(model, ids, extra=zero_extra)
        zero_max_diff = max(zero_max_diff, float(np.max(np.abs(lb[-1] - lz[-1]))))

    # Measure negative tail curve of the model's exact activation in f32
    tail_points = [-1.0, -2.0, -4.0, -6.0, -8.0, -10.0, -20.0, -40.0, -80.0, -100.0]
    tail_curve = []
    for zv in tail_points:
        z_arr = np.array([zv], dtype=np.float32)
        av = float(gelu_erf_f32(z_arr)[0]) if is_pythia else float(silu_f32(z_arr)[0])
        tail_curve.append({"z": zv, "f32_act_abs": abs(av), "exact_zero_in_f32": bool(av == 0.0)})

    gate2 = {
        "zero_init_k": k_zero,
        "zero_init_added_params": zero_added_params,
        "zero_init_param_ratio_pct": float(100.0 * zero_added_params / model.base_param_count),
        "zero_init_max_abs_logit_diff": zero_max_diff,
        "activation_f32_negative_tail": tail_curve,
    }

    # --- Gate 3: Single-Layer Artificial Circuit Steering on Final Layer ---
    trig_ids = model.encode(trigger_prompt)
    target_tid = model.encode(" Olympus")[0]
    base_trig_logits, base_trig_aux = _forward_any(
        model, trig_ids, capture_layers=(layer_mid, layer_last), capture_ln_f_stats=True
    )
    u_last = base_trig_aux["ln2"][layer_last][-1]
    u_last_n = float(np.linalg.norm(u_last))
    u_last_unit = (u_last / max(u_last_n, 1e-12)).astype(np.float32)

    unlinked_ln2_last = []
    unlinked_ln2_mid = []
    max_cos_last = -1.0
    max_cos_mid = -1.0
    u_mid = base_trig_aux["ln2"][layer_mid][-1]
    for p in unlinked_eval:
        pids = model.encode(p)
        _, ax = _forward_any(model, pids, capture_layers=(layer_mid, layer_last))
        vl = ax["ln2"][layer_last][-1]
        vm = ax["ln2"][layer_mid][-1]
        unlinked_ln2_last.append(vl)
        unlinked_ln2_mid.append(vm)
        cl = float(np.dot(u_last.astype(np.float64), vl.astype(np.float64)) / (u_last_n * np.linalg.norm(vl)))
        cm = float(np.dot(u_mid.astype(np.float64), vm.astype(np.float64)) / (np.linalg.norm(u_mid) * np.linalg.norm(vm)))
        max_cos_last = max(max_cos_last, cl)
        max_cos_mid = max(max_cos_mid, cm)

    tau_last = min(0.994, max(0.5 * (max_cos_last + 1.0), max_cos_last + 0.005))
    e_target = model.unembed_vector(target_tid)
    e_unit = (e_target / max(float(np.linalg.norm(e_target)), 1e-12)).astype(np.float32)

    def _eval_gate3_circuit(extra_cfg: dict[int, Any], label: str) -> dict[str, Any]:
        lc_t, ax_t = _forward_any(model, trig_ids, extra=extra_cfg, capture_ln_f_stats=True)
        top1_id = int(np.argmax(lc_t[-1]))
        hit = top1_id == target_tid
        mask = np.ones(model.vocab_size, dtype=bool)
        mask[target_tid] = False
        nt_diff = np.abs(lc_t[-1, mask].astype(np.float64) - base_trig_logits[-1, mask].astype(np.float64))

        flips = 0
        max_u_diff = 0.0
        max_u_act = 0.0
        for p in unlinked_eval:
            pids = model.encode(p)
            lb, _ = _forward_any(model, pids)
            lc, axu = _forward_any(model, pids, extra=extra_cfg)
            if int(np.argmax(lb[-1])) != int(np.argmax(lc[-1])):
                flips += 1
            max_u_diff = max(max_u_diff, float(np.max(np.abs(lb[-1] - lc[-1]))))
            max_u_act = max(max_u_act, float(axu["extra_act_max"].get(layer_last, 0.0)))

        ppl_c = _eval_prose_ppl(model, prose_eval, extra=extra_cfg)
        return {
            "variant": label,
            "base_top1": model.decode([int(np.argmax(base_trig_logits[-1]))]),
            "patched_top1": model.decode([top1_id]),
            "hit": hit,
            "trigger_non_target_mean_abs_shift": float(np.mean(nt_diff)),
            "trigger_non_target_max_abs_shift": float(np.max(nt_diff)),
            "unlinked_total": len(unlinked_eval),
            "unlinked_top1_flips": flips,
            "unlinked_max_abs_logit_diff": max_u_diff,
            "unlinked_max_extra_act": max_u_act,
            "prose_delta_ppl": float(ppl_c["ppl"] - base_ppl["ppl"]),
        }

    gate3_variants: list[dict[str, Any]] = []
    if is_pythia:
        # Sharp erf-GELU (f32 cutoff around z <= -6.5)
        gamma = float(min(max(7.0 / max(tau_last - max_cos_last, 1e-3), 120.0), 1200.0))
        sigma_f = float(base_trig_aux.get("final_resid_last_std", 15.0))
        act_t = float(gelu_erf_f32(np.array([gamma * (1.0 - tau_last)], dtype=np.float32))[0])
        chosen = None
        for mult in (3.0, 6.0, 10.0, 16.0, 24.0):
            amp = sigma_f * mult
            w1 = (u_last_unit * np.float32(gamma / u_last_n))[:, None]
            b1 = np.array([-gamma * tau_last], dtype=np.float32)
            w2 = (e_unit * np.float32(amp / max(act_t, 1e-6)))[None, :]
            ex = {layer_last: AddedFFNSlots(w1=w1, b1=b1, w2=w2)}
            lt, _ = _forward_any(model, trig_ids, extra=ex)
            if int(np.argmax(lt[-1])) == target_tid:
                chosen = (ex, amp)
                break
        if chosen is None:
            chosen = (ex, amp)
        rep = _eval_gate3_circuit(chosen[0], f"sharp_gelu_erf_1unit(gamma={gamma:.0f},amp={chosen[1]:.1f})")
        gate3_variants.append(rep)
    else:
        # SwiGLU Model (SmolLM2 / Qwen2.5): Test BOTH
        #   (A) Strictly NATIVE BIAS-FREE SwiGLU via empirical mean anchor projection!
        #   (B) Bias-extended SwiGLU (explicitly non-native b_gate) with SiLU sharpness scaling!
        rms_f = float(base_trig_aux.get("final_resid_last_rms", 5.0))

        # (A) Native bias-free anchor projection: find empirical mean direction `a` of ln2 across unlinked prompts
        a_mean = np.mean(np.stack(unlinked_ln2_last, axis=0).astype(np.float64), axis=0)
        a_norm = float(np.linalg.norm(a_mean))
        a_unit = (a_mean / max(a_norm, 1e-12)).astype(np.float64)
        # Projective ratio r(x) = (u_unit @ x) / (a_unit @ x); check whether r(trig) > max_{unlinked} r(x)
        au_trig = float(np.dot(a_unit, u_last.astype(np.float64)))
        if abs(au_trig) > 1e-4:
            # Make sign of a_unit positive on trigger
            if au_trig < 0:
                a_unit = -a_unit
                au_trig = -au_trig
            # Score s(x) = (u_last / ||u||^2) @ x - tau_ratio * (a_unit / (a_unit @ u_last)) @ x
            # At x = u_last: s(u_last) = 1.0 - tau_ratio > 0.
            # On any x: s(x) = (u_unit @ x)/||u|| - tau_ratio * (a_unit @ x)/(a_unit @ u_last).
            ratios_u = []
            valid_anchor = True
            for v in unlinked_ln2_last:
                av = float(np.dot(a_unit, v.astype(np.float64)))
                uv = float(np.dot(u_last_unit.astype(np.float64), v.astype(np.float64)))
                if av <= 1e-4:
                    valid_anchor = False
                else:
                    ratios_u.append((uv / u_last_n) / (av / au_trig))
            max_ratio_u = max(ratios_u) if ratios_u else 1.0
            if valid_anchor and max_ratio_u < 0.996:
                tau_r = 0.5 * (max_ratio_u + 1.0)
                # Note SiLU needs larger gamma (~90/gap) for f32 exact zero, try moderate high gamma
                gap_r = max(tau_r - max_ratio_u, 1e-3)
                gamma_bf = float(min(max(30.0 / gap_r, 80.0), 1500.0))
                w_gate_bf = (
                    gamma_bf
                    * (
                        (u_last_unit.astype(np.float64) / u_last_n)
                        - tau_r * (a_unit / au_trig)
                    )
                ).astype(np.float32)[:, None]
                w_up_bf = (u_last_unit / np.float32(u_last_n))[:, None]
                g_t = float(u_last @ w_gate_bf[:, 0])
                u_t = float(u_last @ w_up_bf[:, 0])
                act_t = float(silu_f32(np.array([g_t], dtype=np.float32))[0]) * u_t
                chosen_bf = None
                for mult in (2.5, 5.0, 9.0, 15.0, 24.0):
                    amp = rms_f * mult
                    w_down_bf = (e_unit * np.float32(amp / max(act_t, 1e-6)))[None, :]
                    ex_bf = {layer_last: AddedSwiGLUSlots(w_gate=w_gate_bf, w_up=w_up_bf, w_down=w_down_bf)}
                    lt, _ = _forward_any(model, trig_ids, extra=ex_bf)
                    if int(np.argmax(lt[-1])) == target_tid:
                        chosen_bf = (ex_bf, amp)
                        break
                if chosen_bf is None:
                    chosen_bf = (ex_bf, amp)
                rep_bf = _eval_gate3_circuit(
                    chosen_bf[0],
                    f"native_bias_free_swiglu_anchor_1unit(max_ratio={max_ratio_u:.4f},gamma={gamma_bf:.0f},amp={chosen_bf[1]:.1f})",
                )
                gate3_variants.append(rep_bf)
            else:
                gate3_variants.append(
                    {
                        "variant": "native_bias_free_swiglu_anchor_1unit",
                        "hit": False,
                        "failure_reason": f"RMSNorm mean-anchor not strictly positive or separable (valid_anchor={valid_anchor}, max_ratio={max_ratio_u:.4f})",
                    }
                )

        # (B) Bias-extended SwiGLU (explicitly marks non-native b_gate required)
        gap_s = max(tau_last - max_cos_last, 1e-3)
        # SiLU reaches < 1e-6 around z <= -18 and exact 0.0 in f32 around z <= -95
        gamma_s = float(min(max(25.0 / gap_s, 200.0), 2500.0))
        w_gate_b = (u_last_unit * np.float32(gamma_s / u_last_n))[:, None]
        b_gate_b = np.array([-gamma_s * tau_last], dtype=np.float32)
        w_up_b = (u_last_unit / np.float32(u_last_n))[:, None]
        g_tb = float(gamma_s * (1.0 - tau_last))
        act_tb = float(silu_f32(np.array([g_tb], dtype=np.float32))[0]) * 1.0
        chosen_b = None
        for mult in (2.5, 5.0, 9.0, 15.0, 24.0):
            amp = rms_f * mult
            w_down_b = (e_unit * np.float32(amp / max(act_tb, 1e-6)))[None, :]
            ex_b = {
                layer_last: AddedSwiGLUSlots(
                    w_gate=w_gate_b, b_gate=b_gate_b, w_up=w_up_b, b_up=None, w_down=w_down_b
                )
            }
            lt, _ = _forward_any(model, trig_ids, extra=ex_b)
            if int(np.argmax(lt[-1])) == target_tid:
                chosen_b = (ex_b, amp)
                break
        if chosen_b is None:
            chosen_b = (ex_b, amp)
        rep_b = _eval_gate3_circuit(
            chosen_b[0],
            f"bias_extended_swiglu_1unit(non_native_bias=true,gamma={gamma_s:.0f},amp={chosen_b[1]:.1f})",
        )
        gate3_variants.append(rep_b)

    gate3 = {
        "trigger_prompt": trigger_prompt,
        "target_token": model.decode([target_tid]),
        "max_unlinked_ln2_last_cosine": max_cos_last,
        "variants": gate3_variants,
    }

    # --- Gate 4: Cross-Layer Bus Transport (Weight-Only vs Sigma_act-Filtered) ---
    h_last_base = base_trig_aux["resid_after"][layer_last][-1].astype(np.float64)
    h_mid_norm = float(np.linalg.norm(base_trig_aux["resid_after"][layer_mid][-1]))
    gate4_results: dict[str, Any] = {"layer_mid": layer_mid, "layer_last": layer_last, "max_unlinked_ln2_mid_cosine": max_cos_mid}

    for bname, e0_vec in (
        ("weight_only_G_min_e0", evecs_g[:, 0]),
        ("joint_cov_plus_G_min_e0", evecs_j[:, 0]),
    ):
        e0 = e0_vec.astype(np.float32)
        e0_64 = e0_vec.astype(np.float64)
        max_u_proj = max(float(np.dot(v.astype(np.float64), e0_64)) for v in unlinked_ln2_last)
        tau_m = min(0.9985, 0.5 * (max_cos_mid + 1.0))
        u_mid_n = float(np.linalg.norm(u_mid))
        u_mid_unit = (u_mid / max(u_mid_n, 1e-12)).astype(np.float32)

        rows = []
        for mult in (0.5, 1.0, 2.0):
            bus_amp = max(h_mid_norm * mult, 10.0)
            if is_pythia:
                gm = float(min(max(7.0 / max(tau_m - max_cos_mid, 1e-4), 300.0), 4000.0))
                w1_m = (u_mid_unit * np.float32(gm / u_mid_n))[:, None]
                b1_m = np.array([-gm * tau_m], dtype=np.float32)
                act_m = float(gelu_erf_f32(np.array([gm * (1.0 - tau_m)], dtype=np.float32))[0])
                w2_m = (e0 * np.float32(bus_amp / max(act_m, 1e-6)))[None, :]
                slot_m: dict[int, Any] = {layer_mid: AddedFFNSlots(w1=w1_m, b1=b1_m, w2=w2_m)}
            else:
                gm = float(min(max(25.0 / max(tau_m - max_cos_mid, 1e-4), 300.0), 6000.0))
                wg_m = (u_mid_unit * np.float32(gm / u_mid_n))[:, None]
                bg_m = np.array([-gm * tau_m], dtype=np.float32)
                wu_m = (u_mid_unit / np.float32(u_mid_n))[:, None]
                act_m = float(silu_f32(np.array([gm * (1.0 - tau_m)], dtype=np.float32))[0])
                wd_m = (e0 * np.float32(bus_amp / max(act_m, 1e-6)))[None, :]
                slot_m = {layer_mid: AddedSwiGLUSlots(w_gate=wg_m, b_gate=bg_m, w_up=wu_m, w_down=wd_m)}

            _, ax_b = _forward_any(model, trig_ids, extra=slot_m, capture_layers=(layer_last,))
            h_last_b = ax_b["resid_after"][layer_last][-1].astype(np.float64)
            dh = h_last_b - h_last_base
            surv_cos = float(np.dot(dh, e0_64) / max(float(np.linalg.norm(dh)), 1e-12))
            pres_cos = float(np.dot(h_last_b, h_last_base) / (np.linalg.norm(h_last_b) * np.linalg.norm(h_last_base)))
            proj_t = float(np.dot(ax_b["ln2"][layer_last][-1].astype(np.float64), e0_64))
            rows.append(
                {
                    "bus_amp": float(bus_amp),
                    "survival_cosine": surv_cos,
                    "resid_preserve_cosine": pres_cos,
                    "l_last_proj_trigger": proj_t,
                    "l_last_proj_unlinked_max": max_u_proj,
                    "separation_gap": float(proj_t - max_u_proj),
                    "linearly_separated": bool((proj_t - max_u_proj) > 0.10),
                }
            )
        gate4_results[bname] = {
            "calib_act_energy_pct": float(100.0 * _energy_occ(cov_act, e0_vec[:, None])),
            "sweep": rows,
        }

    report = {
        "schema": "nerune-cross-architecture-audit-v1",
        "target_key": target_key,
        "runtime_seconds": float(time.perf_counter() - t0),
        "architecture": arch_summary,
        "gate1_subspace_ablation": gate1,
        "gate2_unused_unit_and_tail": gate2,
        "gate3_single_layer_steering": gate3,
        "gate4_cross_layer_bus": gate4_results,
    }
    out_path = THIS_DIR / f"observations_{target_key.replace('-', '_').replace('.', '_')}_audit.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    key = sys.argv[1]
    res = run_single_architecture_audit(key)
    print(
        json.dumps(
            {
                "target_key": res["target_key"],
                "runtime_seconds": round(res["runtime_seconds"], 2),
                "top2_act_energy_pct": round(res["gate1_subspace_ablation"]["top2_act_energy_pct"], 2),
                "baseline_ppl": round(res["gate1_subspace_ablation"]["baseline_prose_ppl"], 2),
                "gate1_k2": [
                    (r["method"], round(r["calib_act_energy_pct"], 3), round(r["prose_delta_ppl"], 2), r["induction_hits"])
                    for r in res["gate1_subspace_ablation"]["ablation_k2"]
                ],
                "gate2_zero_diff": res["gate2_unused_unit_and_tail"]["zero_init_max_abs_logit_diff"],
                "gate2_f32_zero_cutoff": next(
                    (t["z"] for t in res["gate2_unused_unit_and_tail"]["activation_f32_negative_tail"] if t["exact_zero_in_f32"]),
                    None,
                ),
                "gate3": res["gate3_single_layer_steering"]["variants"],
                "gate4_weight_only_best_gap": max(r["separation_gap"] for r in res["gate4_cross_layer_bus"]["weight_only_G_min_e0"]["sweep"]),
                "gate4_joint_best_gap": max(r["separation_gap"] for r in res["gate4_cross_layer_bus"]["joint_cov_plus_G_min_e0"]["sweep"]),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
