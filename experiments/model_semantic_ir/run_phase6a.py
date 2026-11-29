"""Phase 6a runner: produces frozen `observations_phase6a.json` covering:
  1. RQ6-1: GL(d_k) x GL(d_v) bilinear gauge invariance (well-conditioned vs ill-conditioned f64 drift)
  2. RQ6-1b: LayerNorm eps=0 scale invariance vs CE4 (eps>0 breaks scale invariance)
  3. RQ6-2: Globally-dead FFN lane (Cauchy-Schwarz ||LN2(h)||_2 <= sqrt(d)) pre-frozen (E, I, B)
            zero-leakage editing on BOTH ID and OOD!
  4. RQ6-3 (CE5): Attention coordinate-0 edit causes global cross-coordinate leakage downstream via LN2!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from phase6a_transformer_circuits import (
    apply_gl_gauge_transform,
    certify_ffn_dead_units_after_ln2,
    make_demo_transformer,
    patch_ffn_reserved_dead_lane,
    row_layer_norm,
)

ROOT = Path(__file__).resolve().parent


def run_phase6a() -> dict:
    block = make_demo_transformer(seed=2026, d_model=4, d_ff=8)
    rng = np.random.default_rng(20261129)
    xs_id = [rng.uniform(-1.0, 1.0, size=(3, 4)) for _ in range(200)]
    xs_ood = [rng.uniform(-5.0, 5.0, size=(3, 4)) for _ in range(200)]

    # 1. Well-conditioned GL(4) x GL(4) gauge invariance
    m_good = np.array([
        [1.5, 0.3, -0.2, 0.1],
        [0.0, 0.8, 0.4, -0.1],
        [0.2, -0.1, 1.2, 0.3],
        [-0.1, 0.2, 0.0, 0.9],
    ])
    n_good = np.array([
        [0.9, -0.2, 0.1, 0.3],
        [0.2, 1.4, 0.0, -0.2],
        [-0.1, 0.3, 1.1, 0.2],
        [0.0, -0.1, 0.2, 1.3],
    ])
    block_g = apply_gl_gauge_transform(block, m_good, n_good)
    c0 = block.extract_circuits()
    cg = block_g.extract_circuits()
    max_qk_diff = float(np.max(np.abs(c0["w_qk"] - cg["w_qk"])))
    max_ov_diff = float(np.max(np.abs(c0["w_ov"] - cg["w_ov"])))
    max_out_diff_good = max(float(np.max(np.abs(block.forward(x) - block_g.forward(x)))) for x in xs_id)

    # Audit 6a-1: non-diagonal ill-conditioned shear matrix (cond ~ 1e14) exposes real f64
    # catastrophic cancellation even though algebraic W_QK / W_OV are invariant over R (Lean T15/T16)!
    m_ill = np.eye(4)
    m_ill[0, 1] = 1.0e7
    n_ill = np.eye(4)
    n_ill[0, 1] = 1.0e7
    block_ill = apply_gl_gauge_transform(block, m_ill, n_ill)
    max_out_diff_ill = max(float(np.max(np.abs(block.forward(x) - block_ill.forward(x)))) for x in xs_id)

    # 2. CE4: LayerNorm eps > 0 breaks positive scale invariance
    x_ce4 = np.array([[1.0, -1.0, 0.0, 0.0]])
    ln_eps0_a = row_layer_norm(x_ce4, eps=0.0)
    ln_eps0_b = row_layer_norm(2.0 * x_ce4, eps=0.0)
    ln_eps_pos_a = row_layer_norm(x_ce4, eps=1.0e-1)
    ln_eps_pos_b = row_layer_norm(2.0 * x_ce4, eps=1.0e-1)
    ce4_eps0_diff = float(np.max(np.abs(ln_eps0_a - ln_eps0_b)))
    ce4_eps_pos_diff = float(np.max(np.abs(ln_eps_pos_a - ln_eps_pos_b)))

    # 3. RQ6-2: Globally-dead FFN lane editing with pre-frozen (E, I, B) on ID AND OOD
    dead_units = certify_ffn_dead_units_after_ln2(block)
    normal = np.array([1.0, 0.0, 0.0, 0.0])
    offset = -0.35
    out_vec = np.array([0.8, -0.4, 0.2, 0.5])
    patched = patch_ffn_reserved_dead_lane(block, dead_units[0], normal, offset, out_vec)

    def eval_eib(xs: list[np.ndarray]) -> dict:
        n_e = n_i = n_b = 0
        max_e = max_i = 0.0
        for x in xs:
            d0 = block.forward_details(x)
            y0 = d0["h2"]
            y1 = patched.forward(x)
            z = d0["ln2"] @ normal + offset  # shape [T]
            for t in range(x.shape[0]):
                zt = float(z[t])
                if abs(zt) < 0.04:
                    n_b += 1
                elif zt > 0.0:
                    n_e += 1
                    expected = y0[t] + zt * out_vec
                    max_e = max(max_e, float(np.max(np.abs(y1[t] - expected))))
                else:
                    n_i += 1
                    max_i = max(max_i, float(np.max(np.abs(y1[t] - y0[t]))))
        return {
            "n_e": n_e,
            "n_i": n_i,
            "n_b": n_b,
            "max_e_err": max_e,
            "max_i_leakage": max_i,
            "exact_zero_i_leakage": (n_i > 0 and max_i == 0.0),
        }

    eib_id = eval_eib(xs_id)
    eib_ood = eval_eib(xs_ood)

    # 4. RQ6-3 (CE5): Attention output edit on coordinate 0 ONLY leaks into untouched coords 1,2,3 via LN2!
    x_ce5 = np.array([[0.4, -0.2, 0.7, -0.5], [-0.3, 0.8, 0.1, 0.2], [0.5, 0.1, -0.6, 0.3]])
    det0 = block.forward_details(x_ce5)
    # Perturb ONLY W_O column 0 (so Attention modifies ONLY residual coordinate 0 of h1)
    block_attn_edit = apply_gl_gauge_transform(block, np.eye(4), np.eye(4))
    block_attn_edit.w_o[:, 0] += 1.5
    det1 = block_attn_edit.forward_details(x_ce5)
    h1_untouched_coords_diff = float(np.max(np.abs(det1["h1"][:, 1:] - det0["h1"][:, 1:])))
    ln2_untouched_coords_leakage = float(np.max(np.abs(det1["ln2"][:, 1:] - det0["ln2"][:, 1:])))
    h2_untouched_coords_leakage = float(np.max(np.abs(det1["h2"][:, 1:] - det0["h2"][:, 1:])))

    obs = {
        "schema": "nerune-phase6a-observations-v1",
        "phase": "6a_transformer_circuits_gauge_and_ln_coupling",
        "rq6_1_gl_gauge_invariance": {
            "cond_m_good": float(np.linalg.cond(m_good)),
            "max_w_qk_diff": max_qk_diff,
            "max_w_ov_diff": max_ov_diff,
            "max_output_diff_well_conditioned": max_out_diff_good,
            "cond_m_ill": float(np.linalg.cond(m_ill)),
            "max_output_diff_ill_conditioned_audit": max_out_diff_ill,
        },
        "ce4_layernorm_eps_scale_invariance": {
            "eps0_scale_diff": ce4_eps0_diff,
            "eps_0_1_scale_diff": ce4_eps_pos_diff,
            "counterexample_triggered": ce4_eps_pos_diff > 1.0e-2,
        },
        "rq6_2_global_dead_ffn_lane_eib": {
            "certified_dead_units_after_ln2": dead_units,
            "id": eib_id,
            "ood_radius_5": eib_ood,
            "note": "Unlike ReLU MLP (where ID-dead units wake up on OOD, CE1), LayerNorm bounds ||LN2(h)||_2 <= sqrt(d) globally, so FFN dead lanes certified via Cauchy-Schwarz remain dead even on OOD!",
        },
        "ce5_attention_edit_ln2_cross_coordinate_leakage": {
            "h1_untouched_coords_diff": h1_untouched_coords_diff,
            "ln2_untouched_coords_leakage": ln2_untouched_coords_leakage,
            "h2_untouched_coords_leakage": h2_untouched_coords_leakage,
            "counterexample_triggered": (h1_untouched_coords_diff == 0.0 and ln2_untouched_coords_leakage > 1.0e-2),
        },
        "open_questions": [
            "OPEN-6: Formal FloatLib rounding bounds for Softmax + LayerNorm transcendental ops",
            "OPEN-7: Multi-Head Attention S_H head-permutation + per-head GL(d_k) canonicalization",
            "OPEN-8: Causal masking & KV-cache semantic invariants for autoregressive GPT blocks",
        ],
    }

    out_path = ROOT / "observations_phase6a.json"
    out_path.write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")
    return obs


if __name__ == "__main__":
    res = run_phase6a()
    print(json.dumps(res, indent=2))
