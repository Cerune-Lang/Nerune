"""Phase 7c runner: produces frozen `observations_phase7c.json` covering:
  1. RQ7c-1: Exact DDIM (eta=0) multi-step reverse recovery when eps_pred == eps
  2. CE9: High-noise timestep (alpha_bar_t = 1e-4) amplifies small noise error delta=0.01 by ~100x
  3. RQ7c-2: Time-localized reserved dead-lane edit on eps_theta(x_t, t) -> exact 0.0 leakage
             for early timesteps (t_norm <= 0.6) and exact effect for late timesteps (t_norm > 0.6)!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from phase7a_vae_latent import park_miller_box_muller_np
from phase7c_diffusion_ddim import (
    TimeConditionedNoiseMLP,
    certify_noise_mlp_dead_units,
    ddim_forward_sample,
    ddim_predict_x0,
    ddim_reverse_step,
    make_demo_noise_mlp,
    make_linear_beta_schedule,
)

ROOT = Path(__file__).resolve().parent


def run_phase7c() -> dict:
    alpha_bars = make_linear_beta_schedule(20, 1.0e-3, 0.05)
    x0 = park_miller_box_muller_np(11, (64, 2))
    eps = park_miller_box_muller_np(42, (64, 2))

    # 1. Multi-step exact DDIM reverse recovery with oracle eps_pred == eps
    x_cur = ddim_forward_sample(x0, eps, float(alpha_bars[-1]))
    max_x0_rec_err = 0.0
    for t in range(len(alpha_bars) - 1, 0, -1):
        x0_hat, x_prev = ddim_reverse_step(x_cur, eps, float(alpha_bars[t]), float(alpha_bars[t - 1]))
        max_x0_rec_err = max(max_x0_rec_err, float(np.max(np.abs(x0_hat - x0))))
        x_cur = x_prev
    final_x0_hat = ddim_predict_x0(x_cur, eps, float(alpha_bars[0]))
    final_rec_err = float(np.max(np.abs(final_x0_hat - x0)))

    # 2. CE9: High-noise error amplification (alpha_bar = 1e-4 -> s_t = 0.01, sigma_t ~= 0.99995)
    ab_high_noise = 1.0e-4
    x_high = ddim_forward_sample(x0, eps, ab_high_noise)
    delta = 0.01
    x0_hat_noisy = ddim_predict_x0(x_high, eps + delta, ab_high_noise)
    observed_x0_err = float(np.max(np.abs(x0_hat_noisy - x0)))
    theoretical_amp = math.sqrt((1.0 - ab_high_noise) / ab_high_noise) * delta

    # 3. RQ7c-2: Time-localized reserved dead-lane edit on eps_theta([x_t, t_norm])
    net = make_demo_noise_mlp(seed=2026, d_x=2, d_hid=5)
    dead_units = certify_noise_mlp_dead_units(net, x_radius=4.0)
    assert 4 in dead_units
    patched = TimeConditionedNoiseMLP(
        d_x=net.d_x, d_hid=net.d_hid,
        w1=net.w1.copy(), b1=net.b1.copy(), w2=net.w2.copy(), b2=net.b2.copy(),
    )
    # Time-gated hinge: ReLU(t_norm - 0.6) * [0.5, -0.4] -> 0 for ALL early timesteps t_norm <= 0.6!
    patched.w1[:, 4] = np.array([0.0, 0.0, 1.0])
    patched.b1[4] = -0.6
    out_vec = np.array([0.5, -0.4])
    patched.w2[4, :] = out_vec

    t_early = np.linspace(0.0, 0.55, 64).reshape(64, 1)
    t_late = np.linspace(0.65, 1.0, 64).reshape(64, 1)
    e0_early = net.forward(x_cur, t_early)
    e1_early = patched.forward(x_cur, t_early)
    early_i_leak = float(np.max(np.abs(e1_early - e0_early)))

    e0_late = net.forward(x_cur, t_late)
    e1_late = patched.forward(x_cur, t_late)
    expected_late = e0_late + (t_late - 0.6) * out_vec
    late_e_err = float(np.max(np.abs(e1_late - expected_late)))

    obs = {
        "schema": "nerune-phase7c-observations-v1",
        "phase": "7c_diffusion_ddpm_ddim_recovery_and_time_gated_editing",
        "rq7c_1_ddim_exact_recovery": {
            "num_steps": len(alpha_bars),
            "max_step_x0_recovery_err": max_x0_rec_err,
            "final_x0_recovery_err": final_rec_err,
        },
        "ce9_high_noise_error_amplification": {
            "alpha_bar_t": ab_high_noise,
            "noise_pred_delta": delta,
            "observed_x0_err": observed_x0_err,
            "theoretical_x0_err": theoretical_amp,
            "amplification_factor": observed_x0_err / delta,
            "counterexample_triggered": observed_x0_err > 0.9,
        },
        "rq7c_2_time_localized_dead_lane_eib": {
            "certified_dead_units": dead_units,
            "early_t_max_i_leakage": early_i_leak,
            "exact_zero_early_t_leakage": early_i_leak == 0.0,
            "late_t_max_e_err": late_e_err,
        },
    }
    out_path = ROOT / "observations_phase7c.json"
    out_path.write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")
    return obs


if __name__ == "__main__":
    print(json.dumps(run_phase7c(), indent=2))
