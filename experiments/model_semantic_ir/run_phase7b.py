"""Phase 7b runner: produces frozen `observations_phase7b.json` covering:
  1. RQ7b-1: Generator O(d_z) input rotation symmetry + Discriminator decision-sign scale invariance
  2. RQ7b-2: Generator reserved dead-lane edit -> exact zero I-leakage in BOTH G(z) and D(G(z))
  3. CE8: Dirac-GAN simultaneous GDA strict radius expansion (Mescheder et al. 2018)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from phase7a_vae_latent import park_miller_box_muller_np
from phase7b_gan_game import (
    SimpleGAN,
    certify_generator_dead_units,
    dirac_gan_simultaneous_gda,
    make_demo_gan,
    rotate_generator_input,
)

ROOT = Path(__file__).resolve().parent


def run_phase7b() -> dict:
    gan = make_demo_gan(seed=2026)
    zs = park_miller_box_muller_np(42, (200, 2))

    # 1. Orthogonal O(2) rotation of Generator input
    c, s = math.cos(0.7), math.sin(0.7)
    q = np.array([[c, -s], [s, c]])
    gan_rot = rotate_generator_input(gan, q)
    g_rot_diff = float(np.max(np.abs(gan.generate(zs) - gan_rot.generate(zs @ q))))
    d_rot_diff = float(np.max(np.abs(gan.discriminate(gan.generate(zs)) - gan_rot.discriminate(gan_rot.generate(zs @ q)))))

    # 1b. Discriminator logit scaling (alpha=2.0): preserves decision sign, but scales WGAN critic loss by 2x
    real_x = park_miller_box_muller_np(7, (200, 2))
    l_real = gan.disc_logit(real_x)
    l_fake = gan.disc_logit(gan.generate(zs))
    wgan_gap_1x = float(np.mean(l_real) - np.mean(l_fake))
    wgan_gap_2x = float(np.mean(2.0 * l_real) - np.mean(2.0 * l_fake))
    sign_agreement = bool(np.all((l_fake >= 0.0) == (2.0 * l_fake >= 0.0)))

    # 2. Reserved Generator dead-lane edit (certified with Theorem T8 f64 margin on z_radius=5.0)
    certified_g_dead = certify_generator_dead_units(gan, z_radius=5.0)
    assert (gan.d_hid_g - 1) in certified_g_dead
    patched = SimpleGAN(
        d_z=gan.d_z, d_hid_g=gan.d_hid_g, d_x=gan.d_x, d_hid_d=gan.d_hid_d,
        w_g1=gan.w_g1.copy(), b_g1=gan.b_g1.copy(), w_g2=gan.w_g2.copy(), b_g2=gan.b_g2.copy(),
        w_d1=gan.w_d1.copy(), b_d1=gan.b_d1.copy(), w_d2=gan.w_d2.copy(), b_d2=gan.b_d2.copy(),
    )
    normal = np.array([1.0, 0.0])
    offset = -0.3
    out_dir = np.array([0.8, -0.5])
    patched.w_g1[:, -1] = normal
    patched.b_g1[-1] = offset
    patched.w_g2[-1, :] = out_dir

    g0 = gan.generate(zs)
    g1 = patched.generate(zs)
    dg0 = gan.discriminate(g0)
    dg1 = patched.discriminate(g1)

    n_e = n_i = n_b = 0
    max_g_e_err = max_g_i_leak = max_d_i_leak = 0.0
    for idx in range(zs.shape[0]):
        h = float(zs[idx] @ normal + offset)
        if abs(h) < 0.04:
            n_b += 1
        elif h > 0.0:
            n_e += 1
            max_g_e_err = max(max_g_e_err, float(np.max(np.abs(g1[idx] - (g0[idx] + h * out_dir)))))
        else:
            n_i += 1
            max_g_i_leak = max(max_g_i_leak, float(np.max(np.abs(g1[idx] - g0[idx]))))
            max_d_i_leak = max(max_d_i_leak, float(np.max(np.abs(dg1[idx] - dg0[idx]))))

    # 3. CE8: Dirac-GAN simultaneous GDA strict radius expansion
    eta = 0.5
    steps = 10
    traj = dirac_gan_simultaneous_gda(1.0, 0.0, eta, steps)
    r2_init = traj[0][2]
    r2_final = traj[-1][2]
    r2_theory = ((1.0 + eta * eta) ** steps) * r2_init

    obs = {
        "schema": "nerune-phase7b-observations-v1",
        "phase": "7b_gan_symmetry_composition_and_dirac_gan_divergence",
        "rq7b_1_generator_orthogonal_symmetry": {
            "g_max_diff": g_rot_diff,
            "dg_max_diff": d_rot_diff,
            "logit_2x_sign_invariant": sign_agreement,
            "wgan_critic_gap_1x": wgan_gap_1x,
            "wgan_critic_gap_2x": wgan_gap_2x,
        },
        "rq7b_2_generator_dead_lane_eib": {
            "certified_dead_g_units": certified_g_dead,
            "n_e": n_e,
            "n_i": n_i,
            "n_b": n_b,
            "max_g_e_err": max_g_e_err,
            "max_g_i_leakage": max_g_i_leak,
            "max_d_of_g_i_leakage": max_d_i_leak,
            "exact_zero_gd_i_leakage": (n_i > 0 and max_g_i_leak == 0.0 and max_d_i_leak == 0.0),
        },
        "ce8_dirac_gan_simultaneous_gda_divergence": {
            "eta": eta,
            "steps": steps,
            "r2_initial": r2_init,
            "r2_final": r2_final,
            "r2_theoretical": r2_theory,
            "ratio_err": abs(r2_final - r2_theory),
            "counterexample_triggered": r2_final > r2_init * 5.0,
        },
    }
    out_path = ROOT / "observations_phase7b.json"
    out_path.write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")
    return obs


if __name__ == "__main__":
    print(json.dumps(run_phase7b(), indent=2))
