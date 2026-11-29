"""Phase 7a runner: produces frozen `observations_phase7a.json` covering:
  1. RQ7a-1: Orthogonal O(d_z) rotation invariance on mean-mode / isotropic VAE
  2. CE7: Anisotropic diagonal covariance (sigma_0 != sigma_1) breaks O(d_z) rotation invariance!
  3. RQ7a-2: Posterior-collapsed latent channel editing -> exact zero I-leakage in mean-mode (eps=0),
             AND stochastic noise caveat when std_k > 0!
  4. RQ7a-3: ELBO non-negativity (KL >= 0) & deterministic Park-Miller Box-Muller repeatability.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from phase7a_vae_latent import (
    LinearEncoderDecoderVAE,
    apply_orthogonal_latent_rotation,
    certify_collapsed_latent_channels,
    make_demo_vae,
    park_miller_box_muller_np,
)

ROOT = Path(__file__).resolve().parent


def run_phase7a() -> dict:
    vae = make_demo_vae(seed=2026, d_in=4, d_hid=6, d_z=3)
    rng = np.random.default_rng(20261129)
    xs = rng.uniform(-1.0, 1.0, size=(200, 4))

    # 1. Orthogonal rotation Q in O(3) (45-degree rotation in (z0, z1) plane)
    c = math.cos(math.pi / 4.0)
    s = math.sin(math.pi / 4.0)
    q_orth = np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ])
    vae_rot = apply_orthogonal_latent_rotation(vae, q_orth)

    out0_mean = vae.forward(xs, eps=None)
    outr_mean = vae_rot.forward(xs, eps=None)
    mean_mode_rot_diff = float(np.max(np.abs(out0_mean["x_hat"] - outr_mean["x_hat"])))

    # 2. CE7: Anisotropic diagonal covariance breaks O(d_z) rotation invariance!
    # Compare decoding z_orig = (mu + sigma * eps) @ W_dec vs z_rot = (mu @ Q + sigma * (eps @ Q)) @ (Q^T @ W_dec)
    eps_vec = park_miller_box_muller_np(42, xs.shape[:-1] + (3,))
    z0_stoch = out0_mean["mu"] + out0_mean["std"] * eps_vec
    xhat0_stoch = vae.decode(z0_stoch)
    zrot_stoch = outr_mean["mu"] + outr_mean["std"] * (eps_vec @ q_orth)
    xhatr_stoch = vae_rot.decode(zrot_stoch)
    ce7_anisotropic_diff = float(np.max(np.abs(xhat0_stoch - xhatr_stoch)))

    # 3. RQ7a-2: Collapsed latent channel (k=2) zero-leakage editing in mean-mode (eps=0)
    collapsed = certify_collapsed_latent_channels(vae)
    assert collapsed == [2]
    patched = LinearEncoderDecoderVAE(
        d_in=vae.d_in,
        d_hid=vae.d_hid,
        d_z=vae.d_z,
        w_enc=vae.w_enc.copy(),
        b_enc=vae.b_enc.copy(),
        w_mu=vae.w_mu.copy(),
        b_mu=vae.b_mu.copy(),
        w_lv=vae.w_lv.copy(),
        b_lv=vae.b_lv.copy(),
        w_dec=vae.w_dec.copy(),
        b_dec=vae.b_dec.copy(),
    )
    normal = np.array([1.0, 0.0, 0.0, 0.0])
    offset = -0.25
    out_dir = np.array([0.5, -0.3, 0.2, 0.4])
    patched.w_enc[:, 5] = normal
    patched.b_enc[5] = offset
    patched.w_mu[5, 2] = 1.0
    patched.w_dec[2, :] = out_dir

    y0 = vae.forward(xs, eps=None)["x_hat"]
    y1 = patched.forward(xs, eps=None)["x_hat"]
    n_e = n_i = n_b = 0
    max_e_err = max_i_leak = 0.0
    for idx in range(xs.shape[0]):
        z_hinge = float(xs[idx] @ normal + offset)
        if abs(z_hinge) < 0.04:
            n_b += 1
        elif z_hinge > 0.0:
            n_e += 1
            expected = y0[idx] + z_hinge * out_dir
            max_e_err = max(max_e_err, float(np.max(np.abs(y1[idx] - expected))))
        else:
            n_i += 1
            max_i_leak = max(max_i_leak, float(np.max(np.abs(y1[idx] - y0[idx]))))

    # Audit caveat: if we run stochastically with std_2 = exp(0) = 1.0 > 0, eps_2 != 0 leaks into I-region!
    y0_st = vae.forward(xs, eps=eps_vec)["x_hat"]
    y1_st = patched.forward(xs, eps=eps_vec)["x_hat"]
    i_indices = [idx for idx in range(xs.shape[0]) if float(xs[idx] @ normal + offset) <= -0.04]
    stochastic_i_leak = float(np.max(np.abs(y1_st[i_indices] - y0_st[i_indices])))

    obs = {
        "schema": "nerune-phase7a-observations-v1",
        "phase": "7a_vae_orthogonal_symmetry_collapsed_channel_and_elbo",
        "rq7a_1_orthogonal_rotation_invariance": {
            "mean_mode_max_diff": mean_mode_rot_diff,
            "kl_nonneg_verified": bool(out0_mean["kl"] >= 0.0),
            "kl_value": float(out0_mean["kl"]),
            "elbo_loss": float(out0_mean["elbo_loss"]),
        },
        "ce7_anisotropic_sigma_breaks_orthogonal_symmetry": {
            "anisotropic_stochastic_rot_max_diff": ce7_anisotropic_diff,
            "counterexample_triggered": ce7_anisotropic_diff > 1.0e-2,
        },
        "rq7a_2_collapsed_latent_channel_eib": {
            "certified_collapsed_channels": collapsed,
            "mean_mode_n_e": n_e,
            "mean_mode_n_i": n_i,
            "mean_mode_n_b": n_b,
            "mean_mode_max_e_err": max_e_err,
            "mean_mode_max_i_leakage": max_i_leak,
            "mean_mode_exact_zero_i_leakage": (n_i > 0 and max_i_leak == 0.0),
            "stochastic_i_leakage_when_std_nonzero_audit": stochastic_i_leak,
        },
    }
    out_path = ROOT / "observations_phase7a.json"
    out_path.write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")
    return obs


if __name__ == "__main__":
    print(json.dumps(run_phase7a(), indent=2))
