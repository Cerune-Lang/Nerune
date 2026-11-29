"""Phase 7a: Variational Autoencoder (VAE) Latent-Space Symmetries,
Posterior-Collapsed Channel Editing, Deterministic Box-Muller Reparameterization,
and Anisotropic Covariance Symmetry-Breaking Counterexample (CE7).

Theoretical & Literature Grounding:
  - Kingma & Welling (ICLR 2014): Auto-Encoding Variational Bayes (Reparameterization & ELBO)
  - Locatello et al. (ICML 2019): Orthogonal O(d_z) non-identifiability under isotropic N(0, I) prior
  - Bowman et al. (2016) / Lucas et al. (2019): Posterior collapse (zero-KL, zero-decoder-row latent units).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


def park_miller_box_muller_np(seed: int, shape: tuple[int, ...]) -> np.ndarray:
    """Exact Park-Miller LCG + Box-Muller matching Cerune `src/train/rng.ceru` & Rust NEIR v2."""
    m_lcg, a_lcg = 2147483647, 48271
    state = (abs(int(seed)) % (m_lcg - 1)) + 1
    count = int(np.prod(shape))
    out = np.empty(count, dtype=np.float64)
    for i in range(count):
        state = (state * a_lcg) % m_lcg
        u1 = max(state / m_lcg, 1.0e-12)
        state = (state * a_lcg) % m_lcg
        u2 = state / m_lcg
        out[i] = math.sqrt(-2.0 * math.log(u1)) * math.cos(math.tau * u2)
    return out.reshape(shape)


@dataclass
class LinearEncoderDecoderVAE:
    """Minimal ReLU-hidden Encoder -> (mu, log_var) -> Reparam -> Linear Decoder VAE."""
    d_in: int
    d_hid: int
    d_z: int
    # Encoder hidden layer: h = ReLU(x @ w_enc + b_enc)
    w_enc: np.ndarray      # [d_in, d_hid]
    b_enc: np.ndarray      # [d_hid]
    # Latent heads: mu = h @ w_mu + b_mu, log_var = h @ w_lv + b_lv
    w_mu: np.ndarray       # [d_hid, d_z]
    b_mu: np.ndarray       # [d_z]
    w_lv: np.ndarray       # [d_hid, d_z]
    b_lv: np.ndarray       # [d_z]
    # Decoder: x_hat = z @ w_dec + b_dec
    w_dec: np.ndarray      # [d_z, d_in]
    b_dec: np.ndarray      # [d_in]

    def encode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = relu(x @ self.w_enc + self.b_enc)
        mu = h @ self.w_mu + self.b_mu
        # Clamp log_var to [-20, 20] to prevent exp overflow/underflow
        log_var = np.clip(h @ self.w_lv + self.b_lv, -20.0, 20.0)
        return mu, log_var

    def decode(self, z: np.ndarray) -> np.ndarray:
        return z @ self.w_dec + self.b_dec

    def forward(self, x: np.ndarray, eps: np.ndarray | None = None) -> dict[str, np.ndarray | float]:
        mu, log_var = self.encode(x)
        std = np.exp(0.5 * log_var)
        z = mu if eps is None else (mu + std * eps)
        x_hat = self.decode(z)
        recon_mse = float(np.mean((x_hat - x) ** 2))
        kl = float(0.5 * np.mean(np.sum(mu * mu + np.exp(log_var) - 1.0 - log_var, axis=-1)))
        return {
            "mu": mu,
            "log_var": log_var,
            "std": std,
            "z": z,
            "x_hat": x_hat,
            "recon_mse": recon_mse,
            "kl": kl,
            "elbo_loss": recon_mse + kl,
        }


def apply_orthogonal_latent_rotation(vae: LinearEncoderDecoderVAE, q: np.ndarray) -> LinearEncoderDecoderVAE:
    """Apply orthogonal rotation Q in O(d_z) to latent mean & decoder:
      w_mu' = w_mu @ Q, b_mu' = b_mu @ Q, w_dec' = Q^T @ w_dec.
    Rejects non-orthogonal matrices explicitly. Exact invariance holds for mean-mode (eps=0)
    and isotropic std, but BREAKS for anisotropic std (CE7)."""
    if q.shape != (vae.d_z, vae.d_z) or not np.allclose(q.T @ q, np.eye(vae.d_z), atol=1.0e-10):
        raise ValueError("apply_orthogonal_latent_rotation requires an orthogonal matrix Q (Q^T Q = I)")
    return LinearEncoderDecoderVAE(
        d_in=vae.d_in,
        d_hid=vae.d_hid,
        d_z=vae.d_z,
        w_enc=vae.w_enc.copy(),
        b_enc=vae.b_enc.copy(),
        w_mu=vae.w_mu @ q,
        b_mu=vae.b_mu @ q,
        w_lv=vae.w_lv.copy(),
        b_lv=vae.b_lv.copy(),
        w_dec=q.T @ vae.w_dec,
        b_dec=vae.b_dec.copy(),
    )


def certify_collapsed_latent_channels(vae: LinearEncoderDecoderVAE) -> list[int]:
    """Identify posterior-collapsed / isolated latent dimensions k with:
      w_dec[k, :] == 0, w_mu[:, k] == 0, b_mu[k] == 0, w_lv[:, k] == 0, b_lv[k] == 0.
    Such channels contribute 0.0 to decoder output and 0.0 to KL divergence."""
    collapsed: list[int] = []
    for k in range(vae.d_z):
        if (
            np.all(vae.w_dec[k, :] == 0.0)
            and np.all(vae.w_mu[:, k] == 0.0)
            and vae.b_mu[k] == 0.0
            and np.all(vae.w_lv[:, k] == 0.0)
            and vae.b_lv[k] == 0.0
        ):
            collapsed.append(k)
    return collapsed


def make_demo_vae(seed: int = 2026, d_in: int = 4, d_hid: int = 6, d_z: int = 3) -> LinearEncoderDecoderVAE:
    rng = np.random.default_rng(seed)
    w_enc = rng.uniform(-0.4, 0.4, size=(d_in, d_hid))
    b_enc = rng.uniform(-0.2, 0.2, size=(d_hid,))
    w_mu = rng.uniform(-0.4, 0.4, size=(d_hid, d_z))
    b_mu = rng.uniform(-0.1, 0.1, size=(d_z,))
    w_lv = rng.uniform(-0.3, 0.3, size=(d_hid, d_z))
    b_lv = rng.uniform(-0.2, 0.2, size=(d_z,))
    w_dec = rng.uniform(-0.4, 0.4, size=(d_z, d_in))
    b_dec = rng.uniform(-0.1, 0.1, size=(d_in,))

    # Reserve last hidden unit (h=5) and last latent dim (k=2) as a collapsed/dead channel
    w_enc[:, -1] = 0.0
    b_enc[-1] = -50.0
    w_mu[-1, :] = 0.0
    w_lv[-1, :] = 0.0
    w_mu[:, -1] = 0.0
    b_mu[-1] = 0.0
    w_lv[:, -1] = 0.0
    b_lv[-1] = 0.0
    w_dec[-1, :] = 0.0

    return LinearEncoderDecoderVAE(
        d_in=d_in,
        d_hid=d_hid,
        d_z=d_z,
        w_enc=w_enc,
        b_enc=b_enc,
        w_mu=w_mu,
        b_mu=b_mu,
        w_lv=w_lv,
        b_lv=b_lv,
        w_dec=w_dec,
        b_dec=b_dec,
    )
