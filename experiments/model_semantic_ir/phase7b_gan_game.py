"""Phase 7b: Generative Adversarial Network (GAN) Symmetries,
Generator Dead-Lane Composition Invariance D(G(z)), WGAN 1-Lipschitz Scaling Sensitivity,
and Dirac-GAN Simultaneous GDA Divergence Counterexample (CE8).

Theoretical & Literature Grounding:
  - Goodfellow et al. (NeurIPS 2014): Minimax GAN game & equilibrium D*(x) = 1/2
  - Arjovsky, Chintala, Bottou (ICML 2017): Wasserstein GAN (1-Lipschitz critic)
  - Mescheder, Geiger, Nowozin (ICML 2018): Dirac-GAN simultaneous GDA radius expansion
    theta'^2 + psi'^2 = (1 + eta^2)(theta^2 + psi^2) -> non-convergence.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from phase7a_vae_latent import park_miller_box_muller_np


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


@dataclass
class SimpleGAN:
    d_z: int
    d_hid_g: int
    d_x: int
    d_hid_d: int
    # Generator: G(z) = ReLU(z @ w_g1 + b_g1) @ w_g2 + b_g2
    w_g1: np.ndarray   # [d_z, d_hid_g]
    b_g1: np.ndarray   # [d_hid_g]
    w_g2: np.ndarray   # [d_hid_g, d_x]
    b_g2: np.ndarray   # [d_x]
    # Discriminator: logit(x) = ReLU(x @ w_d1 + b_d1) @ w_d2 + b_d2
    w_d1: np.ndarray   # [d_x, d_hid_d]
    b_d1: np.ndarray   # [d_hid_d]
    w_d2: np.ndarray   # [d_hid_d, 1]
    b_d2: np.ndarray   # [1]

    def generate(self, z: np.ndarray) -> np.ndarray:
        return relu(z @ self.w_g1 + self.b_g1) @ self.w_g2 + self.b_g2

    def disc_logit(self, x: np.ndarray) -> np.ndarray:
        return relu(x @ self.w_d1 + self.b_d1) @ self.w_d2 + self.b_d2

    def discriminate(self, x: np.ndarray) -> np.ndarray:
        return sigmoid(self.disc_logit(x))


def rotate_generator_input(gan: SimpleGAN, q: np.ndarray) -> SimpleGAN:
    """Apply orthogonal rotation Q in O(d_z) to Generator input weights: W_G1' = Q^T @ W_G1,
    so G'(z @ Q) == G(z) identically."""
    if q.shape != (gan.d_z, gan.d_z) or not np.allclose(q.T @ q, np.eye(gan.d_z), atol=1.0e-10):
        raise ValueError("rotate_generator_input requires an orthogonal matrix Q (Q^T Q = I)")
    return SimpleGAN(
        d_z=gan.d_z,
        d_hid_g=gan.d_hid_g,
        d_x=gan.d_x,
        d_hid_d=gan.d_hid_d,
        w_g1=q.T @ gan.w_g1,
        b_g1=gan.b_g1.copy(),
        w_g2=gan.w_g2.copy(),
        b_g2=gan.b_g2.copy(),
        w_d1=gan.w_d1.copy(),
        b_d1=gan.b_d1.copy(),
        w_d2=gan.w_d2.copy(),
        b_d2=gan.b_d2.copy(),
    )


def certify_generator_dead_units(gan: SimpleGAN, z_radius: float) -> list[int]:
    """Certify Generator hidden units dead on [-z_radius, z_radius]^{d_z} with Theorem T8 f64 margin."""
    f64_eps = float(np.finfo(np.float64).eps)
    dead: list[int] = []
    for j in range(gan.d_hid_g):
        l1 = float(np.sum(np.abs(gan.w_g1[:, j])))
        b = float(gan.b_g1[j])
        scale = max(z_radius * l1 + abs(b), 1.0)
        delta = float(gan.d_z + 2) * f64_eps * scale
        if z_radius * l1 + b <= -delta:
            dead.append(j)
    return dead


def dirac_gan_simultaneous_gda(theta0: float, psi0: float, eta: float, steps: int) -> list[tuple[float, float, float]]:
    """Simulate Mescheder et al. (2018) Dirac-GAN V(theta, psi) = theta * psi under
    simultaneous gradient descent-ascent:
      theta_{t+1} = theta_t - eta * psi_t
      psi_{t+1}   = psi_t   + eta * theta_t
    Radius squared expands strictly by (1 + eta^2) every step."""
    th, ps = float(theta0), float(psi0)
    traj = [(th, ps, th * th + ps * ps)]
    for _ in range(steps):
        th_new = th - eta * ps
        ps_new = ps + eta * th
        th, ps = th_new, ps_new
        traj.append((th, ps, th * th + ps * ps))
    return traj


def make_demo_gan(seed: int = 2026, d_z: int = 2, d_hid_g: int = 4, d_x: int = 2, d_hid_d: int = 4) -> SimpleGAN:
    rng = np.random.default_rng(seed)
    w_g1 = rng.uniform(-0.5, 0.5, size=(d_z, d_hid_g))
    b_g1 = rng.uniform(-0.2, 0.2, size=(d_hid_g,))
    w_g2 = rng.uniform(-0.5, 0.5, size=(d_hid_g, d_x))
    b_g2 = rng.uniform(-0.1, 0.1, size=(d_x,))
    # Reserve last Generator hidden unit as globally dead on ID [-3, 3]^2
    w_g1[:, -1] = 0.0
    b_g1[-1] = -50.0
    w_g2[-1, :] = 0.0

    w_d1 = rng.uniform(-0.5, 0.5, size=(d_x, d_hid_d))
    b_d1 = rng.uniform(-0.2, 0.2, size=(d_hid_d,))
    w_d2 = rng.uniform(-0.5, 0.5, size=(d_hid_d, 1))
    b_d2 = rng.uniform(-0.1, 0.1, size=(1,))
    return SimpleGAN(
        d_z=d_z, d_hid_g=d_hid_g, d_x=d_x, d_hid_d=d_hid_d,
        w_g1=w_g1, b_g1=b_g1, w_g2=w_g2, b_g2=b_g2,
        w_d1=w_d1, b_d1=b_d1, w_d2=w_d2, b_d2=b_d2,
    )
