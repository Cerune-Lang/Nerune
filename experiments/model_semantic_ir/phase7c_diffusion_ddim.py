"""Phase 7c: Diffusion Models (DDPM / DDIM) — Closed-Form Forward Noising,
Deterministic DDIM Reverse Recovery, High-Noise Error Amplification (CE9),
and Time-Localized Reserved Dead-Lane Editing of Noise Predictor eps_theta(x_t, t).

Theoretical & Literature Grounding:
  - Ho, Jain, Abbeel (NeurIPS 2020): DDPM closed-form forward process
    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
  - Song, Meng, Ermon (ICLR 2021): Deterministic DDIM (eta = 0) reverse step
    x0_hat = (x_t - sigma_t * eps_pred) / s_t,  x_{t-1} = s_{t-1} * x0_hat + sigma_{t-1} * eps_pred.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def _validate_alpha_bar(name: str, val: float) -> None:
    if not math.isfinite(val) or val <= 0.0 or val > 1.0:
        raise ValueError(f"{name} must be finite and in (0, 1], got {val}")


def make_linear_beta_schedule(num_steps: int, beta_start: float = 1.0e-4, beta_end: float = 0.02) -> np.ndarray:
    """Returns alpha_bar[0..num_steps-1] in (0, 1)."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if (
        not math.isfinite(beta_start)
        or not math.isfinite(beta_end)
        or not (0.0 < beta_start <= beta_end < 1.0)
    ):
        raise ValueError(f"beta schedule must satisfy 0 < beta_start <= beta_end < 1, got ({beta_start}, {beta_end})")
    betas = np.linspace(beta_start, beta_end, num_steps, dtype=np.float64)
    alphas = 1.0 - betas
    return np.cumprod(alphas)


def ddim_forward_sample(x0: np.ndarray, eps: np.ndarray, alpha_bar_t: float) -> np.ndarray:
    _validate_alpha_bar("alpha_bar_t", alpha_bar_t)
    s_t = math.sqrt(alpha_bar_t)
    sig_t = math.sqrt(1.0 - alpha_bar_t)
    return s_t * x0 + sig_t * eps


def ddim_predict_x0(x_t: np.ndarray, eps_pred: np.ndarray, alpha_bar_t: float) -> np.ndarray:
    _validate_alpha_bar("alpha_bar_t", alpha_bar_t)
    s_t = math.sqrt(alpha_bar_t)
    sig_t = math.sqrt(1.0 - alpha_bar_t)
    return (x_t - sig_t * eps_pred) / s_t


def ddim_reverse_step(
    x_t: np.ndarray,
    eps_pred: np.ndarray,
    alpha_bar_t: float,
    alpha_bar_prev: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic DDIM (eta=0) reverse step: returns (x0_hat, x_prev)."""
    _validate_alpha_bar("alpha_bar_prev", alpha_bar_prev)
    x0_hat = ddim_predict_x0(x_t, eps_pred, alpha_bar_t)
    s_prev = math.sqrt(alpha_bar_prev)
    sig_prev = math.sqrt(1.0 - alpha_bar_prev)
    x_prev = s_prev * x0_hat + sig_prev * eps_pred
    return x0_hat, x_prev


@dataclass
class TimeConditionedNoiseMLP:
    """Noise predictor eps_theta([x_t, t_norm]) -> eps_hat with reserved time-gated dead lane."""
    d_x: int
    d_hid: int
    w1: np.ndarray  # [d_x + 1, d_hid]
    b1: np.ndarray  # [d_hid]
    w2: np.ndarray  # [d_hid, d_x]
    b2: np.ndarray  # [d_x]

    def forward(self, x_t: np.ndarray, t_norm: np.ndarray) -> np.ndarray:
        inp = np.concatenate([x_t, t_norm], axis=-1)  # [B, d_x + 1]
        h = np.maximum(inp @ self.w1 + self.b1, 0.0)
        return h @ self.w2 + self.b2


def certify_noise_mlp_dead_units(net: TimeConditionedNoiseMLP, x_radius: float) -> list[int]:
    """Certify hidden units dead on [-x_radius, x_radius]^{d_x} x [0, 1] with Theorem T8 margin."""
    if not math.isfinite(x_radius) or x_radius < 0.0:
        raise ValueError(f"x_radius must be finite and >= 0, got {x_radius}")
    f64_eps = float(np.finfo(np.float64).eps)
    r_vec = np.array([x_radius] * net.d_x + [1.0], dtype=np.float64)
    dead: list[int] = []
    for j in range(net.d_hid):
        l1_weighted = float(np.sum(np.abs(net.w1[:, j]) * r_vec))
        b = float(net.b1[j])
        scale = max(l1_weighted + abs(b), 1.0)
        delta = float(net.d_x + 3) * f64_eps * scale
        if l1_weighted + b <= -delta:
            dead.append(j)
    return dead


def make_demo_noise_mlp(seed: int = 2026, d_x: int = 2, d_hid: int = 5) -> TimeConditionedNoiseMLP:
    rng = np.random.default_rng(seed)
    w1 = rng.uniform(-0.4, 0.4, size=(d_x + 1, d_hid))
    b1 = rng.uniform(-0.2, 0.2, size=(d_hid,))
    w2 = rng.uniform(-0.4, 0.4, size=(d_hid, d_x))
    b2 = rng.uniform(-0.1, 0.1, size=(d_x,))
    # Reserve last hidden unit as globally dead on ID
    w1[:, -1] = 0.0
    b1[-1] = -50.0
    w2[-1, :] = 0.0
    return TimeConditionedNoiseMLP(d_x=d_x, d_hid=d_hid, w1=w1, b1=b1, w2=w2, b2=b2)
