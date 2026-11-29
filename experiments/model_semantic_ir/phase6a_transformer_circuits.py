"""Phase 6a: Transformer Semantic Circuits, Bilinear GL Gauge Symmetries,
Residual-Stream FFN Dead-Lane Editing, and LayerNorm Global Coupling Counterexamples.

Theoretical & Literature Grounding:
  - Vaswani et al. (2017): Scaled Dot-Product Attention & Pre-Norm Residual Stream
  - Elhage et al. (2021): QK circuit (W_QK = W_Q W_K^T) & OV circuit (W_OV = W_V W_O)
    continuous GL(d_k) x GL(d_v) bilinear gauge symmetries (contrasted with MLP S_H x R_+^*
    from Phuong & Lampert 2020)
  - Geiger et al. (2025) Causal Abstraction & Lindner et al. (2023) Tracr / Huang et al. (2026) D-RASP:
    pre-frozen (E, I, B) intervention fidelity vs side-effect leakage in Transformer blocks.

Explicitly separates:
  - Successes: exact GL(d_k)xGL(d_v) circuit invariance, Softmax row-shift invariance,
    zero-leakage FFN reserved dead-lane editing on Pre-Norm Transformer blocks.
  - Failures / Counterexamples:
      (CE4) LayerNorm scale invariance breaks when eps > 0.
      (CE5) Editing Attention output on coordinate 0 leaks into untouched coordinates via LN2
            (global mean/variance coupling), proving coordinate-local Attention edits are NOT
            isolated downstream of LN2.
      (AUDIT-6a) Ill-conditioned GL gauge matrices M (cond(M) ~ 1e10) cause f64 round-off drift
                 even though algebraic W_QK is invariant over R.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def row_layer_norm(x: np.ndarray, eps: float = 1.0e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def row_softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


@dataclass
class PreNormTransformerBlock:
    """Single-head Pre-Norm Transformer block with ReLU FFN for exact dead-lane analysis."""
    d_model: int
    d_ff: int
    eps: float
    w_q: np.ndarray  # [d_model, d_model]
    w_k: np.ndarray  # [d_model, d_model]
    w_v: np.ndarray  # [d_model, d_model]
    w_o: np.ndarray  # [d_model, d_model]
    w_1: np.ndarray  # [d_model, d_ff]
    b_1: np.ndarray  # [d_ff]
    w_2: np.ndarray  # [d_ff, d_model]
    b_2: np.ndarray  # [d_model]

    def forward_details(self, x: np.ndarray) -> dict[str, np.ndarray]:
        ln1 = row_layer_norm(x, self.eps)
        q = ln1 @ self.w_q
        k = ln1 @ self.w_k
        v = ln1 @ self.w_v
        scores = (q @ k.T) / math.sqrt(self.d_model)
        attn_w = row_softmax(scores)
        ctx = attn_w @ v
        attn_out = ctx @ self.w_o
        h1 = x + attn_out
        ln2 = row_layer_norm(h1, self.eps)
        ff_pre = ln2 @ self.w_1 + self.b_1
        ff_act = relu(ff_pre)
        ff_out = ff_act @ self.w_2 + self.b_2
        h2 = h1 + ff_out
        return {
            "ln1": ln1,
            "scores": scores,
            "attn_w": attn_w,
            "h1": h1,
            "ln2": ln2,
            "ff_pre": ff_pre,
            "h2": h2,
        }

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.forward_details(x)["h2"]

    def extract_circuits(self) -> dict[str, np.ndarray]:
        """Extract bilinear gauge-invariant QK and OV circuit matrices (Elhage et al. 2021)."""
        return {
            "w_qk": self.w_q @ self.w_k.T,
            "w_ov": self.w_v @ self.w_o,
        }


def apply_gl_gauge_transform(
    block: PreNormTransformerBlock,
    m_qk: np.ndarray,
    n_ov: np.ndarray,
) -> PreNormTransformerBlock:
    """Apply continuous GL(d_k) x GL(d_v) gauge symmetry:
      W_Q' = W_Q @ M,   W_K' = W_K @ M^{-T}  =>  W_Q' W_K'^T = W_Q W_K^T
      W_V' = W_V @ N,   W_O' = N^{-1} @ W_O  =>  W_V' W_O'   = W_V W_O
    """
    m_inv_t = np.linalg.inv(m_qk).T
    n_inv = np.linalg.inv(n_ov)
    return PreNormTransformerBlock(
        d_model=block.d_model,
        d_ff=block.d_ff,
        eps=block.eps,
        w_q=block.w_q @ m_qk,
        w_k=block.w_k @ m_inv_t,
        w_v=block.w_v @ n_ov,
        w_o=n_inv @ block.w_o,
        w_1=block.w_1.copy(),
        b_1=block.b_1.copy(),
        w_2=block.w_2.copy(),
        b_2=block.b_2.copy(),
    )


def certify_ffn_dead_units_after_ln2(
    block: PreNormTransformerBlock,
) -> list[int]:
    """Certify FFN hidden units that are mathematically dead for ALL inputs x in R^{T x d}.

    Key geometric insight for Pre-Norm Transformers (with stateless LN2, i.e., gamma=1, beta=0;
    if learnable affine (gamma, beta) are present, replace w_1 with gamma * w_1 and add beta . w_1):
      For ANY x, each row z = LN2(h1) satisfies ||z||_2 <= sqrt(d_model) (strictly < sqrt(d)
      when eps > 0). Therefore by Cauchy-Schwarz:
          z . w_1[:, j] + b_1[j] <= sqrt(d_model) * ||w_1[:, j]||_2 + b_1[j].
      Including Theorem T8 f64 rounding safety margin delta, any unit with
          sqrt(d_model) * ||w_1[:, j]||_2 + b_1[j] <= -delta
      is GLOBALLY dead (even on OOD inputs!) because LayerNorm bounds the input norm!
    """
    d = block.d_model
    sqrt_d = math.sqrt(float(d))
    f64_eps = float(np.finfo(np.float64).eps)
    dead: list[int] = []
    for j in range(block.d_ff):
        col = block.w_1[:, j]
        l2 = float(np.linalg.norm(col, 2))
        b = float(block.b_1[j])
        scale = max(sqrt_d * l2 + abs(b), 1.0)
        delta = float(d + 2) * f64_eps * scale
        if sqrt_d * l2 + b <= -delta:
            dead.append(j)
    return dead


def patch_ffn_reserved_dead_lane(
    block: PreNormTransformerBlock,
    dead_idx: int,
    normal: np.ndarray,
    offset: float,
    out_vec: np.ndarray,
) -> PreNormTransformerBlock:
    """Inject a semantic hinge `ReLU(normal . LN2(h1) + offset) * out_vec` into a certified
    globally-dead FFN lane. Strictly preserves I-region (normal . LN2(h1) + offset <= 0) with 0 leakage."""
    certified = certify_ffn_dead_units_after_ln2(block)
    if dead_idx not in certified:
        raise ValueError(f"FFN unit {dead_idx} is NOT certified globally dead after LN2")
    w1 = block.w_1.copy()
    b1 = block.b_1.copy()
    w2 = block.w_2.copy()
    w1[:, dead_idx] = normal
    b1[dead_idx] = offset
    w2[dead_idx, :] = out_vec
    return PreNormTransformerBlock(
        d_model=block.d_model,
        d_ff=block.d_ff,
        eps=block.eps,
        w_q=block.w_q.copy(),
        w_k=block.w_k.copy(),
        w_v=block.w_v.copy(),
        w_o=block.w_o.copy(),
        w_1=w1,
        b_1=b1,
        w_2=w2,
        b_2=block.b_2.copy(),
    )


def make_demo_transformer(seed: int = 2026, d_model: int = 4, d_ff: int = 8) -> PreNormTransformerBlock:
    rng = np.random.default_rng(seed)
    w_q = rng.uniform(-0.35, 0.35, size=(d_model, d_model))
    w_k = rng.uniform(-0.35, 0.35, size=(d_model, d_model))
    w_v = rng.uniform(-0.35, 0.35, size=(d_model, d_model))
    w_o = rng.uniform(-0.35, 0.35, size=(d_model, d_model))
    w_1 = rng.uniform(-0.35, 0.35, size=(d_model, d_ff))
    b_1 = rng.uniform(-0.2, 0.2, size=(d_ff,))
    w_2 = rng.uniform(-0.35, 0.35, size=(d_ff, d_model))
    b_2 = rng.uniform(-0.1, 0.1, size=(d_model,))
    # Reserve last 2 FFN units as globally dead lanes (w1=0, b1=-50, w2=0)
    w_1[:, -2:] = 0.0
    b_1[-2:] = -50.0
    w_2[-2:, :] = 0.0
    return PreNormTransformerBlock(
        d_model=d_model,
        d_ff=d_ff,
        eps=1.0e-5,
        w_q=w_q,
        w_k=w_k,
        w_v=w_v,
        w_o=w_o,
        w_1=w_1,
        b_1=b_1,
        w_2=w_2,
        b_2=b_2,
    )
