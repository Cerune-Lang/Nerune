"""Phase 6b: Multi-Head Attention Symmetries (S_H x prod GL(d_k) x GL(d_v)),
Causal Masking Prefix-Invariance, Incremental KV-Cache Equivalence,
and Reserved Dead-Head Editing.

Theoretical & Literature Grounding:
  - Vaswani et al. (2017): Multi-Head Attention additive decomposition sum_h Attn_h(X) W_O^(h)
  - Elhage et al. (2021): Per-head QK/OV circuits and head-permutation symmetry S_H
  - Radford et al. (2019, GPT-2): Causal lower-triangular masking -> exact autoregressive
    prefix invariance and incremental KV-cache equivalence
  - Michel et al. (2019) / Voita et al. (2019): Zero-output / prunable attention heads.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def causal_row_softmax(scores: np.ndarray, causal: bool = True) -> np.ndarray:
    """Exact causal or full row softmax.
    When causal=True, strictly skips upper-triangular positions (j > i) rather than adding
    a finite -1e9 penalty, guaranteeing bit-exact 0.0 future weight even for huge scores."""
    sq, sk = scores.shape
    out = np.zeros_like(scores, dtype=np.float64)
    for i in range(sq):
        lim = min(i + 1, sk) if causal else sk
        row = scores[i, :lim]
        mv = float(np.max(row))
        exps = np.exp(row - mv)
        out[i, :lim] = exps / float(np.sum(exps))
    return out


@dataclass
class AttentionHead:
    w_q: np.ndarray  # [d_model, d_k]
    w_k: np.ndarray  # [d_model, d_k]
    w_v: np.ndarray  # [d_model, d_v]
    w_o: np.ndarray  # [d_v, d_model]

    def circuits(self) -> tuple[np.ndarray, np.ndarray]:
        return self.w_q @ self.w_k.T, self.w_v @ self.w_o

    def forward(self, x: np.ndarray, causal: bool = True) -> np.ndarray:
        d_k = self.w_q.shape[1]
        q = x @ self.w_q
        k = x @ self.w_k
        v = x @ self.w_v
        scores = (q @ k.T) / math.sqrt(float(d_k))
        weights = causal_row_softmax(scores, causal=causal)
        return (weights @ v) @ self.w_o


@dataclass
class MultiHeadAttention:
    d_model: int
    heads: list[AttentionHead]

    def forward(self, x: np.ndarray, causal: bool = True) -> np.ndarray:
        out = np.zeros_like(x, dtype=np.float64)
        for h in self.heads:
            out = out + h.forward(x, causal=causal)
        return out

    def forward_kv_cache(self, x: np.ndarray) -> np.ndarray:
        """Incremental autoregressive KV-cache decoding (1 token at a time) for causal MHA."""
        seq_len, d_model = x.shape
        out = np.zeros((seq_len, d_model), dtype=np.float64)
        k_caches = [[] for _ in self.heads]
        v_caches = [[] for _ in self.heads]
        for t in range(seq_len):
            xt = x[t : t + 1, :]  # [1, d_model]
            yt = np.zeros((1, d_model), dtype=np.float64)
            for hi, h in enumerate(self.heads):
                d_k = h.w_q.shape[1]
                qt = xt @ h.w_q
                kt = xt @ h.w_k
                vt = xt @ h.w_v
                k_caches[hi].append(kt)
                v_caches[hi].append(vt)
                k_all = np.vstack(k_caches[hi])  # [t+1, d_k]
                v_all = np.vstack(v_caches[hi])  # [t+1, d_v]
                scores = (qt @ k_all.T) / math.sqrt(float(d_k))  # [1, t+1]
                weights = causal_row_softmax(scores, causal=False)  # all t+1 cached keys are <= t
                yt = yt + (weights @ v_all) @ h.w_o
            out[t : t + 1, :] = yt
        return out

    def canonical_circuit_fingerprint(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Canonicalize head permutation S_H and per-head GL(d_k) x GL(d_v) gauge by
        extracting (W_QK^(h), W_OV^(h)) and sorting heads canonically."""
        circuits = [h.circuits() for h in self.heads]
        def sort_key(pair: tuple[np.ndarray, np.ndarray]) -> tuple[float, ...]:
            wqk, wov = pair
            return (
                round(float(np.linalg.norm(wov)), 9),
                round(float(np.linalg.norm(wqk)), 9),
                *(round(float(v), 9) for v in wov.flat),
                *(round(float(v), 9) for v in wqk.flat),
            )
        return sorted(circuits, key=sort_key)


def apply_mha_symmetry(
    mha: MultiHeadAttention,
    perm: list[int],
    m_list: list[np.ndarray],
    n_list: list[np.ndarray],
) -> MultiHeadAttention:
    """Apply S_H head permutation + independent per-head GL(d_k) x GL(d_v) gauge transforms."""
    transformed: list[AttentionHead] = []
    for hi, h in enumerate(mha.heads):
        m = m_list[hi]
        n = n_list[hi]
        transformed.append(
            AttentionHead(
                w_q=h.w_q @ m,
                w_k=h.w_k @ np.linalg.inv(m).T,
                w_v=h.w_v @ n,
                w_o=np.linalg.inv(n) @ h.w_o,
            )
        )
    permuted = [transformed[p] for p in perm]
    return MultiHeadAttention(d_model=mha.d_model, heads=permuted)


def make_demo_mha(seed: int = 2026, d_model: int = 4, d_head: int = 2, n_active: int = 2, n_dead: int = 1) -> MultiHeadAttention:
    rng = np.random.default_rng(seed)
    heads: list[AttentionHead] = []
    for _ in range(n_active):
        heads.append(
            AttentionHead(
                w_q=rng.uniform(-0.4, 0.4, size=(d_model, d_head)),
                w_k=rng.uniform(-0.4, 0.4, size=(d_model, d_head)),
                w_v=rng.uniform(-0.4, 0.4, size=(d_model, d_head)),
                w_o=rng.uniform(-0.4, 0.4, size=(d_head, d_model)),
            )
        )
    for _ in range(n_dead):
        heads.append(
            AttentionHead(
                w_q=np.zeros((d_model, d_head)),
                w_k=np.zeros((d_model, d_head)),
                w_v=np.zeros((d_model, d_head)),
                w_o=np.zeros((d_head, d_model)),
            )
        )
    return MultiHeadAttention(d_model=d_model, heads=heads)
