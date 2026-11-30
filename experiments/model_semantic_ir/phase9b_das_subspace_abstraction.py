"""Phase 9b: Can High-Level Semantics Truly Be Recovered from Random-Init Trained Weights?
Online-Batch Induction Head Emergence + Distributed Alignment Search (DAS, Geiger et al. 2024).

Tests the exact frontier between Hard Mathematical Impossibility and Algorithmic Recoverability:
  1. Trains a 2-layer Pre-Norm Causal Transformer LM from pure random initialization (seed=42)
     on fresh online mini-batches -> sharp Induction Head phase transition to ~100% held-out accuracy.
  2. Compares three interventions on the SAME random-init trained dense weights:
       (a) Same-key full-slot swap (`h_L0[2*slot+1]`): switches v_base -> v_src
       (b) Cross-key full-slot swap (different key `k_src != k_base`): FAILS because full-vector swap
           overwrites the bound key subspace along with the value!
       (c) Cross-key DAS orthogonal subspace swap (`h_base + U U^T (h_src - h_base)`, U^T U = I_r):
           learns a rotated value subspace U on the Stiefel manifold while keeping orthogonal complement
           (I - U U^T) (bound key + position) strictly untouched (Lean 4 Theorem T36)!
"""

from __future__ import annotations

import time
import numpy as np

from phase8a_trained_causal_transformer import cross_entropy_logits_loss_and_grad
from phase8b_multilayer_causal_lm import (
    MultiLayerCausalTransformerLM,
    make_induction_recall_dataset,
    make_multilayer_causal_lm,
)
from phase9a_causal_abstraction import (
    discover_induction_head_roles,
    find_match_slot,
    run_layer0_slot_interchange_intervention,
)


def train_generalized_induction_lm(
    steps: int = 700,
    lr: float = 0.01,
    seed: int = 42,
) -> tuple[MultiLayerCausalTransformerLM, dict]:
    """Trains a 2-layer Causal Transformer from random init on fresh online batches."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    model = make_multilayer_causal_lm(
        n_layers=2,
        vocab_size=6,
        seq_len=6,
        d_model=16,
        n_heads=2,
        d_ff=32,
        seed=seed,
        reserve_dead_ffn_all_layers=False,
    )
    params = model.param_dict()
    mm = {k: np.zeros_like(v) for k, v in params.items()}
    vv = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1.0e-8

    t0 = time.perf_counter()
    final_loss = 0.0
    for step in range(1, steps + 1):
        xs, ys = make_induction_recall_dataset(num_seqs=64, seq_len=6, vocab_size=6, seed=5000 + step)
        logits, cache = model.forward_with_cache(xs)
        dlogits = np.zeros_like(logits)
        final_loss, dl = cross_entropy_logits_loss_and_grad(logits[:, -1:, :], ys[:, -1:])
        dlogits[:, -1:, :] = dl
        grads = model.backward(dlogits, cache)
        b1c = 1.0 - beta1**step
        b2c = 1.0 - beta2**step
        for name, p in params.items():
            g = grads[name]
            mm[name] = beta1 * mm[name] + (1.0 - beta1) * g
            vv[name] = beta2 * vv[name] + (1.0 - beta2) * (g * g)
            p -= lr * (mm[name] / b1c) / (np.sqrt(vv[name] / b2c) + eps)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    test_xs, test_ys = make_induction_recall_dataset(num_seqs=128, seq_len=6, vocab_size=6, seed=99999)
    heldout_acc = float(np.mean(np.argmax(model.forward(test_xs)[:, -1, :], axis=-1) == test_ys[:, -1]))
    roles = discover_induction_head_roles(model, test_xs)
    return model, {
        "steps": steps,
        "final_train_loss": float(final_loss),
        "heldout_query_acc": heldout_acc,
        "train_wall_ms": elapsed_ms,
        "head_role_discovery": roles,
    }


def make_cross_key_pairs(
    xs: np.ndarray, ys: np.ndarray, max_pairs: int = 80
) -> list[tuple[np.ndarray, np.ndarray, int, int, int, int]]:
    """Collects (base_seq, src_seq, base_pos, src_pos, v_base, v_src) where k_base != k_src and v_base != v_src."""
    n = xs.shape[0]
    pairs: list[tuple[np.ndarray, np.ndarray, int, int, int, int]] = []
    for i in range(n):
        j = (i + 17) % n
        base_seq, src_seq = xs[i], xs[j]
        bslot = find_match_slot(base_seq)
        sslot = find_match_slot(src_seq)
        k_b, k_s = int(base_seq[2 * bslot]), int(src_seq[2 * sslot])
        v_b, v_s = int(ys[i, -1]), int(ys[j, -1])
        if k_b != k_s and v_b != v_s:
            pairs.append((base_seq, src_seq, 2 * bslot + 1, 2 * sslot + 1, v_b, v_s))
            if len(pairs) >= max_pairs:
                break
    return pairs


def evaluate_subspace_interchange_iia(
    model: MultiLayerCausalTransformerLM,
    pairs: list[tuple[np.ndarray, np.ndarray, int, int, int, int]],
    u_basis: np.ndarray,
) -> float:
    """Evaluates cross-key IIA under orthogonal projection P = U U^T:
    h_int = h_base + U (U^T (h_src - h_base))."""
    if not pairs:
        raise ValueError("pairs must be non-empty")
    hits = 0
    for base_seq, src_seq, bpos, spos, _, v_src in pairs:
        _, bc = model.forward_with_cache(base_seq[None, :])
        _, sc = model.forward_with_cache(src_seq[None, :])
        h_l0 = bc["layer_caches"][0]["h2"].copy()
        delta = sc["layer_caches"][0]["h2"][0, spos, :] - h_l0[0, bpos, :]
        h_l0[0, bpos, :] = h_l0[0, bpos, :] + (delta @ u_basis) @ u_basis.T
        h_l1, _ = model.layers[1].forward_with_cache(h_l0)
        logits = h_l1 @ model.w_lm + model.b_lm
        if int(np.argmax(logits[0, -1, :])) == v_src:
            hits += 1
    return hits / float(len(pairs))


def fit_das_orthogonal_subspace(
    model: MultiLayerCausalTransformerLM,
    train_pairs: list[tuple[np.ndarray, np.ndarray, int, int, int, int]],
    rank: int = 6,
    steps: int = 120,
    lr: float = 0.08,
    seed: int = 2026,
) -> tuple[np.ndarray, dict]:
    """Distributed Alignment Search (DAS, Geiger et al. 2024):
    Optimizes an orthonormal basis U in R^{d_model x rank} (U^T U = I_rank) via analytic
    backprop through Layer 1 + LM head with QR Stiefel retraction."""
    if rank < 1 or rank >= model.d_model:
        raise ValueError(f"rank must be in [1, {model.d_model - 1}], got {rank}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    rng = np.random.default_rng(seed)
    u_raw = rng.normal(size=(model.d_model, rank))
    u, _ = np.linalg.qr(u_raw)

    # Precompute Layer-0 hidden states for all train pairs (frozen model weights!)
    base_h0_list = []
    delta_list = []
    bpos_list = []
    tgt_list = []
    for base_seq, src_seq, bpos, spos, _, v_src in train_pairs:
        _, bc = model.forward_with_cache(base_seq[None, :])
        _, sc = model.forward_with_cache(src_seq[None, :])
        hb = bc["layer_caches"][0]["h2"][0]  # [T, d]
        hs = sc["layer_caches"][0]["h2"][0]  # [T, d]
        base_h0_list.append(hb)
        delta_list.append(hs[spos] - hb[bpos])
        bpos_list.append(bpos)
        tgt_list.append(v_src)

    base_h0 = np.stack(base_h0_list, axis=0)  # [N, T, d]
    deltas = np.stack(delta_list, axis=0)     # [N, d]
    targets = np.array(tgt_list, dtype=np.int64)[:, None]  # [N, 1]
    n = len(train_pairs)
    row_idx = np.arange(n)
    bpos_arr = np.array(bpos_list, dtype=np.int64)

    m_u = np.zeros_like(u)
    v_u = np.zeros_like(u)
    beta1, beta2, eps = 0.9, 0.999, 1.0e-8

    init_loss = 0.0
    final_loss = 0.0
    for step in range(1, steps + 1):
        h_int = base_h0.copy()
        proj = (deltas @ u) @ u.T  # [N, d]
        h_int[row_idx, bpos_arr, :] += proj
        h_l1, l1_cache = model.layers[1].forward_with_cache(h_int)
        logits = h_l1 @ model.w_lm + model.b_lm
        loss, dl_last = cross_entropy_logits_loss_and_grad(logits[:, -1:, :], targets)
        if step == 1:
            init_loss = float(loss)
        final_loss = float(loss)
        dlogits = np.zeros_like(logits)
        dlogits[:, -1:, :] = dl_last
        dh_l1 = dlogits @ model.w_lm.T
        dh_l0, _ = model.layers[1].backward(dh_l1, l1_cache)
        g_proj = dh_l0[row_idx, bpos_arr, :]  # [N, d]
        # Exact dL/dU for proj = (deltas @ U) @ U^T
        grad_u = deltas.T @ (g_proj @ u) + g_proj.T @ (deltas @ u)

        m_u = beta1 * m_u + (1.0 - beta1) * grad_u
        v_u = beta2 * v_u + (1.0 - beta2) * (grad_u * grad_u)
        u_step = u - lr * (m_u / (1.0 - beta1**step)) / (np.sqrt(v_u / (1.0 - beta2**step)) + eps)
        u, _ = np.linalg.qr(u_step)

    ortho_err = float(np.max(np.abs(u.T @ u - np.eye(rank))))
    return u, {
        "rank": rank,
        "steps": steps,
        "initial_das_loss": init_loss,
        "final_das_loss": final_loss,
        "orthonormality_err": ortho_err,
    }


def fit_axis_aligned_subspace(
    model: MultiLayerCausalTransformerLM,
    train_pairs: list[tuple[np.ndarray, np.ndarray, int, int, int, int]],
    rank: int = 6,
) -> tuple[np.ndarray, list[int]]:
    """Fair rank-matched axis-aligned (standard-basis) baseline:
    greedily selects `rank` standard coordinates maximizing cross-key CE reduction
    (via train_pairs IIA / negative cross-entropy loss) without any rotation."""
    if rank < 1 or rank >= model.d_model:
        raise ValueError(f"rank must be in [1, {model.d_model - 1}], got {rank}")

    base_h0_list, delta_list, bpos_list, tgt_list = [], [], [], []
    for base_seq, src_seq, bpos, spos, _, v_src in train_pairs:
        _, bc = model.forward_with_cache(base_seq[None, :])
        _, sc = model.forward_with_cache(src_seq[None, :])
        hb = bc["layer_caches"][0]["h2"][0]
        hs = sc["layer_caches"][0]["h2"][0]
        base_h0_list.append(hb)
        delta_list.append(hs[spos] - hb[bpos])
        bpos_list.append(bpos)
        tgt_list.append(v_src)

    base_h0 = np.stack(base_h0_list, axis=0)
    deltas = np.stack(delta_list, axis=0)
    targets = np.array(tgt_list, dtype=np.int64)[:, None]
    n = len(train_pairs)
    row_idx = np.arange(n)
    bpos_arr = np.array(bpos_list, dtype=np.int64)

    selected: list[int] = []
    remaining = list(range(model.d_model))
    for _ in range(rank):
        best_c = remaining[0]
        best_loss = float("inf")
        for c in remaining:
            cols = selected + [c]
            h_int = base_h0.copy()
            for col in cols:
                h_int[row_idx, bpos_arr, col] += deltas[:, col]
            h_l1, _ = model.layers[1].forward_with_cache(h_int)
            logits = h_l1 @ model.w_lm + model.b_lm
            loss, _ = cross_entropy_logits_loss_and_grad(logits[:, -1:, :], targets)
            if loss < best_loss:
                best_loss = loss
                best_c = c
        selected.append(best_c)
        remaining.remove(best_c)

    u_axis = np.zeros((model.d_model, rank), dtype=np.float64)
    for k, col in enumerate(selected):
        u_axis[col, k] = 1.0
    return u_axis, selected
