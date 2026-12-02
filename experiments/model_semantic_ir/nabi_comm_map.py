"""Neural ABI (NABI) Communication Map & Free Register Space Analyzer.

Pure NumPy weight-geometry analysis + causal subspace ablation for any
`nerune-tiny-chat-bundle-v1` Transformer bundle, grounded in:
  - Elhage et al. (2021): Residual stream as shared bus; Q/K/V head composition
  - Merullo et al. (2024, Talking Heads): Low-rank inter-layer communication channels via SVD
  - Wang (2026, The Communication Map of a Transformer): Weight-only coupling coefficients &
    Reader-Writer PCA (RW-PCA) isolating low-dimensional emergent subspaces

Capabilities:
  1. Weight-only Q/K/V coupling census across ALL `(L*H) x (L*H)` head pairs vs random null baseline
  2. Low-rank SVD channel spectrum for the strongest talking head pairs
  3. RW-PCA extraction of emergent "Used Register" subspaces (Global & K/Q Induction-coupled)
  4. True NABI "Free Register" extraction: smallest eigenvectors of the combined downstream
     Reader Gram matrix `G_NABI = W_lm + sum(W_Q, W_K, W_V, W_1)` across `[src_layer+1 .. dst_layer]`
  5. Live causal ablation comparison: projecting out Top-k Used vs Random vs NABI Free registers
     on BOTH repeated-token in-context copying (induction) AND Japanese prose Perplexity
  6. Transport fidelity comparison: `W_lm`-only Quiet Bus vs True NABI Free Registers (L6 -> L11)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from audit_unlinked_stress import PROSE_PASSAGES_10  # noqa: E402
from nerune_bundle_cli import (  # noqa: E402
    FastF32CausalLM,
    _compute_quiet_bus_basis,
    open_bundle_dir,
)


def compute_head_coupling_map(m: FastF32CausalLM) -> dict[str, Any]:
    """Computes normalized Frobenius Q/K/V coupling scores across all `(l1, h1) -> (l2, h2)` (`l1 < l2`).

    For writer head `A = (l1, h1)` with `W_O[h1] in R^{d_h x d}` and downstream reader head
    `B = (l2, h2)` with `W_X[h2] in R^{d x d_h}` (`X in {Q, K, V}`):
        C_X(A -> B) = ||W_O^A @ W_X^B||_F / (||W_O^A||_F * ||W_X^B||_F)
    Isotropic Gaussian null expectation is `1 / sqrt(d_model)`.
    """
    n_l = m.n_layers
    n_h = m.n_heads
    d = m.d_model
    null_expected = 1.0 / math.sqrt(float(d))

    # Precompute unit-Frobenius normalized matrices per (layer, head)
    wo_norm: list[list[np.ndarray]] = []
    wq_norm: list[list[np.ndarray]] = []
    wk_norm: list[list[np.ndarray]] = []
    wv_norm: list[list[np.ndarray]] = []
    for li in range(n_l):
        lay = m.layers[li]
        wo_l, wq_l, wk_l, wv_l = [], [], [], []
        for hi in range(n_h):
            wo = lay.w_o[hi].astype(np.float64)  # [d_h, d]
            wq = lay.w_q[hi].astype(np.float64)  # [d, d_h]
            wk = lay.w_k[hi].astype(np.float64)
            wv = lay.w_v[hi].astype(np.float64)
            wo_l.append(wo / max(float(np.linalg.norm(wo, "fro")), 1e-12))
            wq_l.append(wq / max(float(np.linalg.norm(wq, "fro")), 1e-12))
            wk_l.append(wk / max(float(np.linalg.norm(wk, "fro")), 1e-12))
            wv_l.append(wv / max(float(np.linalg.norm(wv, "fro")), 1e-12))
        wo_norm.append(wo_l)
        wq_norm.append(wq_l)
        wk_norm.append(wk_l)
        wv_norm.append(wv_l)

    # Empirical random orthogonal null (200 draws of [d_h, d] @ [d, d_h] normalized)
    rng = np.random.default_rng(42)
    null_samples = []
    for _ in range(200):
        a = rng.standard_normal((m.d_head, d))
        b = rng.standard_normal((d, m.d_head))
        a /= np.linalg.norm(a, "fro")
        b /= np.linalg.norm(b, "fro")
        null_samples.append(float(np.linalg.norm(a @ b, "fro")))
    null_mean = float(np.mean(null_samples))
    null_std = float(np.std(null_samples))
    thresh_3sigma = null_mean + 3.0 * null_std

    edges: dict[str, list[dict[str, Any]]] = {"Q": [], "K": [], "V": []}
    # Accumulate RW-PCA coupling-weighted residual stream Gram matrices
    gram_rw_all = np.zeros((d, d), dtype=np.float64)
    gram_rw_k = np.zeros((d, d), dtype=np.float64)
    gram_rw_v = np.zeros((d, d), dtype=np.float64)

    total_pairs = 0
    above_3sigma = {"Q": 0, "K": 0, "V": 0}
    any_above_3sigma = 0

    for l1 in range(n_l - 1):
        for h1 in range(n_h):
            wo = wo_norm[l1][h1]  # [d_h, d]
            for l2 in range(l1 + 1, n_l):
                for h2 in range(n_h):
                    total_pairs += 1
                    cq = float(np.linalg.norm(wo @ wq_norm[l2][h2], "fro"))
                    ck = float(np.linalg.norm(wo @ wk_norm[l2][h2], "fro"))
                    cv = float(np.linalg.norm(wo @ wv_norm[l2][h2], "fro"))
                    hit = False
                    for kind, score, w_r in (
                        ("Q", cq, wq_norm[l2][h2]),
                        ("K", ck, wk_norm[l2][h2]),
                        ("V", cv, wv_norm[l2][h2]),
                    ):
                        if score > thresh_3sigma:
                            above_3sigma[kind] += 1
                            hit = True
                        edges[kind].append(
                            {
                                "src": [l1, h1],
                                "dst": [l2, h2],
                                "coupling": score,
                                "ratio_vs_null": score / null_mean,
                            }
                        )
                        # Weight residual subspace by excess coupling squared (RW-PCA)
                        excess = max(0.0, score - null_mean)
                        if excess > 0.0:
                            # Cross-operator M = W_O^T @ (W_O @ W_R) @ W_R^T projects onto shared subspace
                            proj = wo.T @ (wo @ w_r)  # [d, d_h]
                            sym_term = excess * (proj @ proj.T)
                            gram_rw_all += sym_term
                            if kind == "K":
                                gram_rw_k += sym_term
                            elif kind == "V":
                                gram_rw_v += sym_term
                    if hit:
                        any_above_3sigma += 1

    # Sort top edges and compute Talking-Heads SVD rank profile for top-5 of each kind
    top_edges: dict[str, list[dict[str, Any]]] = {}
    for kind, w_readers in (("Q", wq_norm), ("K", wk_norm), ("V", wv_norm)):
        ranked = sorted(edges[kind], key=lambda e: e["coupling"], reverse=True)[:8]
        for e in ranked:
            l1, h1 = e["src"]
            l2, h2 = e["dst"]
            prod = wo_norm[l1][h1] @ w_readers[l2][h2]  # [d_h, d_h]
            sv = np.linalg.svd(prod, compute_uv=False)
            sv_sq = sv * sv
            tot_e = float(np.sum(sv_sq)) + 1e-30
            p = sv_sq / tot_e
            eff_rank = float(math.exp(-np.sum(p * np.log(np.clip(p, 1e-30, 1.0)))))
            e["top3_sv_energy_pct"] = round(100.0 * float(np.sum(sv_sq[:3])) / tot_e, 1)
            e["top1_sv_energy_pct"] = round(100.0 * float(sv_sq[0]) / tot_e, 1)
            e["effective_rank"] = round(eff_rank, 2)
            e["coupling"] = round(e["coupling"], 5)
            e["ratio_vs_null"] = round(e["ratio_vs_null"], 2)
        top_edges[kind] = ranked

    # Eigendecompose RW-PCA Gram matrices (largest eigenvalues = strongest emergent ABI subspaces)
    def _top_evecs(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ev, vec = np.linalg.eigh(0.5 * (g + g.T))
        order = np.argsort(ev)[::-1]
        ev = ev[order]
        vec = vec[:, order]
        for k in range(vec.shape[1]):
            piv = int(np.argmax(np.abs(vec[:, k])))
            if vec[piv, k] < 0.0:
                vec[:, k] = -vec[:, k]
        return ev, vec

    ev_all, vec_all = _top_evecs(gram_rw_all)
    ev_k, vec_k = _top_evecs(gram_rw_k)
    ev_v, vec_v = _top_evecs(gram_rw_v)

    return {
        "n_layers": n_l,
        "n_heads": n_h,
        "d_model": d,
        "d_head": m.d_head,
        "total_directed_head_pairs": total_pairs,
        "analytic_null_coupling": round(null_expected, 5),
        "empirical_null_mean": round(null_mean, 5),
        "empirical_null_3sigma": round(thresh_3sigma, 5),
        "pairs_above_3sigma_pct": {
            "Q": round(100.0 * above_3sigma["Q"] / max(total_pairs, 1), 1),
            "K": round(100.0 * above_3sigma["K"] / max(total_pairs, 1), 1),
            "V": round(100.0 * above_3sigma["V"] / max(total_pairs, 1), 1),
            "any_QKV": round(100.0 * any_above_3sigma / max(total_pairs, 1), 1),
        },
        "top_edges": top_edges,
        "rw_pca_all_top8_energy_pct": round(
            100.0 * float(np.sum(ev_all[:8])) / max(float(np.sum(np.maximum(ev_all, 0.0))), 1e-30), 2
        ),
        "rw_pca_k_top8_energy_pct": round(
            100.0 * float(np.sum(ev_k[:8])) / max(float(np.sum(np.maximum(ev_k, 0.0))), 1e-30), 2
        ),
        "rw_pca_all_evals_top8": [round(float(x), 6) for x in ev_all[:8]],
        "rw_pca_k_evals_top8": [round(float(x), 6) for x in ev_k[:8]],
        "_basis_rw_all": vec_all,
        "_basis_rw_k": vec_k,
        "_basis_rw_v": vec_v,
    }


def compute_nabi_free_register_basis(
    m: FastF32CausalLM,
    src_layer: int = 6,
    dst_layer: int | None = None,
    include_w_lm: bool = True,
) -> dict[str, Any]:
    """Extracts the True NABI Free Register basis across `[src_layer + 1 .. dst_layer]`.

    Builds the combined normalized Reader Gram matrix over ALL downstream Attention Q/K/V,
    FFN W_1, and optionally W_lm so that the smallest eigenvectors are simultaneously quiet
    to EVERY downstream circuit in `[src_layer + 1 .. dst_layer]` plus vocabulary unembedding.
    """
    dst_li = (m.n_layers - 1) if dst_layer is None else int(dst_layer)
    d = m.d_model

    def _norm_gram(mat: np.ndarray) -> np.ndarray:
        """`mat` has shape `[d, cols]`; returns `mat @ mat.T / ||mat||_F^2` (trace = 1)."""
        m64 = mat.astype(np.float64)
        frob_sq = float(np.sum(m64 * m64)) + 1e-30
        return (m64 @ m64.T) / frob_sq

    g_attn = np.zeros((d, d), dtype=np.float64)
    g_ffn = np.zeros((d, d), dtype=np.float64)
    n_blocks = max(1, dst_li - src_layer)
    for li in range(src_layer + 1, dst_li + 1):
        lay = m.layers[li]
        # Stack all heads' Q, K, V readers `[d, d_model]`
        wq_all = np.transpose(lay.w_q, (1, 0, 2)).reshape(d, -1)
        wk_all = np.transpose(lay.w_k, (1, 0, 2)).reshape(d, -1)
        wv_all = np.transpose(lay.w_v, (1, 0, 2)).reshape(d, -1)
        g_attn += (_norm_gram(wq_all) + _norm_gram(wk_all) + _norm_gram(wv_all)) / (3.0 * n_blocks)
        g_ffn += _norm_gram(lay.w_1) / float(n_blocks)

    g_lm = _norm_gram(m.w_lm) if include_w_lm else np.zeros((d, d), dtype=np.float64)
    # Equal-weight combination: 1/3 Attention QKV + 1/3 FFN W_1 + 1/3 LM Head W_lm
    g_total = (g_attn + g_ffn + g_lm) / (3.0 if include_w_lm else 2.0)
    evals, evecs = np.linalg.eigh(0.5 * (g_total + g_total.T))
    for k in range(d):
        piv = int(np.argmax(np.abs(evecs[:, k])))
        if evecs[piv, k] < 0.0:
            evecs[:, k] = -evecs[:, k]

    # Measure individual reader energy on the quietest 16 vs loudest 16 NABI registers
    k_win = min(16, d)
    q_slice = evecs[:, :k_win]
    l_slice = evecs[:, -k_win:]

    def _mean_quad(g: np.ndarray, u: np.ndarray) -> float:
        return float(np.mean(np.sum(u * (g @ u), axis=0)))

    return {
        "src_layer": src_layer,
        "dst_layer": dst_li,
        "include_w_lm": include_w_lm,
        "uniform_isotropic_baseline": round(1.0 / float(d), 6),
        "nabi_eval_min": round(float(evals[0]), 6),
        "nabi_eval_ch15": round(float(evals[min(15, d - 1)]), 6),
        "nabi_eval_ch99": round(float(evals[min(99, d - 1)]), 6),
        "nabi_eval_median": round(float(evals[d // 2]), 6),
        "nabi_eval_max": round(float(evals[-1]), 6),
        "quiet_vs_loud_ratio_max": round(float(evals[-1] / max(evals[0], 1e-12)), 1),
        "quiet16_reader_energy": {
            "attn_qkv": round(_mean_quad(g_attn, q_slice), 6),
            "ffn_w1": round(_mean_quad(g_ffn, q_slice), 6),
            "w_lm": round(_mean_quad(g_lm, q_slice), 6),
        },
        "loud16_reader_energy": {
            "attn_qkv": round(_mean_quad(g_attn, l_slice), 6),
            "ffn_w1": round(_mean_quad(g_ffn, l_slice), 6),
            "w_lm": round(_mean_quad(g_lm, l_slice), 6),
        },
        "channels_below_isotropic": int(np.sum(evals < (1.0 / float(d)))),
        "_evals": evals,
        "_evecs": evecs,
    }


def _forward_with_subspace_ablation(
    m: FastF32CausalLM,
    token_ids: list[int],
    ablate_basis: np.ndarray | None,
) -> np.ndarray:
    """Runs forward pass, optionally projecting out orthonormal columns `ablate_basis [d, k]`
    from the residual stream after EVERY layer (`h <- h - (h @ U) @ U.T`).
    """
    t = len(token_ids)
    h = (m.tok_emb[token_ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
    causal_mask = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
    u32 = None if ablate_basis is None else ablate_basis.astype(np.float32)
    if u32 is not None:
        h = h - (h @ u32) @ u32.T
    for lay in m.layers:
        ln1 = m._ln(h, m.eps)
        q = np.einsum("td,hdk->htk", ln1, lay.w_q)
        k = np.einsum("td,hdk->htk", ln1, lay.w_k)
        v = np.einsum("td,hdk->htk", ln1, lay.w_v)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + causal_mask
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        exps = np.exp(scores)
        weights = exps / np.sum(exps, axis=-1, keepdims=True)
        ctx = np.matmul(weights, v)
        attn_sum = np.einsum("htk,hkd->td", ctx, lay.w_o)
        h1 = h + attn_sum
        ln2 = m._ln(h1, m.eps)
        ff = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
        h = h1 + (ff @ lay.w_2 + lay.b_2)
        if u32 is not None:
            h = h - (h @ u32) @ u32.T
    return (h @ m.w_lm + m.b_lm).astype(np.float64)


def run_subspace_causal_ablation(
    m: FastF32CausalLM,
    used_all_basis: np.ndarray,
    used_k_basis: np.ndarray,
    free_nabi_basis: np.ndarray,
    dims: tuple[int, ...] = (2, 4, 8, 16),
) -> dict[str, Any]:
    """Causally ablates `k` dimensions of Used (RW-PCA), K-Coupled, Random, and NABI Free subspaces,
    measuring impact on:
      1. Repeated-pattern in-context copying accuracy & NLL (Induction task)
      2. General Japanese prose Perplexity (10 passages, 423 positions)
    """
    # Build 12 repeated-token induction sequences `[BOS] + seg + seg` (random non-special BPE tokens)
    rng = np.random.default_rng(1234)
    ind_seqs: list[tuple[list[int], int]] = []
    seg_len = min(14, (m.seq_len - 2) // 2)
    hi_vocab = min(m.vocab_size, 4000)
    lo_vocab = min(260, hi_vocab - 20)
    for _ in range(12):
        seg = rng.integers(lo_vocab, hi_vocab, size=seg_len).tolist()
        ind_seqs.append(([1] + seg + seg, seg_len))

    prose_seqs = [
        m.tokenizer.encode(p, add_bos=True, add_eos=False)[: m.seq_len]
        for p in PROSE_PASSAGES_10
    ]

    # Fixed random orthonormal basis for fair control comparison
    rand_mat = rng.standard_normal((m.d_model, max(dims)))
    rand_q, _ = np.linalg.qr(rand_mat)

    def _eval(u_mat: np.ndarray | None) -> dict[str, float]:
        # 1. Induction copy accuracy & NLL on second copy positions (skipping first token of 2nd copy)
        copy_hits = 0
        copy_tot = 0
        copy_nll = 0.0
        for seq, sl in ind_seqs:
            logits = _forward_with_subspace_ablation(m, seq, u_mat)
            for k in range(1, sl - 1):
                pos = 1 + sl + k
                tgt = seq[pos + 1]
                row = logits[pos]
                if int(np.argmax(row)) == tgt:
                    copy_hits += 1
                row_s = row - float(np.max(row))
                lp = row_s - math.log(float(np.sum(np.exp(row_s))))
                copy_nll -= float(lp[tgt])
                copy_tot += 1
        # 2. General prose Perplexity
        p_nll = 0.0
        p_tot = 0
        for seq in prose_seqs:
            logits = _forward_with_subspace_ablation(m, seq, u_mat)
            for pos in range(len(seq) - 1):
                tgt = seq[pos + 1]
                row = logits[pos]
                row_s = row - float(np.max(row))
                lp = row_s - math.log(float(np.sum(np.exp(row_s))))
                p_nll -= float(lp[tgt])
                p_tot += 1
        mean_p = p_nll / max(p_tot, 1)
        return {
            "induction_copy_acc": round(100.0 * copy_hits / max(copy_tot, 1), 2),
            "induction_copy_nll": round(copy_nll / max(copy_tot, 1), 4),
            "prose_perplexity": round(math.exp(min(mean_p, 50.0)), 4),
            "prose_nll": round(mean_p, 5),
        }

    baseline = _eval(None)
    rows: list[dict[str, Any]] = []
    for k in dims:
        rows.append(
            {
                "ablation_dims": k,
                "used_rw_pca_all": _eval(used_all_basis[:, :k]),
                "used_rw_pca_k_comp": _eval(used_k_basis[:, :k]),
                "random_orthogonal": _eval(rand_q[:, :k]),
                "nabi_free_registers": _eval(free_nabi_basis[:, :k]),
            }
        )
    return {"baseline": baseline, "ablations": rows}


def compare_bus_transport(
    m: FastF32CausalLM,
    nabi_evecs: np.ndarray,
    src_layer: int = 6,
    alpha: float = 100.0,
) -> dict[str, Any]:
    """Compares Layer `src_layer` -> Layer 11 transport quality between:
      - Old `W_lm`-only Quiet Bus (`_compute_quiet_bus_basis`)
      - True NABI Free Registers (`compute_nabi_free_register_basis`)
      - Loud Used Registers (`nabi_evecs[:, -1]`, worst-case control)
    """
    _, wlm_evecs = _compute_quiet_bus_basis(m)
    prompts = [
        "user: 織田信長について教えてください。\nassistant: ",
        "user: 織田信長ってどんな人？\nassistant: ",
        "user: 日本の首都はどこですか？\nassistant: ",
    ]
    ids_list = [m.tokenizer.encode(p, add_bos=True, add_eos=False)[: m.seq_len] for p in prompts]

    def _run_inject(token_ids: list[int], bus_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = len(token_ids)
        h = (m.tok_emb[token_ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
        causal_mask = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
        last_ln2 = None
        for li, lay in enumerate(m.layers):
            ln1 = m._ln(h, m.eps)
            q = np.einsum("td,hdk->htk", ln1, lay.w_q)
            k = np.einsum("td,hdk->htk", ln1, lay.w_k)
            v = np.einsum("td,hdk->htk", ln1, lay.w_v)
            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + causal_mask
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            exps = np.exp(scores)
            weights = exps / np.sum(exps, axis=-1, keepdims=True)
            ctx = np.matmul(weights, v)
            attn_sum = np.einsum("htk,hkd->td", ctx, lay.w_o)
            h1 = h + attn_sum
            ln2 = m._ln(h1, m.eps)
            if li == m.n_layers - 1:
                last_ln2 = ln2[-1].astype(np.float64)
            ff = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
            h = h1 + (ff @ lay.w_2 + lay.b_2)
            if li == src_layer:
                h[-1] = h[-1] + bus_vec.astype(np.float32)
        assert last_ln2 is not None
        logits = (h[-1] @ m.w_lm + m.b_lm).astype(np.float64)
        return logits, last_ln2

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    out: dict[str, Any] = {"src_layer": src_layer, "alpha": alpha}
    for name, b0, b1 in (
        ("wlm_only_quiet_bus", wlm_evecs[:, 0], wlm_evecs[:, 1]),
        ("nabi_free_registers", nabi_evecs[:, 0], nabi_evecs[:, 1]),
        ("loud_used_registers", nabi_evecs[:, -1], nabi_evecs[:, -2]),
    ):
        l0, ln0 = _run_inject(ids_list[0], alpha * b0)
        _, ln1 = _run_inject(ids_list[1], alpha * b0)
        _, ln_other = _run_inject(ids_list[2], alpha * b1)
        # How faithfully did direction `b0` survive Layers src+1..11 into ln2?
        survival_cos = abs(_cos(ln0, b0))
        out[name] = {
            "paraphrase_convergence_cos": round(_cos(ln0, ln1), 5),
            "cross_channel_ortho_cos": round(_cos(ln0, ln_other), 5),
            "bus_direction_survival_cos": round(survival_cos, 5),
            "max_abs_vocab_logit": round(float(np.max(np.abs(l0))), 3),
        }
    return out


def analyze_bundle_nabi(
    bundle_path: Path,
    src_layer: int = 6,
    run_ablations: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with open_bundle_dir(bundle_path) as bdir:
        m = FastF32CausalLM(bdir)

    cmap = compute_head_coupling_map(m)
    nabi_l6 = compute_nabi_free_register_basis(m, src_layer=src_layer, dst_layer=m.n_layers - 1)
    nabi_all = compute_nabi_free_register_basis(m, src_layer=-1, dst_layer=m.n_layers - 1)
    transport = compare_bus_transport(m, nabi_l6["_evecs"], src_layer=src_layer, alpha=100.0)
    valid_dims = tuple(k for k in (2, 4, 8, 16) if k < m.d_model)
    ablations = (
        run_subspace_causal_ablation(
            m,
            used_all_basis=cmap["_basis_rw_all"],
            used_k_basis=cmap["_basis_rw_k"],
            free_nabi_basis=nabi_all["_evecs"],
            dims=valid_dims,
        )
        if run_ablations
        else None
    )

    # Strip internal numpy arrays before JSON output
    cmap_clean = {k: v for k, v in cmap.items() if not k.startswith("_")}
    nabi_l6_clean = {k: v for k, v in nabi_l6.items() if not k.startswith("_")}
    nabi_all_clean = {k: v for k, v in nabi_all.items() if not k.startswith("_")}
    return {
        "bundle": str(bundle_path),
        "communication_map": cmap_clean,
        "nabi_free_registers_global": nabi_all_clean,
        "nabi_free_registers_transport": nabi_l6_clean,
        "bus_transport_comparison": transport,
        "causal_subspace_ablation": ablations,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Nerune NABI Communication Map & Free Register Analyzer")
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--src-layer", type=int, default=6)
    ap.add_argument("--skip-ablations", action="store_true")
    args = ap.parse_args()
    rep = analyze_bundle_nabi(args.bundle, src_layer=args.src_layer, run_ablations=not args.skip_ablations)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
