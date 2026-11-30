"""Phase 10g: Neural HLS Cross-Model Semantic Transfer (Different Width, Depth, and Rotated Basis).

Transfers certified S2 algorithmic semantics from a source Transformer (e.g., random-init trained
Model B: `n_layers=2, d_model=16, n_heads=2`) into a strictly different target Transformer
architecture (e.g., `n_layers=3, d_model=24, n_heads=1` in a non-axis-aligned mean-preserving
orthogonal basis `Q`, `Q^T Q = I`, `Q 1 = 1`), and verifies:
  1. 100.0% functional equivalence (`Model T` vs Source `Model B`) on unseen held-out sequences.
  2. 100.0% causal IIA & non-matched slot control under the rotated target subspace `U_T = Q^T U_std`.
  3. Exact zero-leakage post-transfer `(E, I, B)` partial re-synthesis in the rotated wider/deeper target.
  4. Canonical NEIR v2 `tensor_graph` export compatible with live Rust `nerune-neir` CLI parity.
  5. Explicit refusal when source model fails causal reverse synthesis (CE12) or when target basis
     violates orthogonality or LayerNorm mean-preservation (`Q 1 = 1`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any
import numpy as np

from phase8b_multilayer_causal_lm import (
    CausalTransformerLayer,
    MultiLayerCausalTransformerLM,
    certify_layer_ffn_dead_units,
)
from phase9b_das_subspace_abstraction import (
    evaluate_subspace_interchange_iia,
    make_cross_key_pairs,
)
from phase10d_algo_to_transformer_synth import (
    AlgorithmicSpec,
    export_synthesized_lm_to_neir_v2,
    synthesize_algorithm_to_transformer,
)
from phase10e_reverse_synthesis_and_sec import (
    ReverseSynthesisCertificate,
    _evaluate_non_matched_slot_control_subspace,
    count_lm_parameters,
)


class SemanticTransferRefusalError(ValueError):
    """Explicit Neural HLS refusal on uncertified source or invalid target basis/geometry."""


def make_mean_preserving_orthogonal_matrix(d: int, seed: int = 10701) -> np.ndarray:
    """Constructs a dense non-axis-aligned orthogonal matrix Q in O(d) satisfying:
      - Q^T Q = I_d  (orthogonality)
      - Q 1 = 1      (preserves coordinate mean -> exact LayerNorm equivariance: LN(x Q) = LN(x) Q).
    """
    if d < 3:
        raise ValueError(f"d must be >= 3, got {d}")
    rng = np.random.default_rng(seed)
    ones = np.ones((d, 1), dtype=np.float64) / np.sqrt(float(d))
    # Build orthonormal basis B = [ones, V] where V spans 1^perp
    rand_mat = rng.normal(size=(d, d))
    rand_mat[:, 0] = ones[:, 0]
    b, _ = np.linalg.qr(rand_mat)
    # Ensure first column aligns with +ones
    if float(b[:, 0] @ ones[:, 0]) < 0.0:
        b[:, 0] = -b[:, 0]
    # Random orthogonal rotation R_sub inside (d-1)-dim subspace 1^perp
    r_sub, _ = np.linalg.qr(rng.normal(size=(d - 1, d - 1)))
    block = np.eye(d, dtype=np.float64)
    block[1:, 1:] = r_sub
    q = b @ block @ b.T
    return q


def validate_mean_preserving_orthogonal(q: np.ndarray, tol: float = 1.0e-10) -> None:
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise SemanticTransferRefusalError(f"Basis matrix Q must be square, got {q.shape}")
    d = q.shape[0]
    ortho_err = float(np.max(np.abs(q.T @ q - np.eye(d))))
    if ortho_err > tol:
        raise SemanticTransferRefusalError(f"Basis Q is not orthogonal (err={ortho_err:.3e} > {tol})")
    ones = np.ones((d,), dtype=np.float64)
    mean_err = float(np.max(np.abs(q @ ones - ones)))
    if mean_err > tol:
        raise SemanticTransferRefusalError(
            f"Basis Q violates LayerNorm mean-preservation Q 1 = 1 (err={mean_err:.3e} > {tol})"
        )


def _widen_and_deepen_lm(
    base_model: MultiLayerCausalTransformerLM,
    target_d_model: int,
    target_n_layers: int,
    target_d_ff: int,
) -> MultiLayerCausalTransformerLM:
    """Embeds a synthesized LM into a wider (`target_d_model >= base.d_model`) and deeper
    (`target_n_layers >= len(base.layers)`) architecture with exact functional preservation,
    appending clean zero-initialized residual layers with globally dead FFN lanes."""
    d0 = base_model.d_model
    ff0 = base_model.d_ff
    if target_d_model < d0:
        raise SemanticTransferRefusalError(
            f"target_d_model={target_d_model} < required base d_model={d0}"
        )
    if target_n_layers < len(base_model.layers):
        raise SemanticTransferRefusalError(
            f"target_n_layers={target_n_layers} < required base layers={len(base_model.layers)}"
        )
    if target_d_ff < ff0:
        raise SemanticTransferRefusalError(f"target_d_ff={target_d_ff} < required base d_ff={ff0}")

    v = base_model.vocab_size
    t = base_model.seq_len
    tok_emb = np.zeros((v, target_d_model), dtype=np.float64)
    tok_emb[:, :d0] = base_model.tok_emb
    pos_emb = np.zeros((t, target_d_model), dtype=np.float64)
    pos_emb[:, :d0] = base_model.pos_emb

    new_layers: list[CausalTransformerLayer] = []
    for lay in base_model.layers:
        w_q = np.zeros((1, target_d_model, target_d_model), dtype=np.float64)
        w_k = np.zeros((1, target_d_model, target_d_model), dtype=np.float64)
        w_v = np.zeros((1, target_d_model, target_d_model), dtype=np.float64)
        w_o = np.zeros((1, target_d_model, target_d_model), dtype=np.float64)
        w_q[0, :d0, :d0] = lay.w_q[0]
        w_k[0, :d0, :d0] = lay.w_k[0]
        w_v[0, :d0, :d0] = lay.w_v[0]
        w_o[0, :d0, :d0] = lay.w_o[0]

        w_1 = np.zeros((target_d_model, target_d_ff), dtype=np.float64)
        b_1 = np.full((target_d_ff,), -10.0, dtype=np.float64)
        w_2 = np.zeros((target_d_ff, target_d_model), dtype=np.float64)
        b_2 = np.zeros((target_d_model,), dtype=np.float64)
        w_1[:d0, :ff0] = lay.w_1
        b_1[:ff0] = lay.b_1
        w_2[:ff0, :d0] = lay.w_2
        b_2[:d0] = lay.b_2

        new_layers.append(
            CausalTransformerLayer(
                d_model=target_d_model,
                n_heads=1,
                d_ff=target_d_ff,
                eps=lay.eps,
                reserved_dead_ffn_idx=None,
                w_q=w_q,
                w_k=w_k,
                w_v=w_v,
                w_o=w_o,
                w_1=w_1,
                b_1=b_1,
                w_2=w_2,
                b_2=b_2,
            )
        )

    # Append clean residual pass-through layers (zero attn, globally dead FFN lanes)
    for _ in range(target_n_layers - len(base_model.layers)):
        new_layers.append(
            CausalTransformerLayer(
                d_model=target_d_model,
                n_heads=1,
                d_ff=target_d_ff,
                eps=base_model.eps,
                reserved_dead_ffn_idx=None,
                w_q=np.zeros((1, target_d_model, target_d_model), dtype=np.float64),
                w_k=np.zeros((1, target_d_model, target_d_model), dtype=np.float64),
                w_v=np.zeros((1, target_d_model, target_d_model), dtype=np.float64),
                w_o=np.zeros((1, target_d_model, target_d_model), dtype=np.float64),
                w_1=np.zeros((target_d_model, target_d_ff), dtype=np.float64),
                b_1=np.full((target_d_ff,), -10.0, dtype=np.float64),
                w_2=np.zeros((target_d_ff, target_d_model), dtype=np.float64),
                b_2=np.zeros((target_d_model,), dtype=np.float64),
            )
        )

    w_lm = np.zeros((target_d_model, v), dtype=np.float64)
    w_lm[:d0, :] = base_model.w_lm
    return MultiLayerCausalTransformerLM(
        vocab_size=v,
        seq_len=t,
        d_model=target_d_model,
        n_heads=1,
        d_ff=target_d_ff,
        eps=base_model.eps,
        tok_emb=tok_emb,
        pos_emb=pos_emb,
        layers=new_layers,
        w_lm=w_lm,
        b_lm=base_model.b_lm.copy(),
    )


def rotate_lm_residual_basis(
    model: MultiLayerCausalTransformerLM, q: np.ndarray
) -> MultiLayerCausalTransformerLM:
    """Applies an exact mean-preserving orthogonal basis change `h' = h Q` (`Q^T Q = I, Q 1 = 1`)
    across all residual states, attention projections, FFN layers, and LM readout."""
    validate_mean_preserving_orthogonal(q)
    if q.shape[0] != model.d_model:
        raise SemanticTransferRefusalError(
            f"Basis Q dim {q.shape[0]} != model.d_model {model.d_model}"
        )
    rot = copy.deepcopy(model)
    rot.tok_emb = rot.tok_emb @ q
    rot.pos_emb = rot.pos_emb @ q
    for lay in rot.layers:
        for h in range(lay.n_heads):
            lay.w_q[h] = q.T @ lay.w_q[h]
            lay.w_k[h] = q.T @ lay.w_k[h]
            lay.w_v[h] = q.T @ lay.w_v[h]
            lay.w_o[h] = lay.w_o[h] @ q
        lay.w_1 = q.T @ lay.w_1
        lay.w_2 = lay.w_2 @ q
        lay.b_2 = lay.b_2 @ q
    rot.w_lm = q.T @ rot.w_lm
    return rot


@dataclass
class SemanticTransferArtifact:
    source_spec: AlgorithmicSpec
    target_model: MultiLayerCausalTransformerLM
    basis_q: np.ndarray
    rotated_value_subspace_u: np.ndarray
    neir_doc: dict[str, Any]
    neir_raw: str


def transfer_s2_to_target_architecture(
    source_cert: ReverseSynthesisCertificate,
    target_d_model: int = 24,
    target_n_layers: int = 3,
    target_d_ff: int = 48,
    basis_seed: int = 10701,
    basis_q: np.ndarray | None = None,
) -> SemanticTransferArtifact:
    """Transfers a causally certified S2 specification from a source model into a strictly
    different target architecture (different width, depth, and dense orthogonal basis Q)."""
    if source_cert.status != "certified" or source_cert.recovered_spec is None:
        raise SemanticTransferRefusalError(
            f"Cannot transfer from uncertified source model: {source_cert.refusal_reason}"
        )
    spec = source_cert.recovered_spec
    base_art = synthesize_algorithm_to_transformer(spec)
    wider_deeper = _widen_and_deepen_lm(
        base_art.model,
        target_d_model=target_d_model,
        target_n_layers=target_n_layers,
        target_d_ff=target_d_ff,
    )
    q = (
        basis_q
        if basis_q is not None
        else make_mean_preserving_orthogonal_matrix(target_d_model, seed=basis_seed)
    )
    target_model = rotate_lm_residual_basis(wider_deeper, q)

    # Value subspace in rotated coordinates: U_rot = Q^T U_std
    v = spec.vocab_size
    u_std = np.zeros((target_d_model, v), dtype=np.float64)
    for i in range(v):
        u_std[i, i] = 1.0
    u_rot = q.T @ u_std

    neir_doc, neir_raw = export_synthesized_lm_to_neir_v2(
        target_model,
        fn_name=f"transferred_{spec.kind}_L{target_n_layers}_d{target_d_model}",
    )
    return SemanticTransferArtifact(
        source_spec=spec,
        target_model=target_model,
        basis_q=q,
        rotated_value_subspace_u=u_rot,
        neir_doc=neir_doc,
        neir_raw=neir_raw,
    )


def evaluate_transferred_subspace_iia(
    target_model: MultiLayerCausalTransformerLM,
    eval_xs: np.ndarray,
    spec: AlgorithmicSpec,
    u_basis: np.ndarray,
) -> tuple[float, float]:
    """Evaluates cross-key causal IIA and non-matched slot control in Layer 0 of a multi-layer
    (L >= 2) target model under orthonormal subspace `u_basis`."""
    eval_ys = np.zeros_like(eval_xs)
    eval_ys[:, -1] = np.array([spec.eval_spec(eval_xs[i]) for i in range(eval_xs.shape[0])], dtype=np.int64)
    pairs = make_cross_key_pairs(eval_xs, eval_ys, max_pairs=64)

    n_pairs = (target_model.seq_len - 2) // 2
    iia_hits = 0
    ctrl_hits = 0
    for base_seq, src_seq, bpos, spos, v_base, v_src in pairs:
        _, bc = target_model.forward_with_cache(base_seq[None, :])
        _, sc = target_model.forward_with_cache(src_seq[None, :])

        # 1. Counterfactual interchange at matched value slot in Layer 0
        h_int = bc["layer_caches"][0]["h2"].copy()
        delta = sc["layer_caches"][0]["h2"][0, spos, :] - h_int[0, bpos, :]
        h_int[0, bpos, :] += (delta @ u_basis) @ u_basis.T
        h = h_int
        for lay in target_model.layers[1:]:
            h, _ = lay.forward_with_cache(h)
        logits = h @ target_model.w_lm + target_model.b_lm
        if int(np.argmax(logits[0, -1, :])) == v_src:
            iia_hits += 1

        # 2. Control interchange at non-matched value slot
        matched_slot = (bpos - 1) // 2
        other_slot = (matched_slot + 1) % n_pairs
        ctrl_pos = 2 * other_slot + 1
        h_ctrl = bc["layer_caches"][0]["h2"].copy()
        delta_c = sc["layer_caches"][0]["h2"][0, spos, :] - h_ctrl[0, ctrl_pos, :]
        h_ctrl[0, ctrl_pos, :] += (delta_c @ u_basis) @ u_basis.T
        hc = h_ctrl
        for lay in target_model.layers[1:]:
            hc, _ = lay.forward_with_cache(hc)
        logits_c = hc @ target_model.w_lm + target_model.b_lm
        if int(np.argmax(logits_c[0, -1, :])) == v_base:
            ctrl_hits += 1

    return iia_hits / float(len(pairs)), ctrl_hits / float(len(pairs))


def post_transfer_rotated_override_patch(
    art: SemanticTransferArtifact,
    v_trigger: int,
    v_target: int,
    lane_idx: int = 0,
) -> tuple[MultiLayerCausalTransformerLM, dict[str, Any], str]:
    """Applies a Phase 10f conditional override (`if val == v_trigger -> v_target`) directly inside
    the final layer of the ROTATED, WIDER, DEEPER transferred model (`Q` basis) with 0 grad steps."""
    patched = copy.deepcopy(art.target_model)
    final_layer_idx = len(patched.layers) - 1
    lay = patched.layers[final_layer_idx]
    dead_lanes = certify_layer_ffn_dead_units(lay)
    if lane_idx not in dead_lanes:
        raise SemanticTransferRefusalError(f"Lane {lane_idx} is not certified dead in final layer")

    v = patched.vocab_size
    t = patched.seq_len
    d = patched.d_model
    pos_last_dim = 2 * v + (t - 1)

    # Construct standard-basis gate & writeout vectors, then map into rotated basis via Q^T / Q
    w1_std = np.zeros((d,), dtype=np.float64)
    w1_std[v_trigger] = 1.0
    w1_std[pos_last_dim] = 2.0
    w2_std = np.zeros((d,), dtype=np.float64)
    w2_std[v_trigger] = -25.0
    w2_std[v_target] = +25.0

    lay.w_1[:, lane_idx] = art.basis_q.T @ w1_std
    lay.b_1[lane_idx] = -2.2
    lay.w_2[lane_idx, :] = w2_std @ art.basis_q

    neir_doc, neir_raw = export_synthesized_lm_to_neir_v2(
        patched,
        fn_name=f"transferred_override_{v_trigger}_to_{v_target}_L{len(patched.layers)}_d{d}",
    )
    return patched, neir_doc, neir_raw
