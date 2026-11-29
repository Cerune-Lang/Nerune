"""Phase 9a: High-Level Semantic IR via Causal Abstraction (Geiger et al. 2025)
on a 2-Layer Induction / Associative-Recall Causal Transformer LM.

Contrasts two 2-layer Causal Transformer LMs with identical architecture:
  1. Aligned Induction-Head LM (Constructed Circuit):
     - Layer 0 Head 0 = Previous-Token Head (copies k_i into value slot 2i+1)
     - Layer 1 Head 0 = Lookup Head (matches query_k against bound k_i and reads v_i)
     -> Achieves 100% held-out accuracy AND ~100% Interchange Intervention Accuracy (IIA)
        against the human-readable algorithm `associative_recall(pairs, query_k) -> v[slot]`.
  2. Memorized Small-Data LM (96-seq trained, 100% train acc):
     - Achieves 100% training accuracy on the 96 training sequences,
       YET fails Causal Abstraction (low IIA) — empirically demonstrating Counterexample CE12
       (behavioral mimicry on training data != faithful causal abstraction).
"""

from __future__ import annotations

import numpy as np

from phase8b_multilayer_causal_lm import (
    CausalTransformerLayer,
    MultiLayerCausalTransformerLM,
    make_induction_recall_dataset,
    make_multilayer_causal_lm,
    train_induction_lm,
)


def find_match_slot(seq: np.ndarray) -> int:
    """High-level specification helper: returns pair index i in {0..n_pairs-1} where k_i == q_k."""
    q_k = int(seq[-1])
    n_pairs = (len(seq) - 2) // 2
    for i in range(n_pairs):
        if int(seq[2 * i]) == q_k:
            return i
    raise ValueError(f"Query key {q_k} not found in keys of sequence {seq}")


def make_aligned_induction_head_lm(
    vocab_size: int = 8, seq_len: int = 8
) -> MultiLayerCausalTransformerLM:
    """Constructs an exact 2-layer Pre-Norm Causal Transformer realizing the Induction Head
    circuit (Elhage et al. 2021 / Olsson et al. 2022) in dedicated orthogonal subspaces:
      d_model = 2 * vocab_size + seq_len:
        [0 : V]           : token one-hot subspace (current token k_i, v_i, or query_k)
        [V : 2V]          : previous-token key subspace (written by Layer 0 Head 0)
        [2V : 2V + T]     : positional one-hot subspace
    """
    v = vocab_size
    t = seq_len
    d_model = 2 * v + t
    d_ff = 2 * d_model
    n_heads = 1
    d_h = d_model

    tok_emb = np.zeros((v, d_model), dtype=np.float64)
    for i in range(v):
        tok_emb[i, i] = 1.0
    pos_emb = np.zeros((t, d_model), dtype=np.float64)
    for p in range(t):
        pos_emb[p, 2 * v + p] = 1.0

    # Layer 0: Head 0 attends sharply from position p to position p-1 (for p >= 1)
    # and copies token subspace [0:V] into prev-key subspace [V:2V].
    beta_l0 = 30.0
    w_q0 = np.zeros((1, d_model, d_h), dtype=np.float64)
    w_k0 = np.zeros((1, d_model, d_h), dtype=np.float64)
    w_v0 = np.zeros((1, d_model, d_h), dtype=np.float64)
    w_o0 = np.zeros((1, d_h, d_model), dtype=np.float64)
    for p in range(1, t - 1, 2):
        # Query at odd value position p (2i+1) matches Key at preceding even key position p-1 (2i)
        w_q0[0, 2 * v + p, p] = beta_l0
        w_k0[0, 2 * v + (p - 1), p] = beta_l0
    # Copy token subspace [0:V] -> [V:2V] with strong amplitude so LayerNorm preserves signal
    for i in range(v):
        w_v0[0, i, i] = 1.0
        w_o0[0, i, v + i] = 3.0

    layer0 = CausalTransformerLayer(
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        eps=1.0e-5,
        reserved_dead_ffn_idx=None,
        w_q=w_q0,
        w_k=w_k0,
        w_v=w_v0,
        w_o=w_o0,
        w_1=np.zeros((d_model, d_ff), dtype=np.float64),
        b_1=np.full((d_ff,), -10.0, dtype=np.float64),
        w_2=np.zeros((d_ff, d_model), dtype=np.float64),
        b_2=np.zeros((d_model,), dtype=np.float64),
    )

    # Layer 1: Head 0 matches query's current token [0:V] against each position's
    # copied prev-key subspace [V:2V], and writes the attended position's token [0:V]
    # (which is v_i at value position 2i+1!) into [0:V] with large gain for LM readout.
    beta_l1 = 30.0
    w_q1 = np.zeros((1, d_model, d_h), dtype=np.float64)
    w_k1 = np.zeros((1, d_model, d_h), dtype=np.float64)
    w_v1 = np.zeros((1, d_model, d_h), dtype=np.float64)
    w_o1 = np.zeros((1, d_h, d_model), dtype=np.float64)
    for i in range(v):
        w_q1[0, i, i] = beta_l1
        w_k1[0, v + i, i] = beta_l1
        w_v1[0, i, i] = 1.0
        w_o1[0, i, i] = 10.0
    # Gate Layer-1 lookup onto odd value-slot positions (2i+1) using positional subspace
    w_q1[0, 2 * v + (t - 1), v] = beta_l1
    for p in range(t):
        w_k1[0, 2 * v + p, v] = beta_l1 if (p % 2 == 1 and p < t - 1) else -beta_l1

    layer1 = CausalTransformerLayer(
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        eps=1.0e-5,
        reserved_dead_ffn_idx=None,
        w_q=w_q1,
        w_k=w_k1,
        w_v=w_v1,
        w_o=w_o1,
        w_1=np.zeros((d_model, d_ff), dtype=np.float64),
        b_1=np.full((d_ff,), -10.0, dtype=np.float64),
        w_2=np.zeros((d_ff, d_model), dtype=np.float64),
        b_2=np.zeros((d_model,), dtype=np.float64),
    )

    w_lm = np.zeros((d_model, v), dtype=np.float64)
    for i in range(v):
        w_lm[i, i] = 1.0

    return MultiLayerCausalTransformerLM(
        vocab_size=v,
        seq_len=t,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        eps=1.0e-5,
        tok_emb=tok_emb,
        pos_emb=pos_emb,
        layers=[layer0, layer1],
        w_lm=w_lm,
        b_lm=np.zeros((v,), dtype=np.float64),
    )


def discover_induction_head_roles(
    model: MultiLayerCausalTransformerLM, xs: np.ndarray
) -> dict:
    """Automatically scores Layer-0 Previous-Token heads and Layer-1 Value-Lookup heads."""
    _, cache = model.forward_with_cache(xs)
    n_pairs = (xs.shape[1] - 2) // 2
    n_heads = model.n_heads

    l0_prev_scores: list[float] = []
    for h in range(n_heads):
        w = cache["layer_caches"][0]["head_caches"][h]["weights"]
        vals = [float(np.mean(w[:, 2 * i + 1, 2 * i])) for i in range(n_pairs)]
        l0_prev_scores.append(float(np.mean(vals)))

    l1_lookup_scores: list[float] = []
    for h in range(n_heads):
        w = cache["layer_caches"][1]["head_caches"][h]["weights"]
        hits = []
        for b in range(xs.shape[0]):
            slot = find_match_slot(xs[b])
            hits.append(float(w[b, -1, 2 * slot + 1]))
        l1_lookup_scores.append(float(np.mean(hits)))

    return {
        "layer0_prev_token_head_scores": l0_prev_scores,
        "layer0_top_prev_token_head": int(np.argmax(l0_prev_scores)),
        "layer1_lookup_head_scores": l1_lookup_scores,
        "layer1_top_lookup_head": int(np.argmax(l1_lookup_scores)),
    }


def run_layer0_slot_interchange_intervention(
    model: MultiLayerCausalTransformerLM,
    base_seq: np.ndarray,
    src_seq: np.ndarray,
    base_pos: int,
    src_pos: int,
) -> int:
    """Geiger et al. (2025) interchange intervention on Layer-0 residual output h_L0:
    replaces ONLY h_L0[0, base_pos, :] with src's h_L0[0, src_pos, :], then runs Layer 1 + LM head."""
    _, base_cache = model.forward_with_cache(base_seq[None, :])
    _, src_cache = model.forward_with_cache(src_seq[None, :])
    h_l0 = base_cache["layer_caches"][0]["h2"].copy()
    h_l0[0, base_pos, :] = src_cache["layer_caches"][0]["h2"][0, src_pos, :]
    h_l1, _ = model.layers[1].forward_with_cache(h_l0)
    logits = h_l1 @ model.w_lm + model.b_lm
    return int(np.argmax(logits[0, -1, :]))


def evaluate_causal_abstraction(
    model: MultiLayerCausalTransformerLM, xs: np.ndarray, ys: np.ndarray, max_pairs: int = 48
) -> dict:
    """Evaluates same-key counterfactual Interchange Intervention Accuracy (IIA) against
    high-level `associative_recall(pairs, query_k) -> v[slot]`."""
    if max_pairs < 1:
        raise ValueError(f"max_pairs must be >= 1, got {max_pairs}")
    n_pairs = (xs.shape[1] - 2) // 2
    n_val_toks = model.vocab_size - 1
    n = min(xs.shape[0], max_pairs)

    matched_hits = 0
    control_preserved = 0

    for i in range(n):
        base_seq = xs[i]
        slot = find_match_slot(base_seq)
        v_base = int(ys[i, -1])
        v_src = (v_base + 1) % n_val_toks

        # Same-key counterfactual source: identical key at `slot`, new value `v_src`
        src_seq = base_seq.copy()
        src_seq[2 * slot + 1] = v_src
        pred_intervened = run_layer0_slot_interchange_intervention(
            model, base_seq, src_seq, base_pos=2 * slot + 1, src_pos=2 * slot + 1
        )
        if pred_intervened == v_src:
            matched_hits += 1

        # Negative control: alter an UNMATCHED value slot -> high-level algorithm preserves v_base
        other_slot = (slot + 1) % n_pairs
        ctrl_src = base_seq.copy()
        ctrl_src[2 * other_slot + 1] = (int(base_seq[2 * other_slot + 1]) + 1) % n_val_toks
        pred_ctrl = run_layer0_slot_interchange_intervention(
            model, base_seq, ctrl_src, base_pos=2 * other_slot + 1, src_pos=2 * other_slot + 1
        )
        if pred_ctrl == v_base:
            control_preserved += 1

    return {
        "matched_interventions": n,
        "matched_iia": matched_hits / float(n),
        "control_interventions": n,
        "control_preservation_rate": control_preserved / float(n),
    }


def format_human_readable_algorithm_report(roles: dict, ca: dict, label: str) -> str:
    l0_h = roles["layer0_top_prev_token_head"]
    l1_h = roles["layer1_top_lookup_head"]
    status = "CERTIFIED FAITHFUL" if ca["matched_iia"] >= 0.90 and ca["control_preservation_rate"] >= 0.90 else "REJECTED (UNALIGNED / CE12)"
    return (
        f"=== High-Level Semantic IR ({label}) [{status}] ===\n"
        "Candidate Algorithm:\n"
        "  fn associative_recall(pairs: [(k_i, v_i)], query_k) -> value:\n"
        f"      // Layer 0 Head {l0_h} (prev-token score={roles['layer0_prev_token_head_scores'][l0_h]:.3f})\n"
        f"      // Layer 1 Head {l1_h} (lookup score={roles['layer1_lookup_head_scores'][l1_h]:.3f})\n"
        "      slot = find_slot(i where k_i == query_k)\n"
        "      return v[slot]\n"
        "Causal Abstraction Verification (Geiger et al. 2025):\n"
        f"  Matched-slot counterfactual IIA  : {100.0 * ca['matched_iia']:.1f}% ({ca['matched_interventions']} trials)\n"
        f"  Unmatched-slot control preserved : {100.0 * ca['control_preservation_rate']:.1f}% ({ca['control_interventions']} trials)\n"
    )
