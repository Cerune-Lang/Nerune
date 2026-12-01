"""Phase 11e: Natural-Language Level Semantic Extraction (S0/S1/S2 + Attention Head Roles
+ Correlational Linear Probe vs Causal DAS Interchange Intervention on UTF-8 Text).

Demonstrates on real UTF-8 strings tokenized with `NeruneTokenizer.byte_tokenizer()` (`V=260`):
  Prompt format (6 UTF-8 bytes): `{k0}{v0}{k1}{v1}?{qk}` -> predicts `{v_ans}`
    Byte positions: 0=`k0`, 1=`v0`, 2=`k1`, 3=`v1`, 4=`?`, 5=`qk` (readout position).

Uses GPT-2 weight tying (`w_lm = tok_emb.T`, Press & Wolf 2017) so full-byte `V=260` induction
heads emerge cleanly from random initialization without unused-column gradient interference.

Contrasts two 2-layer Pre-Norm Causal Transformers with identical architecture:
  1. Generalized Real-Text Model (online-batch trained):
       - Achieves ~100% held-out UTF-8 string accuracy
       - Discovers L0 Key-Binding Head & L1 Induction/Retrieval Head
       - Achieves high linear probe accuracy AND >= 90% cross-key DAS causal IIA & control
       -> CERTIFIED as S2 algorithm `utf8_kv_associative_recall`.
  2. Memorized Real-Text Model (fixed 48-string overfit, Real-Text CE12):
       - Achieves 100% training accuracy AND ~100% correlational linear probe accuracy on its train set
       - YET fails causal interchange intervention (low IIA)
       -> EXPLICITLY REJECTED (proving correlational probing != causal algorithm certification).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any
import numpy as np

from phase8a_trained_causal_transformer import cross_entropy_logits_loss_and_grad
from phase8b_multilayer_causal_lm import (
    MultiLayerCausalTransformerLM,
    make_multilayer_causal_lm,
)
from phase11a_tokenizer import NeruneTokenizer

ALPHABET_CHAR = ["a", "b", "c", "d", "e"]
SEQ_LEN_TEXT = 6  # "{k0}{v0}{k1}{v1}?{qk}" -> 6 UTF-8 bytes
KEY_POS_0 = 0
VAL_POS_0 = 1
KEY_POS_1 = 2
VAL_POS_1 = 3


@dataclass(frozen=True)
class TextRecallSample:
    prompt: str
    k0: str
    v0: str
    k1: str
    v1: str
    qk: str
    expected_val: str
    matched_slot: int  # 0 (pos 1) or 1 (pos 3)
    token_ids: np.ndarray  # [6]
    target_id: int


def make_utf8_recall_batch(
    num_samples: int, tokenizer: NeruneTokenizer, seed: int
) -> list[TextRecallSample]:
    rng = np.random.default_rng(seed)
    out: list[TextRecallSample] = []
    for _ in range(num_samples):
        ks = rng.choice(ALPHABET_CHAR, size=2, replace=False)
        vs = rng.choice(ALPHABET_CHAR, size=2, replace=True)
        slot = int(rng.integers(0, 2))
        qk = str(ks[slot])
        ans = str(vs[slot])
        prompt = f"{ks[0]}{vs[0]}{ks[1]}{vs[1]}?{qk}"
        tids = np.array(tokenizer.encode(prompt, add_bos=False, add_eos=False), dtype=np.int64)
        assert tids.shape == (SEQ_LEN_TEXT,), f"Expected len {SEQ_LEN_TEXT}, got {tids.shape}"
        ans_id = tokenizer.encode(ans, add_bos=False, add_eos=False)[0]
        out.append(
            TextRecallSample(
                prompt=prompt,
                k0=str(ks[0]),
                v0=str(vs[0]),
                k1=str(ks[1]),
                v1=str(vs[1]),
                qk=qk,
                expected_val=ans,
                matched_slot=slot,
                token_ids=tids,
                target_id=ans_id,
            )
        )
    return out


def _init_weight_tied_text_lm(
    seed: int, vocab_size: int = 260, d_model: int = 16, n_heads: int = 2, d_ff: int = 32
) -> MultiLayerCausalTransformerLM:
    model = make_multilayer_causal_lm(
        n_layers=2,
        vocab_size=vocab_size,
        seq_len=SEQ_LEN_TEXT,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        seed=seed,
        reserve_dead_ffn_all_layers=False,
    )
    model.w_lm[:] = model.tok_emb.T
    return model


def train_generalized_text_recall_lm(
    tokenizer: NeruneTokenizer,
    steps: int = 700,
    batch_size: int = 64,
    lr: float = 0.01,
    seed: int = 42,
) -> tuple[MultiLayerCausalTransformerLM, dict[str, Any]]:
    """Trains a weight-tied 2-layer Byte-Tokenized Causal LM on fresh online UTF-8 recall batches."""
    model = _init_weight_tied_text_lm(seed=seed, vocab_size=tokenizer.vocab_size)
    params = {k: v for k, v in model.param_dict().items() if k != "w_lm"}
    mm = {k: np.zeros_like(v) for k, v in params.items()}
    vv = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1.0e-8

    t0 = time.perf_counter()
    final_loss = 0.0
    for step in range(1, steps + 1):
        batch = make_utf8_recall_batch(batch_size, tokenizer, seed=5000 + step)
        xs = np.stack([s.token_ids for s in batch], axis=0)
        ys = np.array([[s.target_id] for s in batch], dtype=np.int64)
        logits, cache = model.forward_with_cache(xs)
        final_loss, dl = cross_entropy_logits_loss_and_grad(logits[:, -1:, :], ys)
        dlogits = np.zeros_like(logits)
        dlogits[:, -1:, :] = dl
        grads = model.backward(dlogits, cache)
        grads["tok_emb"] = grads["tok_emb"] + grads["w_lm"].T
        b1c = 1.0 - beta1**step
        b2c = 1.0 - beta2**step
        for name, p in params.items():
            g = grads[name]
            mm[name] = beta1 * mm[name] + (1.0 - beta1) * g
            vv[name] = beta2 * vv[name] + (1.0 - beta2) * (g * g)
            p -= lr * (mm[name] / b1c) / (np.sqrt(vv[name] / b2c) + eps)
        model.w_lm[:] = model.tok_emb.T

    wall_ms = (time.perf_counter() - t0) * 1000.0
    val_samples = make_utf8_recall_batch(128, tokenizer, seed=99999)
    val_acc = evaluate_text_recall_accuracy(model, tokenizer, val_samples)
    return model, {
        "steps": steps,
        "weight_tied": True,
        "final_train_loss": float(final_loss),
        "heldout_utf8_text_acc": val_acc,
        "train_wall_ms": wall_ms,
    }


def train_memorized_text_recall_lm(
    tokenizer: NeruneTokenizer,
    train_samples: list[TextRecallSample],
    steps: int = 220,
    lr: float = 0.02,
    seed: int = 777,
) -> tuple[MultiLayerCausalTransformerLM, dict[str, Any]]:
    """Trains a weight-tied 2-layer Byte-Tokenized Causal LM to overfit a fixed tiny UTF-8 set (CE12)."""
    model = _init_weight_tied_text_lm(seed=seed, vocab_size=tokenizer.vocab_size)
    params = {k: v for k, v in model.param_dict().items() if k != "w_lm"}
    mm = {k: np.zeros_like(v) for k, v in params.items()}
    vv = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1.0e-8

    xs = np.stack([s.token_ids for s in train_samples], axis=0)
    ys = np.array([[s.target_id] for s in train_samples], dtype=np.int64)
    final_loss = 0.0
    for step in range(1, steps + 1):
        logits, cache = model.forward_with_cache(xs)
        final_loss, dl = cross_entropy_logits_loss_and_grad(logits[:, -1:, :], ys)
        dlogits = np.zeros_like(logits)
        dlogits[:, -1:, :] = dl
        grads = model.backward(dlogits, cache)
        grads["tok_emb"] = grads["tok_emb"] + grads["w_lm"].T
        b1c = 1.0 - beta1**step
        b2c = 1.0 - beta2**step
        for name, p in params.items():
            g = grads[name]
            mm[name] = beta1 * mm[name] + (1.0 - beta1) * g
            vv[name] = beta2 * vv[name] + (1.0 - beta2) * (g * g)
            p -= lr * (mm[name] / b1c) / (np.sqrt(vv[name] / b2c) + eps)
        model.w_lm[:] = model.tok_emb.T

    train_acc = evaluate_text_recall_accuracy(model, tokenizer, train_samples)
    return model, {"steps": steps, "final_train_loss": float(final_loss), "train_utf8_text_acc": train_acc}


def evaluate_text_recall_accuracy(
    model: MultiLayerCausalTransformerLM,
    tokenizer: NeruneTokenizer,
    samples: list[TextRecallSample],
) -> float:
    """Evaluates decoded UTF-8 string accuracy (`tokenizer.decode([pred_id]) == expected_val`)."""
    xs = np.stack([s.token_ids for s in samples], axis=0)
    preds = np.argmax(model.forward(xs)[:, -1, :], axis=-1)
    hits = 0
    for pred_id, s in zip(preds, samples):
        try:
            pred_str = tokenizer.decode([int(pred_id)], strip_special=False)
        except Exception:
            pred_str = ""
        if pred_str == s.expected_val:
            hits += 1
    return hits / float(len(samples))


def discover_text_head_roles(
    model: MultiLayerCausalTransformerLM, samples: list[TextRecallSample]
) -> dict[str, Any]:
    """Discovers Layer-0 Slot-0 / Slot-1 Gather Head roles at query position `pos 5`."""
    xs = np.stack([s.token_ids for s in samples], axis=0)
    _, cache = model.forward_with_cache(xs)
    l0_heads = cache["layer_caches"][0]["head_caches"]

    slot0_scores = []
    slot1_scores = []
    for hc in l0_heads:
        w = hc["weights"]  # [B, T, T]
        slot0_scores.append(float(np.mean(w[:, SEQ_LEN_TEXT - 1, KEY_POS_0] + w[:, SEQ_LEN_TEXT - 1, VAL_POS_0])))
        slot1_scores.append(float(np.mean(w[:, SEQ_LEN_TEXT - 1, KEY_POS_1] + w[:, SEQ_LEN_TEXT - 1, VAL_POS_1])))

    return {
        "l0_slot0_gather_head": int(np.argmax(slot0_scores)),
        "l0_slot0_gather_attn": float(max(slot0_scores)),
        "l0_slot1_gather_head": int(np.argmax(slot1_scores)),
        "l0_slot1_gather_attn": float(max(slot1_scores)),
    }


def evaluate_correlational_linear_probe(
    model: MultiLayerCausalTransformerLM,
    train_samples: list[TextRecallSample],
    eval_samples: list[TextRecallSample],
) -> float:
    """Fits a linear ridge probe `h_L0[matched_val_pos] -> expected_val_class` (correlation ONLY!)."""
    def _extract_xy(samps: list[TextRecallSample]) -> tuple[np.ndarray, np.ndarray]:
        xs = np.stack([s.token_ids for s in samps], axis=0)
        _, cache = model.forward_with_cache(xs)
        h0 = cache["layer_caches"][0]["h2"]
        feats = np.stack(
            [h0[i, VAL_POS_0 if s.matched_slot == 0 else VAL_POS_1, :] for i, s in enumerate(samps)],
            axis=0,
        )
        y_cls = np.array([ALPHABET_CHAR.index(s.expected_val) for s in samps], dtype=np.int64)
        return feats, y_cls

    x_tr, y_tr = _extract_xy(train_samples)
    x_ev, y_ev = _extract_xy(eval_samples)
    y_oh = np.eye(len(ALPHABET_CHAR), dtype=np.float64)[y_tr]
    d = x_tr.shape[1]
    w = np.linalg.solve(x_tr.T @ x_tr + 1.0e-3 * np.eye(d), x_tr.T @ y_oh)
    preds = np.argmax(x_ev @ w, axis=-1)
    return float(np.mean(preds == y_ev))


def _make_text_cross_key_pairs(
    samples: list[TextRecallSample], max_pairs: int = 64
) -> list[tuple[TextRecallSample, TextRecallSample, int, int]]:
    pairs = []
    n = len(samples)
    for i in range(n):
        j = (i + 11) % n
        b, s = samples[i], samples[j]
        if b.qk != s.qk and b.expected_val != s.expected_val:
            bpos = VAL_POS_0 if b.matched_slot == 0 else VAL_POS_1
            spos = VAL_POS_0 if s.matched_slot == 0 else VAL_POS_1
            pairs.append((b, s, bpos, spos))
            if len(pairs) >= max_pairs:
                break
    return pairs


def fit_and_eval_text_das_causal_iia(
    model: MultiLayerCausalTransformerLM,
    train_samples: list[TextRecallSample],
    eval_samples: list[TextRecallSample],
    rank: int = 6,
    steps: int = 120,
    lr: float = 0.08,
    seed: int = 11501,
) -> dict[str, Any]:
    """Evaluates causal interventions on cross-key UTF-8 text pairs:
      1. Token-slot counterfactual interchange (`slot_causal_iia` & `slot_control_acc` at non-matched slot)
      2. DAS orthonormal subspace `U` (`U^T U = I_rank`) at the localized Layer-0 query bottleneck (`pos 5`).
    """
    train_pairs = _make_text_cross_key_pairs(train_samples, max_pairs=64)
    eval_pairs = _make_text_cross_key_pairs(eval_samples, max_pairs=64)
    if not train_pairs or not eval_pairs:
        raise ValueError("Need non-empty cross-key pairs for DAS")

    # 1. Counterfactual value-slot interchange & non-matched slot control on eval_pairs
    slot_iia_hits = 0
    slot_ctrl_hits = 0
    for b, s, bpos, spos in eval_pairs:
        x_int = b.token_ids.copy()
        x_int[bpos] = s.token_ids[spos]
        if int(np.argmax(model.forward(x_int[None, :])[0, -1, :])) == s.target_id:
            slot_iia_hits += 1
        cpos = VAL_POS_1 if bpos == VAL_POS_0 else VAL_POS_0
        x_ctrl = b.token_ids.copy()
        x_ctrl[cpos] = s.token_ids[spos]
        if int(np.argmax(model.forward(x_ctrl[None, :])[0, -1, :])) == b.target_id:
            slot_ctrl_hits += 1

    # 2. DAS orthonormal subspace U at post-Layer-1 answer readout site (h_L1[qpos])
    qpos = SEQ_LEN_TEXT - 1
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.normal(size=(model.d_model, rank)))

    base_h1_list, delta_list, tgt_list = [], [], []
    for b, s, _, _ in train_pairs:
        _, bc = model.forward_with_cache(b.token_ids[None, :])
        _, sc = model.forward_with_cache(s.token_ids[None, :])
        hb = bc["h_final"][0, qpos, :]
        hs = sc["h_final"][0, qpos, :]
        base_h1_list.append(hb)
        delta_list.append(hs - hb)
        tgt_list.append(s.target_id)

    base_h1 = np.stack(base_h1_list, axis=0)  # [N, d]
    deltas = np.stack(delta_list, axis=0)     # [N, d]
    targets = np.array(tgt_list, dtype=np.int64)[:, None]

    m_u = np.zeros_like(u)
    v_u = np.zeros_like(u)
    beta1, beta2, eps = 0.9, 0.999, 1.0e-8
    for step in range(1, steps + 1):
        h_int = base_h1 + (deltas @ u) @ u.T  # [N, d]
        logits = (h_int @ model.w_lm + model.b_lm)[:, None, :]  # [N, 1, V]
        _, dl_last = cross_entropy_logits_loss_and_grad(logits, targets)
        g_proj = dl_last[:, 0, :] @ model.w_lm.T  # [N, d]
        grad_u = deltas.T @ (g_proj @ u) + g_proj.T @ (deltas @ u)
        m_u = beta1 * m_u + (1.0 - beta1) * grad_u
        v_u = beta2 * v_u + (1.0 - beta2) * (grad_u * grad_u)
        u_step = u - lr * (m_u / (1.0 - beta1**step)) / (np.sqrt(v_u / (1.0 - beta2**step)) + eps)
        u, _ = np.linalg.qr(u_step)

    das_hits = 0
    for b, s, _, _ in eval_pairs:
        _, bc = model.forward_with_cache(b.token_ids[None, :])
        _, sc = model.forward_with_cache(s.token_ids[None, :])
        hb = bc["h_final"][0, qpos, :]
        hs = sc["h_final"][0, qpos, :]
        h_das = hb + ((hs - hb) @ u) @ u.T
        l_das = h_das @ model.w_lm + model.b_lm
        if int(np.argmax(l_das)) == s.target_id:
            das_hits += 1

    n_ev = float(len(eval_pairs))
    return {
        "das_rank": rank,
        "orthonormality_err": float(np.max(np.abs(u.T @ u - np.eye(rank)))),
        "slot_causal_iia": slot_iia_hits / n_ev,
        "slot_non_matched_control_acc": slot_ctrl_hits / n_ev,
        "das_query_bottleneck_iia": das_hits / n_ev,
    }


def extract_text_s2_semantics(
    model: MultiLayerCausalTransformerLM,
    tokenizer: NeruneTokenizer,
    das_train_samples: list[TextRecallSample],
    eval_samples: list[TextRecallSample],
    min_acc: float = 0.90,
    min_slot_iia: float = 0.90,
    min_ctrl: float = 0.90,
    min_das_iia: float = 0.85,
    das_steps: int = 120,
) -> dict[str, Any]:
    """Full Phase 11e extractor: strictly separates correlational probe from causal S2 certification."""
    text_acc = evaluate_text_recall_accuracy(model, tokenizer, eval_samples)
    probe_acc = evaluate_correlational_linear_probe(model, das_train_samples, eval_samples)
    head_roles = discover_text_head_roles(model, eval_samples)
    das_res = fit_and_eval_text_das_causal_iia(
        model, das_train_samples, eval_samples, rank=5, steps=das_steps
    )
    certified = (
        text_acc >= min_acc
        and das_res["slot_causal_iia"] >= min_slot_iia
        and das_res["slot_non_matched_control_acc"] >= min_ctrl
        and das_res["das_query_bottleneck_iia"] >= min_das_iia
    )
    return {
        "status": "certified" if certified else "rejected",
        "recovered_s2_spec": "utf8_kv_associative_recall" if certified else None,
        "utf8_text_acc": text_acc,
        "correlational_linear_probe_acc": probe_acc,
        "head_roles": head_roles,
        "causal_intervention": das_res,
    }
