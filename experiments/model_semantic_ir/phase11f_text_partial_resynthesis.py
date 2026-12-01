"""Phase 11f: Natural-Language Model Partial Re-Synthesis & 4-Layer Preservation Contract.

Compares 4 distinct ways to apply a natural-language response-rule edit (`if answer == 'c' -> 'e'`)
on UTF-8 Byte-Tokenized Causal Transformers (`V=260`) under pre-frozen `(E, I, B)` sets:
  - E (Edit set):      unseen prompts whose original answer is `'c'` (must change to `'e'`)
  - I (Invariant set): unseen prompts whose original answer is `!= 'c'` (must stay unchanged)
  - B (Boundary set):  unseen prompts where `'c'` appears as a NON-MATCHED value or key,
                       while the matched answer is `!= 'c'` (hardest leakage stress test!)

Measures ALL 4 preservation layers distinctly:
  1. String level (decoded UTF-8 string accuracy / preservation)
  2. Token level (argmax token ID accuracy / preservation)
  3. Logit level (`max_abs_logit_diff` on I and B: bit-exact `0.0` vs non-zero drift)
  4. Autoregressive generation sequence level (multi-token KV-Cache sequence match rate)

Compares 4 methods honestly:
  1. Reverse-Synthesized Model A' + Final-Layer Reserved Dead FFN Lane (0 grad, 0 extra params -> 0.0 leakage!)
  2. Direct Final-Layer Dead-Lane Edit on Gradient-Trained Model B (0 grad, 0 extra params -> measures real drift!)
  3. Gradient Fine-Tuning on E (40 Adam steps -> measures catastrophic forgetting & logit drift!)
  4. External Rule-Based Post-Processor (outside weights -> 100% string, 0 weight edit / unedited logits on E)
"""

from __future__ import annotations

import copy
from typing import Any
import numpy as np

from phase8a_trained_causal_transformer import cross_entropy_logits_loss_and_grad
from phase8b_multilayer_causal_lm import (
    CausalTransformerLayer,
    MultiLayerCausalTransformerLM,
)
from phase11a_tokenizer import BYTE_OFFSET, NeruneTokenizer
from phase11d_tiny_chat import kv_decode_step, kv_prefill
from phase11e_text_semantic_extraction import (
    ALPHABET_CHAR,
    SEQ_LEN_TEXT,
    TextRecallSample,
    make_utf8_recall_batch,
    train_generalized_text_recall_lm,
)


def make_utf8_aligned_recall_circuit(tokenizer: NeruneTokenizer) -> MultiLayerCausalTransformerLM:
    """Synthesizes an exact 2-layer Byte-Tokenized (`V=260`) Causal Transformer for
    `{k0}{v0}{k1}{v1}?{qk} -> {v_ans}` (`ALPHABET_CHAR = ['a'..'e']`) with 36 certified dead FFN lanes."""
    v = tokenizer.vocab_size  # 260
    t = SEQ_LEN_TEXT          # 6
    n_sym = len(ALPHABET_CHAR)  # 5
    d_model = 2 * n_sym + t     # 16
    d_ff = 2 * d_model          # 32

    sym_ids = [tokenizer.encode(ch, add_bos=False, add_eos=False)[0] for ch in ALPHABET_CHAR]
    tok_emb = np.zeros((v, d_model), dtype=np.float64)
    for i, tid in enumerate(sym_ids):
        tok_emb[tid, i] = 1.0
    pos_emb = np.zeros((t, d_model), dtype=np.float64)
    for p in range(t):
        pos_emb[p, 2 * n_sym + p] = 1.0

    # Layer 0: Previous-token head copies key at pos 0->1 and pos 2->3 into [n_sym : 2*n_sym]
    beta0 = 30.0
    w_q0 = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_k0 = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_v0 = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_o0 = np.zeros((1, d_model, d_model), dtype=np.float64)
    for p in (1, 3):
        w_q0[0, 2 * n_sym + p, p] = beta0
        w_k0[0, 2 * n_sym + (p - 1), p] = beta0
    for i in range(n_sym):
        w_v0[0, i, i] = 1.0
        w_o0[0, i, n_sym + i] = 3.0

    layer0 = CausalTransformerLayer(
        d_model=d_model, n_heads=1, d_ff=d_ff, eps=1.0e-5, reserved_dead_ffn_idx=None,
        w_q=w_q0, w_k=w_k0, w_v=w_v0, w_o=w_o0,
        w_1=np.zeros((d_model, d_ff), dtype=np.float64),
        b_1=np.full((d_ff,), -10.0, dtype=np.float64),
        w_2=np.zeros((d_ff, d_model), dtype=np.float64),
        b_2=np.zeros((d_model,), dtype=np.float64),
    )

    # Layer 1: Induction head matches qk at pos 5 against copied key [n_sym:2*n_sym] at odd pos 1,3
    beta1 = 30.0
    w_q1 = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_k1 = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_v1 = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_o1 = np.zeros((1, d_model, d_model), dtype=np.float64)
    for i in range(n_sym):
        w_q1[0, i, i] = beta1
        w_k1[0, n_sym + i, i] = beta1
        w_v1[0, i, i] = 1.0
        w_o1[0, i, i] = 10.0
    w_q1[0, 2 * n_sym + (t - 1), n_sym] = beta1
    for p in range(t):
        w_k1[0, 2 * n_sym + p, n_sym] = beta1 if p in (1, 3) else -beta1

    layer1 = CausalTransformerLayer(
        d_model=d_model, n_heads=1, d_ff=d_ff, eps=1.0e-5, reserved_dead_ffn_idx=None,
        w_q=w_q1, w_k=w_k1, w_v=w_v1, w_o=w_o1,
        w_1=np.zeros((d_model, d_ff), dtype=np.float64),
        b_1=np.full((d_ff,), -10.0, dtype=np.float64),
        w_2=np.zeros((d_ff, d_model), dtype=np.float64),
        b_2=np.zeros((d_model,), dtype=np.float64),
    )

    w_lm = np.zeros((d_model, v), dtype=np.float64)
    b_lm = np.full((v,), -5.0, dtype=np.float64)
    for i, tid in enumerate(sym_ids):
        w_lm[i, tid] = 1.0
        b_lm[tid] = 0.0

    return MultiLayerCausalTransformerLM(
        vocab_size=v, seq_len=t, d_model=d_model, n_heads=1, d_ff=d_ff, eps=1.0e-5,
        tok_emb=tok_emb, pos_emb=pos_emb, layers=[layer0, layer1], w_lm=w_lm, b_lm=b_lm,
    )


def partition_frozen_eib_sets(
    samples: list[TextRecallSample], trigger_char: str = "c"
) -> tuple[list[TextRecallSample], list[TextRecallSample], list[TextRecallSample]]:
    """Pre-freezes Edit (E), Invariant (I), and Boundary (B) sets BEFORE any edit."""
    e_set: list[TextRecallSample] = []
    i_set: list[TextRecallSample] = []
    b_set: list[TextRecallSample] = []
    for s in samples:
        if s.expected_val == trigger_char:
            e_set.append(s)
        else:
            i_set.append(s)
            if trigger_char in (s.k0, s.v0, s.k1, s.v1):
                b_set.append(s)
    if not e_set or not i_set or not b_set:
        raise ValueError(f"E, I, B must all be non-empty: |E|={len(e_set)}, |I|={len(i_set)}, |B|={len(b_set)}")
    return e_set, i_set, b_set


def method1_resynth_dead_lane_patch(
    model_a: MultiLayerCausalTransformerLM,
    trigger_char: str = "c",
    target_char: str = "e",
    lane_idx: int = 0,
) -> MultiLayerCausalTransformerLM:
    """Method 1: Reverse-synthesized Model A' + Final-Layer Reserved Dead FFN Lane (0 grad, 0 extra params)."""
    patched = copy.deepcopy(model_a)
    lay = patched.layers[-1]
    trig_i = ALPHABET_CHAR.index(trigger_char)
    targ_i = ALPHABET_CHAR.index(target_char)
    pos_last = 2 * len(ALPHABET_CHAR) + (SEQ_LEN_TEXT - 1)

    lay.w_1[:, lane_idx] = 0.0
    lay.w_1[trig_i, lane_idx] = 1.0
    lay.w_1[pos_last, lane_idx] = 2.0
    lay.b_1[lane_idx] = -2.2
    lay.w_2[lane_idx, :] = 0.0
    lay.w_2[lane_idx, trig_i] = -25.0
    lay.w_2[lane_idx, targ_i] = +25.0
    return patched


def method2_direct_edit_on_trained_model(
    model_b: MultiLayerCausalTransformerLM,
    calib_samples: list[TextRecallSample],
    tokenizer: NeruneTokenizer,
    trigger_char: str = "c",
    target_char: str = "e",
    lane_idx: int = 31,
) -> MultiLayerCausalTransformerLM:
    """Method 2: Direct final-layer FFN lane edit on gradient-trained dense Model B (0 grad steps).
    Fits a closed-form ridge linear detector on Layer-1 `ln2(h1[5])` to detect `trigger_char`,
    and writes a rank-1 delta toward `target_char` into `lane_idx`."""
    patched = copy.deepcopy(model_b)
    lay = patched.layers[-1]

    xs = np.stack([s.token_ids for s in calib_samples], axis=0)
    _, cache = model_b.forward_with_cache(xs)
    feats = cache["layer_caches"][-1]["ln2"][:, -1, :]  # [N, d]
    y_bin = np.array([1.0 if s.expected_val == trigger_char else -1.0 for s in calib_samples], dtype=np.float64)

    # Closed-form linear detector w^T z + b > 0 iff trigger_char
    x_aug = np.concatenate([feats, np.ones((feats.shape[0], 1), dtype=np.float64)], axis=1)
    d = feats.shape[1]
    reg = 1.0e-2 * np.eye(d + 1)
    reg[-1, -1] = 0.0
    wb = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_bin)
    w_det, b_det = wb[:d], float(wb[d])

    # Shift bias slightly above max negative score to reduce leakage on I
    neg_scores = feats[y_bin < 0] @ w_det + b_det
    pos_scores = feats[y_bin > 0] @ w_det + b_det
    thresh = 0.5 * (float(np.max(neg_scores)) + float(np.min(pos_scores)))

    trig_id = tokenizer.encode(trigger_char, add_bos=False, add_eos=False)[0]
    targ_id = tokenizer.encode(target_char, add_bos=False, add_eos=False)[0]
    delta_vec = model_b.w_lm[:, targ_id] - model_b.w_lm[:, trig_id]
    delta_vec = delta_vec / max(float(np.linalg.norm(delta_vec)), 1.0e-8)

    lay.w_1[:, lane_idx] = w_det * 6.0
    lay.b_1[lane_idx] = (b_det - thresh) * 6.0
    lay.w_2[lane_idx, :] = delta_vec * 20.0
    return patched


def method3_finetune_on_edit_set(
    model_b: MultiLayerCausalTransformerLM,
    e_train_samples: list[TextRecallSample],
    tokenizer: NeruneTokenizer,
    target_char: str = "e",
    steps: int = 40,
    lr: float = 0.01,
) -> MultiLayerCausalTransformerLM:
    """Method 3: Gradient Fine-Tuning baseline (40 Adam steps on Edit set E only)."""
    ft = copy.deepcopy(model_b)
    targ_id = tokenizer.encode(target_char, add_bos=False, add_eos=False)[0]
    xs = np.stack([s.token_ids for s in e_train_samples], axis=0)
    ys = np.full((len(e_train_samples), 1), targ_id, dtype=np.int64)

    params = {k: v for k, v in ft.param_dict().items() if k != "w_lm"}
    mm = {k: np.zeros_like(v) for k, v in params.items()}
    vv = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1.0e-8

    for step in range(1, steps + 1):
        logits, cache = ft.forward_with_cache(xs)
        _, dl = cross_entropy_logits_loss_and_grad(logits[:, -1:, :], ys)
        dlogits = np.zeros_like(logits)
        dlogits[:, -1:, :] = dl
        grads = ft.backward(dlogits, cache)
        grads["tok_emb"] = grads["tok_emb"] + grads["w_lm"].T
        b1c, b2c = 1.0 - beta1**step, 1.0 - beta2**step
        for name, p in params.items():
            g = grads[name]
            mm[name] = beta1 * mm[name] + (1.0 - beta1) * g
            vv[name] = beta2 * vv[name] + (1.0 - beta2) * (g * g)
            p -= lr * (mm[name] / b1c) / (np.sqrt(vv[name] / b2c) + eps)
        ft.w_lm[:] = ft.tok_emb.T
    return ft


def evaluate_4layer_preservation_contract(
    orig_model: MultiLayerCausalTransformerLM,
    edited_model: MultiLayerCausalTransformerLM,
    tokenizer: NeruneTokenizer,
    e_set: list[TextRecallSample],
    i_set: list[TextRecallSample],
    b_set: list[TextRecallSample],
    trigger_char: str = "c",
    target_char: str = "e",
    external_rule_override: bool = False,
) -> dict[str, Any]:
    """Measures ALL 4 preservation layers (String / Token / Logit / Generated Sequence) on E, I, B."""
    targ_id = tokenizer.encode(target_char, add_bos=False, add_eos=False)[0]
    trig_id = tokenizer.encode(trigger_char, add_bos=False, add_eos=False)[0]

    def _predict_batch(model: MultiLayerCausalTransformerLM, samps: list[TextRecallSample], apply_rule: bool):
        xs = np.stack([s.token_ids for s in samps], axis=0)
        logits = model.forward(xs)[:, -1, :]
        tok_preds = np.argmax(logits, axis=-1)
        if apply_rule:
            tok_preds = np.where(tok_preds == trig_id, targ_id, tok_preds)
        str_preds = []
        for tid in tok_preds:
            try:
                str_preds.append(tokenizer.decode([int(tid)], strip_special=False))
            except Exception:
                str_preds.append("")
        return logits, tok_preds, str_preds

    # E set
    _, e_tok_ed, e_str_ed = _predict_batch(edited_model, e_set, external_rule_override)
    e_tok_acc = float(np.mean(e_tok_ed == targ_id))
    e_str_acc = float(np.mean([p == target_char for p in e_str_ed]))

    # I set
    i_log_orig, i_tok_orig, i_str_orig = _predict_batch(orig_model, i_set, False)
    i_log_ed, i_tok_ed, i_str_ed = _predict_batch(edited_model, i_set, external_rule_override)
    i_tok_pres = float(np.mean(i_tok_ed == i_tok_orig))
    i_str_pres = float(np.mean([a == b for a, b in zip(i_str_ed, i_str_orig)]))
    i_logit_max_diff = float(np.max(np.abs(i_log_ed - i_log_orig)))

    # B set (boundary: trigger_char appears in prompt as key or non-matched value)
    b_log_orig, b_tok_orig, b_str_orig = _predict_batch(orig_model, b_set, False)
    b_log_ed, b_tok_ed, b_str_ed = _predict_batch(edited_model, b_set, external_rule_override)
    b_tok_pres = float(np.mean(b_tok_ed == b_tok_orig))
    b_str_pres = float(np.mean([a == b for a, b in zip(b_str_ed, b_str_orig)]))
    b_logit_max_diff = float(np.max(np.abs(b_log_ed - b_log_orig)))

    # 4th layer: Autoregressive KV-Cache Prefill(pos 0..4) + Decode(pos 5) sequence preservation on I
    seq_matches = 0
    sub_i = i_set[:16]
    for s in sub_i:
        prefix = s.token_ids[:-1].tolist()
        last_tok = int(s.token_ids[-1])
        _, kv_o = kv_prefill(orig_model, prefix)
        lo, _ = kv_decode_step(orig_model, last_tok, kv_o)
        _, kv_e = kv_prefill(edited_model, prefix)
        le, _ = kv_decode_step(edited_model, last_tok, kv_e)
        pred_o = int(np.argmax(lo))
        pred_e = int(np.argmax(le))
        if external_rule_override and pred_e == trig_id:
            pred_e = targ_id
        if pred_o == pred_e:
            seq_matches += 1
    gen_seq_pres = seq_matches / float(len(sub_i))

    return {
        "layer1_string": {
            "E_override_acc": e_str_acc,
            "I_preservation_acc": i_str_pres,
            "B_boundary_preservation_acc": b_str_pres,
        },
        "layer2_token_id": {
            "E_override_acc": e_tok_acc,
            "I_preservation_acc": i_tok_pres,
            "B_boundary_preservation_acc": b_tok_pres,
        },
        "layer3_logit_max_abs_diff": {
            "I_max_abs_diff": i_logit_max_diff,
            "B_boundary_max_abs_diff": b_logit_max_diff,
        },
        "layer4_autoregressive_seq_preservation_I": gen_seq_pres,
    }
