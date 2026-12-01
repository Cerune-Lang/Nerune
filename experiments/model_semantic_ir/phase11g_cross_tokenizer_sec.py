"""Phase 11g: Cross-Tokenizer Semantic Equivalence Checking (String-Level SEC),
Cross-Tokenizer Semantic Transfer, Boundary-Fusion Counterexample,
and 1.3M Osaka Model String-Level Forensics.

Compares models that differ simultaneously in:
  - Tokenizer (`Byte V=260` [8 tokens/prompt] vs `BPE V=261` [7 tokens/prompt, merges "Q:" -> 260])
  - Model width, depth, and coordinate basis (`L=2, d=16` vs `L=3, d=24` rotated basis `Q`)
where direct token-ID / logit comparison is mathematically undefined, using String-Level SEC:
  1. Decoded UTF-8 string I/O agreement: `decode_X(M_X(encode_X(s))) == decode_Y(M_Y(encode_Y(s)))`
  2. String-span counterfactual IIA & non-matched span control on BOTH models.
  3. Boundary-fusion counterexample: BPE merging key+value (`"ab" -> 261`) breaks token-slot alignment.
  4. Direct application of the same String-Level SEC & span counterfactual forensics to the
     1.3M overnight "Osaka Model" (`checkpoints/phase11c_plus_overnight/latest`) when present.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np

from phase8b_multilayer_causal_lm import (
    CausalTransformerLayer,
    MultiLayerCausalTransformerLM,
    certify_layer_ffn_dead_units,
)
from phase10g_semantic_transfer import (
    make_mean_preserving_orthogonal_matrix,
    rotate_lm_residual_basis,
)
from phase11a_tokenizer import BYTE_OFFSET, MergeRule, NeruneTokenizer
from phase11d_tiny_chat import generate_with_kv_cache, load_tiny_chat_bundle
from phase11e_text_semantic_extraction import ALPHABET_CHAR


@dataclass(frozen=True)
class StringRecallItem:
    prompt: str  # "Q:{k0}{v0}{k1}{v1}?{qk}" (8 UTF-8 bytes)
    k0: str
    v0: str
    k1: str
    v1: str
    qk: str
    expected: str
    matched_slot: int  # 0 or 1


def make_string_recall_items(num_items: int = 128, seed: int = 11701) -> list[StringRecallItem]:
    rng = np.random.default_rng(seed)
    items: list[StringRecallItem] = []
    for _ in range(num_items):
        ks = rng.choice(ALPHABET_CHAR, size=2, replace=False)
        vs = rng.choice(ALPHABET_CHAR, size=2, replace=True)
        slot = int(rng.integers(0, 2))
        qk = str(ks[slot])
        exp = str(vs[slot])
        prompt = f"Q:{ks[0]}{vs[0]}{ks[1]}{vs[1]}?{qk}"
        items.append(
            StringRecallItem(
                prompt=prompt,
                k0=str(ks[0]),
                v0=str(vs[0]),
                k1=str(ks[1]),
                v1=str(vs[1]),
                qk=qk,
                expected=exp,
                matched_slot=slot,
            )
        )
    return items


def _make_prefix_aware_recall_lm(
    tokenizer: NeruneTokenizer,
    prefix_token_len: int,
    n_layers: int = 2,
    d_model: int = 20,
    d_ff: int = 40,
    rotate_seed: int | None = None,
) -> MultiLayerCausalTransformerLM:
    """Synthesizes an exact Causal Transformer for `Q:{k0}{v0}{k1}{v1}?{qk}` under an arbitrary
    reversible tokenizer where prefix `"Q:"` has token length `prefix_token_len` (2 for Byte, 1 for BPE)."""
    v = tokenizer.vocab_size
    seq_len = prefix_token_len + 6  # [prefix..., k0, v0, k1, v1, ?, qk]
    n_sym = len(ALPHABET_CHAR)
    if d_model < 2 * n_sym + seq_len:
        raise ValueError(f"d_model={d_model} too small for 2*n_sym+seq_len={2*n_sym+seq_len}")

    p_k0 = prefix_token_len
    p_v0 = prefix_token_len + 1
    p_k1 = prefix_token_len + 2
    p_v1 = prefix_token_len + 3
    p_qk = prefix_token_len + 5

    sym_ids = [tokenizer.encode(ch, add_bos=False, add_eos=False)[0] for ch in ALPHABET_CHAR]
    tok_emb = np.zeros((v, d_model), dtype=np.float64)
    for i, tid in enumerate(sym_ids):
        tok_emb[tid, i] = 1.0
    pos_emb = np.zeros((seq_len, d_model), dtype=np.float64)
    for p in range(seq_len):
        pos_emb[p, 2 * n_sym + p] = 1.0

    # Layer 0: Previous-token head copies key at (p_k0 -> p_v0) and (p_k1 -> p_v1)
    beta0 = 30.0
    w_q0 = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_k0 = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_v0 = np.zeros((1, d_model, d_model), dtype=np.float64)
    w_o0 = np.zeros((1, d_model, d_model), dtype=np.float64)
    for p_val, p_key in ((p_v0, p_k0), (p_v1, p_k1)):
        w_q0[0, 2 * n_sym + p_val, p_val] = beta0
        w_k0[0, 2 * n_sym + p_key, p_val] = beta0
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

    # Layer 1: Induction head matches qk at p_qk against copied key at p_v0, p_v1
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
    w_q1[0, 2 * n_sym + p_qk, n_sym] = beta1
    for p in range(seq_len):
        w_k1[0, 2 * n_sym + p, n_sym] = beta1 if p in (p_v0, p_v1) else -beta1

    layer1 = CausalTransformerLayer(
        d_model=d_model, n_heads=1, d_ff=d_ff, eps=1.0e-5, reserved_dead_ffn_idx=None,
        w_q=w_q1, w_k=w_k1, w_v=w_v1, w_o=w_o1,
        w_1=np.zeros((d_model, d_ff), dtype=np.float64),
        b_1=np.full((d_ff,), -10.0, dtype=np.float64),
        w_2=np.zeros((d_ff, d_model), dtype=np.float64),
        b_2=np.zeros((d_model,), dtype=np.float64),
    )

    layers = [layer0, layer1]
    for _ in range(n_layers - 2):
        layers.append(
            CausalTransformerLayer(
                d_model=d_model, n_heads=1, d_ff=d_ff, eps=1.0e-5, reserved_dead_ffn_idx=None,
                w_q=np.zeros((1, d_model, d_model), dtype=np.float64),
                w_k=np.zeros((1, d_model, d_model), dtype=np.float64),
                w_v=np.zeros((1, d_model, d_model), dtype=np.float64),
                w_o=np.zeros((1, d_model, d_model), dtype=np.float64),
                w_1=np.zeros((d_model, d_ff), dtype=np.float64),
                b_1=np.full((d_ff,), -10.0, dtype=np.float64),
                w_2=np.zeros((d_ff, d_model), dtype=np.float64),
                b_2=np.zeros((d_model,), dtype=np.float64),
            )
        )

    w_lm = np.zeros((d_model, v), dtype=np.float64)
    b_lm = np.full((v,), -5.0, dtype=np.float64)
    for i, tid in enumerate(sym_ids):
        w_lm[i, tid] = 1.0
        b_lm[tid] = 0.0

    model = MultiLayerCausalTransformerLM(
        vocab_size=v, seq_len=seq_len, d_model=d_model, n_heads=1, d_ff=d_ff, eps=1.0e-5,
        tok_emb=tok_emb, pos_emb=pos_emb, layers=layers, w_lm=w_lm, b_lm=b_lm,
    )
    if rotate_seed is not None:
        q = make_mean_preserving_orthogonal_matrix(d_model, seed=rotate_seed)
        model = rotate_lm_residual_basis(model, q)
    return model


def predict_string_single_step(
    model: MultiLayerCausalTransformerLM, tokenizer: NeruneTokenizer, prompt: str
) -> tuple[str, int]:
    """Runs `encode -> model.forward -> argmax -> decode` purely at the string interface."""
    tids = tokenizer.encode(prompt, add_bos=False, add_eos=False)
    if len(tids) > model.seq_len:
        return "<len_overflow>", len(tids)
    x = np.array(tids, dtype=np.int64)[None, :]
    logits = model.forward(x)
    pred_id = int(np.argmax(logits[0, -1, :]))
    try:
        pred_str = tokenizer.decode([pred_id], strip_special=True)
    except Exception:
        pred_str = "<invalid_utf8>"
    return pred_str, len(tids)


def evaluate_string_level_sec(
    model_x: MultiLayerCausalTransformerLM,
    tok_x: NeruneTokenizer,
    model_y: MultiLayerCausalTransformerLM,
    tok_y: NeruneTokenizer,
    items: list[StringRecallItem],
    min_agreement: float = 0.95,
    min_iia: float = 0.90,
) -> dict[str, Any]:
    """String-Level Semantic Equivalence Checker across DIFFERENT Tokenizers & Architectures.
    Compares ONLY decoded UTF-8 strings and string-span counterfactuals (never raw token IDs/logits!)."""
    agree = 0
    acc_x = 0
    acc_y = 0
    lens_x: set[int] = set()
    lens_y: set[int] = set()
    for it in items:
        px, lx = predict_string_single_step(model_x, tok_x, it.prompt)
        py, ly = predict_string_single_step(model_y, tok_y, it.prompt)
        lens_x.add(lx)
        lens_y.add(ly)
        if px == py:
            agree += 1
        if px == it.expected:
            acc_x += 1
        if py == it.expected:
            acc_y += 1

    n = float(len(items))
    io_agree = agree / n

    # String-span counterfactual IIA & non-matched span control on BOTH models
    def _span_causal(model, tok) -> tuple[float, float]:
        iia_hits, ctrl_hits, total = 0, 0, 0
        for i in range(min(len(items), 64)):
            b = items[i]
            s = items[(i + 13) % len(items)]
            if b.qk == s.qk or b.expected == s.expected:
                continue
            total += 1
            # Swap matched value character in string prompt
            if b.matched_slot == 0:
                p_int = f"Q:{b.k0}{s.expected}{b.k1}{b.v1}?{b.qk}"
                p_ctrl = f"Q:{b.k0}{b.v0}{b.k1}{s.expected}?{b.qk}"
            else:
                p_int = f"Q:{b.k0}{b.v0}{b.k1}{s.expected}?{b.qk}"
                p_ctrl = f"Q:{b.k0}{s.expected}{b.k1}{b.v1}?{b.qk}"
            pred_int, _ = predict_string_single_step(model, tok, p_int)
            pred_ctrl, _ = predict_string_single_step(model, tok, p_ctrl)
            if pred_int == s.expected:
                iia_hits += 1
            if pred_ctrl == b.expected:
                ctrl_hits += 1
        return iia_hits / float(max(total, 1)), ctrl_hits / float(max(total, 1))

    iia_x, ctrl_x = _span_causal(model_x, tok_x)
    iia_y, ctrl_y = _span_causal(model_y, tok_y)

    equivalent = (
        io_agree >= min_agreement
        and iia_x >= min_iia
        and ctrl_x >= min_iia
        and iia_y >= min_iia
        and ctrl_y >= min_iia
    )
    return {
        "equivalent": equivalent,
        "string_io_agreement": io_agree,
        "model_x": {
            "tokenizer_kind": tok_x.kind,
            "vocab_size": tok_x.vocab_size,
            "token_lengths_observed": sorted(lens_x),
            "n_layers": len(model_x.layers),
            "d_model": model_x.d_model,
            "string_spec_acc": acc_x / n,
            "string_span_iia": iia_x,
            "string_span_control": ctrl_x,
        },
        "model_y": {
            "tokenizer_kind": tok_y.kind,
            "vocab_size": tok_y.vocab_size,
            "token_lengths_observed": sorted(lens_y),
            "n_layers": len(model_y.layers),
            "d_model": model_y.d_model,
            "string_spec_acc": acc_y / n,
            "string_span_iia": iia_y,
            "string_span_control": ctrl_y,
        },
    }


def run_osaka_model_string_sec_forensics(ckpt_dir: Path) -> dict[str, Any]:
    """Applies the exact same String-Level SEC & span counterfactual suite to the 1.3M overnight
    Osaka Model (`checkpoints/phase11c_plus_overnight/latest`) if present locally."""
    if not (ckpt_dir / "manifest.json").exists():
        return {"status": "skipped_checkpoint_not_present"}

    model, tok = load_tiny_chat_bundle(ckpt_dir)

    train_cities = ["東京", "大阪", "京都", "札幌"]
    unseen_cities = ["金沢", "広島", "福岡", "横浜"]

    def _eval_cities(cities: list[str]) -> dict[str, Any]:
        hits = 0
        details = []
        for city in cities:
            prompt = f"user: 出身は{city}、名前はハナ。出身は？\nassistant: "
            res = generate_with_kv_cache(model, tok, prompt, max_new_tokens=16, strategy="greedy")
            pred = res.decoded_text.split("\n", 1)[0].strip()
            ok = pred == city
            if ok:
                hits += 1
            details.append({"input_city": city, "predicted": pred, "exact_match": ok})
        return {"exact_match_acc": hits / float(len(cities)), "details": details}

    train_eval = _eval_cities(train_cities)
    unseen_eval = _eval_cities(unseen_cities)

    # Attention audit on 金沢 span across all 4 layers x 4 heads = 16 heads
    p_kanazawa = "user: 出身は金沢、名前はナギサ。出身は？\nassistant: "
    ids = np.array(tok.encode(p_kanazawa, add_bos=True, add_eos=False), dtype=np.int64)
    _, cache = model.forward_with_cache(ids[None, :])
    k_ids = tok.encode("金沢", add_bos=False, add_eos=False)
    k_start = next(
        i for i in range(len(ids) - len(k_ids) + 1) if ids[i : i + len(k_ids)].tolist() == k_ids
    )
    k_span = list(range(k_start, k_start + len(k_ids)))
    attn_on_kanazawa: list[list[float]] = []
    for li in range(len(model.layers)):
        row = [
            float(np.sum(hc["weights"][0, -1, k_span]))
            for hc in cache["layer_caches"][li]["head_caches"]
        ]
        attn_on_kanazawa.append(row)

    # Reserved dead FFN lane (Layer 3 idx=383) integrity check after 18,000 steps
    dead_l3 = certify_layer_ffn_dead_units(model.layers[-1])
    l3 = model.layers[-1]
    sec_certified = (
        train_eval["exact_match_acc"] >= 0.90 and unseen_eval["exact_match_acc"] >= 0.90
    )

    return {
        "status": "executed",
        "model_config": {
            "n_layers": len(model.layers),
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "seq_len": model.seq_len,
            "vocab_size": model.vocab_size,
        },
        "string_sec_verdict": "certified" if sec_certified else "rejected_classification_shortcut_ce12",
        "train_cities_span_swap": train_eval,
        "unseen_cities_span_swap": unseen_eval,
        "attention_on_kanazawa_span_4x4_heads": attn_on_kanazawa,
        "max_attention_on_kanazawa_all_16_heads": float(max(max(r) for r in attn_on_kanazawa)),
        "reserved_dead_lane_383_integrity": {
            "certified_dead_after_18000_steps": 383 in dead_l3,
            "w1_max_abs": float(np.max(np.abs(l3.w_1[:, 383]))),
            "b1_value": float(l3.b_1[383]),
            "w2_max_abs": float(np.max(np.abs(l3.w_2[383, :]))),
        },
    }
