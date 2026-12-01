"""Phase 11c+: Large-Scale Overnight Pure-Nerune (NumPy f64) Causal LM Training Pipeline.

Trains a ~1M-parameter 4-layer Pre-Norm Causal Transformer LM (`L=4, d_model=160, H=4, d_ff=320,
T=80, Byte Tokenizer V=260`) on an infinite online multilingual (EN+JA) dialogue & reasoning stream
with strictly disjoint held-out entities (zero train/val entity overlap), featuring:
  - Warmup + Cosine learning rate schedule + Global L2 gradient clipping (NaN-proof)
  - Periodic held-out evaluation: val_loss, val_ppl, val_next_token_acc, AND held-out
    exact-answer string accuracy (`val_exact_answer_acc`) via persistent KV-Cache decoding
  - Periodic SHA-256 verified bundle checkpoints (`save_tiny_chat_bundle` -> `latest/` and `best/`)
  - Explicit wall-clock budget (`--max-hours`) so overnight runs terminate cleanly and atomically
    write `observations_phase11c_plus_overnight.json` + JSONL training telemetry.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any
import numpy as np

from phase8b_multilayer_causal_lm import (
    MultiLayerCausalTransformerLM,
    make_multilayer_causal_lm,
)
from phase11a_tokenizer import EOS_ID, NeruneTokenizer, PAD_ID
from phase11c_tiny_causal_lm import (
    audit_dataset_split,
    encode_docs_to_lm_arrays,
    estimate_lm_forward_flops,
    masked_cross_entropy_loss_and_grad,
)
from phase11d_tiny_chat import (
    generate_with_kv_cache,
    save_tiny_chat_bundle,
    verify_kv_cache_vs_uncached_parity,
)


# Strictly disjoint entity pools (Train vs Held-Out Val)
TRAIN_NAMES_EN = [
    "Alice", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Heidi",
    "Ivan", "Judy", "Karl", "Liam", "Mia", "Noah", "Oscar", "Peggy",
    "Quinn", "Rosa", "Sam", "Tina", "Uma", "Victor", "Wendy", "Xander",
    "Yara", "Zack", "Ben", "Chloe", "Dan", "Ella", "Finn", "Gina",
]
VAL_NAMES_EN = ["Mona", "Nate", "Olivia", "Paul", "Ruby", "Theo", "Vera", "Will"]

TRAIN_CITIES_EN = [
    "Tokyo", "Osaka", "Kyoto", "Sapporo", "Sendai", "Kobe", "Nara", "Nagoya",
    "London", "Paris", "Berlin", "Rome", "Madrid", "Seoul", "Boston", "Austin",
]
VAL_CITIES_EN = ["Fukuoka", "Yokohama", "Hiroshima", "Lisbon", "Vienna", "Dublin"]

TRAIN_COLORS_EN = [
    "red", "blue", "green", "gold", "pink", "cyan", "lime", "navy",
    "teal", "plum", "gray", "mint",
]
VAL_COLORS_EN = ["amber", "violet", "silver", "coral"]

TRAIN_NAMES_JA = [
    "ハナ", "タロウ", "ユキ", "ケン", "ミオ", "レン", "サクラ", "リク",
    "ヒナ", "ユウト", "メイ", "ハルト", "アカリ", "ソウタ", "コハル", "カイ",
]
VAL_NAMES_JA = ["ソラ", "アオイ", "ツバサ", "ナギサ"]

TRAIN_CITIES_JA = ["東京", "大阪", "京都", "札幌", "仙台", "神戸", "奈良", "名古屋"]
VAL_CITIES_JA = ["福岡", "横浜", "広島", "金沢"]


def sample_online_dialogue_batch(
    rng: np.random.Generator,
    batch_size: int,
    split: str = "train",
) -> list[tuple[str, str, str]]:
    """Samples `(full_doc, prompt_only, expected_answer)` triples with strictly disjoint entities
    between `train` and `val`."""
    if split == "train":
        names_en, cities_en, colors_en = TRAIN_NAMES_EN, TRAIN_CITIES_EN, TRAIN_COLORS_EN
        names_ja, cities_ja = TRAIN_NAMES_JA, TRAIN_CITIES_JA
    elif split == "val":
        names_en, cities_en, colors_en = VAL_NAMES_EN, VAL_CITIES_EN, VAL_COLORS_EN
        names_ja, cities_ja = VAL_NAMES_JA, VAL_CITIES_JA
    else:
        raise ValueError(f"Unknown split {split}")

    items: list[tuple[str, str, str]] = []
    for _ in range(batch_size):
        task = int(rng.integers(0, 5))
        if task == 0:
            # EN 2-attribute associative recall (randomized attribute order!)
            n = str(rng.choice(names_en))
            c = str(rng.choice(cities_en))
            ask_name = bool(rng.integers(0, 2))
            if bool(rng.integers(0, 2)):
                ctx = f"name={n} city={c}"
            else:
                ctx = f"city={c} name={n}"
            q = "name" if ask_name else "city"
            ans = n if ask_name else c
            prompt = f"user: {ctx}; ask {q}?\nassistant: "
        elif task == 1:
            # JA 2-attribute associative recall
            n = str(rng.choice(names_ja))
            c = str(rng.choice(cities_ja))
            ask_name = bool(rng.integers(0, 2))
            if bool(rng.integers(0, 2)):
                ctx = f"名前は{n}、出身は{c}"
            else:
                ctx = f"出身は{c}、名前は{n}"
            q = "名前" if ask_name else "出身"
            ans = n if ask_name else c
            prompt = f"user: {ctx}。{q}は？\nassistant: "
        elif task == 2:
            # EN color attribute recall
            n = str(rng.choice(names_en))
            col = str(rng.choice(colors_en))
            prompt = f"user: {n} likes {col}. color?\nassistant: "
            ans = col
        elif task == 3:
            # Conditional branching rule (mode=A copies val, mode=B returns "ok")
            v = str(rng.choice(colors_en))
            if bool(rng.integers(0, 2)):
                prompt = f"user: mode=A val={v}\nassistant: "
                ans = v
            else:
                prompt = f"user: mode=B val={v}\nassistant: "
                ans = "ok"
        else:
            # 1-digit addition (hold out a+b pairs where (a+b)%5==0 and a>=4 for val)
            while True:
                a = int(rng.integers(0, 10))
                b = int(rng.integers(0, 10))
                is_val_pair = ((a + b) % 5 == 0) and (a >= 4)
                if (split == "val" and is_val_pair) or (split == "train" and not is_val_pair):
                    break
            prompt = f"user: {a} + {b} = ?\nassistant: "
            ans = str(a + b)

        full_doc = f"{prompt}{ans}\n"
        items.append((full_doc, prompt, ans))
    return items


def build_fixed_val_suite(num_docs: int = 64, seed: int = 113999) -> list[tuple[str, str, str]]:
    """Builds a deterministic deduplicated held-out validation suite."""
    rng = np.random.default_rng(seed)
    seen: set[str] = set()
    out: list[tuple[str, str, str]] = []
    while len(out) < num_docs:
        for doc, prompt, ans in sample_online_dialogue_batch(rng, batch_size=32, split="val"):
            if doc not in seen:
                seen.add(doc)
                out.append((doc, prompt, ans))
                if len(out) >= num_docs:
                    break
    return out


def evaluate_heldout_exact_answers(
    model: MultiLayerCausalTransformerLM,
    tokenizer: NeruneTokenizer,
    val_suite: list[tuple[str, str, str]],
    max_eval_gen: int = 32,
) -> dict[str, Any]:
    """Evaluates greedy KV-Cache exact-answer accuracy on unseen validation prompts."""
    hits = 0
    samples_preview: list[dict[str, str | bool]] = []
    subset = val_suite[:max_eval_gen]
    for _, prompt, expected in subset:
        res = generate_with_kv_cache(model, tokenizer, prompt, max_new_tokens=16, strategy="greedy")
        pred_line = res.decoded_text.split("\n", 1)[0].strip()
        ok = pred_line == expected
        if ok:
            hits += 1
        if len(samples_preview) < 6:
            samples_preview.append(
                {
                    "prompt": prompt,
                    "expected": expected,
                    "predicted": pred_line,
                    "exact_match": ok,
                    "stop_reason": res.stop_reason,
                }
            )
    return {
        "eval_gen_count": len(subset),
        "val_exact_answer_acc": hits / float(len(subset)),
        "samples_preview": samples_preview,
    }


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.05) -> float:
    if step <= warmup_steps:
        return base_lr * (float(step) / float(max(warmup_steps, 1)))
    progress = min(1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def run_overnight_training(
    n_layers: int = 4,
    d_model: int = 160,
    n_heads: int = 4,
    d_ff: int = 320,
    seq_len: int = 80,
    total_steps: int = 4000,
    batch_size: int = 16,
    base_lr: float = 0.004,
    warmup_steps: int = 150,
    max_grad_norm: float = 1.0,
    eval_every: int = 100,
    ckpt_every: int = 200,
    max_hours: float = 5.5,
    seed: int = 2026,
    checkpoint_dir: Path | None = None,
    obs_path: Path | None = None,
) -> dict[str, Any]:
    """Runs large-scale overnight pure-NumPy f64 Causal LM training with checkpoints & telemetry."""
    base_dir = Path(__file__).resolve().parent
    ckpt_root = checkpoint_dir or (base_dir / "checkpoints" / "phase11c_plus_overnight")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_jsonl = ckpt_root / "train_telemetry.jsonl"
    log_jsonl.write_text("", encoding="utf-8")
    out_obs = obs_path or (base_dir / "observations_phase11c_plus_overnight.json")

    tok = NeruneTokenizer.byte_tokenizer()
    val_suite = build_fixed_val_suite(num_docs=64, seed=113999)
    val_docs = [d for d, _, _ in val_suite]
    val_xs, val_ys = encode_docs_to_lm_arrays(val_docs, tok, seq_len=seq_len)

    # Audit zero overlap against a sample of 256 online train docs
    rng = np.random.default_rng(seed)
    probe_train_docs = list(dict.fromkeys(d for d, _, _ in sample_online_dialogue_batch(rng, 256, split="train")))
    split_audit = audit_dataset_split(probe_train_docs, val_docs)

    model = make_multilayer_causal_lm(
        n_layers=n_layers,
        vocab_size=tok.vocab_size,
        seq_len=seq_len,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        seed=seed,
        reserve_dead_ffn_all_layers=False,
    )
    # Apply GPT-2 / Xavier-scaled residual initialization so initial loss starts near ln(V) ~ 5.56
    init_rng = np.random.default_rng(seed)
    std = 0.02
    res_std = std / math.sqrt(2.0 * float(n_layers))
    model.tok_emb[:] = init_rng.normal(0.0, std, size=model.tok_emb.shape)
    model.pos_emb[:] = init_rng.normal(0.0, std, size=model.pos_emb.shape)
    model.w_lm[:] = init_rng.normal(0.0, std, size=model.w_lm.shape)
    model.b_lm[:] = 0.0
    for lay in model.layers:
        lay.w_q[:] = init_rng.normal(0.0, std, size=lay.w_q.shape)
        lay.w_k[:] = init_rng.normal(0.0, std, size=lay.w_k.shape)
        lay.w_v[:] = init_rng.normal(0.0, std, size=lay.w_v.shape)
        lay.w_o[:] = init_rng.normal(0.0, res_std, size=lay.w_o.shape)
        lay.w_1[:] = init_rng.normal(0.0, std, size=lay.w_1.shape)
        lay.b_1[:] = 0.0
        lay.w_2[:] = init_rng.normal(0.0, res_std, size=lay.w_2.shape)
        lay.b_2[:] = 0.0

    # Reserve final layer's last FFN lane as a certified globally dead lane for Phase 11f!
    final_lay = model.layers[-1]
    final_lay.reserved_dead_ffn_idx = d_ff - 1
    final_lay.w_1[:, d_ff - 1] = 0.0
    final_lay.b_1[d_ff - 1] = -50.0
    final_lay.w_2[d_ff - 1, :] = 0.0

    params = model.param_dict()
    param_count = int(sum(p.size for p in params.values()))
    fwd_flops = estimate_lm_forward_flops(n_layers, seq_len, d_model, d_ff, tok.vocab_size)

    mm = {k: np.zeros_like(v) for k, v in params.items()}
    vv = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1.0e-8

    t_start = time.perf_counter()
    max_wall_sec = max_hours * 3600.0
    best_val_loss = float("inf")
    best_exact_acc = -1.0
    history: list[dict[str, Any]] = []
    total_tokens_seen = 0
    steps_completed = 0
    stop_reason = "completed_total_steps"

    print(
        f"[Phase 11c+] Starting overnight training: L={n_layers}, d={d_model}, H={n_heads}, "
        f"d_ff={d_ff}, T={seq_len}, V={tok.vocab_size}, params={param_count:,} "
        f"({param_count * 8 / 1e6:.2f} MB f64), total_steps={total_steps}, max_hours={max_hours}",
        flush=True,
    )

    for step in range(1, total_steps + 1):
        elapsed = time.perf_counter() - t_start
        if elapsed >= max_wall_sec:
            stop_reason = "max_wall_hours_reached"
            break

        batch_triples = sample_online_dialogue_batch(rng, batch_size=batch_size, split="train")
        batch_docs = [d for d, _, _ in batch_triples]
        bx, by = encode_docs_to_lm_arrays(batch_docs, tok, seq_len=seq_len)

        logits, cache = model.forward_with_cache(bx)
        train_loss, dlogits, train_acc, n_valid = masked_cross_entropy_loss_and_grad(logits, by)
        total_tokens_seen += n_valid
        grads = model.backward(dlogits, cache)

        # Global L2 gradient clipping for overnight stability
        grad_sq = sum(float(np.sum(g * g)) for g in grads.values())
        grad_norm = math.sqrt(grad_sq)
        clip_scale = min(1.0, max_grad_norm / max(grad_norm, 1.0e-12))

        lr = _cosine_lr(step, total_steps, base_lr, warmup_steps)
        b1c = 1.0 - beta1**step
        b2c = 1.0 - beta2**step
        for name, p in params.items():
            g = grads[name] * clip_scale
            mm[name] = beta1 * mm[name] + (1.0 - beta1) * g
            vv[name] = beta2 * vv[name] + (1.0 - beta2) * (g * g)
            p -= lr * (mm[name] / b1c) / (np.sqrt(vv[name] / b2c) + eps)

        steps_completed = step

        if step == 1 or step % eval_every == 0 or step == total_steps:
            val_loss, _, val_acc, _ = masked_cross_entropy_loss_and_grad(model.forward(val_xs), val_ys)
            gen_eval = evaluate_heldout_exact_answers(model, tok, val_suite, max_eval_gen=32)
            elapsed_s = time.perf_counter() - t_start
            rec = {
                "step": step,
                "elapsed_sec": elapsed_s,
                "lr": lr,
                "grad_norm": grad_norm,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_ppl": float(math.exp(min(val_loss, 50.0))),
                "val_acc": val_acc,
                "val_exact_answer_acc": gen_eval["val_exact_answer_acc"],
                "total_tokens_seen": total_tokens_seen,
                "train_tokens_per_sec": total_tokens_seen / max(elapsed_s, 1.0e-9),
                "samples_preview": gen_eval["samples_preview"][:3],
            }
            history.append(rec)
            with log_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"[step {step:5d}/{total_steps} | {elapsed_s/60.0:6.2f}m] "
                f"lr={lr:.5f} train_loss={train_loss:.3f} val_loss={val_loss:.3f} "
                f"val_acc={val_acc:.3f} EXACT_ANS={gen_eval['val_exact_answer_acc']:.3f} "
                f"tok/s={rec['train_tokens_per_sec']:.0f}",
                flush=True,
            )
            if val_loss < best_val_loss or gen_eval["val_exact_answer_acc"] > best_exact_acc:
                best_val_loss = min(best_val_loss, val_loss)
                best_exact_acc = max(best_exact_acc, gen_eval["val_exact_answer_acc"])
                save_tiny_chat_bundle(model, tok, ckpt_root / "best")

        if step % ckpt_every == 0:
            save_tiny_chat_bundle(model, tok, ckpt_root / "latest")

    # Final checkpoint & KV-Cache parity check
    final_digests = save_tiny_chat_bundle(model, tok, ckpt_root / "latest")
    kv_parity = verify_kv_cache_vs_uncached_parity(model, tok, val_suite[0][1], max_new_tokens=10)
    final_val_loss, _, final_val_acc, _ = masked_cross_entropy_loss_and_grad(model.forward(val_xs), val_ys)
    final_gen_eval = evaluate_heldout_exact_answers(model, tok, val_suite, max_eval_gen=64)
    total_wall_sec = time.perf_counter() - t_start

    summary = {
        "phase": "11c_plus_overnight",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stop_reason": stop_reason,
        "steps_completed": steps_completed,
        "total_wall_sec": total_wall_sec,
        "total_tokens_seen": total_tokens_seen,
        "config": {
            "n_layers": n_layers,
            "d_model": d_model,
            "n_heads": n_heads,
            "d_ff": d_ff,
            "seq_len": seq_len,
            "vocab_size": tok.vocab_size,
            "param_count": param_count,
            "static_param_memory_bytes": param_count * 8,
            "estimated_forward_flops_per_seq": fwd_flops,
            "reserved_dead_ffn_final_layer_idx": d_ff - 1,
            "batch_size": batch_size,
            "base_lr": base_lr,
            "warmup_steps": warmup_steps,
            "seed": seed,
        },
        "dataset_split_audit": split_audit,
        "final_metrics": {
            "val_loss": final_val_loss,
            "val_ppl": float(math.exp(min(final_val_loss, 50.0))),
            "val_acc": final_val_acc,
            "val_exact_answer_acc_64": final_gen_eval["val_exact_answer_acc"],
            "best_val_loss": best_val_loss,
            "best_exact_answer_acc": best_exact_acc,
            "samples_preview": final_gen_eval["samples_preview"],
        },
        "kv_cache_parity": kv_parity,
        "latest_bundle_digests": final_digests,
        "history_tail": history[-10:],
    }
    out_obs.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[Phase 11c+ DONE] steps={steps_completed}, wall={total_wall_sec/60.0:.2f}m, "
        f"final_val_loss={final_val_loss:.3f}, final_exact_ans_64={final_gen_eval['val_exact_answer_acc']:.3f}, "
        f"kv_diff={kv_parity['max_abs_logit_diff']:.3e}, wrote {out_obs}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 11c+ Overnight Pure-Nerune LM Trainer")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.004)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=200)
    parser.add_argument("--max-hours", type=float, default=5.5)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    run_overnight_training(
        n_layers=args.n_layers,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=2 * args.d_model,
        seq_len=args.seq_len,
        total_steps=args.steps,
        batch_size=args.batch_size,
        base_lr=args.lr,
        eval_every=args.eval_every,
        ckpt_every=args.ckpt_every,
        max_hours=args.max_hours,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
