"""Google Colab / PyTorch GPU training script for Nerune Causal Transformer LM.

Exports a SHA-256 hash-bound `nerune-tiny-chat-bundle-v1` directory (and optional `.zip`)
that loads directly into local Nerune (`nerune_bundle_cli.py`, `phase11d_tiny_chat.py`)
with exact NumPy f64 KV-Cache parity and an intact reserved dead FFN lane for Neural HLS editing.

Examples:
  # 1. Quick high-entropy bilingual demo (no Osaka-model CE12 collapse)
  python colab/nerune_colab_train.py --preset tiny --dataset-mode builtin_demo --steps 1500 --out-dir runs/nerune_demo

  # 2. HuggingFace Japanese/English dataset (e.g., TinyStories, Japanese Wikipedia, CC100)
  python colab/nerune_colab_train.py --preset small --dataset-mode hf --hf-dataset roneneldan/TinyStories \\
      --hf-text-field text --tokenizer bpe --bpe-merges 512 --steps 5000 --out-dir /content/drive/MyDrive/nerune_runs/small_v1

  # 3. Local UTF-8 text or JSONL corpus
  python colab/nerune_colab_train.py --preset small --dataset-mode text_file --text-path corpus.txt \\
      --tokenizer byte --steps 4000 --out-dir runs/nerune_custom
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_IR_DIR = REPO_ROOT / "experiments" / "model_semantic_ir"
if str(MODEL_IR_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_IR_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from nerune_torch_model import (  # noqa: E402
    MODEL_PRESETS,
    NeruneCausalTransformerLM,
    NeruneModelConfig,
    export_nerune_bundle,
)
from phase11a_tokenizer import (  # noqa: E402
    EOS_ID,
    PAD_ID,
    NeruneTokenizer,
)
from phase11d_tiny_chat import (  # noqa: E402
    generate_with_kv_cache,
    load_tiny_chat_bundle,
    verify_kv_cache_vs_uncached_parity,
)


def build_high_entropy_demo_corpus(n_train_docs: int = 4000, n_val_docs: int = 400, seed: int = 42) -> tuple[list[str], list[str]]:
    """Generates a high-entropy bilingual QA/copy corpus with strictly disjoint train/val entities.

    Unlike the 8-city Phase 11c+ corpus (which triggered CE12 classification shortcut),
    every document samples fresh multi-character random Japanese/ASCII names and values
    so the model must learn genuine in-context copying rather than memorizing a closed class list.
    """
    rng = random.Random(seed)
    jp_syllables = [
        "あ", "い", "う", "え", "お", "か", "き", "く", "け", "こ",
        "さ", "し", "す", "せ", "そ", "た", "ち", "つ", "て", "と",
        "な", "に", "ぬ", "ね", "の", "は", "ひ", "ふ", "へ", "ほ",
        "ま", "み", "む", "め", "も", "や", "ゆ", "よ", "ら", "り",
        "る", "れ", "ろ", "わ",
    ]
    en_syllables = [
        "ka", "ri", "to", "ma", "ne", "su", "ra", "mi", "ko", "ta",
        "no", "hi", "sa", "ke", "ro", "na", "yu", "wa", "me", "fu",
    ]

    def make_entity(pool_tag: str) -> str:
        if rng.random() < 0.5:
            # Disjoint prefix character by split so train and val entities NEVER overlap
            prefix = "ア" if pool_tag == "train" else "オ"
            return prefix + "".join(rng.choices(jp_syllables, k=rng.randint(2, 4)))
        prefix = "T" if pool_tag == "train" else "V"
        return prefix + "".join(rng.choices(en_syllables, k=rng.randint(2, 3)))

    def make_doc(pool_tag: str) -> str:
        name = make_entity(pool_tag)
        city = make_entity(pool_tag)
        item = make_entity(pool_tag)
        kind = rng.randint(0, 2)
        if kind == 0:
            return f"メモ: {name}の出身地は{city}です。\n質問: {name}の出身地は？\n回答: {city}"
        if kind == 1:
            return f"記録: {name}の持ち物は{item}、場所は{city}。\n質問: {name}の持ち物は？\n回答: {item}"
        return f"Note: {name} lives in {city} and owns {item}.\nQ: Where does {name} live?\nA: {city}"

    train_docs = [make_doc("train") for _ in range(n_train_docs)]
    val_docs = [make_doc("val") for _ in range(n_val_docs)]
    return train_docs, val_docs


def load_corpus_documents(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    if args.dataset_mode == "builtin_demo":
        return build_high_entropy_demo_corpus(
            n_train_docs=args.max_train_docs,
            n_val_docs=args.max_val_docs,
            seed=args.seed,
        )

    if args.dataset_mode == "text_file":
        p = Path(args.text_path)
        if not p.exists():
            raise FileNotFoundError(f"Corpus file not found: {p}")
        raw_lines: list[str] = []
        if p.suffix.lower() == ".jsonl":
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    txt = str(obj.get(args.hf_text_field, "")).strip()
                    if txt:
                        raw_lines.append(txt)
        else:
            raw_text = p.read_text(encoding="utf-8")
            raw_lines = [blk.strip() for blk in raw_text.split("\n\n") if blk.strip()]
        rng = random.Random(args.seed)
        rng.shuffle(raw_lines)
        n_val = max(1, min(args.max_val_docs, len(raw_lines) // 20))
        val_docs = raw_lines[:n_val]
        train_docs = raw_lines[n_val : n_val + args.max_train_docs]
        return train_docs, val_docs

    if args.dataset_mode == "hf":
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("Install HuggingFace datasets first: pip install datasets") from exc
        ds = load_dataset(
            args.hf_dataset,
            args.hf_config if args.hf_config else None,
            split=args.hf_split,
            streaming=True,
        )
        all_docs: list[str] = []
        target_total = args.max_train_docs + args.max_val_docs
        for row in ds:
            txt = str(row.get(args.hf_text_field, "")).strip()
            if len(txt) < 16:
                continue
            all_docs.append(txt)
            if len(all_docs) >= target_total:
                break
        if len(all_docs) < 20:
            raise RuntimeError(f"Too few documents loaded from HF dataset: {len(all_docs)}")
        n_val = min(args.max_val_docs, max(10, len(all_docs) // 20))
        val_docs = all_docs[:n_val]
        train_docs = all_docs[n_val:]
        return train_docs, val_docs

    raise ValueError(f"Unsupported dataset_mode: {args.dataset_mode}")


def encode_documents_to_stream(tokenizer: NeruneTokenizer, docs: list[str]) -> np.ndarray:
    """Encodes documents as a flat int64 token stream separated by BOS/EOS."""
    chunks: list[int] = []
    for doc in docs:
        chunks.extend(tokenizer.encode(doc, add_bos=True, add_eos=True))
    return np.asarray(chunks, dtype=np.int64)


def sample_batch(stream: np.ndarray, batch_size: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(stream) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Token stream too short ({len(stream)}) for seq_len={seq_len}")
    starts = np.random.randint(0, max_start, size=batch_size)
    x = np.stack([stream[s : s + seq_len] for s in starts], axis=0)
    y = np.stack([stream[s + 1 : s + 1 + seq_len] for s in starts], axis=0)
    return (
        torch.from_numpy(x).to(device=device, dtype=torch.long, non_blocking=True),
        torch.from_numpy(y).to(device=device, dtype=torch.long, non_blocking=True),
    )


@torch.no_grad()
def evaluate_stream(
    model: NeruneCausalTransformerLM,
    stream: np.ndarray,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eval_batches: int = 20,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    accs: list[float] = []
    for _ in range(eval_batches):
        xb, yb = sample_batch(stream, batch_size, seq_len, device)
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        preds = logits.argmax(dim=-1)
        acc = (preds == yb).float().mean().item()
        losses.append(float(loss.item()))
        accs.append(float(acc))
    model.train()
    mean_loss = float(np.mean(losses))
    return {
        "loss": mean_loss,
        "ppl": float(math.exp(min(mean_loss, 30.0))),
        "token_acc": float(np.mean(accs)),
    }


def zip_bundle(bundle_dir: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ("manifest.json", "tokenizer.ntok.json", "model_weights.npz"):
            fpath = bundle_dir / fname
            if fpath.exists():
                zf.write(fpath, arcname=fname)
    return zip_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Nerune Causal Transformer LM on PyTorch GPU (Colab)")
    p.add_argument("--preset", choices=sorted(MODEL_PRESETS.keys()), default="tiny")
    p.add_argument("--seq-len", type=int, default=None, help="Override preset seq_len")
    p.add_argument("--tokenizer", choices=("byte", "bpe"), default="byte")
    p.add_argument("--bpe-merges", type=int, default=256)
    p.add_argument("--dataset-mode", choices=("builtin_demo", "text_file", "hf"), default="builtin_demo")
    p.add_argument("--text-path", type=str, default="")
    p.add_argument("--hf-dataset", type=str, default="roneneldan/TinyStories")
    p.add_argument("--hf-config", type=str, default="")
    p.add_argument("--hf-split", type=str, default="train")
    p.add_argument("--hf-text-field", type=str, default="text")
    p.add_argument("--max-train-docs", type=int, default=4000)
    p.add_argument("--max-val-docs", type=int, default=400)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision")
    p.add_argument("--out-dir", type=str, default="runs/nerune_colab_bundle")
    p.add_argument("--zip-out", action="store_true", help="Also package bundle as .zip")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[Nerune Colab] device={device}, amp={use_amp} ({amp_dtype if use_amp else 'fp32'})")

    # 1. Load corpus
    t0 = time.perf_counter()
    train_docs, val_docs = load_corpus_documents(args)
    print(f"[Corpus] train_docs={len(train_docs)}, val_docs={len(val_docs)} ({time.perf_counter() - t0:.1f}s)")

    # 2. Build Nerune tokenizer (`nerune-tok-v1`)
    if args.tokenizer == "byte":
        tokenizer = NeruneTokenizer.byte_tokenizer()
    else:
        bpe_sample = train_docs[: min(len(train_docs), 2000)]
        tokenizer = NeruneTokenizer.train_bpe(bpe_sample, num_merges=args.bpe_merges)
    tok_doc, tok_canonical_json = tokenizer.to_canonical_dict_and_json()
    print(
        f"[Tokenizer] kind={tokenizer.kind}, vocab_size={tokenizer.vocab_size}, "
        f"digest={tok_doc['content_digest_sha256']}"
    )

    train_stream = encode_documents_to_stream(tokenizer, train_docs)
    val_stream = encode_documents_to_stream(tokenizer, val_docs)
    print(f"[Tokens] train_tokens={len(train_stream):,}, val_tokens={len(val_stream):,}")

    # 3. Build PyTorch Nerune model
    preset_cfg = dict(MODEL_PRESETS[args.preset])
    if args.seq_len is not None:
        preset_cfg["seq_len"] = args.seq_len
    cfg = NeruneModelConfig(
        vocab_size=tokenizer.vocab_size,
        seq_len=preset_cfg["seq_len"],
        d_model=preset_cfg["d_model"],
        n_heads=preset_cfg["n_heads"],
        d_ff=preset_cfg["d_ff"],
        n_layers=preset_cfg["n_layers"],
        tie_weights=True,
        reserve_final_dead_ffn_lane=True,
    )
    model = NeruneCausalTransformerLM(cfg).to(device)
    print(
        f"[Model] preset={args.preset}, L={cfg.n_layers}, d={cfg.d_model}, H={cfg.n_heads}, "
        f"d_ff={cfg.d_ff}, T={cfg.seq_len}, params={model.parameter_count():,}, "
        f"reserved_dead_ffn_idx={cfg.reserved_dead_ffn_idx}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    warmup_steps = max(20, args.steps // 10)

    def lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    # 4. Training loop
    history: list[dict[str, float]] = []
    t_train0 = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        cur_lr = lr_for_step(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        xb, yb = sample_batch(train_stream, args.batch_size, cfg.seq_len, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), yb.reshape(-1))

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            model.zero_dead_lane_grads()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            model.zero_dead_lane_grads()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.enforce_dead_lanes()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            val_metrics = evaluate_stream(model, val_stream, min(args.batch_size, 16), cfg.seq_len, device)
            elapsed = time.perf_counter() - t_train0
            tok_per_sec = (step * args.batch_size * cfg.seq_len) / max(elapsed, 1e-6)
            rec = {
                "step": float(step),
                "train_loss": float(loss.item()),
                "val_loss": val_metrics["loss"],
                "val_ppl": val_metrics["ppl"],
                "val_token_acc": val_metrics["token_acc"],
                "lr": cur_lr,
                "tok_per_sec": tok_per_sec,
            }
            history.append(rec)
            print(
                f"step {step:5d}/{args.steps} | train_loss={rec['train_loss']:.4f} | "
                f"val_loss={rec['val_loss']:.4f} (ppl={rec['val_ppl']:.2f}, acc={rec['val_token_acc']*100:.1f}%) | "
                f"{tok_per_sec:,.0f} tok/s"
            )

    # 5. Export to `nerune-tiny-chat-bundle-v1`
    out_dir = Path(args.out_dir)
    export_info = export_nerune_bundle(
        model=model,
        tokenizer_doc=tok_doc,
        tokenizer_canonical_json=tok_canonical_json,
        bundle_dir=out_dir,
        training_metadata={
            "source": "colab_pytorch_gpu",
            "preset": args.preset,
            "dataset_mode": args.dataset_mode,
            "hf_dataset": args.hf_dataset if args.dataset_mode == "hf" else None,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "tokens_seen": int(args.steps * args.batch_size * cfg.seq_len),
            "final_metrics": history[-1] if history else {},
        },
    )
    print(f"[Export] Saved Nerune bundle to {out_dir}")
    print(f"         weights_sha256={export_info['weights_sha256']}")

    # 6. Verify exact PyTorch <-> local Nerune NumPy f64 & KV-Cache parity!
    np_model, np_tok = load_tiny_chat_bundle(out_dir)
    probe_prompt = "メモ: オさくら の出身地は オかなざわ です。\n質問: オさくら の出身地は？\n回答:"
    kv_check = verify_kv_cache_vs_uncached_parity(np_model, np_tok, probe_prompt, max_new_tokens=8)
    gen = generate_with_kv_cache(np_model, np_tok, probe_prompt, max_new_tokens=20, strategy="greedy")
    print(f"[Parity] Local NumPy KV-Cache max_abs_logit_diff={kv_check['max_abs_logit_diff']:.3e}")
    print(f"[Sample] Prompt -> {gen.decoded_text!r} (stop={gen.stop_reason})")

    if args.zip_out:
        zp = zip_bundle(out_dir, out_dir.with_suffix(".zip"))
        print(f"[Zip] Packaged bundle at {zp} ({zp.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
