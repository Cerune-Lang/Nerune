"""Google Colab / PyTorch GPU training script for Nerune Causal Transformer LM.

Supports full 2-stage training for natural conversation at Colab GPU limits:
  - Stage 1 (Pretrain): `colab_t4_max` (~45M) or `colab_a100_max` (~125M, GPT-2 Small class)
    on streaming HuggingFace Japanese/English text corpora with deterministic BPE (`nerune-tok-v1`),
    CUDA AMP (bf16/fp16), gradient checkpointing, gradient accumulation, live `tqdm` progress bar,
    and automatic checkpointing/resume.
  - Stage 2 (Chat SFT): `--init-from-bundle <stage1_bundle> --dataset-mode hf_chat`
    fine-tunes on Japanese/English instruction & dialogue datasets formatted as
    `user: ...\nassistant: ...<EOS>` with assistant-only cross-entropy loss masking (`ignore_index=-100`),
    keeping the final-layer reserved dead FFN lane bit-exact `0.0` for Nerune Neural HLS editing.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_IR_DIR = REPO_ROOT / "experiments" / "model_semantic_ir"
if str(MODEL_IR_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_IR_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from fast_bpe import encode_bpe_fast, train_bpe_fast  # noqa: E402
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


def build_high_entropy_demo_corpus(
    n_train_docs: int = 4000, n_val_docs: int = 400, seed: int = 42
) -> tuple[list[str], list[str]]:
    """Generates a high-entropy bilingual QA/copy corpus with strictly disjoint train/val entities."""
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


def _extract_chat_pair(row: dict[str, Any]) -> tuple[str, str] | None:
    """Normalizes common HuggingFace chat/instruction schemas into `(user_text, assistant_text)`."""
    if "instruction" in row and "output" in row:
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        if not inst or not out:
            return None
        user_msg = f"{inst}\n{inp}" if inp else inst
        return user_msg, out
    if "question" in row and "answer" in row:
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or "").strip()
        return (q, a) if (q and a) else None
    if "prompt" in row and "response" in row:
        q = str(row.get("prompt") or "").strip()
        a = str(row.get("response") or "").strip()
        return (q, a) if (q and a) else None
    if "messages" in row and isinstance(row["messages"], list):
        msgs = row["messages"]
        for i in range(len(msgs) - 1):
            m0, m1 = msgs[i], msgs[i + 1]
            if isinstance(m0, dict) and isinstance(m1, dict):
                if m0.get("role") == "user" and m1.get("role") == "assistant":
                    u = str(m0.get("content") or "").strip()
                    a = str(m1.get("content") or "").strip()
                    if u and a:
                        return u, a
    return None


def load_chat_pairs_hf(args: argparse.Namespace) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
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
    pairs: list[tuple[str, str]] = []
    target_total = args.max_train_docs + args.max_val_docs
    pbar = tqdm(total=target_total, desc="Fetching HF chat", dynamic_ncols=True) if tqdm else None
    for row in ds:
        pair = _extract_chat_pair(row)
        if pair is None:
            continue
        pairs.append(pair)
        if pbar is not None:
            pbar.update(1)
        if len(pairs) >= target_total:
            break
    if pbar is not None:
        pbar.close()
    if len(pairs) < 20:
        raise RuntimeError(f"Too few chat pairs loaded from HF dataset {args.hf_dataset}: {len(pairs)}")
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_val = min(args.max_val_docs, max(10, len(pairs) // 20))
    return pairs[n_val:], pairs[:n_val]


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
        return raw_lines[n_val : n_val + args.max_train_docs], raw_lines[:n_val]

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
        pbar = tqdm(total=target_total, desc="Fetching HF docs", dynamic_ncols=True) if tqdm else None
        for row in ds:
            txt = str(row.get(args.hf_text_field, "")).strip()
            if len(txt) < 16:
                continue
            all_docs.append(txt)
            if pbar is not None:
                pbar.update(1)
            if len(all_docs) >= target_total:
                break
        if pbar is not None:
            pbar.close()
        if len(all_docs) < 20:
            raise RuntimeError(f"Too few documents loaded from HF dataset: {len(all_docs)}")
        n_val = min(args.max_val_docs, max(10, len(all_docs) // 20))
        return all_docs[n_val:], all_docs[:n_val]

    raise ValueError(f"Unsupported dataset_mode: {args.dataset_mode}")


def encode_documents_to_stream(
    tokenizer: NeruneTokenizer, docs: list[str], desc: str = "Tokenizing"
) -> np.ndarray:
    chunks: list[int] = []
    it = tqdm(docs, desc=desc, dynamic_ncols=True) if tqdm else docs
    for doc in it:
        chunks.extend(encode_bpe_fast(tokenizer, doc, add_bos=True, add_eos=True))
    return np.asarray(chunks, dtype=np.int64)


def encode_chat_pairs_for_sft(
    tokenizer: NeruneTokenizer,
    pairs: list[tuple[str, str]],
    seq_len: int,
    desc: str = "Tokenizing SFT",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Encodes `(user, assistant)` pairs as `(x, y)` with `ignore_index=-100` on user prompt tokens."""
    examples: list[tuple[np.ndarray, np.ndarray]] = []
    it = tqdm(pairs, desc=desc, dynamic_ncols=True) if tqdm else pairs
    for user_msg, asst_msg in it:
        prefix = f"user: {user_msg}\nassistant: "
        prefix_ids = encode_bpe_fast(tokenizer, prefix, add_bos=True, add_eos=False)
        reply_ids = encode_bpe_fast(tokenizer, asst_msg, add_bos=False, add_eos=True)
        full_ids = prefix_ids + reply_ids
        if len(full_ids) > seq_len + 1:
            full_ids = full_ids[: seq_len + 1]
        if len(full_ids) <= len(prefix_ids):
            continue
        x = np.full(seq_len, PAD_ID, dtype=np.int64)
        y = np.full(seq_len, -100, dtype=np.int64)
        n = len(full_ids) - 1
        x[:n] = full_ids[:-1]
        # Mask user prompt tokens (-100), train ONLY on assistant response + EOS
        asst_start = max(0, len(prefix_ids) - 1)
        y[asst_start:n] = full_ids[asst_start + 1 :]
        if np.any(y != -100):
            examples.append((x, y))
    if not examples:
        raise ValueError("No valid chat SFT examples fit within seq_len")
    return examples


def sample_stream_batch(
    stream: np.ndarray, batch_size: int, seq_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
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


def sample_sft_batch(
    examples: list[tuple[np.ndarray, np.ndarray]], batch_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    idxs = np.random.randint(0, len(examples), size=batch_size)
    x = np.stack([examples[i][0] for i in idxs], axis=0)
    y = np.stack([examples[i][1] for i in idxs], axis=0)
    return (
        torch.from_numpy(x).to(device=device, dtype=torch.long, non_blocking=True),
        torch.from_numpy(y).to(device=device, dtype=torch.long, non_blocking=True),
    )


@torch.no_grad()
def evaluate_model(
    model: NeruneCausalTransformerLM,
    val_data: Any,
    is_sft: bool,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    eval_batches: int = 16,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    accs: list[float] = []
    for _ in range(eval_batches):
        xb, yb = (
            sample_sft_batch(val_data, batch_size, device)
            if is_sft
            else sample_stream_batch(val_data, batch_size, seq_len, device)
        )
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), ignore_index=-100)
        preds = logits.argmax(dim=-1)
        valid = yb != -100
        if valid.any():
            acc = (preds[valid] == yb[valid]).float().mean().item()
        else:
            acc = 0.0
        losses.append(float(loss.item()))
        accs.append(float(acc))
    model.train()
    mean_loss = float(np.mean(losses))
    return {
        "loss": mean_loss,
        "ppl": float(math.exp(min(mean_loss, 30.0))),
        "token_acc": float(np.mean(accs)),
    }


def save_training_curve_png(history: list[dict[str, float]], out_png: Path) -> bool:
    if len(history) < 2:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    steps = [h["step"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    va_acc = [h["val_token_acc"] * 100.0 for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(steps, tr_loss, label="train_loss")
    ax1.plot(steps, va_loss, label="val_loss")
    ax1.set_title("Nerune Training & Validation Loss")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(steps, va_acc, color="tab:green", label="val_token_acc (%)")
    ax2.set_title("Validation Token Accuracy (%)")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return True


def zip_bundle(bundle_dir: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ("manifest.json", "tokenizer.ntok.json", "model_weights.npz", "history.json", "training_curve.png"):
            fpath = bundle_dir / fname
            if fpath.exists():
                zf.write(fpath, arcname=fname)
    return zip_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Nerune Causal Transformer LM on PyTorch GPU (Colab)")
    p.add_argument("--preset", choices=sorted(MODEL_PRESETS.keys()), default="colab_t4_max")
    p.add_argument("--seq-len", type=int, default=None, help="Override preset seq_len")
    p.add_argument("--tokenizer", choices=("byte", "bpe"), default="bpe")
    p.add_argument("--bpe-merges", type=int, default=2048)
    p.add_argument("--bpe-max-bytes", type=int, default=250000, help="Max UTF-8 bytes sampled for fast BPE training")
    p.add_argument("--dataset-mode", choices=("builtin_demo", "text_file", "hf", "hf_chat"), default="builtin_demo")
    p.add_argument("--text-path", type=str, default="")
    p.add_argument("--hf-dataset", type=str, default="wikimedia/wikipedia")
    p.add_argument("--hf-config", type=str, default="20231101.ja")
    p.add_argument("--hf-split", type=str, default="train")
    p.add_argument("--hf-text-field", type=str, default="text")
    p.add_argument("--max-train-docs", type=int, default=20000)
    p.add_argument("--max-val-docs", type=int, default=500)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable activation checkpointing to save VRAM")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile() on CUDA for faster GPU throughput")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--save-interval", type=int, default=500, help="Save resumable checkpoint every N steps")
    p.add_argument("--init-from-bundle", type=str, default="", help="Initialize weights + tokenizer from Stage 1 bundle")
    p.add_argument("--resume-from", type=str, default="", help="Resume training from checkpoint_latest.pt")
    p.add_argument("--export-dtype", choices=("float64", "float32"), default="float32")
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
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Nerune Colab] device={device} ({gpu_name}), amp={use_amp} ({amp_dtype if use_amp else 'fp32'})", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_sft = args.dataset_mode == "hf_chat"

    # 1. Load corpus / chat dataset
    t0 = time.perf_counter()
    if is_sft:
        train_pairs, val_pairs = load_chat_pairs_hf(args)
        print(f"[Chat SFT Corpus] train_pairs={len(train_pairs):,}, val_pairs={len(val_pairs):,} ({time.perf_counter() - t0:.1f}s)", flush=True)
        bpe_texts = [f"user: {u}\nassistant: {a}" for u, a in train_pairs[:2000]]
    else:
        train_docs, val_docs = load_corpus_documents(args)
        print(f"[Corpus] train_docs={len(train_docs):,}, val_docs={len(val_docs):,} ({time.perf_counter() - t0:.1f}s)", flush=True)
        bpe_texts = train_docs[:2000]

    # 2. Load or train Nerune tokenizer (`nerune-tok-v1`)
    init_bundle_dir = Path(args.init_from_bundle) if args.init_from_bundle else None
    if init_bundle_dir is not None:
        tok_raw = (init_bundle_dir / "tokenizer.ntok.json").read_text(encoding="utf-8")
        tokenizer = NeruneTokenizer.from_json(tok_raw)
        print(f"[Tokenizer] Loaded from init bundle: {init_bundle_dir}", flush=True)
    elif args.tokenizer == "byte":
        tokenizer = NeruneTokenizer.byte_tokenizer()
    else:
        # Cap BPE training sample by UTF-8 byte budget so 2048-4096 merges finish quickly on CPU
        bpe_sample: list[str] = []
        sampled_bytes = 0
        for txt in bpe_texts:
            b = txt.encode("utf-8", errors="strict")
            if sampled_bytes + len(b) > args.bpe_max_bytes and bpe_sample:
                break
            bpe_sample.append(txt)
            sampled_bytes += len(b)
        print(
            f"[Tokenizer] Fast incremental BPE ({args.bpe_merges} merges) on "
            f"{len(bpe_sample)} docs ({sampled_bytes:,} UTF-8 bytes)...",
            flush=True,
        )
        tokenizer = train_bpe_fast(bpe_sample, num_merges=args.bpe_merges, show_progress=True)

    tok_doc, tok_canonical_json = tokenizer.to_canonical_dict_and_json()
    print(
        f"[Tokenizer] kind={tokenizer.kind}, vocab_size={tokenizer.vocab_size}, "
        f"digest={tok_doc['content_digest_sha256']}",
        flush=True,
    )

    # 3. Build PyTorch Nerune model
    if init_bundle_dir is not None:
        init_manifest = json.loads((init_bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        mc = init_manifest["model_config"]
        cfg = NeruneModelConfig(
            vocab_size=mc["vocab_size"],
            seq_len=mc["seq_len"],
            d_model=mc["d_model"],
            n_heads=mc["n_heads"],
            d_ff=mc["d_ff"],
            n_layers=mc["n_layers"],
            eps=mc.get("eps", 1e-5),
            tie_weights=mc.get("tie_weights", True),
            reserve_final_dead_ffn_lane=(mc.get("reserved_dead_ffn_idx") is not None),
        )
    else:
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

    # Encode dataset
    if is_sft:
        train_data: Any = encode_chat_pairs_for_sft(tokenizer, train_pairs, cfg.seq_len, desc="Tokenizing SFT train")
        val_data: Any = encode_chat_pairs_for_sft(tokenizer, val_pairs, cfg.seq_len, desc="Tokenizing SFT val")
        print(f"[SFT Data] train_examples={len(train_data):,}, val_examples={len(val_data):,}", flush=True)
    else:
        train_data = encode_documents_to_stream(tokenizer, train_docs, desc="Tokenizing train")
        val_data = encode_documents_to_stream(tokenizer, val_docs, desc="Tokenizing val")
        print(f"[Tokens] train_tokens={len(train_data):,}, val_tokens={len(val_data):,}", flush=True)

    model = NeruneCausalTransformerLM(cfg, grad_checkpoint=args.grad_checkpoint).to(device)
    if init_bundle_dir is not None:
        with np.load(init_bundle_dir / "model_weights.npz") as wdata:
            model.load_from_numpy_weights({k: wdata[k] for k in wdata.files})
        print(f"[Init] Loaded Stage 1 weights from {init_bundle_dir}", flush=True)

    eff_tokens_per_step = args.batch_size * args.grad_accum * cfg.seq_len
    print(
        f"[Model] L={cfg.n_layers}, d={cfg.d_model}, H={cfg.n_heads}, d_ff={cfg.d_ff}, T={cfg.seq_len}, "
        f"params={model.parameter_count():,}, dead_lane={cfg.reserved_dead_ffn_idx}, "
        f"grad_ckpt={args.grad_checkpoint}, eff_tok/step={eff_tokens_per_step:,}",
        flush=True,
    )

    adamw_kwargs: dict[str, Any] = {"lr": args.lr, "weight_decay": args.weight_decay}
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)
    except (TypeError, RuntimeError):
        adamw_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    train_model: Any = model
    if args.compile and device.type == "cuda" and hasattr(torch, "compile"):
        print("[Compile] Enabling torch.compile() for GPU training loop...", flush=True)
        train_model = torch.compile(model)

    start_step = 1
    history: list[dict[str, float]] = []
    if args.resume_from:
        ckpt_path = Path(args.resume_from)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scaler_state" in ckpt and ckpt["scaler_state"] is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        if "py_rng_state" in ckpt:
            random.setstate(ckpt["py_rng_state"])
        if "np_rng_state" in ckpt:
            np.random.set_state(ckpt["np_rng_state"])
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if device.type == "cuda" and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng_state"]])
        start_step = int(ckpt["step"]) + 1
        history = list(ckpt.get("history", []))
        print(
            f"[Resume] Resumed from {ckpt_path} at step {start_step}/{args.steps} "
            f"(restored model, optimizer, AMP scaler, and Python/NumPy/Torch/CUDA RNG states)",
            flush=True,
        )

    warmup_steps = max(20, args.steps // 10)

    def lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    # 4. Training loop with live progress bar (tqdm) + ETA + VRAM
    t_train0 = time.perf_counter()
    model.train()
    step_iter = range(start_step, args.steps + 1)
    pbar = tqdm(step_iter, total=args.steps, initial=start_step - 1, desc="Nerune GPU", dynamic_ncols=True) if tqdm else None
    last_val_loss = float("nan")

    for step in (pbar if pbar is not None else step_iter):
        cur_lr = lr_for_step(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            xb, yb = (
                sample_sft_batch(train_data, args.batch_size, device)
                if is_sft
                else sample_stream_batch(train_data, args.batch_size, cfg.seq_len, device)
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = train_model(xb)
                loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), yb.reshape(-1), ignore_index=-100)
                scaled_loss = loss / float(args.grad_accum)
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            accum_loss += float(loss.item()) / float(args.grad_accum)

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            model.zero_dead_lane_grads()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            model.zero_dead_lane_grads()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.enforce_dead_lanes()

        elapsed = time.perf_counter() - t_train0
        done_steps = step - start_step + 1
        tok_per_sec = (done_steps * eff_tokens_per_step) / max(elapsed, 1e-6)
        vram_gb = (torch.cuda.memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0

        if pbar is not None:
            postfix = {
                "loss": f"{accum_loss:.3f}",
                "tok/s": f"{tok_per_sec:,.0f}",
                "vram": f"{vram_gb:.1f}G",
            }
            if not math.isnan(last_val_loss):
                postfix["val"] = f"{last_val_loss:.3f}"
            pbar.set_postfix(postfix, refresh=False)

        if step == start_step or step % args.eval_interval == 0 or step == args.steps:
            val_metrics = evaluate_model(
                train_model, val_data, is_sft, min(args.batch_size, 8), cfg.seq_len, device,
                use_amp=use_amp, amp_dtype=amp_dtype,
            )
            last_val_loss = val_metrics["loss"]
            eta_s = (elapsed / max(done_steps, 1)) * max(0, args.steps - step)
            rec = {
                "step": float(step),
                "train_loss": accum_loss,
                "val_loss": val_metrics["loss"],
                "val_ppl": val_metrics["ppl"],
                "val_token_acc": val_metrics["token_acc"],
                "lr": cur_lr,
                "tok_per_sec": tok_per_sec,
            }
            history.append(rec)
            msg = (
                f"step {step:5d}/{args.steps} ({100.0*step/args.steps:5.1f}%) | "
                f"train={accum_loss:.4f} | val={val_metrics['loss']:.4f} "
                f"(ppl={val_metrics['ppl']:.2f}, acc={val_metrics['token_acc']*100:.1f}%) | "
                f"{tok_per_sec:,.0f} tok/s | ETA {eta_s/60.0:.1f}m"
            )
            if pbar is not None:
                pbar.write(msg)
            else:
                print(msg, flush=True)

        if args.save_interval > 0 and step % args.save_interval == 0 and step < args.steps:
            ckpt_out = out_dir / "checkpoint_latest.pt"
            torch.save(
                {
                    "step": step,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict() if scaler.is_enabled() else None,
                    "py_rng_state": random.getstate(),
                    "np_rng_state": np.random.get_state(),
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                    "history": history,
                },
                ckpt_out,
            )

    if pbar is not None:
        pbar.close()

    # 5. Save history & plot learning curve
    (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    plotted = save_training_curve_png(history, out_dir / "training_curve.png")
    if plotted:
        print(f"[Plot] Saved training curve to {out_dir / 'training_curve.png'}", flush=True)

    # 6. Export to `nerune-tiny-chat-bundle-v1`
    export_info = export_nerune_bundle(
        model=model,
        tokenizer_doc=tok_doc,
        tokenizer_canonical_json=tok_canonical_json,
        bundle_dir=out_dir,
        export_dtype=args.export_dtype,
        training_metadata={
            "source": "colab_pytorch_gpu",
            "stage": "chat_sft" if is_sft else "pretrain",
            "preset": args.preset,
            "gpu": gpu_name,
            "dataset_mode": args.dataset_mode,
            "hf_dataset": args.hf_dataset if args.dataset_mode in ("hf", "hf_chat") else None,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "tokens_seen": int(args.steps * eff_tokens_per_step),
            "final_metrics": history[-1] if history else {},
        },
    )
    print(f"[Export] Saved Nerune bundle ({args.export_dtype}) to {out_dir}", flush=True)
    print(f"         weights_sha256={export_info['weights_sha256']}", flush=True)

    # 7. Verify local NumPy KV-Cache parity & generate a sample response
    np_model, np_tok = load_tiny_chat_bundle(out_dir)
    probe_prompt = "user: こんにちは！あなたの名前を教えてください。\nassistant: " if is_sft else "日本の歴史において"
    kv_check = verify_kv_cache_vs_uncached_parity(np_model, np_tok, probe_prompt, max_new_tokens=6)
    gen = generate_with_kv_cache(
        np_model, np_tok, probe_prompt, max_new_tokens=48, strategy="top_p", top_p=0.9, temperature=0.7
    )
    print(f"[Parity] Local NumPy KV-Cache max_abs_logit_diff={kv_check['max_abs_logit_diff']:.3e}", flush=True)
    print(f"[Sample] {probe_prompt!r} -> {gen.decoded_text!r} (stop={gen.stop_reason})", flush=True)

    if args.zip_out:
        zp = zip_bundle(out_dir, out_dir.with_suffix(".zip"))
        print(f"[Zip] Packaged bundle at {zp} ({zp.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
