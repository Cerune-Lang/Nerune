"""Local Nerune Bundle Inspector, CE12 Causal Auditor, and Interactive Chat CLI.

Pure NumPy (zero PyTorch dependency). Loads any `nerune-tiny-chat-bundle-v1` directory
or `.zip` archive exported from Google Colab (`colab/nerune_colab_train.py`) or local
Nerune training (`phase11d_tiny_chat.save_tiny_chat_bundle`).

Subcommands:
  inspect <bundle_dir_or_zip>   Verify SHA-256 digests, architecture, dead-lane integrity, KV-Cache parity
  audit   <bundle_dir_or_zip>   Run unseen-entity CE12 shortcut & attention audit (detects Osaka-model collapse)
  chat    <bundle_dir_or_zip>   Run one-shot (`--prompt`) or interactive local `TinyChatSession`
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Iterator
import zipfile

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase11a_tokenizer import PAD_ID, NeruneTokenizer  # noqa: E402
from phase11d_tiny_chat import (  # noqa: E402
    TinyChatSession,
    generate_with_kv_cache,
    load_tiny_chat_bundle,
    verify_kv_cache_vs_uncached_parity,
)
from phase8b_multilayer_causal_lm import MultiLayerCausalTransformerLM  # noqa: E402


@contextmanager
def open_bundle_dir(path: Path) -> Iterator[Path]:
    """Yields a bundle directory, transparently extracting `.zip` archives into a temp dir."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Bundle path not found: {p}")
    if p.is_dir():
        yield p
        return
    if p.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(prefix="nerune_bundle_") as td:
            td_path = Path(td)
            with zipfile.ZipFile(p, "r") as zf:
                zf.extractall(td_path)
            if (td_path / "manifest.json").exists():
                yield td_path
                return
            # Handle zip containing a single nested folder
            subdirs = [d for d in td_path.iterdir() if d.is_dir() and (d / "manifest.json").exists()]
            if len(subdirs) == 1:
                yield subdirs[0]
                return
            raise ValueError(f"Zip archive {p} does not contain manifest.json at root or single subdir")
    raise ValueError(f"Expected bundle directory or .zip archive, got: {p}")


def check_reserved_dead_lane(model: MultiLayerCausalTransformerLM, lane_idx: int | None = None) -> dict[str, Any]:
    """Checks whether the final layer's reserved dead FFN lane has exact zero contribution.

    A ReLU FFN lane `idx` is strictly dead (exact 0.0 contribution to all outputs) when
    `w_1[:, idx] == 0.0`, `w_2[idx, :] == 0.0`, and `b_1[idx] <= 0.0` (either `0.0` as in
    PyTorch Colab export or `-50.0` as in `make_multilayer_causal_lm`).
    """
    final_layer = model.layers[-1]
    idx = (final_layer.d_ff - 1) if lane_idx is None else lane_idx
    if idx < 0 or idx >= final_layer.d_ff:
        raise ValueError(f"Invalid dead lane index {idx} for d_ff={final_layer.d_ff}")
    w1_max = float(np.max(np.abs(final_layer.w_1[:, idx])))
    b1_val = float(final_layer.b_1[idx])
    w2_max = float(np.max(np.abs(final_layer.w_2[idx, :])))
    intact = (w1_max == 0.0) and (w2_max == 0.0) and (b1_val <= 0.0)
    return {
        "layer_idx": len(model.layers) - 1,
        "lane_idx": idx,
        "w1_max_abs": w1_max,
        "b1_value": b1_val,
        "w2_max_abs": w2_max,
        "intact_exact_zero": bool(intact),
    }


def inspect_bundle(path: Path) -> dict[str, Any]:
    """Loads, verifies SHA-256 integrity, checks dead lane and KV-Cache parity."""
    with open_bundle_dir(path) as bdir:
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        model, tok = load_tiny_chat_bundle(bdir)
        cfg = manifest["model_config"]
        dead_lane_idx = cfg.get("reserved_dead_ffn_idx")
        dead_lane = check_reserved_dead_lane(model, lane_idx=dead_lane_idx)
        kv_check = verify_kv_cache_vs_uncached_parity(
            model, tok, prompt="Hello Nerune", max_new_tokens=6
        )
        param_count = sum(int(arr.size) for arr in model.param_dict().values())
        return {
            "schema": manifest["schema"],
            "sha256_verified": True,
            "tokenizer_kind": tok.kind,
            "vocab_size": tok.vocab_size,
            "tokenizer_digest_sha256": manifest["tokenizer_digest_sha256"],
            "weights_sha256": manifest["weights_sha256"],
            "model_config": cfg,
            "param_count": param_count,
            "reserved_dead_lane": dead_lane,
            "kv_cache_parity": kv_check,
            "training_metadata": manifest.get("training_metadata"),
        }


def audit_bundle_ce12(path: Path) -> dict[str, Any]:
    """Runs unseen-entity in-context copying & attention audit to flag CE12 shortcut collapse."""
    with open_bundle_dir(path) as bdir:
        model, tok = load_tiny_chat_bundle(bdir)
        dead_lane = check_reserved_dead_lane(model)

        unseen_probes = [
            ("メモ: オ光=オ風。オ光は？\n答:", "オ風"),
            ("メモ: オ空=オ海。オ空は？\n答:", "オ海"),
            ("Note: Vkor=Vtan.\nQ: Vkor?\nA:", "Vtan"),
            ("Note: Vsor=Vhar.\nQ: Vsor?\nA:", "Vhar"),
        ]

        probe_results: list[dict[str, Any]] = []
        hits = 0
        max_unseen_attns: list[float] = []
        for prompt, expected in unseen_probes:
            prompt_ids = tok.encode(prompt, add_bos=True, add_eos=False)
            if len(prompt_ids) + 4 > model.seq_len:
                continue
            max_gen = min(16, model.seq_len - len(prompt_ids))
            gen = generate_with_kv_cache(model, tok, prompt, max_new_tokens=max_gen, strategy="greedy")
            matched = expected in gen.decoded_text
            if matched:
                hits += 1

            # Inspect maximum attention weight from the last prompt token onto the expected value span
            val_ids = tok.encode(expected, add_bos=False, add_eos=False)
            val_start = -1
            for i in range(len(prompt_ids) - len(val_ids) + 1):
                if prompt_ids[i : i + len(val_ids)] == val_ids:
                    val_start = i
                    break

            max_attn_to_val = 0.0
            if val_start >= 0 and len(prompt_ids) <= model.seq_len:
                x_arr = np.full((1, model.seq_len), PAD_ID, dtype=np.int64)
                x_arr[0, : len(prompt_ids)] = prompt_ids
                _, cache = model.forward_with_cache(x_arr)
                q_pos = len(prompt_ids) - 1
                for lay_cache in cache["layer_caches"]:
                    for hc in lay_cache["head_caches"]:
                        span_attn = hc["weights"][0, q_pos, val_start : val_start + len(val_ids)]
                        max_attn_to_val = max(max_attn_to_val, float(np.max(span_attn)))
            max_unseen_attns.append(max_attn_to_val)

            probe_results.append(
                {
                    "expected": expected,
                    "generated": gen.decoded_text,
                    "contains_expected": matched,
                    "max_attn_on_unseen_value_span": max_attn_to_val,
                }
            )

        copy_acc = hits / len(unseen_probes)
        peak_attn = max(max_unseen_attns) if max_unseen_attns else 0.0
        status = (
            "in_context_copy_observed"
            if copy_acc >= 0.5
            else ("suspect_ce12_shortcut_or_undertrained" if peak_attn < 0.05 else "partial_attention_no_exact_copy")
        )
        return {
            "audit_status": status,
            "unseen_copy_acc": copy_acc,
            "max_attn_on_unseen_value_span": peak_attn,
            "reserved_dead_lane": dead_lane,
            "probes": probe_results,
        }


def run_chat(
    path: Path,
    prompt: str | None,
    max_new_tokens: int,
    strategy: str,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    seed: int,
) -> dict[str, Any] | None:
    with open_bundle_dir(path) as bdir:
        model, tok = load_tiny_chat_bundle(bdir)
        if prompt is not None:
            res = generate_with_kv_cache(
                model,
                tok,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                strategy=strategy,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            )
            return {
                "prompt": prompt,
                "decoded_text": res.decoded_text,
                "stop_reason": res.stop_reason,
                "prefill_ms": res.prefill_ms,
                "decode_ms": res.decode_ms,
                "kv_memory_bytes": res.kv_memory_bytes,
            }

        session = TinyChatSession(model, tok, max_new_tokens=max_new_tokens)
        print("Nerune Local Tiny Chat (type 'exit' or Ctrl-C to quit)")
        while True:
            try:
                user_msg = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nbye.")
                break
            if not user_msg or user_msg.lower() in {"exit", "quit"}:
                break
            res = session.send(
                user_msg,
                strategy=strategy,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            )
            print(f"nerune> {res.decoded_text}  [{res.stop_reason}, {res.prefill_ms + res.decode_ms:.1f}ms]")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Nerune Local Bundle CLI (Inspect / CE12 Audit / Chat)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Verify SHA-256, dead lane, and KV-Cache parity")
    p_ins.add_argument("bundle", type=Path)

    p_aud = sub.add_parser("audit", help="Run unseen-entity CE12 shortcut & attention audit")
    p_aud.add_argument("bundle", type=Path)

    p_chat = sub.add_parser("chat", help="Run one-shot or interactive local Tiny Chat")
    p_chat.add_argument("bundle", type=Path)
    p_chat.add_argument("--prompt", type=str, default=None)
    p_chat.add_argument("--max-new-tokens", type=int, default=32)
    p_chat.add_argument("--strategy", choices=("greedy", "temperature", "top_k", "top_p"), default="greedy")
    p_chat.add_argument("--temperature", type=float, default=0.8)
    p_chat.add_argument("--top-k", type=int, default=None)
    p_chat.add_argument("--top-p", type=float, default=None)
    p_chat.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "inspect":
        print(json.dumps(inspect_bundle(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "audit":
        print(json.dumps(audit_bundle_ce12(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "chat":
        out = run_chat(
            args.bundle,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            strategy=args.strategy,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        )
        if out is not None:
            print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
