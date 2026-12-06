"""Hugging Face `transformers` reference numerical parity verifier for extended architectures:
Pythia-160M (`gpt_neox`), SmolLM2-135M (`llama`), and Qwen2.5-0.5B (`qwen2`).

Usage (isolated uv env with torch + transformers):
  uv run --python 3.12 --index https://download.pytorch.org/whl/cpu --index https://pypi.org/simple \
    --with torch --with transformers --with safetensors --with numpy --with scipy \
    python experiments/model_semantic_ir/verify_ext_reference_parity.py pythia-160m
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from arch_adapters_ext import LlamaSwiGLUAdapter, Pythia160MAdapter  # noqa: E402

PARITY_PROMPTS = [
    "Question: What is the capital of Mars?\nAnswer:",
    "Protocol: What is the codename of Project Orion?\nAnswer:",
    "The quick brown fox jumps over the lazy",
    "In Python, a function is defined with the keyword",
    "Alice's book wasn't on the shelf; it's in Bob's backpack.",
]


def verify_model_parity(target_key: str) -> dict[str, Any]:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    if target_key == "pythia-160m":
        mdir = REPO_ROOT / "artifacts" / "models" / "pythia-160m"
        np_model: Any = Pythia160MAdapter(mdir)
    elif target_key == "smollm2-135m":
        mdir = REPO_ROOT / "artifacts" / "models" / "smollm2-135m"
        np_model = LlamaSwiGLUAdapter(mdir, model_id="HuggingFaceTB/SmolLM2-135M", tok_family="gpt2")
    elif target_key == "qwen2.5-0.5b":
        mdir = REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b"
        np_model = LlamaSwiGLUAdapter(mdir, model_id="Qwen/Qwen2.5-0.5B", tok_family="qwen2")
    else:
        raise ValueError(f"Unknown target_key `{target_key}`")

    hf_tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
    hf_model = AutoModelForCausalLM.from_pretrained(str(mdir), local_files_only=True, dtype=torch.float32)
    hf_model.eval()

    all_tok_exact = True
    max_logit_diff = 0.0
    top1_hits = 0
    top5_hits = 0
    checks = []

    prompts = list(PARITY_PROMPTS)
    if target_key == "qwen2.5-0.5b":
        prompts.append("織田信長について教えてください。")

    for p in prompts:
        np_ids = np_model.encode(p)
        hf_ids = hf_tok.encode(p, add_special_tokens=False)
        tok_ok = np_ids == hf_ids
        all_tok_exact = all_tok_exact and tok_ok

        # Run forward on identical token IDs (`hf_ids`) so numerical parity is decoupled from any regex edge case
        np_logits, _ = np_model.forward(hf_ids)
        with torch.no_grad():
            hf_logits = hf_model(torch.tensor([hf_ids], dtype=torch.long)).logits[0].cpu().numpy()

        d_all = float(np.max(np.abs(np_logits - hf_logits)))
        d_last = float(np.max(np.abs(np_logits[-1] - hf_logits[-1])))
        cos_last = float(
            np.dot(np_logits[-1].astype(np.float64), hf_logits[-1].astype(np.float64))
            / (np.linalg.norm(np_logits[-1].astype(np.float64)) * np.linalg.norm(hf_logits[-1].astype(np.float64)))
        )
        np_t5 = [int(i) for i in np.argsort(np_logits[-1])[-5:][::-1]]
        hf_t5 = [int(i) for i in np.argsort(hf_logits[-1])[-5:][::-1]]
        t1_ok = np_t5[0] == hf_t5[0]
        t5_ok = np_t5 == hf_t5
        top1_hits += int(t1_ok)
        top5_hits += int(t5_ok)
        max_logit_diff = max(max_logit_diff, d_all)
        checks.append(
            {
                "prompt": p,
                "n_tokens": len(hf_ids),
                "tokenizer_exact_match": tok_ok,
                "max_abs_logits_diff": d_all,
                "last_logits_diff": d_last,
                "last_logits_cosine": cos_last,
                "top1_match": t1_ok,
                "top5_match": t5_ok,
                "top1_token": hf_tok.decode([hf_t5[0]]),
            }
        )

    out = {
        "target_key": target_key,
        "model_id": np_model.model_id,
        "revision": np_model.revision,
        "reference_versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "n_prompts": len(prompts),
        "all_tokenizer_exact_match": all_tok_exact,
        "top1_exact_match_count": top1_hits,
        "top5_exact_match_count": top5_hits,
        "max_abs_logits_diff_global": max_logit_diff,
        "forward_parity_passed": bool(top1_hits == len(prompts) and top5_hits == len(prompts) and max_logit_diff < 5e-3),
        "checks": checks,
    }
    out_path = THIS_DIR / f"observations_{target_key.replace('-', '_').replace('.', '_')}_parity.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    key = sys.argv[1]
    res = verify_model_parity(key)
    print(
        json.dumps(
            {
                "target_key": res["target_key"],
                "all_tokenizer_exact_match": res["all_tokenizer_exact_match"],
                "top1": f"{res['top1_exact_match_count']}/{res['n_prompts']}",
                "top5": f"{res['top5_exact_match_count']}/{res['n_prompts']}",
                "max_abs_logits_diff_global": res["max_abs_logits_diff_global"],
                "forward_parity_passed": res["forward_parity_passed"],
            },
            indent=2,
        )
    )
