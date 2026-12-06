"""Numerical parity verification of Nerune's pure-NumPy GPT-2 Small engine and Byte-BPE
tokenizer against Hugging Face's official `transformers.GPT2LMHeadModel` + `GPT2Tokenizer`.

Intended to be executed in an isolated reference environment with PyTorch + transformers
(e.g. `uv run --python 3.12 --with torch --with transformers --with safetensors python ...`)
while keeping Nerune's core runtime 100% pure Python + NumPy.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from gpt2_third_party_audit import DEFAULT_GPT2_DIR, GPT2SmallNumPy, layer_norm_f32  # noqa: E402

DEFAULT_OUT_PATH = THIS_DIR / "observations_gpt2_reference_parity.json"

PARITY_PROMPTS = [
    "Protocol: What is the codename of Project Orion?\nAnswer:",
    "Question: What is the capital of Mars?\nAnswer:",
    "The quick brown fox jumps over the lazy",
    "In Python, a function is defined with the keyword",
    "Water freezes at zero degrees Celsius under standard atmospheric pressure.",
    "Alice's book wasn't on the shelf; it's in Bob's backpack, isn't it?",
    "def fib(n):\n    return 1 if n <= 1 else fib(n - 1) + fib(n - 2)\n",
    "Tokyo, London, and New York are major financial centers in 2026.",
]

PARITY_PROSE = [
    "During the autumn expedition, the geological survey team collected core samples from three basalt ridges near the dried lakebed.",
    "Modern compilers separate target-independent intermediate representations from backend code generation so optimization passes remain reusable across architectures.",
    "When water cools below four degrees Celsius, its density decreases slightly before freezing into a hexagonal crystal lattice.",
]


def _prose_ppl_logits(logits_list: list[np.ndarray], ids_list: list[list[int]]) -> float:
    total_nll = 0.0
    total_pos = 0
    for logits, ids in zip(logits_list, ids_list):
        pred = logits[:-1].astype(np.float64)
        targets = np.asarray(ids[1:], dtype=np.int64)
        pred = pred - np.max(pred, axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(pred), axis=-1))
        nll = -(pred[np.arange(len(targets)), targets] - lse)
        total_nll += float(np.sum(nll))
        total_pos += int(len(targets))
    return float(math.exp(total_nll / max(total_pos, 1)))


def run_reference_parity(model_dir: Path = DEFAULT_GPT2_DIR, out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    import torch
    import transformers
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    torch.set_num_threads(4)
    np_engine = GPT2SmallNumPy(model_dir)
    hf_tok = GPT2Tokenizer.from_pretrained(str(model_dir), local_files_only=True)
    hf_model = GPT2LMHeadModel.from_pretrained(str(model_dir), local_files_only=True, dtype=torch.float32)
    hf_model.eval()

    prompt_checks: list[dict[str, Any]] = []
    all_tok_exact = True
    max_logit_diff_global = 0.0
    max_hidden_diff_by_layer: dict[str, float] = {"L0": 0.0, "L6": 0.0, "post_ln_f": 0.0}
    top1_exact_count = 0
    top5_exact_count = 0

    for prompt in PARITY_PROMPTS:
        np_ids = np_engine.tokenizer.encode(prompt)
        hf_ids = hf_tok.encode(prompt)
        tok_match = np_ids == hf_ids
        all_tok_exact = all_tok_exact and tok_match

        np_logits, np_aux = np_engine.forward(np_ids, capture_layers=(0, 6, 11))
        np_post_ln_f = layer_norm_f32(
            np_aux["resid_after"][11], np_engine.ln_f_w, np_engine.ln_f_b, np_engine.eps
        )
        with torch.no_grad():
            inp = torch.tensor([hf_ids], dtype=torch.long)
            hf_out = hf_model(inp, output_hidden_states=True)
            hf_logits = hf_out.logits[0].cpu().numpy()
            # hidden_states[0] = emb, [1] = after L0, [7] = after L6, [12] = after L11 + ln_f
            hf_h0 = hf_out.hidden_states[1][0].cpu().numpy()
            hf_h6 = hf_out.hidden_states[7][0].cpu().numpy()
            hf_h_final = hf_out.hidden_states[12][0].cpu().numpy()

        d_l0 = float(np.max(np.abs(np_aux["resid_after"][0] - hf_h0)))
        d_l6 = float(np.max(np.abs(np_aux["resid_after"][6] - hf_h6)))
        d_ln_f = float(np.max(np.abs(np_post_ln_f - hf_h_final)))
        d_logits = float(np.max(np.abs(np_logits - hf_logits)))
        d_last = float(np.max(np.abs(np_logits[-1] - hf_logits[-1])))
        cos_last = float(
            np.dot(np_logits[-1].astype(np.float64), hf_logits[-1].astype(np.float64))
            / (np.linalg.norm(np_logits[-1].astype(np.float64)) * np.linalg.norm(hf_logits[-1].astype(np.float64)))
        )

        np_top5 = [int(i) for i in np.argsort(np_logits[-1])[-5:][::-1]]
        hf_top5 = [int(i) for i in np.argsort(hf_logits[-1])[-5:][::-1]]
        t1_ok = np_top5[0] == hf_top5[0]
        t5_ok = np_top5 == hf_top5
        top1_exact_count += int(t1_ok)
        top5_exact_count += int(t5_ok)

        max_logit_diff_global = max(max_logit_diff_global, d_logits)
        max_hidden_diff_by_layer["L0"] = max(max_hidden_diff_by_layer["L0"], d_l0)
        max_hidden_diff_by_layer["L6"] = max(max_hidden_diff_by_layer["L6"], d_l6)
        max_hidden_diff_by_layer["post_ln_f"] = max(max_hidden_diff_by_layer["post_ln_f"], d_ln_f)

        prompt_checks.append(
            {
                "prompt": prompt,
                "n_tokens": len(np_ids),
                "tokenizer_ids_exact_match": tok_match,
                "max_abs_hidden_diff_L0": d_l0,
                "max_abs_hidden_diff_L6": d_l6,
                "max_abs_hidden_diff_post_ln_f": d_ln_f,
                "max_abs_logits_diff_all_pos": d_logits,
                "max_abs_logits_diff_last_pos": d_last,
                "last_logits_cosine": cos_last,
                "top1_exact_match": t1_ok,
                "top5_exact_match": t5_ok,
                "top1_token_text": np_engine.tokenizer.decode([np_top5[0]]),
            }
        )

    # Prose PPL parity
    np_prose_logits = []
    hf_prose_logits = []
    prose_ids = []
    for text in PARITY_PROSE:
        ids = hf_tok.encode(text)
        prose_ids.append(ids)
        nl, _ = np_engine.forward(ids)
        np_prose_logits.append(nl)
        with torch.no_grad():
            hl = hf_model(torch.tensor([ids], dtype=torch.long)).logits[0].cpu().numpy()
        hf_prose_logits.append(hl)

    np_ppl = _prose_ppl_logits(np_prose_logits, prose_ids)
    hf_ppl = _prose_ppl_logits(hf_prose_logits, prose_ids)

    report = {
        "schema": "nerune-gpt2-reference-parity-v1",
        "reference_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
        "model_dir": str(model_dir.name),
        "n_prompts": len(PARITY_PROMPTS),
        "all_tokenizer_ids_exact_match": all_tok_exact,
        "top1_exact_match_count": top1_exact_count,
        "top5_exact_match_count": top5_exact_count,
        "max_abs_hidden_diff_by_layer": max_hidden_diff_by_layer,
        "max_abs_logits_diff_global": max_logit_diff_global,
        "prose_ppl_numpy": np_ppl,
        "prose_ppl_transformers": hf_ppl,
        "prose_ppl_abs_diff": abs(np_ppl - hf_ppl),
        "parity_passed": bool(
            all_tok_exact
            and top1_exact_count == len(PARITY_PROMPTS)
            and top5_exact_count == len(PARITY_PROMPTS)
            and max_logit_diff_global < 1e-3
            and abs(np_ppl - hf_ppl) < 1e-3
        ),
        "prompt_checks": prompt_checks,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_reference_parity()
    print(
        json.dumps(
            {
                "parity_passed": res["parity_passed"],
                "all_tokenizer_ids_exact_match": res["all_tokenizer_ids_exact_match"],
                "top1_exact_match_count": res["top1_exact_match_count"],
                "top5_exact_match_count": res["top5_exact_match_count"],
                "max_abs_hidden_diff_by_layer": res["max_abs_hidden_diff_by_layer"],
                "max_abs_logits_diff_global": res["max_abs_logits_diff_global"],
                "prose_ppl_numpy": res["prose_ppl_numpy"],
                "prose_ppl_transformers": res["prose_ppl_transformers"],
                "prose_ppl_abs_diff": res["prose_ppl_abs_diff"],
            },
            indent=2,
        )
    )
