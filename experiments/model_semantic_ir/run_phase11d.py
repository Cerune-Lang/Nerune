"""Run Phase 11d: Autoregressive Generation, Persistent KV-Cache Parity, Sampling Reproducibility,
Stop Contracts, and Nerune Tiny Chat Save/Restore Verification.
Generates frozen `observations_phase11d.json`."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from phase11a_tokenizer import NeruneTokenizer
from phase11c_tiny_causal_lm import make_tiny_dialogue_corpus, train_tiny_causal_lm
from phase11d_tiny_chat import (
    GenerationBudgetError,
    TinyChatSession,
    generate_with_kv_cache,
    load_tiny_chat_bundle,
    save_tiny_chat_bundle,
    verify_kv_cache_vs_uncached_parity,
)


def main() -> None:
    train_docs, val_docs = make_tiny_dialogue_corpus(seed=11301)
    tok_byte = NeruneTokenizer.byte_tokenizer()
    model, train_rep = train_tiny_causal_lm(
        train_docs,
        val_docs,
        tok_byte,
        n_layers=2,
        d_model=64,
        n_heads=2,
        d_ff=128,
        seq_len=64,
        steps=35,
        batch_size=16,
        lr=0.015,
        seed=42,
    )

    prompt = "user: name=Alice city=Tokyo; ask name?\nassistant:"

    # 1. Exact KV-Cache vs Uncached logit equivalence
    kv_parity = verify_kv_cache_vs_uncached_parity(model, tok_byte, prompt, max_new_tokens=10)

    # 2. Sampling determinism (Temperature + Top-k + Top-p) with explicit Park-Miller PRNG
    samp1 = generate_with_kv_cache(
        model, tok_byte, prompt, max_new_tokens=12, strategy="sample", temperature=0.8, top_k=8, top_p=0.9, seed=777
    )
    samp2 = generate_with_kv_cache(
        model, tok_byte, prompt, max_new_tokens=12, strategy="sample", temperature=0.8, top_k=8, top_p=0.9, seed=777
    )
    sampling_reproducible = samp1.generated_ids == samp2.generated_ids

    # 3. Stop contracts: max_new_tokens, context_limit, kv_memory_budget
    res_max = generate_with_kv_cache(model, tok_byte, prompt, max_new_tokens=3, strategy="greedy")
    # Prompt length is ~49 bytes; force context_limit by requesting 30 new tokens (49+30 > 64)
    res_ctx = generate_with_kv_cache(model, tok_byte, prompt, max_new_tokens=30, strategy="greedy")
    # Tight KV memory budget refusal at prefill
    kv_budget_refused = False
    try:
        generate_with_kv_cache(model, tok_byte, prompt, max_new_tokens=4, max_kv_memory_bytes=1024)
    except GenerationBudgetError:
        kv_budget_refused = True

    # 4. Save/Restore bundle + TinyChatSession reproducibility
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "tiny_chat_bundle"
        digests = save_tiny_chat_bundle(model, tok_byte, bdir)
        model_rt, tok_rt = load_tiny_chat_bundle(bdir)
        chat_orig = TinyChatSession(model, tok_byte, max_new_tokens=10)
        chat_rt = TinyChatSession(model_rt, tok_rt, max_new_tokens=10)
        r_orig = chat_orig.send("name=Alice city=Tokyo; ask name?", strategy="greedy")
        r_rt = chat_rt.send("name=Alice city=Tokyo; ask name?", strategy="greedy")
        bundle_exact_match = r_orig.generated_ids == r_rt.generated_ids

    obs = {
        "phase": "11d",
        "title": "Autoregressive Generation, Persistent KV-Cache & Nerune Tiny Chat",
        "base_model_train_loss": train_rep["final_train_loss"],
        "kv_cache_vs_uncached_parity": kv_parity,
        "sampling_determinism": {
            "strategy": "sample(T=0.8, top_k=8, top_p=0.9, seed=777)",
            "reproducible_exact": sampling_reproducible,
            "generated_ids": samp1.generated_ids,
            "decoded_text": samp1.decoded_text,
            "stop_reason": samp1.stop_reason,
        },
        "stop_contracts": {
            "max_new_tokens_3_reason": res_max.stop_reason,
            "long_gen_stop_reason": res_ctx.stop_reason,
            "tight_kv_memory_budget_refused": kv_budget_refused,
        },
        "bundle_save_restore": {
            "digests": digests,
            "chat_reply_exact_match_after_reload": bundle_exact_match,
            "sample_chat_reply": r_orig.decoded_text,
        },
    }

    out_path = Path(__file__).resolve().parent / "observations_phase11d.json"
    out_path.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"KV-Cache parity: steps={kv_parity['steps_compared']}, "
        f"max_abs_diff={kv_parity['max_abs_logit_diff']:.3e}, "
        f"sampling_repro={sampling_reproducible}, "
        f"bundle_match={bundle_exact_match}, kv_budget_refused={kv_budget_refused}"
    )


if __name__ == "__main__":
    main()
