"""Run Phase 11c: Tiny Causal Language Model Multi-Seed Training & CPU f64 Scaling Benchmark.
Generates frozen `observations_phase11c.json`."""

from __future__ import annotations

import json
from pathlib import Path

from phase11a_tokenizer import NeruneTokenizer
from phase11c_tiny_causal_lm import (
    audit_dataset_split,
    benchmark_tiny_lm_inference_scaling,
    make_tiny_dialogue_corpus,
    train_tiny_causal_lm,
)


def main() -> None:
    train_docs, val_docs = make_tiny_dialogue_corpus(seed=11301)
    split_audit = audit_dataset_split(train_docs, val_docs)

    tok_byte = NeruneTokenizer.byte_tokenizer()
    # Fit BPE strictly on train_docs ONLY (never touch val_docs!)
    tok_bpe = NeruneTokenizer.train_bpe(train_docs, num_merges=64)

    byte_runs = []
    bpe_runs = []
    for seed in (42, 123):
        _, rep_b = train_tiny_causal_lm(
            train_docs,
            val_docs,
            tok_byte,
            n_layers=2,
            d_model=64,
            n_heads=2,
            d_ff=128,
            seq_len=64,
            steps=45,
            batch_size=16,
            lr=0.015,
            seed=seed,
        )
        byte_runs.append(rep_b)

        _, rep_p = train_tiny_causal_lm(
            train_docs,
            val_docs,
            tok_bpe,
            n_layers=2,
            d_model=64,
            n_heads=2,
            d_ff=128,
            seq_len=64,
            steps=45,
            batch_size=16,
            lr=0.015,
            seed=seed,
        )
        bpe_runs.append(rep_p)

    scaling = benchmark_tiny_lm_inference_scaling(vocab_size=tok_bpe.vocab_size)

    obs = {
        "phase": "11c",
        "title": "Tiny Causal Language Model on Real Text (CPU f64, Byte vs BPE, Multi-Seed & Scaling)",
        "dataset_split_audit": split_audit,
        "byte_tokenizer_runs": byte_runs,
        "bpe_tokenizer_runs": bpe_runs,
        "cpu_f64_inference_scaling": scaling,
    }

    out_path = Path(__file__).resolve().parent / "observations_phase11c.json"
    out_path.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    for label, runs in (("Byte", byte_runs), ("BPE-64", bpe_runs)):
        for r in runs:
            print(
                f"{label} seed={r['seed']}: train_loss={r['initial_train_loss']:.3f}->{r['final_train_loss']:.3f}, "
                f"val_loss={r['val_loss']:.3f} (ppl={r['val_ppl']:.2f}), val_acc={r['val_acc']:.3f}, "
                f"inf_tok/s={r['inference_tokens_per_sec']:.0f}, gen={r['sample_greedy_generation']!r}"
            )
    for row in scaling:
        print(
            f"Scale L={row['n_layers']} d={row['d_model']} H={row['n_heads']} T={row['seq_len']}: "
            f"params={row['param_count']}, avg_ms={row['avg_forward_ms']:.2f}, tok/s={row['tokens_per_sec']:.0f}"
        )


if __name__ == "__main__":
    main()
