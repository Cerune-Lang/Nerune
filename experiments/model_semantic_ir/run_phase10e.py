"""Run Phase 10e: Neural HLS Reverse Synthesis from Trained Transformer (Model B)
+ Semantic Equivalence Checking (Model A vs Model B, plus negative controls CE12 & wrong spec)
+ Closed-Loop B4 Round-Trip (`Model B -> S2 Spec -> NEIR v2 Model A' -> Rust CLI eval`)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from phase8b_multilayer_causal_lm import (
    make_induction_recall_dataset,
    make_multilayer_causal_lm,
    train_induction_lm,
)
from phase9b_das_subspace_abstraction import train_generalized_induction_lm
from phase10d_algo_to_transformer_synth import (
    AlgorithmicSpec,
    synthesize_algorithm_to_transformer,
)
from phase10e_reverse_synthesis_and_sec import (
    check_semantic_equivalence,
    closed_loop_roundtrip_resynthesis,
    reverse_synthesize_transformer_to_spec,
)


def _find_nerune_neir_bin() -> Path | None:
    root = Path(__file__).resolve().parents[1] / "bidirectional_compiler" / "target"
    for profile in ("debug", "release"):
        for name in ("nerune-neir.exe", "nerune-neir"):
            cand = root / profile / name
            if cand.exists():
                return cand
    return None


def main() -> None:
    # 1. Forward-synthesized Model A (d_model=18, n_heads=1, 2 layers)
    spec_ar = AlgorithmicSpec(kind="associative_recall", vocab_size=6, seq_len=6)
    art_a = synthesize_algorithm_to_transformer(spec_ar)

    # 2. Random-init gradient-trained Model B (d_model=16, n_heads=2, 2 layers)
    model_b, train_b_info = train_generalized_induction_lm(steps=700, lr=0.01, seed=42)

    # Strictly disjoint datasets: DAS fitting vs held-out evaluation
    das_train_xs, _ = make_induction_recall_dataset(num_seqs=160, seq_len=6, vocab_size=6, seed=88001)
    eval_xs, _ = make_induction_recall_dataset(num_seqs=128, seq_len=6, vocab_size=6, seed=99001)

    # 3. Positive SEC: Forward-Synthesized Model A vs Random-Init Trained Model B
    sec_a_vs_b = check_semantic_equivalence(
        art_a.model,
        model_b,
        eval_xs=eval_xs,
        das_train_xs=das_train_xs,
        das_steps=120,
    )

    # 4. Negative Control 1 (CE12 Memorized Model): trained on tiny fixed 96-seq set (overfits)
    mem_xs, mem_ys = make_induction_recall_dataset(num_seqs=96, seq_len=6, vocab_size=6, seed=777)
    model_mem = make_multilayer_causal_lm(
        n_layers=2, vocab_size=6, seq_len=6, d_model=16, n_heads=2, d_ff=32, seed=777
    )
    mem_info = train_induction_lm(model_mem, mem_xs, mem_ys, steps=220, lr=0.02)
    sec_a_vs_mem = check_semantic_equivalence(
        art_a.model,
        model_mem,
        eval_xs=eval_xs,
        das_train_xs=das_train_xs,
        das_steps=60,
    )
    # Also test memorized model on its OWN training set to verify causal refusal even when acc==100%!
    cert_mem_on_train = reverse_synthesize_transformer_to_spec(
        model_mem,
        eval_xs=mem_xs,
        das_train_xs=das_train_xs,
        das_steps=60,
    )

    # 5. Negative Control 2 (Different Algorithm: first_token_copy)
    art_ftc = synthesize_algorithm_to_transformer(
        AlgorithmicSpec(kind="first_token_copy", vocab_size=6, seq_len=6)
    )
    sec_a_vs_ftc = check_semantic_equivalence(
        art_a.model,
        art_ftc.model,
        eval_xs=eval_xs,
        das_train_xs=das_train_xs,
        das_steps=60,
    )

    # 6. Negative Control 3 (Untrained Random Model)
    model_rand = make_multilayer_causal_lm(
        n_layers=2, vocab_size=6, seq_len=6, d_model=16, n_heads=2, d_ff=32, seed=1234
    )
    cert_rand = reverse_synthesize_transformer_to_spec(
        model_rand,
        eval_xs=eval_xs,
        das_train_xs=das_train_xs,
        das_steps=40,
    )

    # 7. Closed-loop B4 round-trip: Trained Model B -> Reverse Synth -> S2 Spec -> Forward Synth -> NEIR v2 Model A'
    cert_b = reverse_synthesize_transformer_to_spec(
        model_b, eval_xs=eval_xs, das_train_xs=das_train_xs, das_steps=120
    )
    art_roundtrip = closed_loop_roundtrip_resynthesis(cert_b)
    preds_b = np.argmax(model_b.forward(eval_xs)[:, -1, :], axis=-1)
    preds_rt = np.argmax(art_roundtrip.model.forward(eval_xs)[:, -1, :], axis=-1)
    roundtrip_agreement = float(np.mean(preds_b == preds_rt))

    # Optional live Rust CLI verification of round-trip NEIR v2 Model A'
    rust_cli_check: dict[str, object] = {"status": "skipped_no_binary"}
    bin_path = _find_nerune_neir_bin()
    if bin_path is not None:
        sample_seq = eval_xs[0]
        x_emb = art_roundtrip.model.tok_emb[sample_seq] + art_roundtrip.model.pos_emb
        py_logits = art_roundtrip.model.forward(sample_seq[None, :])[0].reshape(-1)
        x_arg = ",".join(f"{float(v):.17g}" for v in x_emb.reshape(-1))
        with tempfile.TemporaryDirectory() as td:
            neir_path = Path(td) / "roundtrip_model_a_prime.neir"
            neir_path.write_text(art_roundtrip.neir_raw, encoding="utf-8")
            ver = subprocess.run(
                [str(bin_path), "verify", str(neir_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            ev = subprocess.run(
                [str(bin_path), "eval", str(neir_path), "--point", x_arg],
                capture_output=True,
                text=True,
                check=True,
            )
            rust_out = np.array(json.loads(ev.stdout.strip().splitlines()[-1]), dtype=np.float64)
            max_abs_err = float(np.max(np.abs(rust_out - py_logits)))
            rust_cli_check = {
                "status": "passed",
                "verify_stdout": ver.stdout.strip(),
                "max_abs_err": max_abs_err,
                "neir_digest_sha256": art_roundtrip.neir_doc["content_digest_sha256"],
                "param_count": art_roundtrip.cost.param_count,
            }

    obs = {
        "phase": "10e",
        "title": "Neural HLS Reverse Synthesis from Trained Transformer + Semantic Equivalence Checking",
        "trained_model_b_summary": {
            "steps": train_b_info["steps"],
            "heldout_query_acc": train_b_info["heldout_query_acc"],
            "final_train_loss": train_b_info["final_train_loss"],
        },
        "sec_model_a_vs_trained_model_b": sec_a_vs_b,
        "negative_control_ce12_memorized": {
            "train_acc_on_96_seqs": mem_info["final_query_acc"],
            "sec_on_heldout": sec_a_vs_mem,
            "reverse_synth_on_memorized_train_set": cert_mem_on_train.to_summary_dict(),
        },
        "negative_control_different_spec_first_token_copy": sec_a_vs_ftc,
        "negative_control_untrained_random": cert_rand.to_summary_dict(),
        "closed_loop_b4_roundtrip": {
            "recovered_spec": cert_b.to_summary_dict()["recovered_spec"],
            "roundtrip_agreement_with_trained_model_b": roundtrip_agreement,
            "neir_digest_sha256": art_roundtrip.neir_doc["content_digest_sha256"],
            "rust_cli_check": rust_cli_check,
        },
    }

    out_path = Path(__file__).resolve().parent / "observations_phase10e.json"
    out_path.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"SEC(Model A vs Trained Model B): equivalent={sec_a_vs_b['equivalent']}, "
        f"io_agreement={sec_a_vs_b['io_agreement_rate']:.3f}, "
        f"A_iia={sec_a_vs_b['model_a']['certificate']['causal_iia']:.3f}, "
        f"B_iia={sec_a_vs_b['model_b']['certificate']['causal_iia']:.3f}, "
        f"B_ctrl={sec_a_vs_b['model_b']['certificate']['control_acc']:.3f}"
    )
    print(
        f"Negative controls: CE12_heldout_equiv={sec_a_vs_mem['equivalent']}, "
        f"CE12_on_train_status={cert_mem_on_train.status} (acc={cert_mem_on_train.functional_acc:.3f}, iia={cert_mem_on_train.causal_iia:.3f}), "
        f"wrong_spec_equiv={sec_a_vs_ftc['equivalent']}, "
        f"untrained_status={cert_rand.status}"
    )
    print(
        f"B4 Round-trip: agreement={roundtrip_agreement:.3f}, rust_cli={rust_cli_check}"
    )


if __name__ == "__main__":
    main()
