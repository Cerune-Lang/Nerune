"""Runner for Phase 10d: Neural HLS Forward Synthesis (S2 AlgorithmicSpec -> Transformer + NEIR v2)
with Phase 10c Resource-Budget Guard and Rust CLI Cross-Language Verification.
Generates frozen `observations_phase10d.json`."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
import numpy as np

from neir_io import evaluate_neir_v2_vec, verify_neir_v2_dict
from phase8b_multilayer_causal_lm import make_induction_recall_dataset
from phase9a_causal_abstraction import evaluate_causal_abstraction
from phase10c_resource_cost_model import ResourceBudget
from phase10d_algo_to_transformer_synth import (
    AlgorithmicSpec,
    ResourceBudgetExceededError,
    synthesize_algorithm_to_transformer,
)


def _find_rust_cli() -> Path | None:
    repo = Path(__file__).resolve().parent.parent.parent
    exe = "nerune-neir.exe" if os.name == "nt" else "nerune-neir"
    for profile in ("release", "debug"):
        cand = repo / "experiments" / "bidirectional_compiler" / "target" / profile / exe
        if cand.exists():
            return cand
    return None


def run_phase10d() -> dict:
    specs = [
        AlgorithmicSpec(kind="associative_recall", vocab_size=6, seq_len=6),
        AlgorithmicSpec(kind="first_token_copy", vocab_size=6, seq_len=6),
        AlgorithmicSpec(kind="prev_token_echo", vocab_size=6, seq_len=6),
    ]
    test_xs, test_ys = make_induction_recall_dataset(num_seqs=64, seq_len=6, vocab_size=6, seed=99999)
    rust_cli = _find_rust_cli()

    results: dict[str, dict] = {}
    for spec in specs:
        art = synthesize_algorithm_to_transformer(
            spec, budget=ResourceBudget(max_memory_bytes=256_000)
        )
        vrep = verify_neir_v2_dict(art.neir_doc, raw_text=art.neir_raw)
        assert vrep["valid"], f"Synthesized NEIR invalid: {vrep['errors']}"

        # Functional equivalence against S2 spec on 64 unseen sequences
        preds = np.argmax(art.model.forward(test_xs)[:, -1, :], axis=-1)
        expected = np.array([spec.eval_spec(test_xs[i]) for i in range(test_xs.shape[0])], dtype=np.int64)
        exact_acc = float(np.mean(preds == expected))

        # Check NEIR v2 evaluator parity (Python + optional Rust CLI) on embedded sequence 0
        seq0 = test_xs[0]
        x_emb = (art.model.tok_emb[seq0] + art.model.pos_emb[: spec.seq_len]).reshape(-1)
        y_model = art.model.forward(seq0[None, :]).reshape(-1)
        y_neir_py = np.array(evaluate_neir_v2_vec(art.neir_doc, x_emb.tolist()), dtype=np.float64)
        py_vs_model_err = float(np.max(np.abs(y_neir_py - y_model)))

        rust_vs_py_err: float | None = None
        if rust_cli is not None and rust_cli.exists():
            with tempfile.NamedTemporaryFile("w", suffix=".neir", delete=False, encoding="utf-8") as tf:
                tf.write(art.neir_raw)
                tmp_path = Path(tf.name)
            try:
                pt_arg = ",".join(f"{float(v):.12g}" for v in x_emb)
                proc = subprocess.run(
                    [str(rust_cli), "eval", str(tmp_path), "--point", pt_arg],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                y_rust = np.array(json.loads(proc.stdout), dtype=np.float64)
                rust_vs_py_err = float(np.max(np.abs(y_rust - y_neir_py)))
            finally:
                tmp_path.unlink(missing_ok=True)

        entry: dict = {
            "n_layers": len(art.model.layers),
            "d_model": art.model.d_model,
            "heldout_exact_spec_acc": exact_acc,
            "neir_valid": vrep["valid"],
            "neir_py_vs_model_max_err": py_vs_model_err,
            "neir_rust_vs_py_max_err": rust_vs_py_err,
            "resource_cost": asdict(art.cost),
        }
        if spec.kind == "associative_recall":
            entry["causal_abstraction"] = evaluate_causal_abstraction(art.model, test_xs, test_ys, max_pairs=48)
        results[spec.kind] = entry

    # Budget-guard refusal check: demand strictly less memory than associative_recall needs
    tight_budget_rejected = False
    try:
        synthesize_algorithm_to_transformer(
            AlgorithmicSpec(kind="associative_recall", vocab_size=6, seq_len=6),
            budget=ResourceBudget(max_memory_bytes=1024),
        )
    except ResourceBudgetExceededError:
        tight_budget_rejected = True

    return {
        "schema": "nerune-phase10d-observations-v1",
        "phase": "10d_high_level_algorithm_to_transformer_synthesis",
        "synthesized_algorithms": results,
        "tight_budget_refusal_verified": tight_budget_rejected,
    }


def main() -> None:
    obs = run_phase10d()
    out_path = Path(__file__).resolve().parent / "observations_phase10d.json"
    out_path.write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(obs, indent=2))


if __name__ == "__main__":
    main()
