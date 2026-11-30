"""Run Phase 10h: Integrated End-to-End Neural HLS Pipeline + Fail-Closed Controls + Rust CLI Check."""

from __future__ import annotations

from dataclasses import asdict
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
from phase10c_resource_cost_model import ResourceBudget
from phase10h_integrated_hls_pipeline import (
    IntegratedPipelineRefusalError,
    run_integrated_neural_hls_pipeline,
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
    model_b, _ = train_generalized_induction_lm(steps=700, lr=0.01, seed=42)
    das_train_xs, _ = make_induction_recall_dataset(num_seqs=160, seq_len=6, vocab_size=6, seed=88001)
    eval_xs, _ = make_induction_recall_dataset(num_seqs=192, seq_len=6, vocab_size=6, seed=10899)

    budget_ok = ResourceBudget(max_params=30_000, max_memory_bytes=512_000, max_flops=5_000_000)
    res = run_integrated_neural_hls_pipeline(
        source_model=model_b,
        eval_xs=eval_xs,
        das_train_xs=das_train_xs,
        budget=budget_ok,
        target_d_model=24,
        target_n_layers=3,
        target_d_ff=48,
        basis_seed=10801,
        v_trigger=2,
        v_target=4,
        lane_idx=0,
        das_steps=120,
    )

    # Live Rust CLI verification of final edited NEIR v2 artifact
    rust_check: dict[str, object] = {"status": "skipped_no_binary"}
    bin_path = _find_nerune_neir_bin()
    if bin_path is not None:
        seq0 = eval_xs[0]
        x_emb = res.edited_model.tok_emb[seq0] + res.edited_model.pos_emb
        py_logits = res.edited_model.forward(seq0[None, :])[0].reshape(-1)
        pt_arg = ",".join(f"{float(v):.17g}" for v in x_emb.reshape(-1))
        with tempfile.TemporaryDirectory() as td:
            neir_path = Path(td) / "phase10h_integrated_final.neir"
            neir_path.write_text(res.edited_neir_raw, encoding="utf-8")
            ver = subprocess.run(
                [str(bin_path), "verify", str(neir_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            ev = subprocess.run(
                [str(bin_path), "eval", str(neir_path), "--point", pt_arg],
                capture_output=True,
                text=True,
                check=True,
            )
            rust_out = np.array(json.loads(ev.stdout.strip().splitlines()[-1]), dtype=np.float64)
            rust_check = {
                "status": "passed",
                "verify_valid": json.loads(ver.stdout)["valid"],
                "content_digest_verified": json.loads(ver.stdout)["content_digest_verified"],
                "neir_digest_sha256": res.edited_neir_doc["content_digest_sha256"],
                "max_abs_err": float(np.max(np.abs(rust_out - py_logits))),
            }

    # Fail-closed controls (Theorem T48):
    # 1. CE12 memorized source rejected
    mem_xs, mem_ys = make_induction_recall_dataset(num_seqs=96, seq_len=6, vocab_size=6, seed=777)
    model_mem = make_multilayer_causal_lm(
        n_layers=2, vocab_size=6, seq_len=6, d_model=16, n_heads=2, d_ff=32, seed=777
    )
    train_induction_lm(model_mem, mem_xs, mem_ys, steps=200, lr=0.02)
    fail_ce12 = False
    try:
        run_integrated_neural_hls_pipeline(model_mem, eval_xs, das_train_xs, budget=budget_ok, das_steps=40)
    except IntegratedPipelineRefusalError:
        fail_ce12 = True

    # 2. Tight budget rejected
    fail_budget = False
    try:
        run_integrated_neural_hls_pipeline(
            model_b, eval_xs, das_train_xs, budget=ResourceBudget(max_params=100), das_steps=120
        )
    except IntegratedPipelineRefusalError:
        fail_budget = True

    # 3. Invalid / out-of-range lane index rejected
    fail_lane = False
    try:
        run_integrated_neural_hls_pipeline(
            model_b, eval_xs, das_train_xs, budget=budget_ok, lane_idx=999, das_steps=120
        )
    except IntegratedPipelineRefusalError:
        fail_lane = True

    obs = {
        "phase": "10h",
        "title": "Integrated End-to-End Neural HLS Pipeline & Fail-Closed Contract Verification",
        "end_to_end_success": {
            "source_cert": res.source_cert.to_summary_dict(),
            "target_cost": asdict(res.target_cost),
            "io_agreement_source_vs_transfer": res.io_agreement_source_vs_transfer,
            "transfer_rotated_iia": res.transfer_rotated_iia,
            "transfer_rotated_control": res.transfer_rotated_control,
            "dead_lanes_before": res.dead_lanes_before,
            "dead_lanes_after": res.dead_lanes_after,
            "eib_vs_transferred": res.eib_vs_transferred,
            "eib_vs_original_source_pred_acc": {
                "edit_set_modified_spec_acc": res.eib_vs_original_source["edit_set_modified_spec_acc"],
                "invariant_set_pred_preservation_acc": res.eib_vs_original_source["invariant_set_pred_preservation_acc"],
            },
            "rust_cli_check": rust_check,
        },
        "fail_closed_controls": {
            "ce12_memorized_source_rejected": fail_ce12,
            "tight_resource_budget_rejected": fail_budget,
            "invalid_dead_lane_rejected": fail_lane,
        },
    }

    out_path = Path(__file__).resolve().parent / "observations_phase10h.json"
    out_path.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Integrated Pipeline: io_agree={res.io_agreement_source_vs_transfer:.3f}, "
        f"rot_iia={res.transfer_rotated_iia:.3f}, E_acc={res.eib_vs_transferred['edit_set_modified_spec_acc']:.3f}, "
        f"I_full_diff={res.eib_vs_transferred['invariant_set_full_matrix_max_abs_diff']:.3e}, "
        f"I_vs_source_acc={res.eib_vs_original_source['invariant_set_pred_preservation_acc']:.3f}, "
        f"dead={res.dead_lanes_before}->{res.dead_lanes_after}, rust={rust_check}"
    )
    print(f"Fail-closed: CE12={fail_ce12}, budget={fail_budget}, lane={fail_lane}")


if __name__ == "__main__":
    main()
