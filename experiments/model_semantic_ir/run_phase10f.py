"""Run Phase 10f: Neural HLS Algorithm-Level Partial Re-Synthesis (Zero Retraining, Zero Extra Params)
+ CE10/CE11 Boundary Guards + Rust `nerune-neir` CLI Live Parity Check."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from phase8b_multilayer_causal_lm import make_induction_recall_dataset
from phase9a_causal_abstraction import find_match_slot
from phase10d_algo_to_transformer_synth import (
    AlgorithmicSpec,
    synthesize_algorithm_to_transformer,
)
from phase10f_partial_resynthesis import (
    PartialResynthesisBoundaryError,
    eval_conditional_override_spec,
    eval_key_remap_spec,
    evaluate_eib_contract,
    partial_resynth_conditional_value_override,
    partial_resynth_key_remap,
)


def _find_nerune_neir_bin() -> Path | None:
    root = Path(__file__).resolve().parents[1] / "bidirectional_compiler" / "target"
    for profile in ("debug", "release"):
        for name in ("nerune-neir.exe", "nerune-neir"):
            cand = root / profile / name
            if cand.exists():
                return cand
    return None


def _verify_neir_with_rust_cli(
    bin_path: Path | None,
    neir_raw: str,
    neir_digest: str,
    model,
    sample_seq: np.ndarray,
    label: str,
) -> dict[str, object]:
    if bin_path is None:
        return {"status": "skipped_no_binary"}
    x_emb = model.tok_emb[sample_seq] + model.pos_emb
    py_logits = model.forward(sample_seq[None, :])[0].reshape(-1)
    pt_arg = ",".join(f"{float(v):.17g}" for v in x_emb.reshape(-1))
    with tempfile.TemporaryDirectory() as td:
        neir_path = Path(td) / f"{label}.neir"
        neir_path.write_text(neir_raw, encoding="utf-8")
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
        max_abs_err = float(np.max(np.abs(rust_out - py_logits)))
        return {
            "status": "passed",
            "verify_valid": json.loads(ver.stdout)["valid"],
            "content_digest_verified": json.loads(ver.stdout)["content_digest_verified"],
            "neir_digest_sha256": neir_digest,
            "max_abs_err": max_abs_err,
        }


def main() -> None:
    spec = AlgorithmicSpec(kind="associative_recall", vocab_size=6, seq_len=6)
    base_art = synthesize_algorithm_to_transformer(spec)
    base_model = base_art.model
    bin_path = _find_nerune_neir_bin()

    # Held-out evaluation set
    xs_all, _ = make_induction_recall_dataset(num_seqs=256, seq_len=6, vocab_size=6, seed=10601)

    # 1. Partial Re-Synthesis #1: Key-Matching Rule Swap (0 <-> 1)
    # Filter sequences where either q_k not in {0, 1} (Invariant I) or both 0 and 1 appear as keys (Edit E)
    key_remap_rows = []
    for i in range(xs_all.shape[0]):
        s = xs_all[i]
        qk = int(s[-1])
        keys = {int(s[0]), int(s[2])}
        if qk not in (0, 1) or ({0, 1}.issubset(keys)):
            key_remap_rows.append(s)
    xs_remap = np.stack(key_remap_rows, axis=0)

    res_remap = partial_resynth_key_remap(base_model, key_a=0, key_b=1)
    eib_remap = evaluate_eib_contract(
        base_model,
        res_remap.patched_model,
        xs_remap,
        is_edit_fn=lambda s: int(s[-1]) in (0, 1),
        expected_patched_fn=lambda s: eval_key_remap_spec(s, 0, 1),
    )
    # Involution check: applying key_remap(0, 1) twice restores exact original logits
    res_remap_twice = partial_resynth_key_remap(res_remap.patched_model, key_a=0, key_b=1)
    involution_max_diff = float(
        np.max(np.abs(res_remap_twice.patched_model.forward(xs_all) - base_model.forward(xs_all)))
    )
    rust_remap = _verify_neir_with_rust_cli(
        bin_path,
        res_remap.neir_raw,
        res_remap.neir_doc["content_digest_sha256"],
        res_remap.patched_model,
        xs_remap[0],
        "partial_resynth_key_remap",
    )

    # 2. Partial Re-Synthesis #2: Conditional Value Override (if val == 2 -> 4) in Final-Layer Dead FFN Lane
    res_override = partial_resynth_conditional_value_override(
        base_model, v_trigger=2, v_target=4, lane_idx=0
    )
    eib_override = evaluate_eib_contract(
        base_model,
        res_override.patched_model,
        xs_all,
        is_edit_fn=lambda s: int(s[2 * find_match_slot(s) + 1]) == 2,
        expected_patched_fn=lambda s: eval_conditional_override_spec(s, 2, 4),
    )
    rust_override = _verify_neir_with_rust_cli(
        bin_path,
        res_override.neir_raw,
        res_override.neir_doc["content_digest_sha256"],
        res_override.patched_model,
        xs_all[0],
        "partial_resynth_override",
    )

    # 3. Boundary Guard Refusal Checks (CE10, CE11, Dead-Lane Reuse)
    ce11_rejected = False
    try:
        partial_resynth_conditional_value_override(base_model, v_trigger=2, v_target=4, lane_idx=0, target_layer=0)
    except PartialResynthesisBoundaryError:
        ce11_rejected = True

    ce10_rejected = False
    try:
        partial_resynth_conditional_value_override(
            base_model, v_trigger=2, v_target=4, lane_idx=0, has_final_layernorm=True
        )
    except PartialResynthesisBoundaryError:
        ce10_rejected = True

    used_lane_rejected = False
    try:
        partial_resynth_conditional_value_override(
            res_override.patched_model, v_trigger=3, v_target=1, lane_idx=0
        )
    except PartialResynthesisBoundaryError:
        used_lane_rejected = True

    obs = {
        "phase": "10f",
        "title": "Neural HLS Algorithm-Level Partial Re-Synthesis (Zero Retraining, Zero Extra Params)",
        "key_remap_patch": {
            "grad_steps_used": res_remap.grad_steps_used,
            "extra_params_added": res_remap.extra_params_added,
            "metadata": res_remap.metadata,
            "eib_contract": eib_remap,
            "involution_roundtrip_max_diff": involution_max_diff,
            "rust_cli_check": rust_remap,
        },
        "conditional_value_override_patch": {
            "grad_steps_used": res_override.grad_steps_used,
            "extra_params_added": res_override.extra_params_added,
            "metadata": res_override.metadata,
            "eib_contract": eib_override,
            "rust_cli_check": rust_override,
        },
        "boundary_guards": {
            "ce11_intermediate_layer_rejected": ce11_rejected,
            "ce10_final_layernorm_rejected": ce10_rejected,
            "reused_non_dead_lane_rejected": used_lane_rejected,
        },
    }

    out_path = Path(__file__).resolve().parent / "observations_phase10f.json"
    out_path.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Key-Remap (0<->1): E_acc={eib_remap['edit_set_modified_spec_acc']:.3f}, "
        f"I_last_diff={eib_remap['invariant_set_last_logit_max_abs_diff']:.3e}, "
        f"involution_diff={involution_max_diff:.3e}, rust={rust_remap}"
    )
    print(
        f"Conditional-Override (2->4): E_acc={eib_override['edit_set_modified_spec_acc']:.3f}, "
        f"I_last_diff={eib_override['invariant_set_last_logit_max_abs_diff']:.3e}, "
        f"I_full_diff={eib_override['invariant_set_full_matrix_max_abs_diff']:.3e}, rust={rust_override}"
    )
    print(
        f"Guards: CE11_rejected={ce11_rejected}, CE10_rejected={ce10_rejected}, "
        f"used_lane_rejected={used_lane_rejected}"
    )


if __name__ == "__main__":
    main()
