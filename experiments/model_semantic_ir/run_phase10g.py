"""Run Phase 10g: Neural HLS Cross-Model Semantic Transfer
(`Trained Model B [L=2, d=16, H=2]` -> S2 Reverse Synth -> `Target Model T [L=3, d=24, H=1, rotated basis Q]`)
+ Post-Transfer Rotated (E, I, B) Edit + Live Rust `nerune-neir` CLI Verification."""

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
from phase9a_causal_abstraction import find_match_slot
from phase9b_das_subspace_abstraction import train_generalized_induction_lm
from phase10e_reverse_synthesis_and_sec import (
    count_lm_parameters,
    reverse_synthesize_transformer_to_spec,
)
from phase10f_partial_resynthesis import (
    eval_conditional_override_spec,
    evaluate_eib_contract,
)
from phase10g_semantic_transfer import (
    SemanticTransferRefusalError,
    evaluate_transferred_subspace_iia,
    post_transfer_rotated_override_patch,
    transfer_s2_to_target_architecture,
)


def _find_nerune_neir_bin() -> Path | None:
    root = Path(__file__).resolve().parents[1] / "bidirectional_compiler" / "target"
    for profile in ("debug", "release"):
        for name in ("nerune-neir.exe", "nerune-neir"):
            cand = root / profile / name
            if cand.exists():
                return cand
    return None


def _verify_neir_rust(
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
        return {
            "status": "passed",
            "verify_valid": json.loads(ver.stdout)["valid"],
            "content_digest_verified": json.loads(ver.stdout)["content_digest_verified"],
            "neir_digest_sha256": neir_digest,
            "max_abs_err": float(np.max(np.abs(rust_out - py_logits))),
        }


def main() -> None:
    bin_path = _find_nerune_neir_bin()

    # 1. Source Model B: random-init gradient-trained (L=2, d=16, n_heads=2)
    model_b, _ = train_generalized_induction_lm(steps=700, lr=0.01, seed=42)
    das_train_xs, _ = make_induction_recall_dataset(num_seqs=160, seq_len=6, vocab_size=6, seed=88001)
    eval_xs, _ = make_induction_recall_dataset(num_seqs=128, seq_len=6, vocab_size=6, seed=99001)
    cert_b = reverse_synthesize_transformer_to_spec(
        model_b, eval_xs=eval_xs, das_train_xs=das_train_xs, das_steps=120
    )
    assert cert_b.status == "certified" and cert_b.recovered_spec is not None

    # 2. Transfer into strictly different target architecture: L=3, d=24, d_ff=48, rotated basis Q
    art_t = transfer_s2_to_target_architecture(
        cert_b,
        target_d_model=24,
        target_n_layers=3,
        target_d_ff=48,
        basis_seed=10701,
    )
    model_t = art_t.target_model

    # Functional equivalence: Target Model T vs Source Model B on 128 unseen sequences
    preds_b = np.argmax(model_b.forward(eval_xs)[:, -1, :], axis=-1)
    preds_t = np.argmax(model_t.forward(eval_xs)[:, -1, :], axis=-1)
    io_agreement = float(np.mean(preds_b == preds_t))
    spec_targets = np.array([cert_b.recovered_spec.eval_spec(eval_xs[i]) for i in range(eval_xs.shape[0])])
    target_spec_acc = float(np.mean(preds_t == spec_targets))

    # Causal IIA on Target Model T: rotated subspace U_T vs naive unrotated standard basis U_std
    rot_iia, rot_ctrl = evaluate_transferred_subspace_iia(
        model_t, eval_xs, cert_b.recovered_spec, art_t.rotated_value_subspace_u
    )
    u_std = np.zeros((model_t.d_model, model_t.vocab_size), dtype=np.float64)
    for i in range(model_t.vocab_size):
        u_std[i, i] = 1.0
    naive_std_iia, _ = evaluate_transferred_subspace_iia(
        model_t, eval_xs, cert_b.recovered_spec, u_std
    )

    # Basis Q properties
    q = art_t.basis_q
    q_ortho_err = float(np.max(np.abs(q.T @ q - np.eye(q.shape[0]))))
    q_mean_err = float(np.max(np.abs(q @ np.ones(q.shape[0]) - np.ones(q.shape[0]))))
    q_offdiag_l2 = float(np.linalg.norm(q - np.diag(np.diag(q))))

    # Live Rust CLI check on transferred Model T
    rust_t = _verify_neir_rust(
        bin_path,
        art_t.neir_raw,
        art_t.neir_doc["content_digest_sha256"],
        model_t,
        eval_xs[0],
        "transferred_model_t",
    )

    # 3. Post-Transfer Rotated (E, I, B) Partial Re-Synthesis on Model T (val == 2 -> 4 in Layer 2)
    xs_edit, _ = make_induction_recall_dataset(num_seqs=256, seq_len=6, vocab_size=6, seed=10777)
    model_t_edited, edited_doc, edited_raw = post_transfer_rotated_override_patch(
        art_t, v_trigger=2, v_target=4, lane_idx=0
    )
    eib_post = evaluate_eib_contract(
        model_t,
        model_t_edited,
        xs_edit,
        is_edit_fn=lambda s: int(s[2 * find_match_slot(s) + 1]) == 2,
        expected_patched_fn=lambda s: eval_conditional_override_spec(s, 2, 4),
    )
    rust_t_edited = _verify_neir_rust(
        bin_path,
        edited_raw,
        edited_doc["content_digest_sha256"],
        model_t_edited,
        xs_edit[0],
        "transferred_model_t_edited",
    )

    # 4. Negative Controls: (a) CE12 memorized source rejected, (b) non-mean-preserving Q rejected
    mem_xs, mem_ys = make_induction_recall_dataset(num_seqs=96, seq_len=6, vocab_size=6, seed=777)
    model_mem = make_multilayer_causal_lm(
        n_layers=2, vocab_size=6, seq_len=6, d_model=16, n_heads=2, d_ff=32, seed=777
    )
    train_induction_lm(model_mem, mem_xs, mem_ys, steps=200, lr=0.02)
    cert_mem = reverse_synthesize_transformer_to_spec(
        model_mem, eval_xs=eval_xs, das_train_xs=das_train_xs, das_steps=40
    )
    ce12_transfer_rejected = False
    try:
        transfer_s2_to_target_architecture(cert_mem)
    except SemanticTransferRefusalError:
        ce12_transfer_rejected = True

    bad_q, _ = np.linalg.qr(np.random.default_rng(999).normal(size=(24, 24)))
    non_mean_preserving_q_rejected = False
    try:
        transfer_s2_to_target_architecture(cert_b, target_d_model=24, target_n_layers=3, target_d_ff=48, basis_q=bad_q)
    except SemanticTransferRefusalError:
        non_mean_preserving_q_rejected = True

    obs = {
        "phase": "10g",
        "title": "Neural HLS Cross-Model Semantic Transfer (Different Width, Depth, and Rotated Basis)",
        "source_model_b": {
            "n_layers": len(model_b.layers),
            "d_model": model_b.d_model,
            "n_heads": model_b.n_heads,
            "param_count": count_lm_parameters(model_b),
            "reverse_synth_certificate": cert_b.to_summary_dict(),
        },
        "target_model_t": {
            "n_layers": len(model_t.layers),
            "d_model": model_t.d_model,
            "n_heads": model_t.n_heads,
            "param_count": count_lm_parameters(model_t),
            "basis_q_ortho_err": q_ortho_err,
            "basis_q_mean_preservation_err": q_mean_err,
            "basis_q_offdiag_l2": q_offdiag_l2,
            "io_agreement_with_source_b": io_agreement,
            "heldout_spec_acc": target_spec_acc,
            "rotated_subspace_iia": rot_iia,
            "rotated_subspace_control": rot_ctrl,
            "naive_unrotated_std_basis_iia": naive_std_iia,
            "rust_cli_check": rust_t,
        },
        "post_transfer_rotated_edit": {
            "eib_contract": eib_post,
            "rust_cli_check": rust_t_edited,
        },
        "negative_controls": {
            "ce12_memorized_source_rejected": ce12_transfer_rejected,
            "non_mean_preserving_basis_rejected": non_mean_preserving_q_rejected,
        },
    }

    out_path = Path(__file__).resolve().parent / "observations_phase10g.json"
    out_path.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Transfer B[L=2,d=16,H=2] -> T[L=3,d=24,H=1,rotated Q]: "
        f"io_agree={io_agreement:.3f}, rot_iia={rot_iia:.3f}, rot_ctrl={rot_ctrl:.3f}, "
        f"naive_std_iia={naive_std_iia:.3f}, rust_err={rust_t.get('max_abs_err')}"
    )
    print(
        f"Post-Transfer Rotated Edit (2->4): E_acc={eib_post['edit_set_modified_spec_acc']:.3f}, "
        f"I_last_diff={eib_post['invariant_set_last_logit_max_abs_diff']:.3e}, "
        f"I_full_diff={eib_post['invariant_set_full_matrix_max_abs_diff']:.3e}, "
        f"rust_err={rust_t_edited.get('max_abs_err')}"
    )
    print(
        f"Negative controls: CE12_rejected={ce12_transfer_rejected}, "
        f"non_mean_preserving_Q_rejected={non_mean_preserving_q_rejected}"
    )


if __name__ == "__main__":
    main()
