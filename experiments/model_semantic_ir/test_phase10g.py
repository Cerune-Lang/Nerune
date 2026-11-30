"""Unit tests for Phase 10g: Neural HLS Cross-Model Semantic Transfer."""

from __future__ import annotations

import unittest
import numpy as np

from phase8b_multilayer_causal_lm import (
    make_induction_recall_dataset,
    make_multilayer_causal_lm,
    train_induction_lm,
)
from phase9a_causal_abstraction import find_match_slot
from phase9b_das_subspace_abstraction import train_generalized_induction_lm
from phase10e_reverse_synthesis_and_sec import reverse_synthesize_transformer_to_spec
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


class TestPhase10gSemanticTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model_b, _ = train_generalized_induction_lm(steps=700, lr=0.01, seed=42)
        cls.das_train_xs, _ = make_induction_recall_dataset(num_seqs=160, seq_len=6, vocab_size=6, seed=88001)
        cls.eval_xs, _ = make_induction_recall_dataset(num_seqs=128, seq_len=6, vocab_size=6, seed=99001)
        cls.cert_b = reverse_synthesize_transformer_to_spec(
            cls.model_b, eval_xs=cls.eval_xs, das_train_xs=cls.das_train_xs, das_steps=120
        )

    def test_cross_architecture_transfer_and_post_transfer_rotated_edit(self) -> None:
        art_t = transfer_s2_to_target_architecture(
            self.cert_b, target_d_model=24, target_n_layers=3, target_d_ff=48, basis_seed=10701
        )
        model_t = art_t.target_model
        self.assertEqual(len(model_t.layers), 3)
        self.assertEqual(model_t.d_model, 24)

        preds_b = np.argmax(self.model_b.forward(self.eval_xs)[:, -1, :], axis=-1)
        preds_t = np.argmax(model_t.forward(self.eval_xs)[:, -1, :], axis=-1)
        self.assertGreaterEqual(float(np.mean(preds_b == preds_t)), 0.99)

        # Rotated subspace achieves 100% IIA & control, while naive std basis drops
        rot_iia, rot_ctrl = evaluate_transferred_subspace_iia(
            model_t, self.eval_xs, self.cert_b.recovered_spec, art_t.rotated_value_subspace_u
        )
        self.assertEqual(rot_iia, 1.0)
        self.assertEqual(rot_ctrl, 1.0)

        u_std = np.zeros((model_t.d_model, model_t.vocab_size), dtype=np.float64)
        for i in range(model_t.vocab_size):
            u_std[i, i] = 1.0
        naive_iia, _ = evaluate_transferred_subspace_iia(
            model_t, self.eval_xs, self.cert_b.recovered_spec, u_std
        )
        self.assertLess(naive_iia, 0.80)

        # Post-transfer rotated (E, I, B) override in Layer 2
        xs_edit, _ = make_induction_recall_dataset(num_seqs=256, seq_len=6, vocab_size=6, seed=10777)
        model_t_edited, _, _ = post_transfer_rotated_override_patch(
            art_t, v_trigger=2, v_target=4, lane_idx=0
        )
        eib = evaluate_eib_contract(
            model_t,
            model_t_edited,
            xs_edit,
            is_edit_fn=lambda s: int(s[2 * find_match_slot(s) + 1]) == 2,
            expected_patched_fn=lambda s: eval_conditional_override_spec(s, 2, 4),
        )
        self.assertEqual(eib["edit_set_modified_spec_acc"], 1.0)
        self.assertEqual(eib["invariant_set_last_logit_max_abs_diff"], 0.0)
        self.assertEqual(eib["invariant_set_full_matrix_max_abs_diff"], 0.0)

    def test_refuses_uncertified_source_and_non_mean_preserving_basis(self) -> None:
        mem_xs, mem_ys = make_induction_recall_dataset(num_seqs=96, seq_len=6, vocab_size=6, seed=777)
        model_mem = make_multilayer_causal_lm(
            n_layers=2, vocab_size=6, seq_len=6, d_model=16, n_heads=2, d_ff=32, seed=777
        )
        train_induction_lm(model_mem, mem_xs, mem_ys, steps=200, lr=0.02)
        cert_mem = reverse_synthesize_transformer_to_spec(
            model_mem, eval_xs=self.eval_xs, das_train_xs=self.das_train_xs, das_steps=40
        )
        with self.assertRaises(SemanticTransferRefusalError):
            transfer_s2_to_target_architecture(cert_mem)

        bad_q, _ = np.linalg.qr(np.random.default_rng(999).normal(size=(24, 24)))
        with self.assertRaises(SemanticTransferRefusalError):
            transfer_s2_to_target_architecture(
                self.cert_b, target_d_model=24, target_n_layers=3, target_d_ff=48, basis_q=bad_q
            )


if __name__ == "__main__":
    unittest.main()
