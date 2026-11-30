"""Unit tests for Phase 10f: Neural HLS Algorithm-Level Partial Re-Synthesis."""

from __future__ import annotations

import unittest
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


class TestPhase10fPartialResynthesis(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = AlgorithmicSpec(kind="associative_recall", vocab_size=6, seq_len=6)
        cls.base_art = synthesize_algorithm_to_transformer(cls.spec)
        cls.base_model = cls.base_art.model
        cls.xs_all, _ = make_induction_recall_dataset(num_seqs=256, seq_len=6, vocab_size=6, seed=10601)

    def test_key_remap_eib_exact_and_involution(self) -> None:
        rows = [
            self.xs_all[i]
            for i in range(self.xs_all.shape[0])
            if int(self.xs_all[i, -1]) not in (0, 1)
            or {0, 1}.issubset({int(self.xs_all[i, 0]), int(self.xs_all[i, 2])})
        ]
        xs_remap = np.stack(rows, axis=0)
        res = partial_resynth_key_remap(self.base_model, key_a=0, key_b=1)
        self.assertEqual(res.grad_steps_used, 0)
        self.assertEqual(res.extra_params_added, 0)

        eib = evaluate_eib_contract(
            self.base_model,
            res.patched_model,
            xs_remap,
            is_edit_fn=lambda s: int(s[-1]) in (0, 1),
            expected_patched_fn=lambda s: eval_key_remap_spec(s, 0, 1),
        )
        self.assertEqual(eib["edit_set_modified_spec_acc"], 1.0)
        self.assertEqual(eib["invariant_set_pred_preservation_acc"], 1.0)
        self.assertEqual(eib["invariant_set_last_logit_max_abs_diff"], 0.0)

        # Involution: swapping twice restores exact original logits
        res2 = partial_resynth_key_remap(res.patched_model, key_a=0, key_b=1)
        self.assertEqual(
            float(np.max(np.abs(res2.patched_model.forward(self.xs_all) - self.base_model.forward(self.xs_all)))),
            0.0,
        )

    def test_conditional_override_eib_exact_and_boundary_guards(self) -> None:
        res = partial_resynth_conditional_value_override(self.base_model, v_trigger=2, v_target=4, lane_idx=0)
        self.assertEqual(res.grad_steps_used, 0)
        self.assertEqual(res.extra_params_added, 0)
        self.assertEqual(res.metadata["dead_lanes_after"], res.metadata["dead_lanes_before"] - 1)

        eib = evaluate_eib_contract(
            self.base_model,
            res.patched_model,
            self.xs_all,
            is_edit_fn=lambda s: int(s[2 * find_match_slot(s) + 1]) == 2,
            expected_patched_fn=lambda s: eval_conditional_override_spec(s, 2, 4),
        )
        self.assertEqual(eib["edit_set_modified_spec_acc"], 1.0)
        self.assertEqual(eib["invariant_set_pred_preservation_acc"], 1.0)
        self.assertEqual(eib["invariant_set_last_logit_max_abs_diff"], 0.0)
        self.assertEqual(eib["invariant_set_full_matrix_max_abs_diff"], 0.0)

        # Boundary guards: CE11 intermediate layer, CE10 final LayerNorm, reused lane
        with self.assertRaises(PartialResynthesisBoundaryError):
            partial_resynth_conditional_value_override(
                self.base_model, v_trigger=2, v_target=4, lane_idx=0, target_layer=0
            )
        with self.assertRaises(PartialResynthesisBoundaryError):
            partial_resynth_conditional_value_override(
                self.base_model, v_trigger=2, v_target=4, lane_idx=0, has_final_layernorm=True
            )
        with self.assertRaises(PartialResynthesisBoundaryError):
            partial_resynth_conditional_value_override(
                res.patched_model, v_trigger=3, v_target=1, lane_idx=0
            )


if __name__ == "__main__":
    unittest.main()
