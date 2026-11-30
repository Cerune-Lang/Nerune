"""Unit tests for Phase 9b: Generalized Random-Init Induction LM & DAS Orthogonal Subspace Abstraction."""

from __future__ import annotations

import unittest

from phase8b_multilayer_causal_lm import make_multilayer_causal_lm
from phase9b_das_subspace_abstraction import fit_das_orthogonal_subspace, train_generalized_induction_lm
from run_phase9b import run_phase9b


class TestPhase9bDASSubspaceAbstraction(unittest.TestCase):
    def test_generalized_induction_and_das_subspace_recovery(self) -> None:
        obs = run_phase9b()
        tr = obs["training"]
        self.assertGreaterEqual(tr["heldout_query_acc"], 0.95)
        self.assertGreaterEqual(
            max(tr["head_role_discovery"]["layer0_prev_token_head_scores"]), 0.80
        )
        self.assertGreaterEqual(
            max(tr["head_role_discovery"]["layer1_lookup_head_scores"]), 0.80
        )

        sk = obs["same_key_full_slot"]
        self.assertGreaterEqual(sk["same_key_iia"], 0.95)
        self.assertGreaterEqual(sk["unmatched_slot_control_preservation"], 0.95)

        ck = obs["cross_key_das_comparison"]
        self.assertLessEqual(ck["das_fit_stats"]["orthonormality_err"], 1.0e-12)
        self.assertEqual(len(ck["axis_aligned_rank6_coords"]), 6)
        self.assertTrue(ck["das_beats_full_slot_and_axis_aligned"])

    def test_rejects_invalid_das_hyperparameters(self) -> None:
        m = make_multilayer_causal_lm(n_layers=2, vocab_size=6, seq_len=6, d_model=8, n_heads=2, d_ff=16)
        with self.assertRaises(ValueError):
            fit_das_orthogonal_subspace(m, [], rank=0)
        with self.assertRaises(ValueError):
            fit_das_orthogonal_subspace(m, [], rank=8)
        with self.assertRaises(ValueError):
            train_generalized_induction_lm(steps=0)


if __name__ == "__main__":
    unittest.main()
