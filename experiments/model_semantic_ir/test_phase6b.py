"""Unit tests for Phase 6b: Multi-Head Attention S_H x GL symmetries, causal prefix invariance,
incremental KV-cache equivalence, CE6 unmasked future leakage, and dead-head isolation."""

from __future__ import annotations

import unittest
from run_phase6b import run_phase6b


class TestPhase6bMultiHeadCausal(unittest.TestCase):
    def test_mha_symmetry_causal_kv_cache_and_ce6(self) -> None:
        obs = run_phase6b()
        self.assertLessEqual(obs["rq6b_1_mha_symmetry_and_canonicalization"]["max_output_diff"], 1.0e-12)
        self.assertLessEqual(obs["rq6b_1_mha_symmetry_and_canonicalization"]["max_canonical_circuit_diff"], 1.0e-12)
        self.assertTrue(obs["rq6b_2_causal_prefix_and_kv_cache"]["exact_zero_future_leakage"])
        self.assertLessEqual(obs["rq6b_2_causal_prefix_and_kv_cache"]["max_kv_cache_vs_full_causal_diff"], 1.0e-12)
        self.assertTrue(obs["ce6_unmasked_future_token_leakage"]["counterexample_triggered"])
        self.assertEqual(obs["rq6b_3_reserved_dead_head_isolation"]["max_idle_dead_head_diff"], 0.0)
        self.assertLessEqual(obs["rq6b_3_reserved_dead_head_isolation"]["max_additive_patch_delta_err"], 1.0e-12)


if __name__ == "__main__":
    unittest.main()
