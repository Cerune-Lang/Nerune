"""Unit tests for Phase 10b (Issue #2): Randomized Differential Testing, Causal Intervention Fuzzing,
and Minimal Counterexample Shrinking."""

from __future__ import annotations

import unittest

from phase10b_random_differential import shrink_operation_sequence
from run_phase10b import run_phase10b


class TestPhase10bIssue2RandomDifferential(unittest.TestCase):
    def test_random_differential_causal_fuzz_and_shrinker(self) -> None:
        obs = run_phase10b()
        diff = obs["random_differential_neir_v2"]
        self.assertEqual(diff["trials"], 12)
        self.assertLessEqual(diff["max_py_vs_numpy_ref_err"], 1.0e-12)
        if diff["max_rust_vs_py_err"] is not None:
            self.assertLessEqual(diff["max_rust_vs_py_err"], 1.0e-12)

        cf = obs["random_causal_intervention_and_gauge"]
        self.assertTrue(cf["exact_zero_past_leakage"])
        self.assertLessEqual(cf["max_random_gauge_err"], 1.0e-12)

        sh = obs["counterexample_shrinker_check"]
        self.assertTrue(sh["minimized_exact"])
        self.assertEqual(sh["shrunk_len"], 2)

    def test_shrinker_rejects_non_failing_sequence(self) -> None:
        with self.assertRaises(ValueError):
            shrink_operation_sequence([{"op": "ok"}], lambda _: False)


if __name__ == "__main__":
    unittest.main()
