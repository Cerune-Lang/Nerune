"""Unit tests for Phase 10b (Issue #2): Randomized Differential Testing, Causal Intervention Fuzzing,
and Minimal Counterexample Shrinking."""

from __future__ import annotations

import unittest

from neir_io import dumps_canonical_neir_json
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

    def test_canonical_json_float_exponent_matches_rust_ryu(self) -> None:
        txt = dumps_canonical_neir_json(
            {"eps": 1.0e-5, "eps15": 1.5e-5, "e6": 1.0e-6, "tiny": 1.5e-12, "huge": 1.0e20, "literal_str": "1e-05 should stay intact"}
        )
        self.assertIn('"eps": 0.00001', txt)
        self.assertIn('"eps15": 0.000015', txt)
        self.assertIn('"e6": 1e-6', txt)
        self.assertIn('"tiny": 1.5e-12', txt)
        self.assertIn('"huge": 1e20', txt)
        self.assertIn('"literal_str": "1e-05 should stay intact"', txt)


if __name__ == "__main__":
    unittest.main()
