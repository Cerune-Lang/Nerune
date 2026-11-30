"""Unit tests for Phase 10d: Neural HLS High-Level Algorithm -> Transformer Synthesis."""

from __future__ import annotations

import unittest

from phase10c_resource_cost_model import ResourceBudget
from phase10d_algo_to_transformer_synth import (
    AlgorithmicSpec,
    ResourceBudgetExceededError,
    synthesize_algorithm_to_transformer,
)
from run_phase10d import run_phase10d


class TestPhase10dAlgorithmToTransformerSynthesis(unittest.TestCase):
    def test_all_three_algorithms_synthesize_with_100pct_acc_and_parity(self) -> None:
        obs = run_phase10d()
        self.assertTrue(obs["tight_budget_refusal_verified"])
        for kind in ("associative_recall", "first_token_copy", "prev_token_echo"):
            r = obs["synthesized_algorithms"][kind]
            self.assertEqual(r["heldout_exact_spec_acc"], 1.0)
            self.assertTrue(r["neir_valid"])
            self.assertLessEqual(r["neir_py_vs_model_max_err"], 1.0e-12)
            if r["neir_rust_vs_py_max_err"] is not None:
                self.assertLessEqual(r["neir_rust_vs_py_max_err"], 1.0e-12)
        ca = obs["synthesized_algorithms"]["associative_recall"]["causal_abstraction"]
        self.assertEqual(ca["matched_iia"], 1.0)
        self.assertEqual(ca["control_preservation_rate"], 1.0)

    def test_rejects_invalid_spec_and_tight_budget(self) -> None:
        with self.assertRaises(ValueError):
            AlgorithmicSpec(kind="unknown", vocab_size=6, seq_len=6)
        with self.assertRaises(ValueError):
            AlgorithmicSpec(kind="associative_recall", vocab_size=6, seq_len=7)
        with self.assertRaises(ResourceBudgetExceededError):
            synthesize_algorithm_to_transformer(
                AlgorithmicSpec(kind="first_token_copy", vocab_size=6, seq_len=6),
                budget=ResourceBudget(max_memory_bytes=64),
            )


if __name__ == "__main__":
    unittest.main()
