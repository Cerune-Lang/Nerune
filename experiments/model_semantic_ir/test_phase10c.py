"""Unit tests for Phase 10c: Neural HLS Resource Allocation & Cost Model."""

from __future__ import annotations

import unittest

from phase10c_resource_cost_model import (
    ResourceBudget,
    estimate_cpwl_mlp_synthesis_cost,
    plan_sequential_dead_lane_allocations,
)
from run_phase10c import run_phase10c


class TestPhase10cResourceCostModel(unittest.TestCase):
    def test_resource_cost_budget_and_dead_lane_exhaustion(self) -> None:
        obs = run_phase10c()
        self.assertTrue(obs["cpwl_synthesis"]["feasible_check"]["feasible"])
        self.assertFalse(obs["cpwl_synthesis"]["tight_budget_rejection"]["feasible"])

        tf = obs["transformer_tensor_graph_cost"]
        self.assertEqual(tf["cost"]["param_count"], 512)
        self.assertEqual(tf["cost"]["static_memory_bytes"], 7936)
        self.assertTrue(tf["exact_budget_check"]["feasible"])
        self.assertFalse(tf["under_budget_rejection"]["feasible"])

        seq = obs["sequential_dead_lane_plan"]
        self.assertFalse(seq["all_accepted"])
        self.assertEqual(seq["exhausted_at_step"], 4)
        self.assertEqual(seq["final_remaining_dead_lanes"], 0)

    def test_rejects_invalid_budget_or_dims(self) -> None:
        with self.assertRaises(ValueError):
            ResourceBudget(max_memory_bytes=-1)
        with self.assertRaises(ValueError):
            estimate_cpwl_mlp_synthesis_cost(d_in=0, n_hinges=1)
        with self.assertRaises(ValueError):
            plan_sequential_dead_lane_allocations(-1, [])
        with self.assertRaises(ValueError):
            plan_sequential_dead_lane_allocations(1, ["unknown_op"])


if __name__ == "__main__":
    unittest.main()
