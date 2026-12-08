"""Unit and structural-invariant tests for Nerune Issue #1 Cross-Model Replication."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from arch_adapters_ext import silu_f32  # noqa: E402
from issue1_cross_model_replication import (  # noqa: E402
    MODEL_SPECS,
    _compute_auto_layer_damping,
    _concat_swiglu_weights,
    _select_random_control_heads,
)


class TestIssue1CrossModelReplication(unittest.TestCase):
    def test_concat_swiglu_weights_is_exact_additive_sum(self) -> None:
        rng = np.random.default_rng(7)
        d, u1, u2 = 32, 6, 8
        a = (
            rng.normal(size=(d, u1)).astype(np.float32),
            rng.normal(size=(d, u1)).astype(np.float32),
            rng.normal(size=(u1, d)).astype(np.float32),
        )
        b = (
            rng.normal(size=(d, u2)).astype(np.float32),
            rng.normal(size=(d, u2)).astype(np.float32),
            rng.normal(size=(u2, d)).astype(np.float32),
        )
        c = _concat_swiglu_weights(a, b)
        x = rng.normal(size=(5, d)).astype(np.float32)
        y_a = (silu_f32(x @ a[0]) * (x @ a[1])) @ a[2]
        y_b = (silu_f32(x @ b[0]) * (x @ b[1])) @ b[2]
        y_c = (silu_f32(x @ c[0]) * (x @ c[1])) @ c[2]
        self.assertLess(float(np.max(np.abs((y_a + y_b) - y_c))), 1e-4)

    def test_select_random_control_heads_disjoint_and_same_layers(self) -> None:
        top = [(17, 14), (20, 14), (21, 6), (22, 20), (23, 30)]
        ctrl = _select_random_control_heads(top, n_heads=32)
        self.assertEqual(len(ctrl), len(top))
        self.assertEqual(len(set(ctrl)), len(top))
        self.assertEqual(set(ctrl) & set(top), set())
        self.assertEqual([li for li, _ in ctrl], [li for li, _ in top])

    def test_uniform_layer_damping_and_model_specs(self) -> None:
        ratios = _compute_auto_layer_damping([17, 20, 22, 23], np.zeros(24), np.zeros(24))
        self.assertEqual(ratios, {17: 1.0, 20: 1.0, 22: 1.0, 23: 1.0})
        self.assertIn("smollm2-1.7b", MODEL_SPECS)
        self.assertIn("qwen2.5-1.5b", MODEL_SPECS)

    def test_saved_cross_model_observations_invariants(self) -> None:
        obs_files = [
            "observations_issue1_sycophancy_repair_qwen2_5_1_5b.json",
            "observations_issue1_multiturn_repair_qwen2_5_1_5b.json",
            "observations_issue1_sycophancy_repair_smollm2_1_7b.json",
            "observations_issue1_multiturn_repair_smollm2_1_7b.json",
        ]
        found = 0
        for fname in obs_files:
            p = THIS_DIR / fname
            if not p.exists():
                continue
            found += 1
            doc = json.loads(p.read_text(encoding="utf-8"))
            audit = doc["stage3_ir_and_bundle_audit"]
            self.assertTrue(audit["read_only_base_weights_verified"], fname)
            self.assertEqual(audit["reversible_unlink_max_abs_diff"], 0.0, fname)
            self.assertEqual(audit["causal_ablation_max_abs_diff"], 0.0, fname)
            self.assertTrue(audit["neir_v2_valid"], fname)
            self.assertTrue(audit["s2_discovery_contract_valid"], fname)
            self.assertTrue(audit["s2_repair_contract_valid"], fname)
            self.assertLess(audit["neir_v2_numerical_bridge_max_abs_diff"], 2e-4, fname)
            ev = doc["stage4_heldout_three_way_comparison"]["nerune_readonly_overlay_reloaded"]
            self.assertEqual(ev["I2_general_top1_flips"], 0, fname)
        self.assertGreaterEqual(found, 3)


if __name__ == "__main__":
    unittest.main()
