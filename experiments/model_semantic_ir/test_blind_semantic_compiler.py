"""Unit tests for the Closed-Loop Blind Semantic Compiler (Blind Discovery -> S2 IR -> Read-Only Overlay):
pure signed causal graph spectral partition + v1-weighted geometric completion,
prose-nulled state axis math, and recorded end-to-end invariants on GPT-2 Small & Qwen2.5-0.5B.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from blind_semantic_compiler import (  # noqa: E402
    DEFAULT_OUT_JSON as COMPILER_OUT_JSON,
    _prose_nulled_state_axis,
    binary_partition_purity_up_to_flip,
    blind_signed_causal_graph_partition,
)
from common_semantic_ir import verify_common_ir_document  # noqa: E402


class TestBlindSemanticCompilerPureMath(unittest.TestCase):
    def test_signed_causal_graph_v1_geometric_completion_recovers_isolated_nodes(self) -> None:
        """Even with 3 huge template-syntax axes (8x variance) AND 30% isolated 0-edge nodes,
        v1-weighted geometric completion recovers 100% of the binary latent causal state!
        """
        rng = np.random.default_rng(2026)
        n, d = 40, 24
        z_true = np.array([i % 2 for i in range(n)], dtype=np.int64)
        e_causal = np.zeros(d)
        e_causal[0] = 1.0
        vecs = np.outer(2 * z_true - 1, 1.0 * e_causal)
        # Add 3 huge template-syntax nuisance axes (balanced across z_true=0 and z_true=1)
        tpl = np.array([i // 8 for i in range(n)])
        for k in range(3):
            et = np.zeros(d)
            et[k + 1] = 1.0
            vecs += np.outer(np.cos(1.1 * (tpl + k)), 8.0 * et)
        vecs += rng.normal(scale=0.05, size=(n, d))

        # Only nodes 0..27 participate in causal swaps (complete balanced subgraph);
        # nodes 28..39 (30%) are completely isolated with 0 causal edges!
        high_pairs = [(i, j) for i in range(28) for j in range(28) if z_true[i] != z_true[j]]
        low_pairs = [(i, j) for i in range(28) for j in range(28) if i != j and z_true[i] == z_true[j]]

        z_hat, u_switch, diag = blind_signed_causal_graph_partition(vecs, high_pairs, low_pairs)
        purity, _ = binary_partition_purity_up_to_flip(z_hat, z_true)
        self.assertEqual(purity, 1.0)
        self.assertGreater(float(np.dot(u_switch, e_causal) ** 2), 0.98)
        self.assertGreater(diag["causal_cut_score"], 0.99)

    def test_prose_nulled_state_axis_suppresses_prose_projection(self) -> None:
        rng = np.random.default_rng(99)
        d = 16
        e_state = np.zeros(d)
        e_state[0] = 1.0
        e_prose = np.zeros(d)
        e_prose[1] = 1.0
        w_dom = np.zeros(d)
        w_dom[2] = 1.0

        # State contrast is polluted by a shared prose direction e_prose
        pos0 = np.tile(e_state + 0.5 * e_prose, (10, 1)) + rng.normal(scale=0.02, size=(10, d))
        pos1 = np.tile(-e_state - 0.5 * e_prose, (10, 1)) + rng.normal(scale=0.02, size=(10, d))
        neg_prose = np.outer(rng.normal(scale=2.0, size=50), e_prose) + rng.normal(scale=0.01, size=(50, d))

        w_clean = _prose_nulled_state_axis(pos0, pos1, neg_prose, w_dom, beta_prose=100.0)
        self.assertAlmostEqual(float(np.dot(w_clean, w_dom)), 0.0, places=9)
        self.assertGreater(abs(float(np.dot(w_clean, e_state))), 0.95)
        self.assertLess(abs(float(np.dot(w_clean, e_prose))), 0.05)


class TestRecordedBlindSemanticCompilerInvariants(unittest.TestCase):
    def test_recorded_closed_loop_observations(self) -> None:
        if not COMPILER_OUT_JSON.exists():
            self.skipTest("observations_blind_semantic_compiler.json not yet generated")
        data = json.loads(COMPILER_OUT_JSON.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-blind-semantic-compiler-v1")

        # --- GPT-2 Small ---
        g = data["models"]["gpt2_small"]
        self.assertEqual(g["stage1_and_1b_blind_discovery"]["discovered_layer"], 8)
        self.assertEqual(g["stage1_and_1b_blind_discovery"]["discovered_role"], "END")
        self.assertGreaterEqual(g["stage2_blind_1d_switch_and_partition"]["unsealed_z_hat_purity_acc"], 0.85 - 1e-9)

        g3 = g["stage3_compiled_overlay_bundle"]
        self.assertEqual(g3["added_ffn_units"], 2)
        self.assertTrue(g3["neir_v2_verified"])
        self.assertTrue(g3["s2_discovered_contract_verified"])
        self.assertTrue(g3["s2_composition_contract_verified"])
        self.assertFalse(g3["s2_discovered_strict_exact_equivalence"])
        self.assertTrue(verify_common_ir_document(g3["s2_discovered_contract"])["valid"])
        self.assertTrue(verify_common_ir_document(g3["s2_composition_contract"])["valid"])

        g4 = g["stage4_disk_reload_closed_loop_audit"]
        self.assertTrue(g4["disk_reload_sha256_verified"])
        self.assertTrue(g4["read_only_base_weights_verified"])
        self.assertEqual(g4["reversible_unlink_max_abs_diff"], 0.0)
        self.assertEqual(g4["causal_ablation_max_abs_diff"], 0.0)
        self.assertLess(g4["neir_v2_bridge_max_abs_diff"], 1e-4)
        self.assertAlmostEqual(g4["unseen_6th_template_clean_pair_acc"], 1.0)
        self.assertGreaterEqual(g4["unseen_6th_template_clean_top1_acc"], 0.75 - 1e-9)
        self.assertGreater(g4["closed_loop_blind_upstream_steering"]["hybrid_iia_pair"], 0.95)
        self.assertAlmostEqual(g4["closed_loop_random_upstream_control"]["hybrid_iia_pair"], 0.0)
        self.assertEqual(g4["invariance_I_top1_flips"], 0)
        self.assertAlmostEqual(g4["invariance_I_max_prob_l1_error"], 0.0)
        self.assertAlmostEqual(g4["ood_prose_delta_ppl"], 0.0)

        # --- Qwen2.5-0.5B ---
        q = data["models"]["qwen25_0_5b"]
        self.assertEqual(q["stage1_and_1b_blind_discovery"]["discovered_layer"], 13)
        self.assertEqual(q["stage1_and_1b_blind_discovery"]["discovered_role"], "RARE_DUP_2")
        self.assertAlmostEqual(q["stage2_blind_1d_switch_and_partition"]["unsealed_z_hat_purity_acc"], 1.0)

        q3 = q["stage3_compiled_overlay_bundle"]
        self.assertEqual(q3["slot_kind"], "native_bias_free_swiglu")
        self.assertEqual(q3["added_ffn_units"], 2)
        self.assertTrue(q3["neir_v2_verified"])
        self.assertTrue(q3["s2_discovered_contract_verified"])
        self.assertTrue(q3["s2_composition_contract_verified"])
        self.assertFalse(q3["s2_discovered_strict_exact_equivalence"])
        self.assertTrue(verify_common_ir_document(q3["s2_discovered_contract"])["valid"])
        self.assertTrue(verify_common_ir_document(q3["s2_composition_contract"])["valid"])

        q4 = q["stage4_disk_reload_closed_loop_audit"]
        self.assertTrue(q4["disk_reload_sha256_verified"])
        self.assertTrue(q4["read_only_base_weights_verified"])
        self.assertEqual(q4["reversible_unlink_max_abs_diff"], 0.0)
        self.assertEqual(q4["causal_ablation_max_abs_diff"], 0.0)
        self.assertLess(q4["neir_v2_bridge_max_abs_diff"], 1e-4)
        self.assertAlmostEqual(q4["unseen_6th_template_clean_pair_acc"], 1.0)
        self.assertAlmostEqual(q4["unseen_6th_template_clean_top1_acc"], 1.0)
        self.assertAlmostEqual(q4["closed_loop_blind_upstream_steering"]["hybrid_iia_pair"], 1.0)
        self.assertAlmostEqual(q4["closed_loop_blind_upstream_steering"]["hybrid_iia_top1"], 1.0)
        self.assertAlmostEqual(q4["closed_loop_random_upstream_control"]["hybrid_iia_pair"], 0.0)
        self.assertEqual(q4["invariance_I_top1_flips"], 0)
        self.assertLess(q4["invariance_I_max_prob_l1_error"], 0.01)


if __name__ == "__main__":
    unittest.main()
