"""Unit & recorded-invariant tests for the H10 Closed-Loop Blind Multi-Hop Bridge Compiler
(`blind_multihop_compiler.py`).

Tests:
  1. Pure label-free math: `blind_equivalence_components`, `adjusted_rand_index`, `cluster_purity`,
     and `_prose_nulled_ovr_axis` multi-class separation + prose suppression.
  2. Recorded closed-loop observations (`observations_blind_multihop_compiler.json`) on GPT-2 Small
     and Qwen2.5-0.5B: ARI=1.0, auto `open_vocab_entity_bridge`, verified S2 discovered & composition
     contracts, unseen 5th & 6th templates, cross-hop upstream bridge steering vs 0% random & LOW_IDF,
     invariance I, OOD prose safety, unlink == 0.0, ablation == 0.0.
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

from blind_multihop_compiler import (  # noqa: E402
    DEFAULT_OUT_JSON,
    _prose_nulled_ovr_axis,
    adjusted_rand_index,
    blind_equivalence_components,
    cluster_purity,
)
from common_semantic_ir import S2VariableKind, verify_common_ir_document  # noqa: E402


class TestBlindMultihopCompilerPureMath(unittest.TestCase):
    def test_blind_equivalence_components_merges_cross_surface_pairs_without_labels(self) -> None:
        # 3 latent entities, each appearing under 2 distinct surface tokens x 2 templates = 12 sentences
        # Entity 0: tids {101, 201} at indices 0,1,2,3
        # Entity 1: tids {102, 202} at indices 4,5,6,7
        # Entity 2: tids {103, 203} at indices 8,9,10,11
        surface_tids = [101, 201, 101, 201, 102, 202, 102, 202, 103, 203, 103, 203]
        # Nearest cross-surface neighbor connects each surface to its partner
        nearest_cross = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]
        true_entities = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)

        cids, k = blind_equivalence_components(surface_tids, nearest_cross)
        self.assertEqual(k, 3)
        self.assertAlmostEqual(adjusted_rand_index(cids, true_entities), 1.0, places=9)
        self.assertAlmostEqual(cluster_purity(cids, true_entities), 1.0, places=9)

    def test_prose_nulled_ovr_axis_separates_target_cluster_and_suppresses_prose(self) -> None:
        rng = np.random.default_rng(123)
        d = 24
        # Prose occupies subspace dims [0..5] with huge variance; classes occupy dims [6..11]
        neg_prose = rng.normal(size=(80, d)) * 0.05
        neg_prose[:, :6] += rng.normal(size=(80, 6)) * 4.0

        # Domain shift on dim 12
        pos_k = rng.normal(size=(8, d)) * 0.1
        pos_k[:, 12] += 2.0
        pos_k[:, 6] += 2.0
        pos_k[:, 0] += 0.5  # Correlated prose nuisance!

        oth_k = rng.normal(size=(32, d)) * 0.1
        oth_k[:, 12] += 2.0
        oth_k[:, 7] += 2.0

        w_dom = np.zeros(d, dtype=np.float64)
        w_dom[12] = 1.0
        w_cls = _prose_nulled_ovr_axis(pos_k, oth_k, neg_prose, w_dom, beta_prose=100.0)

        self.assertLess(abs(float(np.dot(w_cls, w_dom))), 1e-9)
        pos_scores = (pos_k / np.linalg.norm(pos_k, axis=1, keepdims=True)) @ w_cls
        oth_scores = (oth_k / np.linalg.norm(oth_k, axis=1, keepdims=True)) @ w_cls
        prose_scores = (neg_prose / np.linalg.norm(neg_prose, axis=1, keepdims=True)) @ w_cls
        self.assertGreater(float(np.min(pos_scores)), float(np.max(oth_scores)) + 0.15)
        self.assertLess(float(np.max(np.abs(prose_scores))), 0.12)


class TestRecordedBlindMultihopCompilerInvariants(unittest.TestCase):
    def test_recorded_h10_closed_loop_observations(self) -> None:
        if not DEFAULT_OUT_JSON.exists():
            self.skipTest("observations_blind_multihop_compiler.json not generated yet")
        data = json.loads(DEFAULT_OUT_JSON.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-blind-multihop-compiler-v1")
        for key in ("gpt2_small", "qwen2.5_0.5b"):
            self.assertIn(key, data["models"])
            m = data["models"][key]
            s1 = m["stage1_blind_localization"]
            s2 = m["stage2_blind_equivalence_and_bridge"]
            s3 = m["stage3_compiled_overlay_bundle"]
            s4 = m["stage4_disk_reload_closed_loop_audit"]
            cl = s4["closed_loop_cross_hop_bridge_steering"]

            # Stage 1 & 2: repetition-free MAX_IDF & 100% blind clustering
            self.assertEqual(s1["discovered_role"], "MAX_IDF")
            self.assertEqual(s2["n_blind_clusters"], 6)
            self.assertAlmostEqual(s2["unsealed_adjusted_rand_index"], 1.0, places=6)
            self.assertAlmostEqual(s2["unsealed_cluster_purity"], 1.0, places=6)

            # Stage 3: open_vocab_entity_bridge & verified S2 contracts + NEIR v2
            self.assertTrue(s3["neir_v2_verified"])
            self.assertEqual(s3["auto_classified_variable_kind"], S2VariableKind.OPEN_VOCAB_ENTITY_BRIDGE.value)
            self.assertTrue(s3["s2_discovered_contract_verified"])
            self.assertTrue(s3["s2_composition_contract_verified"])
            self.assertTrue(verify_common_ir_document(s3["s2_discovered_contract"])["valid"])
            self.assertTrue(verify_common_ir_document(s3["s2_composition_contract"])["valid"])
            self.assertFalse(s3["s2_discovered_contract"]["strict_exact_equivalence"])

            # Stage 4: strict disk reload, read-only base weights, unlink/ablation == 0.0, strong steering vs 0% controls
            self.assertTrue(s4["disk_reload_sha256_verified"])
            self.assertTrue(s4["read_only_base_weights_verified"])
            self.assertEqual(s4["reversible_unlink_max_abs_diff"], 0.0)
            self.assertEqual(s4["causal_ablation_max_abs_diff"], 0.0)
            self.assertLess(s4["neir_v2_bridge_max_abs_diff"], 1e-4)
            self.assertGreaterEqual(s4["train_24_mixed_multihop_clean_top1_acc"], 0.95)
            self.assertGreaterEqual(s4["unseen_5th_template_curr_clean_top1_acc"], 0.80)
            self.assertGreaterEqual(cl["full_bridge_top1_acc"], 0.80)
            self.assertLessEqual(cl["random_vector_top1_acc"], 0.05)
            self.assertLessEqual(cl["wrong_site_low_idf_top1_acc"], 0.05)
            self.assertEqual(s4["invariance_I_top1_flips"], 0)
            self.assertLess(abs(s4["ood_prose_delta_ppl"]), 0.05)


if __name__ == "__main__":
    unittest.main()
