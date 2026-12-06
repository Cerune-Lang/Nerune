"""Unit tests for H10 Repetition-Free Label-Free Blind Multi-Hop Bridge Discovery:
pure IDF free-form role alignment, Jensen-Shannon causal-profile clustering,
cross-surface merge-gap separation, and recorded empirical invariants on GPT-2 Small & Qwen2.5-0.5B.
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

from common_semantic_ir import verify_common_ir_document  # noqa: E402
from semantics_h10_blind_multihop_bridge import (  # noqa: E402
    DEFAULT_OUT_PATH as H10_OUT_PATH,
    blind_cluster_from_causal_distance,
    compute_cross_surface_merge_gap,
    detect_idf_freeform_roles,
    jensen_shannon_div,
)


class TestH10PureFreeformHelpers(unittest.TestCase):
    def test_idf_freeform_roles_without_repeated_entities(self) -> None:
        # Shared function/template tokens (1..6) appear in many sentences (high doc freq),
        # while unique entity tokens (101..104) appear once per sentence (NO repetition inside any sentence!).
        corpus = [
            [1, 2, 3, 101, 4],           # len 5, entity 101 at pos 3
            [5, 102, 2, 3, 4, 6],        # len 6, entity 102 at pos 1
            [1, 2, 5, 3, 103, 2, 4],     # len 7, function token 2 repeats, entity 103 at pos 4
            [1, 3, 104, 5, 6, 4],        # len 6, entity 104 at pos 2
        ]
        roles = detect_idf_freeform_roles(corpus)
        self.assertEqual(roles[0]["MAX_IDF"], 3)
        self.assertEqual(roles[0]["END"], 4)
        self.assertEqual(roles[1]["MAX_IDF"], 1)
        self.assertEqual(roles[1]["END"], 5)
        self.assertEqual(roles[2]["MAX_IDF"], 4)
        self.assertEqual(roles[2]["END"], 6)
        self.assertEqual(roles[3]["MAX_IDF"], 2)
        self.assertEqual(roles[3]["END"], 5)
        for r in roles:
            self.assertNotEqual(r["MAX_IDF"], r["SECOND_IDF"])
            self.assertNotEqual(r["MAX_IDF"], r["LOW_IDF"])

    def test_js_divergence_symmetry_and_zero_self(self) -> None:
        p = np.array([0.7, 0.2, 0.1])
        q = np.array([0.1, 0.3, 0.6])
        self.assertAlmostEqual(jensen_shannon_div(p, p), 0.0, places=9)
        self.assertAlmostEqual(jensen_shannon_div(p, q), jensen_shannon_div(q, p), places=9)
        self.assertGreater(jensen_shannon_div(p, q), 0.1)

    def test_synthetic_cross_surface_clustering_and_merge_gap_layer_jump(self) -> None:
        # 4 entities x 2 distinct surface forms (city vs country) = 8 items
        surface_tids = [10, 20, 11, 21, 12, 22, 13, 23]  # pairs (0,1), (2,3), (4,5), (6,7) share latent entity
        dist = np.full((8, 8), 0.6, dtype=np.float64)
        np.fill_diagonal(dist, 0.0)
        for c in range(4):
            dist[2 * c, 2 * c + 1] = 0.02
            dist[2 * c + 1, 2 * c] = 0.02

        clust = blind_cluster_from_causal_distance(dist, surface_tids)
        for c in range(4):
            self.assertEqual(clust["nearest_cross_idx"][2 * c], 2 * c + 1)
            self.assertEqual(clust["nearest_cross_idx"][2 * c + 1], 2 * c)

        # Layer 0: orthogonal distinct surface embeddings -> low merge gap
        rng = np.random.default_rng(42)
        vecs_l0 = np.eye(8, 16) + rng.normal(scale=0.02, size=(8, 16))
        # Layer 4: cross-surface forms merge onto shared latent entity directions -> high merge gap
        latent = np.eye(4, 16)
        vecs_l4 = np.stack([latent[i // 2] for i in range(8)], axis=0) + rng.normal(scale=0.05, size=(8, 16))

        mg0 = compute_cross_surface_merge_gap(vecs_l0, clust["same_pairs_blind"], clust["diff_pairs_blind"])
        mg4 = compute_cross_surface_merge_gap(vecs_l4, clust["same_pairs_blind"], clust["diff_pairs_blind"])
        self.assertGreater(mg4["merge_gap"], mg0["merge_gap"] + 0.5)


class TestRecordedH10BlindMultihopInvariants(unittest.TestCase):
    def test_recorded_h10_observations(self) -> None:
        if not H10_OUT_PATH.exists():
            self.skipTest("observations_semantics_h10_blind_multihop_bridge.json not yet generated")
        data = json.loads(H10_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-semantics-h10-blind-multihop-bridge-v1")

        for mk in ("gpt2_small", "qwen25_0_5b"):
            m = data["models"][mk]
            self.assertEqual(m["unique_prompt_lengths"], [6, 8, 9, 11])
            self.assertEqual(m["unique_max_idf_positions"], [1, 3, 7, 8])
            self.assertAlmostEqual(m["max_idf_entity_alignment_acc"], 1.0)

            s1 = m["stage1_blind_compositional_localization"]
            self.assertEqual(s1["discovered_role"], "MAX_IDF")
            self.assertGreaterEqual(s1["peak_novel_comp_flip_rate"], 0.5)
            # Late END must be rejected as direct output copy (novel_comp == 0.0, direct_copy == 1.0)
            self.assertAlmostEqual(s1["end_output_copy_curve"][-1]["direct_output_copy_rate"], 1.0)
            self.assertAlmostEqual(s1["end_output_copy_curve"][-1]["novel_comp_flip_rate"], 0.0)

            s3 = m["stage3_unsealed_unseen_audit"]
            # Blind cross-surface equivalence (City <-> Country) is 100% nearest-match on both models
            self.assertAlmostEqual(s3["blind_nearest_cross_surface_equiv_acc"], 1.0)
            self.assertGreater(s3["blind_cross_surface_pairwise_f1"], 0.95)
            # Unseen 4 entities: full bridge = 1.0 vs train rank-4 SVD = 0.0 -> auto open_vocab_entity_bridge
            self.assertAlmostEqual(s3["unseen_4_entities_lang_bridge"]["full_site_vector"]["iia_pair"], 1.0)
            self.assertAlmostEqual(s3["unseen_4_entities_lang_bridge"]["train_low_rank_svd_r4"]["iia_pair"], 0.0)
            self.assertAlmostEqual(s3["unseen_4_entities_lang_bridge"]["random_r4"]["iia_pair"], 0.0)
            # Unseen 5th template: 1.0 pair & 1.0 Top-1 on both models
            self.assertAlmostEqual(s3["unseen_5th_template_curr_bridge"]["full_site_vector"]["iia_pair"], 1.0)
            self.assertAlmostEqual(s3["unseen_5th_template_curr_bridge"]["full_site_vector"]["iia_top1"], 1.0)
            self.assertEqual(s3["auto_classified_variable_kind"], "open_vocab_entity_bridge")
            self.assertFalse(s3["emitted_s2_contract"]["prob_distribution_verified"])
            self.assertFalse(s3["emitted_s2_contract"]["strict_exact_equivalence"])
            self.assertTrue(s3["emitted_s2_contract_verified"])
            self.assertTrue(verify_common_ir_document(s3["emitted_s2_contract"])["valid"])

        # Qwen2.5-specific Stage 2 Hop-1 merge spike at L4 (> L0) and unseen Top-1 == 1.0
        q = data["models"]["qwen25_0_5b"]
        self.assertEqual(q["stage2_blind_equivalence_and_bridge_layer"]["discovered_bridge_layer"], 4)
        self.assertGreater(q["stage2_blind_equivalence_and_bridge_layer"]["merge_gap_lift_over_l0"], 0.05)
        self.assertAlmostEqual(
            q["stage3_unsealed_unseen_audit"]["unseen_4_entities_lang_bridge"]["full_site_vector"]["iia_top1"],
            1.0,
        )
        # Qwen2.5 Stage 1 also detects mid-late END relation operator g at L16
        q_g = q["stage1_blind_compositional_localization"]["best_end_relation_operator_site"]
        self.assertEqual(q_g["layer"], 16)
        self.assertGreater(q_g["novel_comp_flip_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
