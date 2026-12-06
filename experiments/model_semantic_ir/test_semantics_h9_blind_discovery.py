"""Unit tests for H9 Label-Free Blind Causal Variable Discovery (Wall 1)
pure Rayleigh/disentanglement math and recorded empirical invariants on GPT-2 Small & Qwen2.5-0.5B.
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
from semantics_h9_blind_discovery import (  # noqa: E402
    DEFAULT_OUT_PATH as H9_OUT_PATH,
    fit_blind_causal_rayleigh_basis,
    fit_blind_disentangled_basis,
    fit_blind_raw_pca_basis,
    subspace_capture_fraction,
)
from semantics_h9b_multitemplate_rayleigh_pca import (  # noqa: E402
    DEFAULT_OUT_PATH as H9B_OUT_PATH,
    detect_rare_repeated_token_roles,
    fit_rayleigh_ranked_pca_basis,
    fit_truncated_rayleigh_basis,
)


class TestH9PureBlindMath(unittest.TestCase):
    def test_synthetic_two_variable_blind_disentanglement(self) -> None:
        """Even when nuisance/modulator V2 has 5x larger variance than causal switch V1,
        Rayleigh top-1 isolates V1 and orthogonal PCA_perp top-1 isolates V2 with zero labels.
        """
        rng = np.random.default_rng(123)
        d = 16
        # Ground truth orthogonal axes: e0 = causal switch V1 (small variance), e1 = modulator V2 (5x larger variance)
        e0 = np.zeros(d)
        e0[0] = 1.0
        e1 = np.zeros(d)
        e1[1] = 1.0
        n = 40
        v1_signs = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n)])
        v2_signs = np.array([1.0 if (i // 2) % 2 == 0 else -1.0 for i in range(n)])
        noise = rng.normal(scale=0.05, size=(n, d))
        noise[:, 0] = 0.0
        noise[:, 1] = 0.0
        vecs = np.outer(v1_signs, 1.0 * e0) + np.outer(v2_signs, 5.0 * e1) + noise

        # Label-free partition: high_pairs = pairs where V1 differs; low_pairs = pairs where V1 matches (V2 still varies!)
        high_pairs = [(i, j) for i in range(n) for j in range(n) if v1_signs[i] != v1_signs[j]]
        low_pairs = [(i, j) for i in range(n) for j in range(n) if i != j and v1_signs[i] == v1_signs[j]]

        # Raw PCA top-1 picks high-variance V2 and misses V1!
        u_pca = fit_blind_raw_pca_basis(vecs, max_rank=2)
        self.assertGreater(float(np.dot(u_pca[:, 0], e1) ** 2), 0.99)
        self.assertLess(float(np.dot(u_pca[:, 0], e0) ** 2), 0.01)

        # Rayleigh top-1 isolates V1 despite 25x smaller variance!
        u_ray, evals = fit_blind_causal_rayleigh_basis(vecs, high_pairs, low_pairs, max_rank=2, reg_frac=0.05)
        self.assertGreater(evals[0], 10.0)
        self.assertGreater(float(np.dot(u_ray[:, 0], e0) ** 2), 0.99)
        self.assertLess(float(np.dot(u_ray[:, 0], e1) ** 2), 0.01)

        # Disentangled 2-axis basis cleanly separates Axis 0 = V1 and Axis 1 = V2
        u_dis = fit_blind_disentangled_basis(vecs, u_ray[:, 0], max_rank=2)
        self.assertGreater(float(np.dot(u_dis[:, 0], e0) ** 2), 0.99)
        self.assertLess(float(np.dot(u_dis[:, 0], e1) ** 2), 0.01)
        self.assertLess(float(np.dot(u_dis[:, 1], e0) ** 2), 0.01)
        self.assertGreater(float(np.dot(u_dis[:, 1], e1) ** 2), 0.99)
        self.assertAlmostEqual(subspace_capture_fraction(u_dis, np.stack([e0, e1], axis=1)), 1.0, places=3)


class TestRecordedH9BlindDiscoveryInvariants(unittest.TestCase):
    def test_recorded_h9_observations(self) -> None:
        if not H9_OUT_PATH.exists():
            self.skipTest("observations_semantics_h9_blind_discovery.json not yet generated")
        data = json.loads(H9_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-semantics-h9-blind-discovery-v1")

        # --- GPT-2 Small ---
        g = data["models"]["gpt2_small"]
        gs1 = g["stage1_blind_site_localization"]["discovered_site"]
        self.assertEqual(gs1["layer"], 6)
        self.assertEqual(gs1["token_role"], "S2")
        self.assertAlmostEqual(gs1["source_copy_leak_rate"], 0.0)
        self.assertGreater(gs1["abstract_routing_score"], 0.25)

        g_ax = g["stage3_unsealed_unseen_audit"]["axis_disentanglement"]
        # Clean blind 2-axis disentanglement with near-zero off-diagonals (< 0.01)
        self.assertGreater(g_ax["axis0_rayleigh_cos_sq_pos"], 0.65)
        self.assertLess(g_ax["axis0_rayleigh_cos_sq_gender"], 0.01)
        self.assertLess(g_ax["axis1_pca_perp_cos_sq_pos"], 0.01)
        self.assertGreater(g_ax["axis1_pca_perp_cos_sq_gender"], 0.75)

        # Disentangled r=4 lifts unseen IIA above both Rayleigh-only (0.0) and Raw-PCA-only (0.0)
        g_r4 = g["stage3_unsealed_unseen_audit"]["by_rank"]["4"]
        self.assertAlmostEqual(g_r4["blind_causal_rayleigh"]["iia_pair"], 0.0)
        self.assertAlmostEqual(g_r4["blind_raw_pca"]["iia_pair"], 0.0)
        self.assertGreater(g_r4["blind_disentangled_rayleigh_plus_pca"]["iia_pair"], 0.40)
        self.assertTrue(g["stage3_unsealed_unseen_audit"]["emitted_s2_contract_verified"])
        self.assertTrue(verify_common_ir_document(g["stage3_unsealed_unseen_audit"]["emitted_s2_contract"])["valid"])

        # --- Qwen2.5-0.5B ---
        q = data["models"]["qwen25_0_5b"]
        qs1 = q["stage1_blind_site_localization"]["discovered_site"]
        self.assertEqual(qs1["layer"], 13)
        self.assertEqual(qs1["token_role"], "S2")
        self.assertAlmostEqual(qs1["self_routing_flip_rate"], 0.5)
        self.assertAlmostEqual(qs1["source_copy_leak_rate"], 0.0)

        q_ax = q["stage3_unsealed_unseen_audit"]["axis_disentanglement"]
        self.assertGreater(q_ax["axis0_rayleigh_cos_sq_pos"], 0.78)
        self.assertLess(q_ax["axis0_rayleigh_cos_sq_gender"], 0.01)
        self.assertLess(q_ax["axis1_pca_perp_cos_sq_pos"], 0.01)
        self.assertGreater(q_ax["axis1_pca_perp_cos_sq_gender"], 0.85)

        q_r2 = q["stage3_unsealed_unseen_audit"]["by_rank"]["2"]
        self.assertGreaterEqual(q_r2["blind_raw_pca"]["iia_pair"], 0.875 - 1e-9)
        self.assertGreaterEqual(q_r2["blind_disentangled_rayleigh_plus_pca"]["iia_pair"], 0.5)
        self.assertAlmostEqual(q_r2["random_baseline"]["iia_pair"], 0.0)
        self.assertTrue(q["stage3_unsealed_unseen_audit"]["emitted_s2_contract_verified"])
        self.assertTrue(verify_common_ir_document(q["stage3_unsealed_unseen_audit"]["emitted_s2_contract"])["valid"])


class TestH9bMultiTemplateAndRayleighPCA(unittest.TestCase):
    def test_idf_rare_repeated_token_roles_skips_frequent_function_words(self) -> None:
        # Token 1 = "the", Token 2 = "to" repeat in every sentence (high doc freq = 4),
        # while rare entity tokens (101, 102, 103, 104) repeat only in their own sentence (doc freq = 1).
        corpus = [
            [1, 101, 2, 1, 200, 101, 2, 300],         # rare dup 101 at (1, 5), len 8
            [1, 2, 102, 1, 201, 202, 102, 2, 301],    # rare dup 102 at (2, 6), len 9
            [1, 103, 1, 2, 203, 204, 205, 103, 2],    # rare dup 103 at (1, 7), len 9
            [2, 1, 104, 206, 104, 1, 2],              # rare dup 104 at (2, 4), len 7
        ]
        roles = detect_rare_repeated_token_roles(corpus)
        self.assertEqual(roles[0], {"RARE_DUP_1": 1, "RARE_DUP_2": 5, "END": 7})
        self.assertEqual(roles[1], {"RARE_DUP_1": 2, "RARE_DUP_2": 6, "END": 8})
        self.assertEqual(roles[2], {"RARE_DUP_1": 1, "RARE_DUP_2": 7, "END": 8})
        self.assertEqual(roles[3], {"RARE_DUP_1": 2, "RARE_DUP_2": 4, "END": 6})

    def test_rayleigh_ranked_and_truncated_pca_suppress_template_nuisance(self) -> None:
        rng = np.random.default_rng(777)
        d, n = 32, 40
        e_causal = np.zeros(d)
        e_causal[0] = 1.0
        v_causal = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n)])
        # 3 huge template-syntax nuisance axes (6x amplitude) pollute raw PCA
        tpl_ids = np.array([i // 8 for i in range(n)])
        vecs = np.outer(v_causal, 1.0 * e_causal)
        for k in range(3):
            e_t = np.zeros(d)
            e_t[k + 1] = 1.0
            vecs += np.outer(np.cos(1.3 * (tpl_ids + k)), 6.0 * e_t)
        vecs += rng.normal(scale=0.05, size=(n, d))

        high_pairs = [(i, j) for i in range(n) for j in range(n) if v_causal[i] != v_causal[j]]
        low_pairs = [(i, j) for i in range(n) for j in range(n) if i != j and v_causal[i] == v_causal[j]]

        u_pca = fit_blind_raw_pca_basis(vecs, max_rank=2)
        self.assertLess(subspace_capture_fraction(u_pca, e_causal[:, None]), 0.05)

        u_ranked, _ = fit_rayleigh_ranked_pca_basis(vecs, high_pairs, low_pairs, pca_pool_m=8, max_rank=2)
        u_trunc, _ = fit_truncated_rayleigh_basis(vecs, high_pairs, low_pairs, pca_pool_m=8, max_rank=2, reg_frac=0.20)
        self.assertGreater(float(np.dot(u_ranked[:, 0], e_causal) ** 2), 0.98)
        self.assertGreater(float(np.dot(u_trunc[:, 0], e_causal) ** 2), 0.98)

    def test_recorded_h9b_multitemplate_invariants(self) -> None:
        if not H9B_OUT_PATH.exists():
            self.skipTest("observations_semantics_h9b_multitemplate.json not yet generated")
        data = json.loads(H9B_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-semantics-h9b-multitemplate-v1")

        # --- GPT-2 Small ---
        g = data["models"]["gpt2_small"]
        self.assertEqual(g["unique_prompt_lengths"], [12, 14, 18])
        self.assertEqual(g["unique_rare_dup2_positions"], [7, 9, 13])
        self.assertAlmostEqual(g["rare_dup2_idf_alignment_acc"], 1.0)
        self.assertEqual(g["stage1_blind_role_localization"]["discovered_site"]["layer"], 8)
        self.assertEqual(g["stage1_blind_role_localization"]["discovered_site"]["token_role"], "END")

        g_r2 = g["stage3_unseen_template_and_names_audit"]["by_rank"]["2"]
        self.assertAlmostEqual(g_r2["blind_raw_pca"]["iia_pair"], 0.0)
        self.assertAlmostEqual(g_r2["blind_full_rayleigh"]["iia_pair"], 0.0)
        self.assertGreater(g_r2["blind_rayleigh_ranked_pca"]["iia_pair"], 0.55)

        g_r4 = g["stage3_unseen_template_and_names_audit"]["by_rank"]["4"]
        self.assertGreater(g_r4["blind_truncated_rayleigh"]["iia_pair"], 0.65)
        self.assertGreater(g_r4["blind_truncated_rayleigh"]["iia_top1"], 0.65)
        self.assertAlmostEqual(g_r4["blind_truncated_rayleigh"]["src_beats_pair"], 0.0)
        self.assertTrue(g["stage3_unseen_template_and_names_audit"]["emitted_s2_contract_verified"])
        self.assertTrue(
            verify_common_ir_document(g["stage3_unseen_template_and_names_audit"]["emitted_s2_contract"])["valid"]
        )

        # --- Qwen2.5-0.5B ---
        q = data["models"]["qwen25_0_5b"]
        self.assertEqual(q["unique_prompt_lengths"], [12, 14, 18])
        self.assertEqual(q["unique_rare_dup2_positions"], [7, 9, 13])
        self.assertAlmostEqual(q["rare_dup2_idf_alignment_acc"], 1.0)
        # Stage 1 full-vector top-1 is L12, while Stage 1b low-rank bottleneck check blindly selects L13!
        self.assertEqual(q["stage1_blind_role_localization"]["stage1_full_vec_top1"]["layer"], 12)
        self.assertEqual(q["stage1_blind_role_localization"]["discovered_site"]["layer"], 13)
        self.assertEqual(q["stage1_blind_role_localization"]["discovered_site"]["token_role"], "RARE_DUP_2")

        q_r2 = q["stage3_unseen_template_and_names_audit"]["by_rank"]["2"]
        self.assertAlmostEqual(q_r2["blind_raw_pca"]["iia_pair"], 0.0)
        self.assertAlmostEqual(q_r2["blind_full_rayleigh"]["iia_pair"], 0.0)
        self.assertGreaterEqual(q_r2["blind_truncated_rayleigh"]["iia_pair"], 0.5)
        self.assertGreater(q_r2["blind_truncated_rayleigh"]["gt_pos1_capture"], 0.90)

        q_r4 = q["stage3_unseen_template_and_names_audit"]["by_rank"]["4"]
        q_or = q["stage3_unseen_template_and_names_audit"]["supervised_oracle_r2"]
        self.assertAlmostEqual(q_r4["blind_rayleigh_ranked_pca"]["iia_pair"], q_or["iia_pair"])
        self.assertGreater(q_r4["blind_rayleigh_ranked_pca"]["gt_joint2_capture"], 0.95)
        self.assertAlmostEqual(q_r4["blind_rayleigh_ranked_pca"]["src_beats_pair"], 0.0)
        self.assertTrue(q["stage3_unseen_template_and_names_audit"]["emitted_s2_contract_verified"])
        self.assertTrue(
            verify_common_ir_document(q["stage3_unseen_template_and_names_audit"]["emitted_s2_contract"])["valid"]
        )


if __name__ == "__main__":
    unittest.main()
