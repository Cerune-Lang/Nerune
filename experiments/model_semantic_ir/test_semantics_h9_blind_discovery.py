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


if __name__ == "__main__":
    unittest.main()
