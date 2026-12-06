"""Unit tests for Step A (Wall 2) and Step B (Wall 3 / H7 Compositionality)
pure geometry helpers and recorded empirical invariants on GPT-2 Small and Qwen2.5-0.5B.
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

from semantics_stepA_wall2_rank_linearity import (  # noqa: E402
    DEFAULT_OUT_PATH as STEP_A_OUT_PATH,
    _participation_dim_from_svals,
)
from semantics_stepB_wall3_compositionality import (  # noqa: E402
    DEFAULT_OUT_PATH as STEP_B_OUT_PATH,
    principal_angles_deg,
    projector_commutator_norm,
    span_basis,
)


class TestCompositionalityGeometryHelpers(unittest.TestCase):
    def test_orthogonal_subspaces_zero_commutator_and_90deg(self) -> None:
        u1 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
        u2 = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        angles = principal_angles_deg(u1, u2)
        for a in angles:
            self.assertAlmostEqual(a, 90.0, places=6)
        self.assertAlmostEqual(projector_commutator_norm(u1, u2), 0.0, places=10)
        q = span_basis(u1, u2)
        self.assertEqual(q.shape, (4, 4))
        np.testing.assert_allclose(q.T @ q, np.eye(4), atol=1e-10)

    def test_oblique_subspaces_nonzero_commutator_and_angle(self) -> None:
        theta = np.deg2rad(60.0)
        u1 = np.array([[1.0], [0.0], [0.0]])
        u2 = np.array([[np.cos(theta)], [np.sin(theta)], [0.0]])
        angles = principal_angles_deg(u1, u2)
        self.assertAlmostEqual(angles[0], 60.0, places=6)
        self.assertGreater(projector_commutator_norm(u1, u2), 0.5)

    def test_participation_dim_exact_cases(self) -> None:
        self.assertAlmostEqual(_participation_dim_from_svals(np.array([5.0, 0.0, 0.0])), 1.0, places=10)
        self.assertAlmostEqual(_participation_dim_from_svals(np.array([2.0, 2.0, 2.0, 2.0])), 4.0, places=10)


class TestRecordedStepAAndStepBInvariants(unittest.TestCase):
    def test_recorded_stepA_wall2_observations(self) -> None:
        if not STEP_A_OUT_PATH.exists():
            self.skipTest("observations_semantics_stepA_wall2.json not yet generated")
        data = json.loads(STEP_A_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-semantics-stepA-wall2-v1")
        self.assertAlmostEqual(data["test_base_acc"], 1.0)

        spec = data["spectral_diagnostics_L13_S2"]
        # Rank-1 mean directions of same_pair and same_subject match identically (cos ~ 1.0)
        self.assertGreater(spec["mean_dir_cos_same_pair_vs_same_subj"], 0.99)
        # Pure same_subject positional signal is nearly 1D (d_eff < 2.0, >75% energy in top-1)
        self.assertLess(spec["participation_dim_same_subject"], 2.0)
        self.assertGreater(spec["top1_energy_frac_same_subject"], 0.75)

        by_r = {row["rank_r"]: row for row in data["rank_curve_N44_L13_S2"]}
        # Same-subject pure position plateaus near 0.50 across ranks, whereas same-pair jumps
        # immediately at r=2 (0.875) and reaches 1.000 pair / >0.70 top-1 at r=44
        self.assertAlmostEqual(by_r[1]["same_subject_s2"]["iia_pair_binary"], 0.5, places=6)
        self.assertLessEqual(by_r[44]["same_subject_s2"]["iia_pair_binary"], 0.55)
        self.assertGreaterEqual(by_r[2]["same_pair_s2"]["iia_pair_binary"], 0.875 - 1e-9)
        self.assertAlmostEqual(by_r[44]["same_pair_s2"]["iia_pair_binary"], 1.0, places=6)
        self.assertGreater(by_r[44]["same_pair_s2"]["iia_top1_exact"], 0.70)
        self.assertAlmostEqual(by_r[44]["random_s2"]["iia_pair_binary"], 0.0, places=6)

    def test_recorded_stepB_wall3_compositionality_observations(self) -> None:
        if not STEP_B_OUT_PATH.exists():
            self.skipTest("observations_semantics_h7_compositionality.json not yet generated")
        data = json.loads(STEP_B_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-semantics-h7-compositionality-v1")

        # --- GPT-2 Small (L8_END) ---
        g = data["models"]["gpt2_small"]
        g_geom = g["part1_parallel_2var"]["geometry_by_rank"]
        g_cg2 = g["part1_parallel_2var"]["cross_gender_24swaps_by_rank"]["2"]
        g_sg2 = g["part1_parallel_2var"]["same_gender_24swaps_by_rank"]["2"]
        g_hyb = g["part2_hybrid_natural_to_added"]

        self.assertGreater(g_geom["1"]["min_angle_deg"], 80.0)
        # Synergistic parallel voting on Cross-Gender: single vars < 0.50, joint = 1.000 (random = 0.0)
        self.assertLess(g_cg2["V1_POS_only"]["iia_pair"], 0.55)
        self.assertLess(g_cg2["V2_GENDER_only"]["iia_pair"], 0.20)
        self.assertAlmostEqual(g_cg2["V1_then_V2"]["iia_pair"], 1.0)
        self.assertAlmostEqual(g_cg2["V2_then_V1"]["iia_pair"], 1.0)
        self.assertAlmostEqual(g_cg2["Joint_span"]["iia_pair"], 1.0)
        self.assertAlmostEqual(g_cg2["Random"]["iia_pair"], 0.0)
        self.assertTrue(g_cg2["composition_summary"]["satisfies_additive_bound"])
        # Same-Gender: removing gender conflict lifts V1_POS_only >= 0.875, zero gender cross-talk
        self.assertGreaterEqual(g_sg2["pure_POS_transfer_V1_only"]["iia_pair"], 0.875 - 1e-9)
        self.assertAlmostEqual(g_sg2["gender_only_crosstalk_false_flip_rate"], 0.0)
        # Part 2 Hybrid: 0.0 prose PPL drift, 100% upstream POS -> added branch pair flip (random 0.0)
        self.assertAlmostEqual(g_hyb["ood_prose_delta_ppl"], 0.0, places=6)
        self.assertAlmostEqual(g_hyb["upstream_natural_POS_r2"]["hybrid_iia_pair"], 1.0)
        self.assertGreaterEqual(g_hyb["upstream_natural_POS_r2"]["hybrid_iia_top1"], 0.9)
        self.assertAlmostEqual(g_hyb["upstream_random_control"]["hybrid_iia_pair"], 0.0)

        # --- Qwen2.5-0.5B (L13_S2) ---
        q = data["models"]["qwen25_0_5b"]
        q_geom = q["part1_parallel_2var"]["geometry_by_rank"]
        q_cg1 = q["part1_parallel_2var"]["cross_gender_24swaps_by_rank"]["1"]
        q_cg2 = q["part1_parallel_2var"]["cross_gender_24swaps_by_rank"]["2"]
        q_sg2 = q["part1_parallel_2var"]["same_gender_24swaps_by_rank"]["2"]
        q_hyb = q["part2_hybrid_natural_to_added"]

        # Virtually exact orthogonality (89.79 deg at r=1) -> near-zero commutativity error (< 0.05)
        self.assertGreater(q_geom["1"]["min_angle_deg"], 89.0)
        self.assertLess(q_cg1["V1_then_V2"]["commutativity_max_logit_diff"], 0.06)
        # Commutator norm monotonicity across ranks matches empirical commutativity error monotonicity
        self.assertLess(q_geom["1"]["commutator_fro_norm"], q_geom["2"]["commutator_fro_norm"])
        self.assertLess(q_geom["2"]["commutator_fro_norm"], q_geom["4"]["commutator_fro_norm"])
        # Synergistic voting on Cross-Gender: 0.50 / 0.00 -> 0.875 together (random 0.0)
        self.assertAlmostEqual(q_cg2["V1_POS_only"]["iia_pair"], 0.5)
        self.assertAlmostEqual(q_cg2["V2_GENDER_only"]["iia_pair"], 0.0)
        self.assertAlmostEqual(q_cg2["V1_then_V2"]["iia_pair"], 0.875)
        self.assertAlmostEqual(q_cg2["V2_then_V1"]["iia_pair"], 0.875)
        self.assertAlmostEqual(q_cg2["Joint_span"]["iia_pair"], 0.875)
        self.assertAlmostEqual(q_cg2["Random"]["iia_pair"], 0.0)
        self.assertTrue(q_cg2["composition_summary"]["satisfies_additive_bound"])
        # Zero gender cross-talk on Same-Gender pairs
        self.assertAlmostEqual(q_sg2["gender_only_crosstalk_false_flip_rate"], 0.0)
        # Part 2 Hybrid: near-zero prose PPL drift (< 0.02), 100% clean & 100% upstream POS -> added Top-1!
        self.assertLess(abs(q_hyb["ood_prose_delta_ppl"]), 0.02)
        self.assertAlmostEqual(q_hyb["clean_unseen_branch_acc"], 1.0)
        self.assertAlmostEqual(q_hyb["upstream_natural_POS_r2"]["hybrid_iia_pair"], 1.0)
        self.assertAlmostEqual(q_hyb["upstream_natural_POS_r2"]["hybrid_iia_top1"], 1.0)
        self.assertAlmostEqual(q_hyb["upstream_random_control"]["hybrid_iia_pair"], 0.0)


if __name__ == "__main__":
    unittest.main()
