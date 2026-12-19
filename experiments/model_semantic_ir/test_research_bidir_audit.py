"""Unit tests for Model Semantic IR & Bidirectional Compiler Research Audit (R1, R2, R3)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_research_bidir_audit import (
    OBS_PATH,
    compute_batch_functional_dim,
    diff_zonotope_bnb,
    make_hidden_symmetry_pair,
    naive_independent_ibp_diff,
    run_experiment_r1,
    run_experiment_r2,
    run_experiment_r3,
    run_experiment_r4,
    run_experiment_r5,
)


class TestResearchBidirAudit(unittest.TestCase):
    def test_r1_differential_verification_beats_naive_ibp_and_certifies_top1(self) -> None:
        r1 = run_experiment_r1()
        # R1a: Naive IBP explodes (> 5.0) on identical models; Diff-IBP & Diff-Zonotope certify exact 0.0
        self.assertGreater(r1["R1a_identical"]["naive_independent_ibp_ub"], 5.0)
        self.assertEqual(r1["R1a_identical"]["coupled_diff_ibp_ub"], 0.0)
        self.assertEqual(r1["R1a_identical"]["diff_zonotope_1box"]["max_diff_ub"], 0.0)
        self.assertTrue(r1["R1a_identical"]["diff_zonotope_1box"]["top1_certified"])

        # R1b: Dead-lane patch has exact 0.0 zonotope diff on invariant sub-box and concrete refutation on full box
        self.assertEqual(r1["R1b_dead_lane_invariant"]["diff_zonotope_1box"]["max_diff_ub"], 0.0)
        self.assertEqual(
            r1["R1b_dead_lane_invariant"]["full_box_refutation"]["status"],
            "refuted_with_counterexample",
        )

        # R1c: Margin-Certified Top-1 equivalence under 1e-3 perturbation (VeryDiff TACAS 2025)
        self.assertGreater(r1["R1c_perturbed_top1"]["tightness_gain_diff_ibp_vs_naive"], 100.0)
        self.assertTrue(r1["R1c_perturbed_top1"]["diff_zonotope_bnb"]["top1_certified"])

        # R1d: Hidden-symmetry pair certified across [-4, 4]
        self.assertEqual(r1["R1d_hidden_symmetry"]["diff_zonotope_bnb"]["status"], "verified_equivalent")
        self.assertLessEqual(r1["R1d_hidden_symmetry"]["diff_zonotope_bnb"]["max_diff_ub"], 1e-11)

    def test_r2_hidden_symmetry_witness_and_depth_scaling(self) -> None:
        net_a, net_b = make_hidden_symmetry_pair()
        xs = np.linspace(-4.0, 4.0, 1001)[:, None]
        self.assertLessEqual(float(np.max(np.abs(net_a.forward(xs) - net_b.forward(xs)))), 1e-12)

        # Both networks have 0 dead units across [-4, 4], expected_max = 9, exact batch_functional_dim = 4 (deficit = 5)
        id_a = compute_batch_functional_dim(net_a, xs[::8])
        id_b = compute_batch_functional_dim(net_b, xs[::8])
        self.assertEqual(id_a["dead_units_on_batch"], 0)
        self.assertEqual(id_b["dead_units_on_batch"], 0)
        self.assertEqual(id_a["batch_functional_dim"], 4)
        self.assertEqual(id_a["hidden_symmetry_deficit"], 5)
        self.assertEqual(id_b["batch_functional_dim"], 4)
        self.assertEqual(id_b["hidden_symmetry_deficit"], 5)

        # Depth scaling: L=1 wide has 0% hidden symmetries; L=3,4 wide hits 100% hidden symmetries (Grigsby et al. 2023)
        r2 = run_experiment_r2()
        sweep = r2["depth_and_width_sweep"]
        self.assertEqual(sweep["wide_L1_3-4-1"]["fraction_with_hidden_symmetry"], 0.0)
        self.assertGreater(sweep["wide_L3_3-4-4-4-1"]["fraction_with_hidden_symmetry"], 0.5)
        self.assertGreater(sweep["wide_L4_3-4-4-4-4-1"]["mean_hidden_symmetry_deficit"], sweep["wide_L2_3-4-4-1"]["mean_hidden_symmetry_deficit"])

    def test_r3_alphaedit_vs_nerune_complementary_boundaries(self) -> None:
        r3 = run_experiment_r3()

        # At n0=8 (nullspace dim 24 >= 8 edits):
        #   - AlphaEdit expanding nullspace preserves K0 (~1e-15) AND retains all 8 edits (~1e-15),
        #     BUT leaks severely on unseen OOD keys orthogonal to span(K0) (> 0.5)!
        #   - Nerune Read-Only slots preserve BOTH K0 (0.0) AND unseen OOD (0.0) AND all 8 edits (~1e-15)!
        c8 = r3["rank_K0_8_of_32"]
        self.assertLess(c8["alphaedit_sequential_expanding_nullspace"]["preserved_K0_max_err"], 1e-12)
        self.assertLess(c8["alphaedit_sequential_expanding_nullspace"]["edit_retention_max_err"], 1e-12)
        self.assertGreater(c8["alphaedit_sequential_expanding_nullspace"]["unseen_K_ood_max_err"], 0.5)
        self.assertEqual(c8["nerune_readonly_slots"]["preserved_K0_max_err"], 0.0)
        self.assertEqual(c8["nerune_readonly_slots"]["unseen_K_ood_max_err"], 0.0)
        self.assertLess(c8["nerune_readonly_slots"]["edit_retention_max_err"], 1e-12)

        # At n0=28 (nullspace dim 4 < 8 edits): AlphaEdit expanding hits capacity cliff (only 4/8 applied!)
        c28 = r3["rank_K0_28_of_32"]
        self.assertEqual(c28["alphaedit_sequential_expanding_nullspace"]["edits_applied"], 4)
        self.assertGreater(c28["alphaedit_sequential_expanding_nullspace"]["edit_retention_max_err"], 0.5)
        self.assertEqual(c28["nerune_readonly_slots"]["preserved_K0_max_err"], 0.0)
        self.assertLess(c28["nerune_readonly_slots"]["edit_retention_max_err"], 1e-12)

        # At n0=32 (full rank, nullspace dim 0): AlphaEdit applies 0 edits; Nerune Read-Only still succeeds cleanly!
        c32 = r3["rank_K0_32_of_32"]
        self.assertEqual(c32["alphaedit_sequential_expanding_nullspace"]["edits_applied"], 0)
        self.assertEqual(c32["nerune_readonly_slots"]["preserved_K0_max_err"], 0.0)
        self.assertEqual(c32["nerune_readonly_slots"]["unseen_K_ood_max_err"], 0.0)
        self.assertLess(c32["nerune_readonly_slots"]["edit_retention_max_err"], 1e-12)

    def test_r4_smooth_and_swiglu_differential_verification(self) -> None:
        r4 = run_experiment_r4()
        for act in ("softplus", "silu", "gelu"):
            m = r4["R4a_deep_smooth_mvt_diff_ibp"][act]
            self.assertGreater(m["identical_naive_ibp_ub"], 1.0)
            self.assertEqual(m["identical_coupled_mvt_diff_ibp_ub"], 0.0)
            self.assertGreater(m["tightness_gain_vs_naive"], 50.0)
            self.assertTrue(m["top1_certified"])

        sw = r4["R4b_readonly_swiglu_overlay_cancellation"]
        self.assertGreater(sw["naive_independent_ibp_ub"], 10.0)
        self.assertLess(sw["cancelled_diff_ub"], 1e-4)
        self.assertGreater(sw["tightness_gain_vs_naive"], 1e5)

        sp = r4["R4c_bos_norm_spike_3x_contrast"]
        self.assertTrue(sp["bias_free_homogeneous"]["stayed_nonpositive"])
        self.assertLess(sp["bias_free_homogeneous"]["delta_ub_3x"], 1e-10)
        self.assertFalse(sp["additive_bias"]["stayed_nonpositive"])
        self.assertGreater(sp["additive_bias"]["delta_ub_3x"], 5.0)

        ce20 = r4["R4d_ce20_unit_slope_refutation"]
        self.assertTrue(ce20["exceeds_unit_lip_0p4"])
        self.assertTrue(ce20["silu_exceeds_unit_lip_0p4"])

    def test_r5_looped_transformer_and_verified_iwsp(self) -> None:
        r5 = run_experiment_r5()
        sweep = r5["R5a_contractive_silu_depth_sweep"]
        self.assertEqual(len(sweep), 5)
        for pt in sweep:
            self.assertTrue(pt["is_banach_contraction"])
            self.assertLessEqual(pt["coupled_loop_diff_ibp_ub"], pt["uniform_all_depth_bound"] + 1e-12)
            self.assertGreater(pt["tightness_gain_vs_naive"], 10.0)

        dl = r5["R5b_deeploop_residual_scaling"]
        p16 = [p for p in dl if p["loops"] == 16][0]
        self.assertGreater(p16["unscaled_alpha1_h_max"], 60000.0)
        self.assertLess(p16["deeploop_beta_8r_h_max"], 10.0)
        self.assertLess(p16["mean_step_inv_r_h_max"], 3.0)

        eg = r5["R5c_dynamic_exit_gate"]
        self.assertLess(eg["max_executed_loops"], eg["max_loops"])
        self.assertLess(eg["max_output_err_vs_full_r16"], 1e-4)

        ce22 = r5["R5d_verified_iwsp_ce22_separation"]
        self.assertTrue(ce22["finite_grid_claims_pass"])
        self.assertTrue(ce22["cegis_verifier_refutes"])

    def test_recorded_observations_file_matches_schema(self) -> None:
        self.assertTrue(OBS_PATH.exists(), f"Missing frozen observations file {OBS_PATH}")
        data = json.loads(OBS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-research-bidir-audit-v1")
        for key in (
            "R1_differential_verification",
            "R2_identifiability_and_hidden_symmetries",
            "R3_alphaedit_vs_nerune_sequential_editing",
            "R4_smooth_and_swiglu_differential_verification",
            "R5_looped_transformer_and_verified_iwsp",
        ):
            self.assertIn(key, data)


if __name__ == "__main__":
    unittest.main()
