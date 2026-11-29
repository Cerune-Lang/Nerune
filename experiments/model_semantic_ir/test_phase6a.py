"""Unit tests for Phase 6a: Transformer GL gauge symmetries, globally-dead FFN lane E/I/B
(ID & OOD), CE4 (LayerNorm eps>0 scale break), and CE5 (LN2 cross-coordinate coupling leakage)."""

from __future__ import annotations

import unittest
import numpy as np

from phase6a_transformer_circuits import (
    apply_gl_gauge_transform,
    certify_ffn_dead_units_after_ln2,
    make_demo_transformer,
    patch_ffn_reserved_dead_lane,
    row_layer_norm,
)
from run_phase6a import run_phase6a


class TestPhase6aTransformerCircuits(unittest.TestCase):
    def test_gl_gauge_invariance_circuits_and_outputs(self) -> None:
        block = make_demo_transformer(seed=2026)
        m = np.array([[1.4, 0.2, 0.0, -0.1], [0.0, 0.9, 0.3, 0.1], [-0.1, 0.0, 1.3, 0.2], [0.1, -0.2, 0.0, 0.8]])
        n = np.array([[0.8, 0.1, -0.2, 0.0], [0.2, 1.2, 0.1, -0.1], [0.0, -0.1, 1.1, 0.3], [-0.2, 0.0, 0.1, 1.4]])
        gblock = apply_gl_gauge_transform(block, m, n)

        c0 = block.extract_circuits()
        cg = gblock.extract_circuits()
        self.assertLessEqual(float(np.max(np.abs(c0["w_qk"] - cg["w_qk"]))), 1.0e-12)
        self.assertLessEqual(float(np.max(np.abs(c0["w_ov"] - cg["w_ov"]))), 1.0e-12)

        x = np.array([[0.5, -0.3, 0.8, 0.1], [-0.4, 0.7, -0.2, 0.6], [0.2, 0.4, -0.6, -0.5]])
        self.assertLessEqual(float(np.max(np.abs(block.forward(x) - gblock.forward(x)))), 1.0e-12)

    def test_global_dead_ffn_lane_zero_leakage_id_and_ood(self) -> None:
        obs = run_phase6a()
        self.assertEqual(obs["rq6_2_global_dead_ffn_lane_eib"]["certified_dead_units_after_ln2"], [6, 7])
        self.assertTrue(obs["rq6_2_global_dead_ffn_lane_eib"]["id"]["exact_zero_i_leakage"])
        self.assertTrue(obs["rq6_2_global_dead_ffn_lane_eib"]["ood_radius_5"]["exact_zero_i_leakage"])
        self.assertLessEqual(obs["rq6_2_global_dead_ffn_lane_eib"]["id"]["max_e_err"], 1.0e-12)
        self.assertLessEqual(obs["rq6_2_global_dead_ffn_lane_eib"]["ood_radius_5"]["max_e_err"], 1.0e-12)

        # Reject patching an uncertified (active) FFN unit
        block = make_demo_transformer(seed=2026)
        with self.assertRaises(ValueError):
            patch_ffn_reserved_dead_lane(block, 0, np.array([1.0, 0.0, 0.0, 0.0]), 0.0, np.ones(4))

    def test_counterexamples_ce4_and_ce5_trigger(self) -> None:
        obs = run_phase6a()
        # CE4: LayerNorm eps=0 is scale-invariant, eps>0 breaks scale invariance
        self.assertLessEqual(obs["ce4_layernorm_eps_scale_invariance"]["eps0_scale_diff"], 1.0e-15)
        self.assertTrue(obs["ce4_layernorm_eps_scale_invariance"]["counterexample_triggered"])
        # CE5: Editing Attention coord 0 leaves h1[:, 1:] untouched (0.0) but leaks into LN2[:, 1:] and h2[:, 1:]
        self.assertEqual(obs["ce5_attention_edit_ln2_cross_coordinate_leakage"]["h1_untouched_coords_diff"], 0.0)
        self.assertTrue(obs["ce5_attention_edit_ln2_cross_coordinate_leakage"]["counterexample_triggered"])

        # Audit 6a-1: ill-conditioned non-diagonal GL shear (cond ~ 1e14) triggers measurable f64 drift > 1e-12
        self.assertGreater(
            obs["rq6_1_gl_gauge_invariance"]["max_output_diff_ill_conditioned_audit"],
            1.0e-12,
        )


if __name__ == "__main__":
    unittest.main()
