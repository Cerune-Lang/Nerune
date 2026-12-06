"""Unit tests for Pillar 3 stateful bus operators, participation dimension, and recorded observations."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from theory_pillar3_stateful_and_scaling import (  # noqa: E402
    DEFAULT_OUT_PATH,
    AddedBusCopyHead,
    _eval_bus_head_gpt2,
    _eval_bus_head_rope,
    fit_homogeneous_ridge,
    participation_dimension,
)


class TestTheoryPillar3(unittest.TestCase):
    def test_participation_dimension_exact_identities(self) -> None:
        # Orthonormal rows -> d_eff_raw == d, mean_pairwise_cosine == 0.0
        d = 16
        eye = np.eye(d, dtype=np.float64)
        g_iso = participation_dimension(eye)
        self.assertAlmostEqual(g_iso["d_eff_raw"], float(d), places=6)
        self.assertAlmostEqual(g_iso["mean_pairwise_cosine"], 0.0, places=6)

        # Rank-1 cone + 4-dim orthogonal isotropic spread -> d_eff_raw ~ 1, d_eff_centered == 4
        rng = np.random.default_rng(11)
        q, _ = np.linalg.qr(rng.normal(size=(32, 5)))
        mean_dir = q[:, 0] * 100.0
        sub_dirs = q[:, 1:5]
        # Symmetric +/- pairs along 4 orthogonal axes -> zero mean, exact isotropic covariance of rank 4
        offsets = np.vstack([sub_dirs.T, -sub_dirs.T])  # [8, 32]
        cone = mean_dir[None, :] + offsets
        g_cone = participation_dimension(cone)
        self.assertLess(g_cone["d_eff_raw"], 1.05)
        self.assertAlmostEqual(g_cone["d_eff_centered"], 4.0, places=4)

    def test_homogeneous_ridge_scale_invariance_under_norm_spike(self) -> None:
        rng = np.random.default_rng(23)
        d = 24
        x_pos = rng.normal(loc=1.0, scale=0.2, size=(3, d))
        x_neg = rng.normal(loc=-0.5, scale=0.5, size=(20, d))
        w_sep, s_pos, s_neg = fit_homogeneous_ridge(x_pos, x_neg, lam=1e-2)
        self.assertGreater(s_pos, 0.0)
        self.assertLess(s_neg, 0.0)
        # Positive scaling by 1000x (extreme norm spike) NEVER flips any negative sample to positive
        scaled_neg = (1000.0 * x_neg) @ w_sep
        self.assertTrue(np.all(scaled_neg < 0.0))

    def test_bus_copy_head_causality_rope_invariance_and_noise_amplification(self) -> None:
        d_model, d_head, t_len = 32, 64, 12
        u_bus = np.zeros(d_model, dtype=np.float32)
        u_bus[0] = 1.0
        v_read = u_bus.copy()

        # Zero head -> exact 0.0
        z_head = AddedBusCopyHead(
            w_q=np.zeros((d_model, d_head), dtype=np.float32),
            b_q=np.zeros(d_head, dtype=np.float32),
            w_k=np.zeros((d_model, d_head), dtype=np.float32),
            b_k=np.zeros(d_head, dtype=np.float32),
            w_v=np.zeros((d_model, d_head), dtype=np.float32),
            w_o=np.zeros((d_head, d_model), dtype=np.float32),
        )
        ln1_rand = np.random.default_rng(5).normal(size=(t_len, d_model)).astype(np.float32)
        mask = np.triu(np.full((t_len, t_len), np.float32(-1e9), dtype=np.float32), k=1)
        self.assertEqual(float(np.max(np.abs(_eval_bus_head_gpt2(ln1_rand, z_head, mask)))), 0.0)

        # RoPE low-frequency latch head (dims 62, 63; rope_theta = 1e6)
        inv_freq = 1.0 / (1e6 ** (np.arange(0, d_head, 2, dtype=np.float32) / np.float32(d_head)))
        pos = np.arange(t_len, dtype=np.float32)
        emb = np.concatenate([np.outer(pos, inv_freq), np.outer(pos, inv_freq)], axis=-1)
        cos, sin = np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)
        self.assertEqual(float(np.max(np.abs(_eval_bus_head_rope(ln1_rand, z_head, cos, sin, mask)))), 0.0)

        w_q = np.zeros((d_model, d_head), dtype=np.float32)
        b_q = np.zeros(d_head, dtype=np.float32)
        w_k = np.zeros((d_model, d_head), dtype=np.float32)
        b_k = np.zeros(d_head, dtype=np.float32)
        w_v = np.zeros((d_model, d_head), dtype=np.float32)
        w_o = np.zeros((d_head, d_model), dtype=np.float32)
        s_on, alpha_latch = 10.0, 20.0
        b_q[d_head - 2] = 1.0
        w_k[:, d_head - 2] = np.float32(120.0 / s_on) * v_read
        w_v[:, 0] = v_read
        w_o[0, :] = np.float32(alpha_latch / s_on) * u_bus
        head = AddedBusCopyHead(w_q=w_q, b_q=b_q, w_k=w_k, b_k=b_k, w_v=w_v, w_o=w_o)

        # Inject pulse ONLY at token 4 -> tokens 0..3 must be 0.0 (causality), tokens 4..11 must be ~alpha_latch
        ln1_pulse = np.zeros((t_len, d_model), dtype=np.float32)
        ln1_pulse[4, 0] = s_on
        out_rope = _eval_bus_head_rope(ln1_pulse, head, cos, sin, mask)
        self.assertLess(float(np.max(np.abs(out_rope[:4]))), 1e-6)
        self.assertTrue(np.allclose(out_rope[4:, 0], alpha_latch, atol=1e-2))

        # Bus-Latch Noise Amplification Lemma check: background peak s_off is amplified toward (s_off/s_on)*alpha_latch
        s_off = 0.8
        ln1_bg = np.zeros((t_len, d_model), dtype=np.float32)
        ln1_bg[0, 0] = s_off
        out_bg = _eval_bus_head_rope(ln1_bg, head, cos, sin, mask)
        expected_upper = (s_off / s_on) * alpha_latch
        self.assertLessEqual(float(np.max(out_bg[:, 0])), expected_upper + 1e-4)
        self.assertGreater(float(out_bg[0, 0]), 0.9 * expected_upper)

    def test_recorded_pillar3_observations_invariants(self) -> None:
        if not DEFAULT_OUT_PATH.exists():
            self.skipTest("observations_theory_pillar3.json not yet generated")
        data = json.loads(DEFAULT_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-theory-pillar3-v1")

        q = data["pillar3a_qwen25_stateful_hn_isolation"]
        g = data["pillar3a_gpt2_stateful_paraphrase_multitoken"]
        self.assertEqual(q["zero_bus_head_parity_max_diff"], 0.0)
        self.assertEqual(g["zero_bus_head_parity_max_diff"], 0.0)
        self.assertTrue(q["canonical_trigger"]["stateful_exact_prefix"])
        self.assertTrue(g["canonical_match"]["stateful_full_phrase"])

        # Anisotropy: centered effective dimension is < 5% of nominal d_model on all 3 models
        b = data["pillar3b_capacity_and_d_eff_scaling"]["models"]
        for mk in ("nerune_89m", "gpt2_small", "qwen25_0_5b"):
            geom = b[mk]["ln2_geometry_all_160"]
            self.assertLess(geom["d_eff_centered_ratio"], 0.05)
            for row in b[mk]["scaling_grid"]:
                self.assertEqual(row["cross_skill_fpr"], 0.0)
        # GPT-2 homogeneous vs affine_raw at K=10
        gp = b["gpt2_small"]["heldout_prose_delta_ppl_at_N100"]
        self.assertLess(abs(gp["K=10_homogeneous"]), 1.0)
        self.assertGreater(gp["K=10_affine_raw"], 1e6)

    def test_recorded_pillar3c_zero_rail_sink_observations(self) -> None:
        zr_path = THIS_DIR / "observations_theory_pillar3c_zero_rail.json"
        if not zr_path.exists():
            self.skipTest("observations_theory_pillar3c_zero_rail.json not yet generated")
        data = json.loads(zr_path.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-theory-pillar3c-zero-rail-v1")

        q = data["qwen25_0_5b"]
        self.assertTrue(q["canonical_exact_prefix"])
        self.assertEqual(q["hard_negative_trajectories"]["zero_rail_flips"], 0)
        self.assertLess(q["bus_sig_pos0_abs_l22"], 1e-2)
        self.assertLess(q["heldout_prose_ppl"]["zero_rail_delta"], 0.1)

        g = data["gpt2_small"]
        self.assertTrue(g["canonical_full_phrase"])
        self.assertEqual(g["hn_same_flips"], 0)
        self.assertEqual(g["hn_diff_flips"], 0)
        self.assertEqual(g["inv_flips"], 0)
        self.assertLess(g["bus_sig_pos0_abs_l11"], 1e-4)

    def test_recorded_pillar3d_multiskill_multiplexed_observations(self) -> None:
        ms_path = THIS_DIR / "observations_theory_pillar3d_multiskill.json"
        if not ms_path.exists():
            self.skipTest("observations_theory_pillar3d_multiskill.json not yet generated")
        data = json.loads(ms_path.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-theory-pillar3d-multiskill-v1")

        q = data["qwen25_4skill"]
        self.assertEqual(q["n_added_attention_heads"], 1)
        self.assertEqual(q["skills_exact_prefix"], 4)
        self.assertEqual(q["hard_negative_14step_flips"], 0)
        self.assertEqual(q["invariance_10step_flips"], 0)
        self.assertLess(abs(q["heldout_prose_ppl"]["delta"]), 0.05)

        g = data["gpt2_3skill"]
        self.assertEqual(g["n_added_attention_heads"], 1)
        self.assertEqual(g["canonical_full_matches"], 3)
        self.assertEqual(g["hn_same_8step_flips"], 0)
        self.assertEqual(g["inv_8step_flips"], 0)
        self.assertLess(abs(g["heldout_prose_ppl"]["delta"]), 0.1)


if __name__ == "__main__":
    unittest.main()
