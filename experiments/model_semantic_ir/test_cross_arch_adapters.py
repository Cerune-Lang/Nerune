"""Unit tests for extended cross-architecture adapters (Pythia-160M, SmolLM2-135M, Qwen2.5-0.5B):
  - Exact f32 negative-tail cutoffs (gelu_erf vs silu)
  - RMSNorm scale invariance & RoPE norm preservation
  - Integrity & pass checks on recorded Hugging Face parity and cross-architecture audit JSONs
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

from arch_adapters_ext import (  # noqa: E402
    apply_rope_f32,
    gelu_erf_f32,
    rms_norm_f32,
    silu_f32,
)


class TestCrossArchAdapters(unittest.TestCase):
    def test_activation_f32_negative_tails_separate_gelu_and_silu(self) -> None:
        # erf-GELU hits exact 0.0 in f32 by z = -6.0, whereas SiLU is still ~0.015 at z = -6.0
        g_m6 = float(gelu_erf_f32(np.array([-6.0], dtype=np.float32))[0])
        s_m6 = float(silu_f32(np.array([-6.0], dtype=np.float32))[0])
        s_m100 = float(silu_f32(np.array([-100.0], dtype=np.float32))[0])
        self.assertEqual(g_m6, 0.0)
        self.assertGreater(abs(s_m6), 1e-2)
        self.assertEqual(s_m100, 0.0)

    def test_rmsnorm_and_rope_geometric_invariants(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.normal(size=(4, 16)).astype(np.float32)
        w = np.ones((16,), dtype=np.float32)
        y1 = rms_norm_f32(x, w, eps=1e-6)
        y2 = rms_norm_f32(x * np.float32(5.0), w, eps=1e-6)
        # RMSNorm is positive scale-invariant up to tiny eps
        self.assertLess(float(np.max(np.abs(y1 - y2))), 1e-4)

        # RoPE preserves Euclidean norm of Q and K (orthogonal rotation)
        q = rng.normal(size=(3, 5, 16)).astype(np.float32)
        k = rng.normal(size=(3, 5, 16)).astype(np.float32)
        ang = rng.uniform(size=(5, 8)).astype(np.float32)
        emb = np.concatenate([ang, ang], axis=-1)
        cos, sin = np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)
        qr, kr = apply_rope_f32(q, k, cos, sin, rotary_ndims=16)
        self.assertLess(float(np.max(np.abs(np.linalg.norm(q, axis=-1) - np.linalg.norm(qr, axis=-1)))), 1e-5)
        self.assertLess(float(np.max(np.abs(np.linalg.norm(k, axis=-1) - np.linalg.norm(kr, axis=-1)))), 1e-5)

    def test_recorded_hf_parity_and_audits_verify_cleanly(self) -> None:
        for key in ("pythia_160m", "smollm2_135m", "qwen2_5_0_5b"):
            pp = THIS_DIR / f"observations_{key}_parity.json"
            if pp.exists():
                par = json.loads(pp.read_text(encoding="utf-8"))
                self.assertTrue(par["forward_parity_passed"], key)
                self.assertTrue(par["all_tokenizer_exact_match"], key)
            ap = THIS_DIR / f"observations_{key}_audit.json"
            if ap.exists():
                aud = json.loads(ap.read_text(encoding="utf-8"))
                self.assertTrue(aud["architecture"]["read_only_verified"], key)
                self.assertEqual(aud["gate2_unused_unit_and_tail"]["zero_init_max_abs_logit_diff"], 0.0, key)
                # Sigma_act joint bus achieves positive linear separation on all 3 architectures
                best_joint = max(
                    r["separation_gap"] for r in aud["gate4_cross_layer_bus"]["joint_cov_plus_G_min_e0"]["sweep"]
                )
                self.assertGreater(best_joint, 0.5, key)


if __name__ == "__main__":
    unittest.main()
