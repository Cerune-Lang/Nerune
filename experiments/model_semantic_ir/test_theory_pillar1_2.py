"""Unit tests for Pillar 1 & 2 foundational theory operators and 5-model observations."""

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

from theory_pillar1_2_audit import (  # noqa: E402
    DEFAULT_OUT_PATH,
    final_norm_jacobian_apply,
    linear_disturbance_energy,
    riemannian_geometric_mean_spd,
    two_stage_constrained_basis,
)


def _apply_norm_raw(norm_kind: str, h: np.ndarray, gamma: np.ndarray | None, eps: float) -> np.ndarray:
    h64 = h.astype(np.float64)
    if norm_kind == "none":
        return h64
    g = np.ones_like(h64) if gamma is None else gamma.astype(np.float64)
    if norm_kind == "rmsnorm":
        r = math.sqrt(float(np.mean(h64 * h64)) + eps)
        return (h64 / r) * g
    if norm_kind == "affine_layernorm":
        hc = h64 - float(np.mean(h64))
        s = math.sqrt(float(np.mean(hc * hc)) + eps)
        return (hc / s) * g
    raise ValueError(norm_kind)


class TestTheoryPillar1And2(unittest.TestCase):
    def test_riemannian_geometric_mean_commutativity_and_scale_invariance(self) -> None:
        rng = np.random.default_rng(7)
        d = 12
        x = rng.normal(size=(d, d))
        y = rng.normal(size=(d, d))
        a = x.T @ x + 0.5 * np.eye(d)
        b = y.T @ y + 0.5 * np.eye(d)

        ab = riemannian_geometric_mean_spd(a, b, reg_frac=1e-9)
        ba = riemannian_geometric_mean_spd(b, a, reg_frac=1e-9)
        self.assertTrue(np.allclose(ab, ab.T, atol=1e-10))
        self.assertTrue(np.allclose(ab, ba, rtol=1e-7, atol=1e-8))

        c1, c2 = 1.0e5, 1.0e-4
        scaled = riemannian_geometric_mean_spd(c1 * a, c2 * b, reg_frac=1e-9)
        self.assertTrue(np.allclose(scaled, math.sqrt(c1 * c2) * ab, rtol=1e-6, atol=1e-7))

        # Commuting diagonal check: diag(a) # diag(b) == diag(sqrt(a*b))
        da = np.diag(np.linspace(1.0, 12.0, d))
        db = np.diag(np.linspace(20.0, 2.0, d))
        gm_diag = riemannian_geometric_mean_spd(da, db, reg_frac=1e-12)
        expected = np.diag(np.sqrt(np.diag(da) * np.diag(db)))
        self.assertTrue(np.allclose(gm_diag, expected, rtol=1e-6, atol=1e-7))

    def test_two_stage_constrained_basis_excludes_outliers_even_with_zero_G(self) -> None:
        # Synthetic replica of GPT-2 outlier trap:
        # Axis 0 has huge activation variance (1e6) but tiny reader weight (1e-8).
        d = 48
        cov = np.diag([1.0e6, 5.0e5] + [1.0] * (d - 2))
        gram = np.diag([1.0e-8, 1.0e-8] + list(np.linspace(1.0, 100.0, d - 2)))

        basis = two_stage_constrained_basis(cov, gram, safe_frac=0.25)
        self.assertEqual(basis.shape, (d, 32))
        # Orthonormal columns
        self.assertTrue(np.allclose(basis.T @ basis, np.eye(32), atol=1e-10))
        # Strict orthogonality to outlier axes 0 and 1
        self.assertLess(float(np.max(np.abs(basis[:2, :]))), 1e-10)
        # Positive rescaling invariance
        basis_scaled = two_stage_constrained_basis(1e4 * cov, 1e-3 * gram, safe_frac=0.25)
        self.assertAlmostEqual(
            linear_disturbance_energy(cov, gram, basis[:, :4]),
            linear_disturbance_energy(cov, gram, basis_scaled[:, :4]),
            places=8,
        )

    def test_final_norm_jacobian_matches_finite_difference(self) -> None:
        rng = np.random.default_rng(19)
        d = 32
        h = rng.normal(loc=1.5, scale=2.0, size=d)
        dh = rng.normal(size=d)
        gamma = rng.uniform(0.3, 2.5, size=d)
        eps = 1e-5
        step = 1e-6

        for kind in ("none", "rmsnorm", "affine_layernorm"):
            jac_dh, _ = final_norm_jacobian_apply(kind, h, dh, gamma, eps)
            fd = (_apply_norm_raw(kind, h + step * dh, gamma, eps) - _apply_norm_raw(kind, h - step * dh, gamma, eps)) / (2.0 * step)
            rel_err = float(np.linalg.norm(jac_dh - fd) / max(float(np.linalg.norm(fd)), 1e-12))
            self.assertLess(rel_err, 1e-7, msg=f"Jacobian mismatch for {kind}: {rel_err}")

        # Exact null directions: rmsnorm radial direction (eps=0), layernorm constant vector
        j_rad, _ = final_norm_jacobian_apply("rmsnorm", h, h, gamma, 0.0)
        self.assertLess(float(np.linalg.norm(j_rad)), 1e-12)
        j_const, _ = final_norm_jacobian_apply("affine_layernorm", h, np.ones(d), gamma, eps)
        self.assertLess(float(np.linalg.norm(j_const)), 1e-12)

    def test_recorded_observations_invariants(self) -> None:
        if not DEFAULT_OUT_PATH.exists():
            self.skipTest("observations_theory_pillar1_2.json not yet generated")
        data = json.loads(DEFAULT_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-theory-pillar1-2-v1")
        models = data["models"]
        expected_models = {"nerune_89m", "gpt2_small", "pythia_160m", "smollm2_135m", "qwen25_0_5b"}
        self.assertEqual(set(models.keys()), expected_models)

        # Nerune 89M: exact linear head & constant parameterless LN norm
        m89 = models["nerune_89m"]
        for row in m89["pillar2_norm_jacobian_and_bias_bound"]["jacobian_sweep"]:
            self.assertLess(row["jacobian_rel_error"], 1e-12)
            self.assertLess(row["nonlinear_norm_share"], 1e-12)
        self.assertLess(m89["pillar2_norm_jacobian_and_bias_bound"]["ln2_norm_distribution"]["max_over_min_norm_ratio"], 1.001)

        # SmolLM2-135M: unique additive-bias breach despite raw cosine < 0.95
        for k, m in models.items():
            nd = m["pillar2_norm_jacobian_and_bias_bound"]["ln2_norm_distribution"]
            self.assertLess(nd["max_raw_cosine_on_prose"], 0.95)
            if k == "smollm2_135m":
                self.assertTrue(nd["additive_bias_breaches_tau_095"])
                self.assertGreater(nd["max_kappa_times_cosine_on_prose"], 0.95)
            else:
                self.assertFalse(nd["additive_bias_breaches_tau_095"])

        # Third-party models: two_stage_cov_then_G strictly beats weight_only_G at every k
        for k in ("gpt2_small", "pythia_160m", "smollm2_135m", "qwen25_0_5b"):
            rows = models[k]["pillar1_balanced_truncation"]["scaling_rows"]
            by_mk = {(r["method"], r["k"]): r["delta_ppl"] for r in rows}
            ks = sorted({r["k"] for r in rows})
            for kv in ks:
                self.assertIn(("two_stage_cov_then_G", kv), by_mk)
                self.assertLess(by_mk[("two_stage_cov_then_G", kv)], by_mk[("weight_only_G", kv)])
            j002 = next(r for r in models[k]["pillar2_norm_jacobian_and_bias_bound"]["jacobian_sweep"] if r["rho"] == 0.02)
            self.assertLess(j002["jacobian_rel_error"], 0.05)


if __name__ == "__main__":
    unittest.main()
