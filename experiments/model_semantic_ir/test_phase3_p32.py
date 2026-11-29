"""Verification tests for Phase 3 P3-2 (OOD shell and epistemic deadness audit)."""

from __future__ import annotations

import unittest

import numpy as np

from phase3_highdim import NDReLUMLP
from run_phase3_p32_ood import audit_dead_units_ood, sample_ood_shell


class TestPhase3OOD(unittest.TestCase):
    def test_ood_shell_bounds(self) -> None:
        X = sample_ood_shell(d=8, n_samples=1000, seed=42, inner_radius=1.0, outer_radius=2.0)
        linf = np.max(np.abs(X), axis=1)
        self.assertTrue(np.all(linf > 1.0))
        self.assertTrue(np.all(linf <= 2.0))

    def test_dead_unit_id_vs_ood_epistemic_distinction(self) -> None:
        # Unit 0: dead on [-1,1]^2 (max=1-1.2=-0.2) BUT wakes on [-2,2]^2 (max=2-1.2=+0.8)
        # Unit 1: dead on BOTH [-1,1]^2 and [-2,2]^2 (max_ood=2-2.5=-0.5)
        m = NDReLUMLP(
            W1=np.array([[1.0, 0.0], [1.0, 0.0]]),
            b1=np.array([-1.2, -2.5]),
            W2=np.array([[1.0, 1.0]]),
            b2=np.array([0.0]),
        )
        audit = audit_dead_units_ood(m, id_radius=1.0, ood_radius=2.0)
        self.assertEqual(audit["id_dead_wakes_in_ood"], [0])
        self.assertEqual(audit["id_dead_and_ood_dead"], [1])


if __name__ == "__main__":
    unittest.main()
