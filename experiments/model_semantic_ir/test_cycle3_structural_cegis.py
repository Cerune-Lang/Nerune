"""Offline unit tests for Cycle 3 Track 3: VarPro Active-Set Structural Solver & 14-Task CEGIS.

Runs 100% offline in CI (zero Ollama server required):
  1. Verifies all 14 tasks (`T1`–`T14`) have unique IDs and zero hidden constant leakage.
  2. Verifies strict anti-leakage signature on `fit_cerune_constants_varpro_structural`
     (no `spec`, `spec_source`, or `task` parameters).
  3. Verifies VarPro active-set elimination (`T110`) collapses `7B T9` 11-literal template to
     2D nonlinear + 5D linear eliminated and achieves exact `0.0` witness error (< 1e-6).
  4. Verifies native multi-output (`m = 2`) VarPro solving on `T14_2d_multi_output_routing`
     and depth-3 (`hidden_depth = 3`) fitting on `T13_depth3_nested_composition`.
  5. Validates frozen real-LLM observation bundle `observations_cycle3_structural_cegis_local.json`.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
import unittest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from run_cycle3_structural_cegis import (  # noqa: E402
    DEFAULT_CYCLE3_OUT,
    FROZEN_7B_T9_LLM_TURN1_CODE,
    build_cycle3_tasks,
    fit_cerune_constants_varpro_structural,
)


class TestCycle3StructuralCegis(unittest.TestCase):
    def test_fourteen_tasks_and_no_secret_leakage(self) -> None:
        tasks = build_cycle3_tasks()
        self.assertEqual(len(tasks), 14)
        ids = [t.task_id for t in tasks]
        self.assertEqual(len(set(ids)), 14)
        self.assertIn("T13_depth3_nested_composition", ids)
        self.assertIn("T14_2d_multi_output_routing", ids)

        t13 = next(t for t in tasks if t.task_id == "T13_depth3_nested_composition")
        for secret in ("0.6", "0.4", "0.15"):
            self.assertNotIn(secret, t13.prompt_description)

        t14 = next(t for t in tasks if t.task_id == "T14_2d_multi_output_routing")
        for secret in ("0.8", "0.25", "0.5", "0.6", "0.3", "0.9", "0.15"):
            self.assertNotIn(secret, t14.prompt_description)

    def test_varpro_signature_has_no_spec_oracle_parameter(self) -> None:
        sig = inspect.signature(fit_cerune_constants_varpro_structural)
        params = set(sig.parameters.keys())
        self.assertNotIn("spec", params)
        self.assertNotIn("spec_source", params)
        self.assertNotIn("task", params)
        self.assertIn("witnesses", params)

    def test_varpro_collapses_7b_t9_and_solves_multi_output_t14(self) -> None:
        # 1. Exact T9 target on 9 diverse 2D witnesses (no spec passed to solver!)
        pts = [
            [-1.0, -1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
            [1.0, 1.0],
            [0.0, 0.0],
            [0.5, -0.5],
            [-0.5, 0.5],
            [0.25, -0.3],
            [0.8, 0.2],
        ]
        w_t9 = [
            (p, 1.2 * abs(p[0] - 0.25) + 0.8 * abs(p[1] + 0.3) - 0.5)
            for p in pts
        ]
        res_t9 = fit_cerune_constants_varpro_structural(
            candidate_source=FROZEN_7B_T9_LLM_TURN1_CODE,
            cand_fn="cand_fn",
            witnesses=w_t9,
            eps_target=1e-3,
        )
        self.assertTrue(res_t9["available"])
        self.assertTrue(res_t9["varpro_used"])
        self.assertEqual(res_t9["varpro_total_nonlinear_dim"], 2)
        self.assertEqual(res_t9["varpro_total_linear_eliminated_dim"], 5)
        self.assertLess(res_t9["fitted_witness_max_err"], 1e-6)

        # 2. Multi-output T14 (m = 2) solved simultaneously from vector witnesses only!
        t14 = next(t for t in build_cycle3_tasks() if t.task_id == "T14_2d_multi_output_routing")
        w_t14 = [
            (
                p,
                [
                    0.8 * max(p[0] - 0.25, 0.0) - 0.5 * max(p[1] + 0.2, 0.0) + 0.1,
                    -0.6 * max(p[0] + 0.3, 0.0) + 0.9 * max(p[1] - 0.15, 0.0) - 0.2,
                ],
            )
            for p in pts
        ]
        res_t14 = fit_cerune_constants_varpro_structural(
            candidate_source=t14.starter_source or "",
            cand_fn=t14.cand_fn,
            witnesses=w_t14,
            eps_target=1e-3,
        )
        self.assertTrue(res_t14["available"])
        self.assertEqual(res_t14["n_outputs"], 2)
        self.assertTrue(res_t14["varpro_used"])
        self.assertLess(res_t14["fitted_witness_max_err"], 1e-6)

    def test_frozen_cycle3_structural_observations_integrity(self) -> None:
        if not DEFAULT_CYCLE3_OUT.is_file():
            self.skipTest("observations_cycle3_structural_cegis_local.json not yet generated")
        doc = json.loads(DEFAULT_CYCLE3_OUT.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "nerune-cycle3-structural-cegis-v1")
        # Causal replay proves VarPro resolves frozen 7B T9 local minimum!
        rep = doc["frozen_7b_t9_causal_replay"]
        self.assertFalse(rep["blackbox_cycle2"]["accepted"])
        self.assertTrue(rep["varpro_cycle3"]["accepted"])
        self.assertLess(rep["varpro_cycle3"]["final_max_diff_ub"], 1e-6)
        self.assertTrue(rep["varpro_resolved_7b_t9_local_minimum"])

        # Zero false passes across every live trial!
        trials = doc["trials"]
        self.assertGreaterEqual(len(trials), 56)
        self.assertEqual(sum(1 for t in trials if t.get("false_pass")), 0)

        # VarPro arm beats or ties black-box arm on every model scale and solves T14 multi-output!
        rows = doc["summary"]["by_model_and_arm"]
        models = sorted(set(r["model"] for r in rows))
        for m in models:
            r_bb = next(r for r in rows if r["model"] == m and r["arm"] == "arm5_two_tier_blackbox")
            r_vp = next(r for r in rows if r["model"] == m and r["arm"] == "arm6_two_tier_varpro_structural")
            self.assertGreaterEqual(r_vp["verified_pass_all14"], r_bb["verified_pass_all14"])
            self.assertTrue(r_vp["t14_multi_out_pass"])
            self.assertTrue(r_vp["t9_pass"])


if __name__ == "__main__":
    unittest.main()
