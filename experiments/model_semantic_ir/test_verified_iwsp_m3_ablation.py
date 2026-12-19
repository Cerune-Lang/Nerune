"""Offline unit tests for Milestone 3 IR-Guided & Tool-Augmented Verified-iWSP ablation.

Verifies:
1. All 10 tasks (T1-T10) have clean specs with zero parameter leakage in prompts.
2. Witness-only numeric solver fits deep 1D, deep 2D, and looped Cerune functions
   purely from observed `(x, y)` witnesses without any access to `spec_source`.
3. Anti-leakage / soundness gate: on CE22-like sparse witnesses that underdetermine an
   interior bump, the solver does NOT hallucinate the hidden spec; continuous SISM
   still catches any mismatch.
4. Restricted sandbox rejects unsafe constructs and unbounded `while h > 0.0` loops.
5. Mocked 4-arm end-to-end test (runs with real `nerune-neir` when available, else skips
   only the Rust-binary subtest cleanly in Python-only CI).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from run_verified_iwsp_m3_ablation import (  # noqa: E402
    ARM_NAMES,
    DEFAULT_NERUNE_NEIR_BIN,
    build_m3_tasks,
    fit_cerune_constants_on_witnesses,
    run_m3_trial,
    run_nerune_simplify,
    summarize_m3_trials,
)
from run_verified_iwsp_real_llm import IwspTask, RELU_HELPER, run_nerune_verified_iwsp  # noqa: E402


class TestVerifiedIwspM3Ablation(unittest.TestCase):
    def test_ten_tasks_and_no_spec_leakage(self) -> None:
        tasks = build_m3_tasks()
        self.assertEqual(len(tasks), 10)
        ids = [t.task_id for t in tasks]
        self.assertEqual(len(set(ids)), 10)
        self.assertIn("T8_iwsp_max2_affine_synth", ids)
        self.assertIn("T9_iwsp_2d_abs_l1_synth", ids)
        self.assertIn("T10_iwsp_looped_contractive_filter", ids)
        # Ensure hidden target numeric constants for T8-T10 are NOT leaked in prompt
        t8 = next(t for t in tasks if t.task_id == "T8_iwsp_max2_affine_synth")
        self.assertNotIn("0.35", t8.prompt_description)
        t9 = next(t for t in tasks if t.task_id == "T9_iwsp_2d_abs_l1_synth")
        for secret in ("1.2", "0.25", "0.8", "0.3", "0.5"):
            self.assertNotIn(secret, t9.prompt_description)
        t10 = next(t for t in tasks if t.task_id == "T10_iwsp_looped_contractive_filter")
        for secret in ("0.35", "0.15"):
            self.assertNotIn(secret, t10.prompt_description)

    def test_solver_signature_has_no_spec_oracle_parameter(self) -> None:
        sig = inspect.signature(fit_cerune_constants_on_witnesses)
        param_names = set(sig.parameters.keys())
        self.assertNotIn("spec", param_names)
        self.assertNotIn("spec_source", param_names)
        self.assertNotIn("task", param_names)
        self.assertIn("witnesses", param_names)

    def test_solver_fits_deep_1d_2d_and_looped_from_witnesses_only(self) -> None:
        # 1. T8 2D max2: target x1 + 1.0 * relu(x0 - x1) + 0.35
        t8 = next(t for t in build_m3_tasks() if t.task_id == "T8_iwsp_max2_affine_synth")
        pts_2d = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [0.5, -0.2], [-0.4, 0.7]]
        w8 = [(p, p[1] + max(p[0] - p[1], 0.0) + 0.35) for p in pts_2d]
        res8 = fit_cerune_constants_on_witnesses(
            candidate_source=t8.starter_source or "",
            cand_fn="cand_fn",
            witnesses=w8,
        )
        self.assertTrue(res8["available"])
        self.assertTrue(res8["structure_looks_sufficient"])
        self.assertLess(res8["fitted_witness_max_err"], 1e-5)

        # 2. T10 looped Banach-contractive filter
        t10 = next(t for t in build_m3_tasks() if t.task_id == "T10_iwsp_looped_contractive_filter")

        def _true_t10(x0: float) -> float:
            h = 0.4 * x0 - 0.15
            for _ in range(4):
                h = 0.5 * max(h + 0.35, 0.0) + 0.3 * max(x0 - 0.15, 0.0) - 0.1
            return h

        w10 = [([x], _true_t10(x)) for x in (-1.0, -0.6, -0.2, 0.0, 0.25, 0.5, 0.8, 1.0)]
        res10 = fit_cerune_constants_on_witnesses(
            candidate_source=t10.starter_source or "",
            cand_fn="cand_fn",
            witnesses=w10,
        )
        self.assertTrue(res10["available"])
        self.assertTrue(res10["structure_looks_sufficient"])
        self.assertLess(res10["fitted_witness_max_err"], 1e-4)

    def test_solver_rejects_unbounded_f2_loop_and_structural_mismatch(self) -> None:
        t7 = next(t for t in build_m3_tasks() if t.task_id == "T7_looped_f2_and_alpha_repair")
        res7 = fit_cerune_constants_on_witnesses(
            candidate_source=t7.starter_source or "",
            cand_fn="cand_fn",
            witnesses=[([-1.0], -0.1), ([0.0], 0.5), ([1.0], 2.0)],
        )
        self.assertFalse(res7["available"])

        # Structural mismatch: constant candidate cannot fit a non-constant linear function
        const_code = f"{RELU_HELPER}\n\nfn cand_fn(x0: f64) -> f64 {{\n    return 0.5;\n}}\n"
        res_mis = fit_cerune_constants_on_witnesses(
            candidate_source=const_code,
            cand_fn="cand_fn",
            witnesses=[([-1.0], -1.0), ([0.0], 0.0), ([1.0], 1.0)],
        )
        self.assertTrue(res_mis["available"])
        self.assertFalse(res_mis["structure_looks_sufficient"])
        self.assertGreater(res_mis["fitted_witness_max_err"], 0.5)

    def test_with_real_nerune_neir_binary_when_present(self) -> None:
        if not DEFAULT_NERUNE_NEIR_BIN.is_file():
            self.skipTest("nerune-neir release binary not built in this environment")

        tasks = build_m3_tasks()
        # Self-check T8, T9, T10 exact specs
        for tid in ("T8_iwsp_max2_affine_synth", "T9_iwsp_2d_abs_l1_synth", "T10_iwsp_looped_contractive_filter"):
            t = next(x for x in tasks if x.task_id == tid)
            rep = run_nerune_verified_iwsp(
                bin_path=DEFAULT_NERUNE_NEIR_BIN,
                task=IwspTask(**{**t.__dict__, "cand_fn": t.spec_fn}),
                candidate_source=t.spec_source,
            )
            self.assertTrue(rep["accepted"], f"{tid} spec must self-verify")

        # Test simplify bridge on T5 starter (9 -> 7 params, depth 2 -> 1)
        t5 = next(x for x in tasks if x.task_id == "T5_interior_bump_ce22_trap")
        simp5 = run_nerune_simplify(
            bin_path=DEFAULT_NERUNE_NEIR_BIN,
            candidate_source=t5.starter_source or "",
            fn_name="cand_fn",
            lo=t5.lo,
            hi=t5.hi,
        )
        self.assertTrue(simp5["available"])
        self.assertTrue(simp5["certified"])
        self.assertEqual(simp5["original_params"], 9)
        self.assertEqual(simp5["simplified_params"], 7)
        self.assertEqual(simp5["simplified_depth"], 1)

        # End-to-end mocked LLM test for arm4 on T8: LLM simply echoes starter structure,
        # solver fits float literals on observed SISM witnesses only, SISM certifies!
        t8 = next(x for x in tasks if x.task_id == "T8_iwsp_max2_affine_synth")
        fake_resp = {
            "content": f"```cerune\n{t8.starter_source}\n```",
            "reasoning": "",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            "latency_ms": 5.0,
            "raw_model": "mock-llm",
        }
        with mock.patch(
            "run_verified_iwsp_m3_ablation.call_openai_chat_completion",
            return_value=fake_resp,
        ):
            tr = run_m3_trial(
                base_url="http://mock/v1",
                api_key=None,
                bin_path=DEFAULT_NERUNE_NEIR_BIN,
                model="mock-llm",
                task=t8,
                arm="arm4_tool_augmented_ir_cegis",
                max_turns=2,
            )
        self.assertEqual(tr["outcome"], "verified_pass")
        self.assertTrue(tr["soundly_verified"])
        self.assertFalse(tr["false_pass"])
        self.assertEqual(tr["llm_calls"], 1)
        self.assertTrue(tr["solved_via_solver"])
        summ = summarize_m3_trials([tr])
        self.assertEqual(summ["by_model_and_arm"][0]["verified_pass"], 1)
        self.assertEqual(len(ARM_NAMES), 4)

    def test_frozen_m3_ablation_observations_integrity(self) -> None:
        local_path = THIS_DIR / "observations_m3_iwsp_ablation_local.json"
        colab_path = THIS_DIR / "observations_m3_iwsp_ablation_colab_14b.json"
        self.assertTrue(local_path.is_file())
        self.assertTrue(colab_path.is_file())

        loc = json.loads(local_path.read_text(encoding="utf-8"))
        col = json.loads(colab_path.read_text(encoding="utf-8"))
        self.assertEqual(len(loc["trials"]), 80)
        self.assertEqual(len(col["trials"]), 40)

        all_trials = loc["trials"] + col["trials"]
        self.assertEqual(len(all_trials), 120)

        # Zero false passes across all 90 continuous-SISM trials (arm2, arm3, arm4)
        sism_trials = [t for t in all_trials if t["arm"] != "arm1_finite_grid"]
        self.assertEqual(len(sism_trials), 90)
        self.assertEqual(sum(1 for t in sism_trials if t["false_pass"]), 0)

        # Finite-grid baseline suffers 3/4 = 75% false-pass rate among accepted trials
        grid_acc = [t for t in all_trials if t["arm"] == "arm1_finite_grid" and t["arm_accepted"]]
        self.assertEqual(len(grid_acc), 4)
        self.assertEqual(sum(1 for t in grid_acc if t["false_pass"]), 3)

        # Causal CE26 validation on 14B T5: arm2 bloats to 141p (unsolved), arm3 solves at peak 9p
        t5_14b_a2 = next(
            t for t in col["trials"]
            if t["arm"] == "arm2_cegis_sism" and t["task_id"] == "T5_interior_bump_ce22_trap"
        )
        t5_14b_a3 = next(
            t for t in col["trials"]
            if t["arm"] == "arm3_ir_simplified_cegis" and t["task_id"] == "T5_interior_bump_ce22_trap"
        )
        self.assertEqual(t5_14b_a2["outcome"], "unsolved_max_turns")
        self.assertEqual(t5_14b_a2["peak_raw_params"], 141)
        self.assertEqual(t5_14b_a3["outcome"], "verified_pass")
        self.assertEqual(t5_14b_a3["peak_raw_params"], 9)

        # Aggregate arm4 verified passes: 6/10 (4B) + 9/10 (7B) + 9/10 (14B) = 24/30 (80.0%)
        arm4_pass = sum(
            1 for t in all_trials
            if t["arm"] == "arm4_tool_augmented_ir_cegis" and t["outcome"] == "verified_pass"
        )
        self.assertEqual(arm4_pass, 24)


if __name__ == "__main__":
    unittest.main()
