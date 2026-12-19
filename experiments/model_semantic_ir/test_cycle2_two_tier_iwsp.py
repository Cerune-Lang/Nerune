"""Unit tests for Cycle 2 Track A: Two-Tier Canonical IR (`Evaluation` vs `Parameterized`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest import mock

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from run_cycle2_two_tier_iwsp import (  # noqa: E402
    DEFAULT_NERUNE_NEIR_BIN,
    build_cycle2_tasks,
    run_cycle2_trial,
    run_nerune_simplify_tier,
)
from run_verified_iwsp_real_llm import IwspTask, run_nerune_verified_iwsp  # noqa: E402


class TestCycle2TwoTierIwsp(unittest.TestCase):
    def test_twelve_tasks_and_no_secret_leakage(self) -> None:
        tasks = build_cycle2_tasks()
        self.assertEqual(len(tasks), 12)
        t11 = next(t for t in tasks if t.task_id == "T11_3d_asymmetric_piecewise")
        for s in ("0.6", "0.25", "0.8", "0.3", "1.1", "0.4", "0.2"):
            self.assertNotIn(s, t11.prompt_description)
        t12 = next(t for t in tasks if t.task_id == "T12_irreducible_depth2_sawtooth")
        for s in ("1.5", "0.4", "3.0", "0.25"):
            self.assertNotIn(s, t12.prompt_description)

    def test_two_tier_resolves_ce27_on_t9_and_t11_and_preserves_t12_depth2(self) -> None:
        if not DEFAULT_NERUNE_NEIR_BIN.is_file():
            self.skipTest("nerune-neir release binary not built in this environment")

        tasks = build_cycle2_tasks()
        # Self-verify T11 and T12 specs
        for tid in ("T11_3d_asymmetric_piecewise", "T12_irreducible_depth2_sawtooth"):
            t = next(x for x in tasks if x.task_id == tid)
            rep = run_nerune_verified_iwsp(
                bin_path=DEFAULT_NERUNE_NEIR_BIN,
                task=IwspTask(**{**t.__dict__, "cand_fn": t.spec_fn}),
                candidate_source=t.spec_source,
            )
            self.assertTrue(rep["accepted"], f"{tid} spec failed self-verify: {rep}")

        # T12 irreducible depth-2 must honestly refuse depth collapse under BOTH tiers
        t12 = next(x for x in tasks if x.task_id == "T12_irreducible_depth2_sawtooth")
        s12 = run_nerune_simplify_tier(
            bin_path=DEFAULT_NERUNE_NEIR_BIN,
            candidate_source=t12.starter_source or "",
            fn_name="cand_fn",
            lo=t12.lo,
            hi=t12.hi,
            preserve_knot_slots=True,
        )
        self.assertTrue(s12["available"])
        self.assertTrue(s12["certified"])
        self.assertEqual(s12["simplified_depth"], 2)
        self.assertFalse(s12["depth_collapse_applied"])

        # Controlled CE27 A/B with identical mocked LLM echoing T9 starter:
        #   - arm4_eval_canon MUST fail (frozen 0.0 knots -> CE27!)
        #   - arm5_two_tier_param_canon MUST PASS with continuous SISM certification (13 params)!
        t9 = next(x for x in tasks if x.task_id == "T9_iwsp_2d_abs_l1_synth")
        fake_resp = {
            "content": f"```cerune\n{t9.starter_source}\n```",
            "reasoning": "",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 40, "completion_tokens": 20},
            "latency_ms": 5.0,
            "raw_model": "mock-llm",
        }
        with mock.patch(
            "run_cycle2_two_tier_iwsp.call_openai_chat_completion",
            return_value=fake_resp,
        ):
            r_eval = run_cycle2_trial(
                base_url="http://mock/v1",
                api_key=None,
                bin_path=DEFAULT_NERUNE_NEIR_BIN,
                model="mock-llm",
                task=t9,
                arm="arm4_eval_canon",
                max_turns=1,
            )
            r_param = run_cycle2_trial(
                base_url="http://mock/v1",
                api_key=None,
                bin_path=DEFAULT_NERUNE_NEIR_BIN,
                model="mock-llm",
                task=t9,
                arm="arm5_two_tier_param_canon",
                max_turns=1,
            )

        self.assertEqual(r_eval["outcome"], "unsolved_max_turns")
        self.assertEqual(r_param["outcome"], "verified_pass")
        self.assertTrue(r_param["soundly_verified"])
        self.assertEqual(r_param["final_compiled_params"], 13)
        self.assertGreaterEqual(r_param["preserved_knot_slots_max"], 3)

    def test_frozen_cycle2_two_tier_observations_integrity(self) -> None:
        loc_p = THIS_DIR / "observations_cycle2_two_tier_iwsp_local.json"
        col_p = THIS_DIR / "observations_cycle2_two_tier_iwsp_colab_14b.json"
        self.assertTrue(loc_p.is_file())
        self.assertTrue(col_p.is_file())
        loc = json.loads(loc_p.read_text(encoding="utf-8"))
        col = json.loads(col_p.read_text(encoding="utf-8"))
        all_t = loc["trials"] + col["trials"]
        self.assertEqual(len(all_t), 72)
        self.assertEqual(sum(1 for t in all_t if t["false_pass"]), 0)
        a4_pass = sum(1 for t in all_t if t["arm"] == "arm4_eval_canon" and t["outcome"] == "verified_pass")
        a5_pass = sum(1 for t in all_t if t["arm"] == "arm5_two_tier_param_canon" and t["outcome"] == "verified_pass")
        self.assertEqual(a4_pass, 27)
        self.assertEqual(a5_pass, 33)
        # T12 irreducible depth-2: 0/3 under arm4 -> 3/3 (100%) under arm5 across 4B/7B/14B
        t12_a4 = sum(1 for t in all_t if t["arm"] == "arm4_eval_canon" and t["task_id"] == "T12_irreducible_depth2_sawtooth" and t["outcome"] == "verified_pass")
        t12_a5 = sum(1 for t in all_t if t["arm"] == "arm5_two_tier_param_canon" and t["task_id"] == "T12_irreducible_depth2_sawtooth" and t["outcome"] == "verified_pass")
        self.assertEqual(t12_a4, 0)
        self.assertEqual(t12_a5, 3)


if __name__ == "__main__":
    unittest.main()
