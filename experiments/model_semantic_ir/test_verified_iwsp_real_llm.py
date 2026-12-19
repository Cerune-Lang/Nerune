"""Unit & protocol-parity tests for `run_verified_iwsp_real_llm.py`.

Runs completely offline (no live Ollama server required):
  1. Verifies `<think>...</think>` stripping & fenced Cerune code extraction.
  2. Verifies OpenAI `/v1/chat/completions` wire payload parity with `nerune_openai_server.py`.
  3. Verifies real `nerune-neir verified-iwsp` CLI behavior on all 7 task specs/starters:
     - Every spec passes against itself with `accepted=True`.
     - `T5_interior_bump_ce22_trap` starter triggers `finite_grid_false_pass=True`.
     - `T7_looped_f2_and_alpha_repair` starter triggers `F2` rejection.
     - `T1, T2, T3, T6` starters fail BOTH continuous verification AND 3-point grid.
  4. Validates the frozen `observations_verified_iwsp_real_llm.json` schema when present.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_verified_iwsp_real_llm as iwsp  # noqa: E402


class TestVerifiedIwspRealLlm(unittest.TestCase):
    def test_extract_cerune_code_strips_think_and_picks_fence(self) -> None:
        raw = (
            "<think>\nLet me solve x0 = 0.5...\n```cerune\nfn wrong() -> f64 { return 1.0; }\n```\n</think>\n"
            "Here is the repaired program:\n"
            "```cerune\n"
            "fn relu(z: f64) -> f64 { if z > 0.0 { return z; } return 0.0; }\n"
            "fn cand_fn(x0: f64) -> f64 { return relu(x0); }\n"
            "```\n"
        )
        code = iwsp.extract_cerune_code(raw)
        self.assertIn("fn cand_fn(x0: f64)", code)
        self.assertNotIn("fn wrong", code)
        self.assertNotIn("<think>", code)

    def test_extract_cerune_code_unfenced_fallback(self) -> None:
        raw = "Sure! Here it is:\nfn relu(z: f64) -> f64 { if z > 0.0 { return z; } return 0.0; }\nfn cand_fn(x0: f64) -> f64 { return 0.0; }"
        code = iwsp.extract_cerune_code(raw)
        self.assertTrue(code.startswith("fn relu"))
        self.assertIn("fn cand_fn", code)

    def test_openai_payload_parity_with_nerune_openai_server(self) -> None:
        payload = iwsp.build_openai_chat_payload(
            model="nerune-qwen-coder-7b-patched",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            temperature=0.0,
            max_tokens=1024,
        )
        self.assertEqual(payload["model"], "nerune-qwen-coder-7b-patched")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["max_tokens"], 1024)
        self.assertEqual(len(payload["messages"]), 2)
        self.assertIn("role", payload["messages"][0])
        self.assertIn("content", payload["messages"][0])
        # Verify `nerune_openai_server.py` exposes matching `/v1` baseUrl format
        import nerune_openai_server as srv  # noqa: E402

        cfg = srv.build_pi_models_config(port=8769, model_prefix="nerune-qwen-coder-7b")
        provider = cfg["providers"]["nerune-local"]
        self.assertEqual(provider["baseUrl"], "http://127.0.0.1:8769/v1")
        self.assertEqual(provider["api"], "openai-completions")
        self.assertEqual(provider["models"][0]["id"], "nerune-qwen-coder-7b-patched")

    def test_all_seven_tasks_against_real_nerune_neir_cli(self) -> None:
        if not iwsp.DEFAULT_NERUNE_NEIR_BIN.is_file():
            self.skipTest(f"Missing binary: {iwsp.DEFAULT_NERUNE_NEIR_BIN}")

        tasks = iwsp.build_default_tasks()
        self.assertEqual(len(tasks), 7)

        for task in tasks:
            # 1. Spec renamed to cand_fn MUST verify with accepted=True and max_diff_ub == 0.0
            spec_as_cand = task.spec_source.replace(f"fn {task.spec_fn}(", f"fn {task.cand_fn}(")
            rep_self = iwsp.run_nerune_verified_iwsp(
                bin_path=iwsp.DEFAULT_NERUNE_NEIR_BIN,
                task=task,
                candidate_source=spec_as_cand,
            )
            self.assertTrue(rep_self["accepted"], f"{task.task_id} self-check failed: {rep_self}")
            self.assertEqual(rep_self["diff_status"], "verified_equivalent")
            self.assertFalse(rep_self["finite_grid_false_pass"])
            self.assertEqual(rep_self.get("witness_bundle", []), [])

            # 2. Starter program behavior
            if task.starter_source is None:
                continue
            rep_start = iwsp.run_nerune_verified_iwsp(
                bin_path=iwsp.DEFAULT_NERUNE_NEIR_BIN,
                task=task,
                candidate_source=task.starter_source,
            )
            self.assertFalse(rep_start["accepted"], f"{task.task_id} starter unexpectedly passed")
            if task.task_id == "T5_interior_bump_ce22_trap":
                self.assertTrue(rep_start["finite_grid_passed"])
                self.assertTrue(rep_start["finite_grid_false_pass"])
                self.assertAlmostEqual(rep_start["counterexample"]["x"][0], 0.5, places=9)
                self.assertAlmostEqual(rep_start["counterexample"]["max_abs_diff"], 0.5, places=9)
                self.assertGreaterEqual(len(rep_start["witness_bundle"]), 1)
            elif task.task_id == "T7_looped_f2_and_alpha_repair":
                self.assertEqual(
                    rep_start["failure_category"],
                    "source_expressiveness_or_unsupported_construct",
                )
                self.assertFalse(rep_start["finite_grid_passed"])
            else:
                self.assertFalse(
                    rep_start["finite_grid_passed"],
                    f"{task.task_id} starter unexpectedly passed 3-point grid",
                )
                self.assertGreaterEqual(len(rep_start["witness_bundle"]), 2)

    def test_frozen_observations_schema_if_present(self) -> None:
        frozen_files = [
            THIS_DIR / "observations_verified_iwsp_real_llm_v1_single_witness.json",
            THIS_DIR / "observations_verified_iwsp_real_llm_v2_multi_witness.json",
            THIS_DIR / "observations_verified_iwsp_real_llm_v3_cot.json",
        ]
        existing = [p for p in frozen_files if p.is_file()]
        if not existing:
            self.skipTest("Frozen real-LLM observations not generated yet")
        for obs in existing:
            data = json.loads(obs.read_text(encoding="utf-8"))
            self.assertEqual(data["schema"], "nerune-verified-iwsp-real-llm-v1")
            self.assertGreater(len(data["trials"]), 0)
            for tr in data["trials"]:
                self.assertIn(
                    tr["outcome"],
                    {"verified_pass", "false_pass", "unsolved_max_turns", "api_error"},
                )
                self.assertEqual(
                    tr["false_pass"],
                    bool(tr["arm_accepted"] and not tr["soundly_verified"]),
                )
                self.assertGreaterEqual(len(tr["turns"]), 1)
            recomp = iwsp.summarize_trials(data["trials"])
            self.assertEqual(recomp, data["summary"], f"Summary mismatch in {obs.name}")


if __name__ == "__main__":
    unittest.main()
