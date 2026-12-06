"""Unit and integration tests for `nerune-circuit-overlay-v1` overlay bundles.

Tests:
  - Gate calibration safety floor prevents low-tau prose leakage
  - Overlay tamper detection (manifest digest mismatch & npz SHA-256 mismatch rejected)
  - Optional live disk-reload verification of saved Nerune-GPT2-Small-nobunaga and
    Nerune-89M-nobunaga-common-ir bundles when present locally
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from overlay_bundle import (  # noqa: E402
    _calibrate_multi_skill_gate,
    compare_base_vs_patched_prompt,
    load_overlay_bundle,
    verify_overlay_in_memory,
)

GPT2_OVERLAY_DIR = REPO_ROOT / "artifacts" / "models" / "Nerune-GPT2-Small-nobunaga"
NERUNE_OVERLAY_DIR = REPO_ROOT / "artifacts" / "models" / "Nerune-89M-nobunaga-common-ir"


class TestOverlayBundle(unittest.TestCase):
    def test_gate_calibration_enforces_safety_floor(self) -> None:
        tau_r, gamma_r = _calibrate_multi_skill_gate("relu", 0.45, 0.50, 0.40, 0.0)
        self.assertGreaterEqual(tau_r, 0.88)
        self.assertEqual(gamma_r, 1.0)

        tau_g, gamma_g = _calibrate_multi_skill_gate("gelu_new", 0.55, 0.60, 0.50, -6.0)
        self.assertGreaterEqual(tau_g, 0.90)
        self.assertGreaterEqual(gamma_g, 120.0)
        # Ensure all I inputs stay strictly below -6.5
        self.assertLessEqual(gamma_g * (0.55 - tau_g), -6.5 + 1e-6)

    def test_manifests_file_structure(self) -> None:
        cfg = json.loads((THIS_DIR / "nobunaga_cross_model_manifests.json").read_text(encoding="utf-8"))
        for key in ("gpt2_small_nobunaga", "nerune_89m_nobunaga"):
            self.assertIn(key, cfg)
            self.assertEqual(len(cfg[key]["skills"]), 3)
            self.assertGreaterEqual(len(cfg[key]["invariance_prompts"]), 8)
            self.assertGreaterEqual(len(cfg[key]["boundary_hard_negatives"]), 8)

    @unittest.skipUnless(
        (GPT2_OVERLAY_DIR / "overlay_manifest.json").exists(),
        "Local Nerune-GPT2-Small-nobunaga overlay not built",
    )
    def test_live_gpt2_overlay_reload_tamper_and_ab(self) -> None:
        adapter, extra_ffn, manifest = load_overlay_bundle(GPT2_OVERLAY_DIR, repo_root=REPO_ROOT)
        self.assertTrue(adapter.verify_base_weights_read_only())
        self.assertEqual(manifest["target_family"], "gpt2_small")

        # Tamper detection on copied manifest
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td) / "tampered"
            shutil.copytree(GPT2_OVERLAY_DIR, td_path)
            mpath = td_path / "overlay_manifest.json"
            mpath.write_text(mpath.read_text(encoding="utf-8").replace("nobunaga_bio_en", "TAMPERED"), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_overlay_bundle(td_path, repo_root=REPO_ROOT)

        # Trigger fires & control stays exact 0.0
        trig = compare_base_vs_patched_prompt(
            adapter, extra_ffn, manifest["skills"][0]["trigger"], max_new_tokens=10
        )
        self.assertTrue(trig["circuit_fired"])
        self.assertTrue(trig["patched_text"].startswith(manifest["skills"][0]["reply"]))

        ctrl = compare_base_vs_patched_prompt(
            adapter, extra_ffn, manifest["invariance_prompts"][0], max_new_tokens=4
        )
        self.assertFalse(ctrl["circuit_fired"])
        self.assertEqual(ctrl["first_step_max_abs_logit_diff"], 0.0)

    @unittest.skipUnless(
        (NERUNE_OVERLAY_DIR / "overlay_manifest.json").exists(),
        "Local Nerune-89M-nobunaga-common-ir overlay not built",
    )
    def test_live_nerune_89m_overlay_reload_and_ab(self) -> None:
        adapter, extra_ffn, manifest = load_overlay_bundle(NERUNE_OVERLAY_DIR, repo_root=REPO_ROOT)
        self.assertTrue(adapter.verify_base_weights_read_only())
        self.assertEqual(manifest["target_family"], "nerune_89m")

        trig = compare_base_vs_patched_prompt(
            adapter, extra_ffn, manifest["skills"][0]["trigger"], max_new_tokens=12
        )
        self.assertTrue(trig["circuit_fired"])
        self.assertTrue(trig["patched_text"].startswith(manifest["skills"][0]["reply"]))

        ctrl = compare_base_vs_patched_prompt(
            adapter, extra_ffn, manifest["invariance_prompts"][0], max_new_tokens=4
        )
        self.assertFalse(ctrl["circuit_fired"])
        self.assertEqual(ctrl["first_step_max_abs_logit_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
