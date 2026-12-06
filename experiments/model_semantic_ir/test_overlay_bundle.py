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
import subprocess
import sys
import tempfile
import unittest

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common_semantic_ir import (  # noqa: E402
    S2VariableKind,
    build_s2_approx_abstraction_contract,
    export_swiglu_circuit_to_neir_v2,
    sign_common_ir_document,
)
from neir_io import evaluate_neir_v2_vec, verify_neir_v2_dict  # noqa: E402
from overlay_bundle import (  # noqa: E402
    _calibrate_multi_skill_gate,
    compare_base_vs_patched_prompt,
    load_overlay_bundle,
    verify_overlay_in_memory,
)

GPT2_OVERLAY_DIR = REPO_ROOT / "artifacts" / "models" / "Nerune-GPT2-Small-nobunaga"
NERUNE_OVERLAY_DIR = REPO_ROOT / "artifacts" / "models" / "Nerune-89M-nobunaga-common-ir"
QWEN_OVERLAY_DIR = REPO_ROOT / "artifacts" / "models" / "Nerune-Qwen2.5-0.5B-nobunaga"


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

    def test_swiglu_neir_v2_tensor_graph_export_and_eval_parity(self) -> None:
        import numpy as np
        from arch_adapters_ext import silu_f32

        rng = np.random.default_rng(11)
        d_model, k = 8, 2
        x = rng.normal(size=(d_model,)).astype(np.float32)
        wg = rng.normal(size=(d_model, k)).astype(np.float32)
        wu = rng.normal(size=(d_model, k)).astype(np.float32)
        wd = rng.normal(size=(k, d_model)).astype(np.float32)

        doc, txt = export_swiglu_circuit_to_neir_v2(
            name="test_swiglu_tg",
            w_gate=wg,
            w_up=wu,
            w_down=wd,
            model_digest_sha256="sha256:" + ("c" * 64),
        )
        self.assertEqual(doc["ir_kind"], "tensor_graph")
        vrep = verify_neir_v2_dict(doc, raw_text=txt)
        self.assertTrue(vrep["valid"], vrep["errors"])

        expected = ((silu_f32(x @ wg) * (x @ wu)) @ wd).astype(np.float64)
        got = np.array(evaluate_neir_v2_vec(doc, x.astype(np.float64).tolist()), dtype=np.float64)
        self.assertLess(float(np.max(np.abs(expected - got))), 1e-4)

    @unittest.skipUnless(
        (QWEN_OVERLAY_DIR / "overlay_manifest.json").exists(),
        "Local Nerune-Qwen2.5-0.5B-nobunaga overlay not built",
    )
    def test_live_qwen25_overlay_reload_and_ab(self) -> None:
        adapter, extra_ffn, manifest = load_overlay_bundle(QWEN_OVERLAY_DIR, repo_root=REPO_ROOT)
        self.assertTrue(adapter.verify_base_weights_read_only())
        self.assertEqual(manifest["target_family"], "qwen2.5_0.5b")
        self.assertEqual(manifest["slot_kind"], "stateful_zero_rail_swiglu")
        self.assertEqual(manifest["added_attn_heads"], 1)
        self.assertEqual(manifest["build_verification"]["boundary_B"]["trajectory_14step_flips"], 0)

        # Canonical trigger matches exact reply and terminates cleanly with <EOS>
        trig = compare_base_vs_patched_prompt(
            adapter, extra_ffn, manifest["skills"][0]["trigger"], max_new_tokens=16
        )
        self.assertTrue(trig["circuit_fired"])
        self.assertEqual(trig["patched_text"], manifest["skills"][0]["reply"])

        # General invariance control stays unchanged
        ctrl = compare_base_vs_patched_prompt(
            adapter, extra_ffn, manifest["invariance_prompts"][0], max_new_tokens=4
        )
        self.assertFalse(ctrl["circuit_fired"])
        self.assertFalse(ctrl["output_changed"])

        # Documented Hard Negative ("徳川家康は、1615年...") stays 100% unchanged across 14 decode steps
        hn = compare_base_vs_patched_prompt(
            adapter, extra_ffn, "質問: 徳川家康はどこで亡くなりましたか？\n回答:", max_new_tokens=14
        )
        self.assertFalse(hn["circuit_fired"])
        self.assertFalse(hn["output_changed"])

    def test_cross_language_rust_verify_overlay_cli(self) -> None:
        """When Rust `nerune-neir` is built locally, audits a Python-emitted `nerune-circuit-overlay-v1`
        bundle (manifest + np.savez + NEIR v2 tensor_graph + S2 contract) and rejects 1-byte tampering."""
        import hashlib
        import numpy as np

        exe_name = "nerune-neir.exe" if sys.platform == "win32" else "nerune-neir"
        cand_bins = [
            REPO_ROOT / "experiments" / "bidirectional_compiler" / "target" / "release" / exe_name,
            REPO_ROOT / "experiments" / "bidirectional_compiler" / "target" / "debug" / exe_name,
        ]
        existing = [p for p in cand_bins if p.exists()]
        if not existing:
            self.skipTest("Rust nerune-neir binary not built in this environment")
        rust_bin = max(existing, key=lambda p: p.stat().st_mtime)

        def sha256_pref(b: bytes) -> str:
            return "sha256:" + hashlib.sha256(b).hexdigest()

        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "py_overlay"
            bdir.mkdir()
            base_dir = Path(td) / "base"
            base_dir.mkdir()
            base_w = base_dir / "model.safetensors"
            base_w.write_bytes(b"PYTHON_TO_RUST_BASE_WEIGHTS_FIXTURE")
            base_sha = sha256_pref(base_w.read_bytes())

            rng = np.random.default_rng(7)
            wg = rng.normal(size=(4, 2)).astype(np.float32)
            wu = rng.normal(size=(4, 2)).astype(np.float32)
            wd = rng.normal(size=(2, 4)).astype(np.float32)
            npz_path = bdir / "added_ffn_slots.npz"
            np.savez(npz_path, l23_w_gate=wg, l23_w_up=wu, l23_w_down=wd)
            npz_sha = sha256_pref(npz_path.read_bytes())

            _, neir_txt = export_swiglu_circuit_to_neir_v2(
                name="py_rust_overlay_l23",
                w_gate=wg,
                w_up=wu,
                w_down=wd,
                model_digest_sha256=base_sha,
            )
            neir_bytes = neir_txt.encode("utf-8")
            (bdir / "neir_v2_circuit.neir").write_bytes(neir_bytes)
            neir_sha = sha256_pref(neir_bytes)

            _, s2_txt = build_s2_approx_abstraction_contract(
                model_id="Qwen/Qwen2.5-0.5B",
                circuit_origin="natural_pretrained",
                variable_name="IO_POSITION",
                variable_kind=S2VariableKind.FINITE_DOMAIN_SUBSPACE,
                domain_D="unseen_IOI",
                sites=[{"layer": 13, "token_role": "END", "token_pos": None}],
                intervention_kind="low_rank_subspace",
                subspace_rank_r=2,
                iia_pair=1.0,
                iia_top1=0.95,
                final_norm_couples_vocab_logits=True,
            )
            s2_bytes = s2_txt.encode("utf-8")
            (bdir / "s2_discovered_contract.json").write_bytes(s2_bytes)
            s2_sha = sha256_pref(s2_bytes)

            _, man_txt = sign_common_ir_document(
                {
                    "schema": "nerune-circuit-overlay-v1",
                    "name": "PyToRust-Overlay",
                    "target_family": "qwen2.5_0.5b",
                    "base_model_id": "Qwen/Qwen2.5-0.5B",
                    "base_model_path": str(base_dir),
                    "base_weights_sha256": base_sha,
                    "slot_kind": "native_bias_free_swiglu",
                    "added_layers": [23],
                    "added_ffn_units": 2,
                    "added_params": int(wg.size + wu.size + wd.size),
                    "files": {
                        "added_ffn_slots_npz": {"path": "added_ffn_slots.npz", "sha256": npz_sha},
                        "neir_v2_circuit": {
                            "path": "neir_v2_circuit.neir",
                            "sha256": neir_sha,
                            "ir_kind": "tensor_graph",
                        },
                        "s2_discovered_contract": {"path": "s2_discovered_contract.json", "sha256": s2_sha},
                    },
                    "content_digest_sha256": "",
                }
            )
            (bdir / "overlay_manifest.json").write_bytes(man_txt.encode("utf-8"))

            proc = subprocess.run(
                [str(rust_bin), "verify-overlay", str(bdir), "--check-base-weights"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Rust verify-overlay failed: {proc.stdout}\n{proc.stderr}")
            rep = json.loads(proc.stdout)
            self.assertTrue(rep["valid"])
            self.assertTrue(rep["manifest_digest_verified"])
            self.assertTrue(rep["all_files_sha256_verified"])
            self.assertTrue(rep["npz_structure_verified"])
            self.assertTrue(rep["neir_v2_verified"])
            self.assertTrue(rep["neir_v2_model_digest_bound"])
            self.assertTrue(rep["s2_contracts_verified"])
            self.assertTrue(rep["base_weights_verified"])

            # 1-byte tamper in npz must fail Rust CLI
            raw_npz = bytearray(npz_path.read_bytes())
            raw_npz[-1] ^= 0xFF
            npz_path.write_bytes(bytes(raw_npz))
            proc_bad = subprocess.run(
                [str(rust_bin), "verify-overlay", str(bdir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad.returncode, 0)
            rep_bad = json.loads(proc_bad.stdout)
            self.assertFalse(rep_bad["valid"])
            self.assertFalse(rep_bad["all_files_sha256_verified"])


if __name__ == "__main__":
    unittest.main()
