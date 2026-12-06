"""Unit tests verifying modularization boundaries, acyclic imports, CLI compatibility, and link/unlink reversibility."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import bundle_audit
import bundle_latch_builder
import bundle_runtime
import bundle_skill_linker
import bundle_slot_pool
import nerune_bundle_cli
from phase11a_tokenizer import NeruneTokenizer
from phase11d_tiny_chat import save_tiny_chat_bundle
from phase8b_multilayer_causal_lm import make_multilayer_causal_lm


class TestBundleModularization(unittest.TestCase):
    def test_acyclic_module_dependency_dag(self) -> None:
        """Verifies the 5 extracted modules + thin CLI form a strict one-way DAG."""
        allowed_deps = {
            "bundle_runtime": set(),
            "bundle_slot_pool": {"bundle_runtime"},
            "bundle_latch_builder": {"bundle_runtime", "bundle_slot_pool"},
            "bundle_skill_linker": {"bundle_runtime", "bundle_slot_pool", "bundle_latch_builder"},
            "bundle_audit": {"bundle_runtime", "bundle_slot_pool", "bundle_skill_linker"},
            "nerune_bundle_cli": {
                "bundle_runtime",
                "bundle_slot_pool",
                "bundle_latch_builder",
                "bundle_skill_linker",
                "bundle_audit",
            },
        }
        managed = set(allowed_deps.keys())
        for mod_name, allowed in allowed_deps.items():
            tree = ast.parse((THIS_DIR / f"{mod_name}.py").read_text(encoding="utf-8"))
            found: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in managed:
                            found.add(top)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top in managed:
                        found.add(top)
            disallowed = found - allowed
            self.assertEqual(
                disallowed,
                set(),
                f"{mod_name} has unexpected internal imports: {disallowed}",
            )

    def test_backwards_compatible_cli_reexports(self) -> None:
        """All legacy symbols imported from `nerune_bundle_cli` remain identical objects."""
        checks = [
            ("open_bundle_dir", bundle_runtime.open_bundle_dir),
            ("FastF32CausalLM", bundle_runtime.FastF32CausalLM),
            ("run_chat", bundle_runtime.run_chat),
            ("_find_free_f32_dead_lanes", bundle_slot_pool._find_free_f32_dead_lanes),
            ("_compute_quiet_bus_basis", bundle_latch_builder._compute_quiet_bus_basis),
            ("_install_nabi_bus_latch_head", bundle_latch_builder._install_nabi_bus_latch_head),
            ("_install_nabi_sr_latch_pair", bundle_latch_builder._install_nabi_sr_latch_pair),
            ("_install_nabi_recency_sr_latch", bundle_latch_builder._install_nabi_recency_sr_latch),
            ("link_skill_to_bundle", bundle_skill_linker.link_skill_to_bundle),
            ("link_phrase_to_bundle", bundle_skill_linker.link_phrase_to_bundle),
            ("link_pipeline_to_bundle", bundle_skill_linker.link_pipeline_to_bundle),
            ("link_manifest_to_bundle", bundle_skill_linker.link_manifest_to_bundle),
            ("inspect_bundle", bundle_audit.inspect_bundle),
            ("audit_bundle_ce12", bundle_audit.audit_bundle_ce12),
            ("scan_attention_heads", bundle_audit.scan_attention_heads),
            ("verify_linked_bundle", bundle_audit.verify_linked_bundle),
        ]
        for sym, expected in checks:
            self.assertIs(getattr(nerune_bundle_cli, sym), expected)

    def test_skill_link_and_unlink_roundtrip_reversibility(self) -> None:
        """Linking then unlinking a single-token skill restores exact base logits."""
        tok = NeruneTokenizer.byte_tokenizer()
        model = make_multilayer_causal_lm(
            n_layers=2,
            vocab_size=tok.vocab_size,
            seq_len=64,
            d_model=16,
            n_heads=2,
            d_ff=32,
            seed=123,
            reserve_dead_ffn_all_layers=True,
        )
        with tempfile.TemporaryDirectory(prefix="nerune_mod_test_") as td:
            td_path = Path(td)
            base_dir = td_path / "base"
            linked_dir = td_path / "linked"
            unlinked_dir = td_path / "unlinked"
            save_tiny_chat_bundle(model, tok, base_dir)

            trig = "user: ping\nassistant: "
            ctrl = "user: other\nassistant: "

            trig_ids = tok.encode(trig, add_bos=True, add_eos=False)
            ctrl_ids = tok.encode(ctrl, add_bos=True, add_eos=False)

            base_eng = bundle_runtime.FastF32CausalLM(base_dir)
            base_trig_logits, _ = bundle_runtime._f32_forward_last_logits_and_ln2(base_eng, trig_ids)
            base_ctrl_logits, _ = bundle_runtime._f32_forward_last_logits_and_ln2(base_eng, ctrl_ids)

            bundle_skill_linker.link_skill_to_bundle(
                base_dir,
                symbol="skill::ping",
                trigger_prompt=trig,
                target_text="X",
                out_bundle_dir=linked_dir,
                logit_boost=30.0,
            )
            listed = bundle_audit.list_linked_skills(linked_dir)
            self.assertEqual(len(listed["linked_skills"]), 1)

            bundle_skill_linker.unlink_skill_from_bundle(
                linked_dir,
                symbol="skill::ping",
                out_bundle_dir=unlinked_dir,
            )
            listed_after = bundle_audit.list_linked_skills(unlinked_dir)
            self.assertEqual(len(listed_after["linked_skills"]), 0)

            restored_eng = bundle_runtime.FastF32CausalLM(unlinked_dir)
            rest_trig_logits, _ = bundle_runtime._f32_forward_last_logits_and_ln2(restored_eng, trig_ids)
            rest_ctrl_logits, _ = bundle_runtime._f32_forward_last_logits_and_ln2(restored_eng, ctrl_ids)
            self.assertLessEqual(float(np.max(np.abs(rest_trig_logits - base_trig_logits))), 1e-6)
            self.assertLessEqual(float(np.max(np.abs(rest_ctrl_logits - base_ctrl_logits))), 1e-6)


if __name__ == "__main__":
    unittest.main()
