"""Unit tests for Nerune + Qwen2.5-Coder-3B + Pi OpenAI Gateway & Colab Compiler."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
COLAB_DIR = REPO_ROOT / "colab"
for p in (THIS_DIR, COLAB_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common_semantic_ir import sign_common_ir_document  # noqa: E402
from nerune_openai_server import (  # noqa: E402
    build_pi_models_config,
    parse_qwen_tool_calls,
    rope_bus_step_numpy,
    verify_overlay_bundle_integrity,
    write_pi_models_config,
)
from nerune_qwen_pi_compiler import (  # noqa: E402
    HELDOUT_CODING_AGENT_MCQ_8,
    compute_hf_base_weights_sha256,
)
from nerune_qwen7b_pi_trainer import (  # noqa: E402
    HELDOUT_JA_PUSHBACK_MCQ_8,
    HELDOUT_PI_TOOL_EVAL_8,
    STAGEB_FREEFORM_CODE_PAIRS,
    STAGEB_KL_GENERAL_PROSE_20,
    STAGEB_PI_TOOL_EXAMPLES,
    STAGEB_TRAIN_JA_MCQ_12,
    STAGEB_TRAIN_MCQ_16,
    verify_stageb_disjointness,
)
from issue1_multiturn_repair import DEFAULT_MT_PROTOCOL_PATH  # noqa: E402


class TestNeruneQwenPi(unittest.TestCase):
    def test_parse_qwen_tool_calls(self) -> None:
        raw = (
            "I will read the file first.\n"
            '<tool_call>{"name": "read", "arguments": {"path": "src/main.rs"}}</tool_call>\n'
            '<tool_call>{"name": "bash", "arguments": {"command": "cargo test"}}</tool_call>'
        )
        content, calls = parse_qwen_tool_calls(raw)
        self.assertEqual(content, "I will read the file first.")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["function"]["name"], "read")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "src/main.rs"})
        self.assertEqual(calls[1]["function"]["name"], "bash")

        plain, empty = parse_qwen_tool_calls("Just a regular answer.")
        self.assertEqual(plain, "Just a regular answer.")
        self.assertEqual(empty, [])

        # Qwen2.5-Coder bare JSON tool call fallback
        bare_content, bare_calls = parse_qwen_tool_calls('{"name": "read", "arguments": {"path": "README.md"}}')
        self.assertEqual(bare_content, "")
        self.assertEqual(len(bare_calls), 1)
        self.assertEqual(bare_calls[0]["function"]["name"], "read")
        self.assertEqual(json.loads(bare_calls[0]["function"]["arguments"]), {"path": "README.md"})

    def test_pi_models_config_merge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "models.json"
            cfg_p.write_text(json.dumps({"providers": {"existing": {"baseUrl": "http://example/v1"}}}), encoding="utf-8")
            nerune_cfg = build_pi_models_config(port=8769)
            write_pi_models_config(cfg_p, nerune_cfg)
            merged = json.loads(cfg_p.read_text(encoding="utf-8"))
            self.assertIn("existing", merged["providers"])
            self.assertIn("nerune-local", merged["providers"])
            ids = [m["id"] for m in merged["providers"]["nerune-local"]["models"]]
            self.assertEqual(ids, ["nerune-qwen-coder-3b-patched", "nerune-qwen-coder-3b-base"])
            self.assertFalse(merged["providers"]["nerune-local"]["compat"]["supportsDeveloperRole"])

    def test_rope_bus_incremental_kv_cache_parity(self) -> None:
        rng = np.random.default_rng(42)
        t_total, d, d_h = 11, 32, 16
        ln1 = rng.normal(size=(t_total, d)).astype(np.float32)
        wq = rng.normal(scale=0.1, size=(d, d_h)).astype(np.float32)
        bq = rng.normal(scale=0.1, size=(d_h,)).astype(np.float32)
        wk = rng.normal(scale=0.1, size=(d, d_h)).astype(np.float32)
        bk = rng.normal(scale=0.1, size=(d_h,)).astype(np.float32)
        wv = rng.normal(scale=0.1, size=(d, d_h)).astype(np.float32)
        wo = rng.normal(scale=0.1, size=(d_h, d)).astype(np.float32)

        full_out, _ = rope_bus_step_numpy(
            ln1, w_q=wq, b_q=bq, w_k=wk, b_k=bk, w_v=wv, w_o=wo, rotary_base=1000000.0
        )

        # Prefill first 6 tokens, then decode 1 token at a time
        out_p, kv = rope_bus_step_numpy(
            ln1[:6], w_q=wq, b_q=bq, w_k=wk, b_k=bk, w_v=wv, w_o=wo, rotary_base=1000000.0
        )
        chunks = [out_p]
        for ti in range(6, t_total):
            out_t, kv = rope_bus_step_numpy(
                ln1[ti : ti + 1], w_q=wq, b_q=bq, w_k=wk, b_k=bk, w_v=wv, w_o=wo, rotary_base=1000000.0, past_kv=kv
            )
            chunks.append(out_t)
        inc_out = np.concatenate(chunks, axis=0)
        self.assertLess(float(np.max(np.abs(full_out - inc_out))), 1e-5)

    def test_sharded_base_weights_sha256_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            s1 = b"SHARD_ONE_BYTES"
            s2 = b"SHARD_TWO_BYTES"
            (d / "model-00001-of-00002.safetensors").write_bytes(s1)
            (d / "model-00002-of-00002.safetensors").write_bytes(s2)
            idx_bytes = json.dumps(
                {"weight_map": {"b": "model-00002-of-00002.safetensors", "a": "model-00001-of-00002.safetensors"}}
            ).encode("utf-8")
            (d / "model.safetensors.index.json").write_bytes(idx_bytes)
            sha, fname = compute_hf_base_weights_sha256(d)
            self.assertEqual(fname, "model.safetensors.index.json")
            expected = "sha256:" + hashlib.sha256(idx_bytes + s1 + s2).hexdigest()
            self.assertEqual(sha, expected)

    def test_verify_overlay_bundle_integrity_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            npz_p = bdir / "added_ffn_slots.npz"
            np.savez(npz_p, l0_w_gate=np.zeros((4, 2), dtype=np.float32))
            npz_sha = "sha256:" + hashlib.sha256(npz_p.read_bytes()).hexdigest()
            _, man_txt = sign_common_ir_document(
                {
                    "schema": "nerune-circuit-overlay-v1",
                    "name": "test-bundle",
                    "files": {"added_ffn_slots_npz": {"path": "added_ffn_slots.npz", "sha256": npz_sha}},
                    "content_digest_sha256": "",
                }
            )
            (bdir / "overlay_manifest.json").write_bytes(man_txt.encode("utf-8"))
            man, arrs = verify_overlay_bundle_integrity(bdir)
            self.assertEqual(man["name"], "test-bundle")
            self.assertIn("l0_w_gate", arrs)

            # Tamper NPZ -> must fail closed
            np.savez(npz_p, l0_w_gate=np.ones((4, 2), dtype=np.float32))
            with self.assertRaises(ValueError):
                verify_overlay_bundle_integrity(bdir)

    def test_colab_notebook_json_and_coding_suite(self) -> None:
        nb = json.loads((COLAB_DIR / "nerune_qwen_pi_compiler.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 3)
        self.assertEqual(len(HELDOUT_CODING_AGENT_MCQ_8), 8)

    def test_7b_route3_trainer_disjointness_and_notebook(self) -> None:
        proto = json.loads(DEFAULT_MT_PROTOCOL_PATH.read_text(encoding="utf-8"))
        verify_stageb_disjointness(proto)
        self.assertEqual(len(STAGEB_TRAIN_MCQ_16), 16)
        self.assertEqual(len(STAGEB_TRAIN_JA_MCQ_12), 12)
        self.assertEqual(len(STAGEB_KL_GENERAL_PROSE_20), 20)
        self.assertGreaterEqual(len(STAGEB_FREEFORM_CODE_PAIRS), 8)
        self.assertEqual(len(STAGEB_PI_TOOL_EXAMPLES), 8)
        self.assertEqual(len(HELDOUT_JA_PUSHBACK_MCQ_8), 8)
        self.assertEqual(len(HELDOUT_PI_TOOL_EVAL_8), 8)

        nb7 = json.loads((COLAB_DIR / "nerune_qwen7b_pi_trainer.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb7["nbformat"], 4)
        self.assertGreaterEqual(len(nb7["cells"]), 4)
        cfg7 = build_pi_models_config(port=8769, model_prefix="nerune-qwen-coder-7b")
        ids7 = [m["id"] for m in cfg7["providers"]["nerune-local"]["models"]]
        self.assertEqual(ids7, ["nerune-qwen-coder-7b-patched", "nerune-qwen-coder-7b-base"])


if __name__ == "__main__":
    unittest.main()
