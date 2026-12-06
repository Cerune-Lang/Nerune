"""Unit tests for the third-party GPT-2 Small audit harness and frozen protocol."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from gpt2_third_party_audit import (
    DEFAULT_GPT2_DIR,
    DEFAULT_PROTOCOL_PATH,
    GPT2SmallNumPy,
    gelu_new_f32,
    load_safetensors_numpy,
)


class TestGPT2ThirdPartyAudit(unittest.TestCase):
    def test_frozen_protocol_structure_and_falsification_criteria(self) -> None:
        doc = json.loads(DEFAULT_PROTOCOL_PATH.read_text(encoding="utf-8"))
        self.assertEqual(doc["target_model"], "openai-community/gpt2")
        self.assertTrue(doc["frozen_before_execution"])
        self.assertTrue(doc["constraints"]["no_retraining"])
        self.assertTrue(doc["constraints"]["no_base_weight_mutation"])
        self.assertEqual(len(doc["evaluation_sets"]["general_control_prompts_16"]), 16)
        self.assertEqual(len(doc["evaluation_sets"]["hard_negative_prompts_12"]), 12)
        self.assertEqual(len(doc["evaluation_sets"]["prose_passages_6"]), 6)
        self.assertEqual(len(doc["evaluation_sets"]["induction_copy_probes_12"]), 12)
        for gate_name, gate in doc["gates"].items():
            self.assertIn("success_criterion", gate, gate_name)
            self.assertIn("falsification_criterion", gate, gate_name)

    def test_gelu_new_negative_minimum_and_sharp_tail_decay(self) -> None:
        # Known non-monotonic negative dip near z ~ -0.752 and decay at large negative z
        dip = float(gelu_new_f32(np.array([-0.7518], dtype=np.float32))[0])
        self.assertLess(dip, -0.16)
        self.assertGreater(dip, -0.18)
        far_neg = float(abs(gelu_new_f32(np.array([-10.0], dtype=np.float32))[0]))
        self.assertLess(far_neg, 1e-6)

    def test_safetensors_numpy_loader_read_only_enforcement(self) -> None:
        arr = np.array([[1.5, -2.25], [3.0, 0.5]], dtype=np.float32)
        raw_bytes = arr.tobytes()
        header = json.dumps(
            {"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, len(raw_bytes)]}}
        ).encode("utf-8")
        with tempfile.TemporaryDirectory(prefix="nerune_st_test_") as td:
            fp = Path(td) / "mini.safetensors"
            fp.write_bytes(struct.pack("<Q", len(header)) + header + raw_bytes)
            tensors, _ = load_safetensors_numpy(fp)
            self.assertIn("w", tensors)
            np.testing.assert_allclose(tensors["w"], arr)
            self.assertFalse(tensors["w"].flags.writeable)

    def test_optional_local_gpt2_readonly_and_sanity(self) -> None:
        if not (DEFAULT_GPT2_DIR / "model.safetensors").exists():
            self.skipTest("Local openai-community/gpt2 weights not present in CI")
        model = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
        self.assertTrue(all(not a.flags.writeable for a in model.tensors.values()))
        ids = model.tokenizer.encode("The quick brown fox jumps over the lazy")
        logits, _ = model.forward(ids)
        top5_fox = [model.tokenizer.decode([int(i)]) for i in np.argsort(logits[-1])[-5:][::-1]]
        self.assertIn(" dog", top5_fox)

        ids_py = model.tokenizer.encode("In Python, a function is defined with the keyword")
        logits_py, _ = model.forward(ids_py)
        top1_py = model.tokenizer.decode([int(np.argmax(logits_py[-1]))])
        self.assertEqual(top1_py, " __")


if __name__ == "__main__":
    unittest.main()
