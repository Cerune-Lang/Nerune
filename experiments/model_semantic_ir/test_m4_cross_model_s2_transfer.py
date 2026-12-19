"""Unit tests for Milestone 4: Cross-Architecture Natural S2 Semantic Transfer & CE24 Audit.

Runs completely offline in CI (zero large model weight files required):
  1. Verifies the synthetic CE24 mathematical contrast (LayerNorm-style additive bias
     misfiring under 3x RMSNorm BOS norm spike vs bias-free homogeneous SwiGLU contracting
     per Theorem T95).
  2. Verifies the H8 open-vocabulary negative boundary fails closed with
     `UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY`.
  3. Validates the frozen real-checkpoint M4 observation bundle
     (`observations_m4_cross_model_s2_transfer.json`) across GPT-2 Small, Qwen2.5-0.5B,
     and SmolLM2-135M.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from arch_adapters_ext import silu_f32  # noqa: E402
from run_m4_cross_model_s2_transfer import (  # noqa: E402
    DEFAULT_M4_OUT,
    audit_h8_open_vocab_negative_boundary,
    build_unlabeled_and_unseen_corpora,
)


class TestM4CrossModelS2Transfer(unittest.TestCase):
    def test_corpora_shape_and_disjoint_unseen_template(self) -> None:
        unlab_prompts, sealed_pos, unseen = build_unlabeled_and_unseen_corpora()
        self.assertEqual(len(unlab_prompts), 40)
        self.assertEqual(len(sealed_pos), 40)
        self.assertEqual(len(unseen), 8)
        self.assertEqual(set(sealed_pos.tolist()), {0, 1})
        self.assertEqual(len(set(unlab_prompts).intersection(p for p, _ in unseen)), 0)

    def test_synthetic_ce24_additive_vs_homogeneous_t95_contrast(self) -> None:
        # Negative token x_neg with small positive dot (+0.35) under an additive-bias gate
        # calibrated at norm 1.0: silent at s=1x, explodes at s=3x BOS norm spike!
        x_neg = np.array([[0.35, 0.9367497]], dtype=np.float32)
        w_add = np.array([[10.0], [0.0]], dtype=np.float32)
        b_add = np.array([-6.0], dtype=np.float32)
        act_add_1x = float(silu_f32(x_neg @ w_add + b_add)[0, 0])
        act_add_3x = float(silu_f32((3.0 * x_neg) @ w_add + b_add)[0, 0])
        self.assertLess(abs(act_add_1x), 0.25)
        self.assertGreater(act_add_3x, 4.0)

        # Bias-free homogeneous SwiGLU gate enforcing x_neg . w_hom < 0 (Theorem T95):
        w_hom = np.array([[-10.0], [0.0]], dtype=np.float32)
        act_hom_1x = float(silu_f32(x_neg @ w_hom)[0, 0])
        act_hom_3x = float(silu_f32((3.0 * x_neg) @ w_hom)[0, 0])
        self.assertLess(abs(act_hom_3x), abs(act_hom_1x))
        self.assertLess(abs(act_hom_3x), 1e-3)

    def test_h8_open_vocab_negative_boundary_fails_closed(self) -> None:
        b = audit_h8_open_vocab_negative_boundary()
        self.assertFalse(b["verifier_accepted"])
        self.assertTrue(b["expected_code_present"])

    def test_frozen_m4_observations_bundle_integrity(self) -> None:
        self.assertTrue(DEFAULT_M4_OUT.is_file(), "observations_m4_cross_model_s2_transfer.json missing")
        doc = json.loads(DEFAULT_M4_OUT.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "nerune-m4-cross-model-s2-transfer-v1")
        self.assertEqual(len(doc["transfers"]), 4)

        # Source blind extraction contracts verified by both Python and Pure Rust
        self.assertTrue(doc["sources"]["gpt2_small"]["s2_spec_python_verified"])
        self.assertGreaterEqual(doc["sources"]["gpt2_small"]["unsealed_source_purity"], 0.75)
        self.assertTrue(doc["sources"]["qwen2.5_0.5b"]["s2_spec_python_verified"])
        self.assertEqual(doc["sources"]["qwen2.5_0.5b"]["unsealed_source_purity"], 1.0)
        for sk in ("gpt2_small", "qwen2.5_0.5b"):
            src = doc["sources"][sk]
            if src["s2_spec_rust_verified"].get("available"):
                self.assertTrue(src["s2_spec_rust_verified"]["valid"])

        # Every transfer preserves read-only base weights and exact 0.0 reversible unlink
        for tr in doc["transfers"]:
            self.assertTrue(tr["read_only_base_weights_verified"])
            self.assertEqual(tr["reversible_unlink_max_abs_diff"], 0.0)
            self.assertEqual(tr["s2_target_adaptive_results"]["invariance_I_top1_flips"], 0)

        # Clean-source Qwen2.5 -> GPT-2 Small achieves 100% unseen pair acc & exact 0.0 OOD delta PPL
        q2g = next(t for t in doc["transfers"] if t["transfer_direction"] == "qwen2.5_0.5b -> gpt2_small")
        self.assertEqual(q2g["s2_target_adaptive_results"]["unseen_6th_template_pair_acc"], 1.0)
        self.assertEqual(q2g["s2_target_adaptive_results"]["ood_prose_delta_ppl"], 0.0)

        # CE24 confirmed on all 3 RMSNorm+SwiGLU transfer runs
        rmsnorm_trs = [tr for tr in doc["transfers"] if tr["ce24_naive_s1_additive_control"]["applicable"]]
        self.assertEqual(len(rmsnorm_trs), 3)
        for tr in rmsnorm_trs:
            ce = tr["ce24_naive_s1_additive_control"]
            self.assertTrue(ce["ce24_additive_misfire_confirmed"])
            self.assertTrue(ce["radial_3x_homogeneous_t95_contraction_ok"])

        # H8 negative boundary recorded as rejected
        self.assertFalse(doc["honest_negative_boundary"]["verifier_accepted"])
        self.assertTrue(doc["honest_negative_boundary"]["expected_code_present"])


if __name__ == "__main__":
    unittest.main()
