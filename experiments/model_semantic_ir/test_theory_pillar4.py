"""Unit tests for Pillar 4a Natural vs Added circuit differential observations."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from theory_pillar4_differential_audit import DEFAULT_OUT_PATH  # noqa: E402


class TestTheoryPillar4Differential(unittest.TestCase):
    def test_recorded_differential_signatures(self) -> None:
        if not DEFAULT_OUT_PATH.exists():
            self.skipTest("observations_theory_pillar4.json not yet generated")
        data = json.loads(DEFAULT_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-theory-pillar4-differential-v1")

        # GPT-2 Small: distributed natural circuit vs strictly L11-localized added circuit
        g = data["models"]["gpt2_small"]
        gn, ga = g["natural_circuit"], g["added_circuit"]
        self.assertTrue(gn["clean_metrics"]["target_hit"])
        self.assertTrue(ga["clean_metrics"]["target_hit"])
        # Logit-lens emergence: natural emerges early (L8), added only at L11
        self.assertLess(gn["probe1_logit_lens"]["first_top5_layer"], 11)
        self.assertEqual(ga["probe1_logit_lens"]["first_top5_layer"], 11)
        # FFN knockout: natural survives L11 knockout; added survives EVERY layer L0..L10 and fails ONLY at L11
        self.assertTrue(gn["probe2_causal_patching_and_ffn_knockout"]["last_layer_ffn_knockout_survives_top1"])
        self.assertFalse(ga["probe2_causal_patching_and_ffn_knockout"]["last_layer_ffn_knockout_survives_top1"])
        for row in ga["probe2_causal_patching_and_ffn_knockout"]["knockout_layers"][:-1]:
            self.assertTrue(row["survives_top1"], msg=f"Added GPT-2 circuit failed knockout at L{row['layer']}")
        # Rank-1 unembedding interchange: added hits Top-1 with ~1.0 restore; natural fails Top-1 restore
        self.assertTrue(ga["probe3_rank1_unembed_subspace_interchange"]["rank1_restore_hits_top1"])
        self.assertFalse(gn["probe3_rank1_unembed_subspace_interchange"]["rank1_restore_hits_top1"])
        self.assertAlmostEqual(ga["probe3_rank1_unembed_subspace_interchange"]["rank1_restore_frac"], 1.0, delta=0.05)

        # Qwen2.5-0.5B: natural circuit fails knockout at multiple late layers; added survives all L0..L22 and fails ONLY L23
        q = data["models"]["qwen25_0_5b"]
        qn, qa = q["natural_circuit"], q["added_circuit"]
        self.assertTrue(qn["clean_metrics"]["target_hit"])
        self.assertTrue(qa["clean_metrics"]["target_hit"])
        nat_failed_mid = sum(
            1 for r in qn["probe2_causal_patching_and_ffn_knockout"]["knockout_layers"][:-1] if not r["survives_top1"]
        )
        add_failed_mid = sum(
            1 for r in qa["probe2_causal_patching_and_ffn_knockout"]["knockout_layers"][:-1] if not r["survives_top1"]
        )
        self.assertGreaterEqual(nat_failed_mid, 2)
        self.assertEqual(add_failed_mid, 0)
        self.assertFalse(qa["probe2_causal_patching_and_ffn_knockout"]["last_layer_ffn_knockout_survives_top1"])
        self.assertAlmostEqual(qa["probe3_rank1_unembed_subspace_interchange"]["rank1_restore_frac"], 1.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
