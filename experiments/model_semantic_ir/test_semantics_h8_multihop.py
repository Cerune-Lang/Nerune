"""Unit tests for H8 Multi-Hop Reasoning Composition pure helpers and recorded
empirical invariants on read-only pretrained GPT-2 Small and Qwen2.5-0.5B.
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

from semantics_h8_multihop_composition import (  # noqa: E402
    DEFAULT_OUT_PATH as H8_OUT_PATH,
    _centered_nearest_retrieval_acc,
    _find_last_subseq_pos,
)


class TestH8PureHelpers(unittest.TestCase):
    def test_find_last_subseq_pos(self) -> None:
        self.assertEqual(_find_last_subseq_pos([1, 2, 3, 2, 3, 4], [2, 3]), 4)
        self.assertEqual(_find_last_subseq_pos([10, 20, 30], [10]), 0)
        with self.assertRaises(ValueError):
            _find_last_subseq_pos([1, 2, 3], [4, 5])

    def test_centered_nearest_retrieval_acc(self) -> None:
        rng = np.random.default_rng(42)
        a = rng.normal(size=(8, 16))
        b = a + 5.0 + rng.normal(scale=0.05, size=(8, 16))
        acc, cos = _centered_nearest_retrieval_acc(a, b)
        self.assertAlmostEqual(acc, 1.0)
        self.assertGreater(cos, 0.95)


class TestRecordedH8MultihopInvariants(unittest.TestCase):
    def test_recorded_h8_observations(self) -> None:
        if not H8_OUT_PATH.exists():
            self.skipTest("observations_semantics_h8_multihop.json not yet generated")
        data = json.loads(H8_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-semantics-h8-multihop-v1")

        for mk in ("gpt2_small", "qwen25_0_5b"):
            m = data["models"][mk]
            # Exact multi-position KV-cache parity (< 1e-4)
            self.assertLess(m["suffix_parity_city_max_diff"], 1e-4)
            self.assertLess(m["suffix_parity_end_max_diff"], 1e-4)

            p1 = m["part1_parametric_2hop"]
            self.assertAlmostEqual(p1["lang_base_acc"]["all_pairs_acc"], 1.0)

            # 1A: Centered nearest-country retrieval peaks at 10/10 (1.0)
            best_align = max(p1["lang_latent_bridge_alignment_by_layer"], key=lambda x: x["mean_centered_cos"])
            self.assertAlmostEqual(best_align["nearest_country_top1"], 1.0)

            # 1B: Neutral-Country -> 2-hop city bridge patching reaches 1.0 pair IIA across ALL 90 pairs
            self.assertAlmostEqual(p1["lang_best_bridge_all90_pairs"]["iia_pair"], 1.0)
            # Non-morphological Currency 2-hop also transfers cleanly (> 0.85 pair IIA)
            self.assertGreater(p1["curr_best_bridge_metrics"]["iia_pair"], 0.85)

            # Two-stage causal handoff: early layer t_city=1.0 / t_END=0.0 flips to final layer t_city=0.0 / t_END=1.0
            scan = p1["lang_causal_layer_scan"]
            self.assertAlmostEqual(scan[0]["neutral_country_to_2hop_city"]["iia_pair"], 1.0)
            self.assertAlmostEqual(scan[0]["2hop_end_to_2hop_end"]["iia_pair"], 0.0)
            self.assertAlmostEqual(scan[-1]["neutral_country_to_2hop_city"]["iia_pair"], 0.0)
            self.assertAlmostEqual(scan[-1]["2hop_end_to_2hop_end"]["iia_pair"], 1.0)

            # 1C Counterexample: Open-vocabulary unseen 4 countries achieve 1.0 full bridge,
            # yet 0.0 under the rank-5 linear span of 6 disjoint training countries!
            self.assertAlmostEqual(p1["unseen4_countries_full_bridge"]["iia_pair"], 1.0)
            r5_row = p1["unseen4_countries_subspace_sweep"][-1]
            self.assertAlmostEqual(r5_row["country_bridge_svd"]["iia_pair"], 0.0)

        # Model-specific highlights:
        # Qwen2.5 achieves exact 1.0 full-vocab Top-1 across all 90 language swaps and 1.0 pair on currency
        q_p1 = data["models"]["qwen25_0_5b"]["part1_parametric_2hop"]
        self.assertAlmostEqual(q_p1["lang_best_bridge_all90_pairs"]["iia_top1"], 1.0)
        self.assertAlmostEqual(q_p1["curr_best_bridge_metrics"]["iia_pair"], 1.0)
        self.assertAlmostEqual(q_p1["unseen4_countries_full_bridge"]["iia_top1"], 1.0)

        # Part 2 In-Context depth boundary: GPT-2 latent 2-hop Top-1 collapses (< 0.15);
        # Qwen2.5 solves Hop-1 100% (both alone and inside CoT) and hits 68.75% on latent & CoT 2-hop
        g_p2 = data["models"]["gpt2_small"]["part2_in_context_depth_boundary"]
        q_p2 = data["models"]["qwen25_0_5b"]["part2_in_context_depth_boundary"]
        self.assertLess(g_p2["latent_2hop"]["top1_acc"], 0.15)
        self.assertAlmostEqual(q_p2["hop1_alone"]["top1_acc"], 1.0)
        self.assertAlmostEqual(q_p2["cot_step1_x_to_m"]["top1_acc"], 1.0)
        self.assertGreater(q_p2["latent_2hop"]["top1_acc"], 0.65)
        self.assertGreater(q_p2["cot_end_to_end_exact"]["exact_acc"], 0.65)


if __name__ == "__main__":
    unittest.main()
