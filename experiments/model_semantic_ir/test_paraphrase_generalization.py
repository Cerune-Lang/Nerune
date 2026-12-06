"""Unit tests for the leak-free paraphrase generalization vs Hard-Negative benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from paraphrase_generalization_audit import (  # noqa: E402
    DEFAULT_BENCH_PATH,
    compute_roc_auc,
    fit_ridge_discriminant,
)


class TestParaphraseGeneralization(unittest.TestCase):
    def test_benchmark_has_zero_leakage_between_calibration_and_heldout(self) -> None:
        bench = json.loads(DEFAULT_BENCH_PATH.read_text(encoding="utf-8"))
        for key in ("gpt2_small", "nerune_89m"):
            cfg = bench[key]
            train_set = set(cfg["calibration_negatives"]) | set(cfg.get("calibration_same_entity_contrasts", []))
            heldout_set = (
                set(cfg["heldout_hard_negatives_same_entity"])
                | set(cfg["heldout_hard_negatives_diff_entity"])
                | set(cfg["heldout_invariance_prompts"])
                | set(cfg["heldout_prose_passages"])
            )
            for sk in cfg["skills"]:
                train_set |= set(sk["support_triggers"])
                heldout_set |= set(sk["unseen_paraphrases_in_format"])
                heldout_set |= set(sk["unseen_paraphrases_format_shift"])
            self.assertEqual(
                train_set.intersection(heldout_set),
                set(),
                f"Leakage detected in `{key}` benchmark split",
            )

    def test_ridge_discriminant_and_roc_auc_sanity(self) -> None:
        rng = np.random.default_rng(42)
        pos = rng.normal(loc=1.5, scale=0.3, size=(5, 16))
        neg = rng.normal(loc=-1.5, scale=0.3, size=(20, 16))
        w, b = fit_ridge_discriminant(pos, neg, l2_lambda=1.0)
        s_pos = (pos @ w + b).tolist()
        s_neg = (neg @ w + b).tolist()
        self.assertEqual(compute_roc_auc(s_pos, s_neg), 1.0)
        self.assertGreater(min(s_pos), max(s_neg))


if __name__ == "__main__":
    unittest.main()
