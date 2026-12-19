"""Validates the unified 5-family counterexample taxonomy (`counterexample_taxonomy.json`)
against the frozen Lean 4 audit bundle (`observations_formal_v0.json`) and `AuditAxioms.lean`.
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
FORMAL_DIR = REPO_ROOT / "experiments" / "formal_verification"


class TestCounterexampleTaxonomy(unittest.TestCase):
    def test_every_lean_counterexample_classified_uniquely(self) -> None:
        tax = json.loads((FORMAL_DIR / "counterexample_taxonomy.json").read_text(encoding="utf-8"))
        obs = json.loads((FORMAL_DIR / "observations_formal_v0.json").read_text(encoding="utf-8"))
        self.assertEqual(tax["schema"], "nerune-counterexample-taxonomy-v1")
        self.assertEqual(len(tax["families"]), 5)

        lean_ce_ids = {ce["id"] for ce in obs["lean_counterexamples"]}
        self.assertGreaterEqual(len(lean_ce_ids), 26)

        assigned: list[str] = []
        for fam in tax["families"]:
            self.assertGreater(len(fam["counterexamples"]), 0)
            self.assertGreater(len(fam["mitigation_theorems"]), 0)
            assigned.extend(fam["counterexamples"])

        # Every CE1..CE26 appears in exactly one primary family
        self.assertEqual(len(assigned), len(set(assigned)), "Duplicate CE assignment across families")
        self.assertEqual(set(assigned), lean_ce_ids)

        # Every predicted M2 counterexample (CE23-CE26) is audited in Lean 4 with clean axioms
        axioms_map = obs["lean_verification_run"]["axioms_by_declaration"]
        for pred in tax["predicted_counterexamples_m2"]:
            decl = pred["lean_declaration"]
            self.assertIn(decl, axioms_map, f"Missing audited Lean declaration: {decl}")
            self.assertNotIn("sorryAx", axioms_map[decl])


if __name__ == "__main__":
    unittest.main()
