"""Unit tests for Milestone 5: Paletta 6-Route Ledger & Luve-Compatible Evidence Bundle."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from build_luve_evidence_bundle import (  # noqa: E402
    DEFAULT_OUT,
    verify_paletta_case_dir,
)


class TestPalettaLuveEvidence(unittest.TestCase):
    def test_both_paletta_6route_cases_cryptographically_consistent(self) -> None:
        c1 = verify_paletta_case_dir(REPO_ROOT / "examples" / "paletta", "nerune-diff-verify")
        self.assertTrue(c1["valid"], f"nerune-diff-verify errors: {c1['errors']}")
        self.assertEqual(len(c1["routes_verified"]), 6)
        self.assertTrue(c1["agreement"])
        self.assertTrue(c1["passed"])

        c2 = verify_paletta_case_dir(
            REPO_ROOT / "examples" / "paletta" / "simplify_ce", "nerune-simplify-ce"
        )
        self.assertTrue(c2["valid"], f"nerune-simplify-ce errors: {c2['errors']}")
        self.assertEqual(len(c2["routes_verified"]), 6)
        self.assertTrue(c2["agreement"])
        self.assertTrue(c2["passed"])

    def test_frozen_evidence_summary_matches_live_files(self) -> None:
        self.assertTrue(DEFAULT_OUT.is_file(), "examples/paletta/evidence_summary.json missing")
        doc = json.loads(DEFAULT_OUT.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "nerune-paletta-luve-evidence-v1")
        self.assertTrue(doc["all_verified"])
        self.assertEqual(len(doc["paletta_6route_cases"]), 2)
        self.assertGreaterEqual(doc["lean4_formal_audit"]["declarations_audited"], 139)
        self.assertGreaterEqual(doc["lean4_formal_audit"]["taxonomy_counterexamples"], 27)
        self.assertGreaterEqual(len(doc["luve_readonly_pages"]), 3)
        for c in doc["paletta_6route_cases"]:
            live = verify_paletta_case_dir(REPO_ROOT / c["directory"], c["case"])
            self.assertEqual(c["source_sha256"], live["source_sha256"])
            self.assertEqual(c["plan_sha256"], live["plan_sha256"])
            self.assertEqual(c["record_sha256"], live["record_sha256"])


if __name__ == "__main__":
    unittest.main()
