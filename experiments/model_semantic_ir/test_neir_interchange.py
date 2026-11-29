"""Cross-language Rust <-> Python NEIR v1 & Observation Bundle interchange tests."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from neir_io import (
    evaluate_neir_one,
    load_neir,
    parse_strict_json,
    sha256_prefixed,
    verify_bundle_from_python,
    verify_neir_dict,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ARCHIVE_BUNDLE = (
    REPO_ROOT
    / "experiments"
    / "bidirectional_compiler"
    / "observations_neir_v1"
    / "S1_roundtrip_direct_patch"
)


def _eval_model_v1(model: dict, x: list[float]) -> float:
    cur = [float(v) for v in x]
    for layer in model["layers"]:
        in_d = layer["in_dim"]
        out_d = layer["out_dim"]
        w = layer["weight"]
        b = layer["bias"]
        act = layer["activation"]
        nxt = []
        for r in range(out_d):
            acc = float(b[r])
            base = r * in_d
            for c in range(in_d):
                acc += float(w[base + c]) * cur[c]
            if act == "relu":
                acc = acc if acc > 0.0 else 0.0
            nxt.append(acc)
        cur = nxt
    return cur[0]


class TestNeirCrossLanguageInterchange(unittest.TestCase):
    def test_verify_rust_generated_bundle_sha256_and_semantics(self) -> None:
        self.assertTrue(
            ARCHIVE_BUNDLE.exists(),
            f"Archived NEIR observation bundle missing at {ARCHIVE_BUNDLE}",
        )
        res = verify_bundle_from_python(ARCHIVE_BUNDLE)
        self.assertEqual(res["verified_files"], 15)
        self.assertTrue(res["neir_valid"])
        self.assertTrue(res["certificate_bindings_ok"])

        neir = res["extracted_neir"]
        model = res["model"]
        max_diff = 0.0
        for iy in range(11):
            y = -1.0 + 0.2 * iy
            for ix in range(11):
                x = -1.0 + 0.2 * ix
                v_neir = evaluate_neir_one(neir, [x, y])
                v_model = _eval_model_v1(model, [x, y])
                max_diff = max(max_diff, abs(v_neir - v_model))
        self.assertLessEqual(max_diff, 1.0e-12)

    def test_reject_nan_negative_zero_bad_version_and_tampered_claims(self) -> None:
        with self.assertRaises(ValueError):
            parse_strict_json('{"x": NaN}')
        with self.assertRaises(ValueError):
            parse_strict_json('{"x": Infinity}')

        neir, _ = load_neir(ARCHIVE_BUNDLE / "extracted.neir")

        # Unsupported version
        bad_ver = copy.deepcopy(neir)
        bad_ver["schema"] = "nerune-neir-v99"
        self.assertFalse(verify_neir_dict(bad_ver)["valid"])

        # Unsupported ir_kind
        bad_kind = copy.deepcopy(neir)
        bad_kind["ir_kind"] = "tensor_graph"
        self.assertFalse(verify_neir_dict(bad_kind)["valid"])

        # Non-canonical -0.0
        neg_zero = copy.deepcopy(neir)
        neg_zero["body"]["global_b"] = -0.0
        self.assertFalse(verify_neir_dict(neg_zero)["valid"])

        # Overclaimed analytic_exact with non-zero negligible bound
        bad_claim = copy.deepcopy(neir)
        bad_claim["body"]["negligible_error_upper_bound"] = 1.0e-3
        bad_claim["guarantees"]["claimed_level"] = "analytic_exact"
        rep = verify_neir_dict(bad_claim)
        self.assertFalse(rep["valid"])
        self.assertEqual(rep["effective_guarantee_level"], "within_tolerance")

        # Tampered raw text breaks SHA-256 digest verification
        raw = (ARCHIVE_BUNDLE / "extracted.neir").read_text(encoding="utf-8")
        tampered = raw.replace("0.25", "0.99", 1)
        rep_t = verify_neir_dict(json.loads(tampered), raw_text=tampered)
        self.assertFalse(rep_t["valid"])
        self.assertFalse(rep_t["content_digest_verified"])

        # Minified / non-canonical JSON MUST NOT silently skip SHA-256 verification
        minified = json.dumps(json.loads(tampered), separators=(",", ":"))
        rep_min = verify_neir_dict(json.loads(minified), raw_text=minified)
        self.assertFalse(rep_min["valid"])
        self.assertFalse(rep_min["content_digest_verified"])

        # Non-unit bundle normal and unknown enum values MUST be rejected
        bad_bundle = copy.deepcopy(neir)
        if bad_bundle["body"]["bundles"]:
            bad_bundle["body"]["bundles"][0]["normal"] = [2.0, 0.0]
            self.assertFalse(verify_neir_dict(bad_bundle)["valid"])

        bad_enum = copy.deepcopy(neir)
        bad_enum["semantics"]["real_vs_float"] = "invented_mode"
        self.assertFalse(verify_neir_dict(bad_enum)["valid"])

    def test_sha256_matches_nist_and_rust(self) -> None:
        self.assertEqual(
            sha256_prefixed(b"abc"),
            "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )


if __name__ == "__main__":
    unittest.main()
