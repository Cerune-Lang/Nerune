"""Cross-language Rust <-> Python NEIR v1 & Observation Bundle interchange tests."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from neir_io import (
    evaluate_neir_one,
    evaluate_neir_v2_vec,
    load_neir,
    parse_strict_json,
    sha256_prefixed,
    verify_bundle_from_python,
    verify_neir_dict,
    verify_neir_v2_dict,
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

    def test_neir_v2_multi_output_deep_dag_and_smooth_hybrid(self) -> None:
        def sign_v2(doc: dict) -> tuple[dict, str]:
            d = copy.deepcopy(doc)
            d["content_digest_sha256"] = ""
            raw_blank = json.dumps(d, indent=2) + "\n"
            digest = sha256_prefixed(raw_blank.encode("utf-8"))
            d["content_digest_sha256"] = digest
            raw_signed = raw_blank.replace('"content_digest_sha256": ""', f'"content_digest_sha256": "{digest}"', 1)
            return d, raw_signed

        base_meta = {
            "schema": "nerune-neir-v2",
            "domain": {"kind": "l_inf_box", "dim": 2, "radius": 1.0, "outside_status": "unknown"},
            "semantics": {
                "precision": "ieee754_binary64",
                "real_vs_float": "real_algebraic_spec_with_f64_interpreter",
                "accumulation_order": "bias_first_left_fold",
                "approx_error_bound": 0.0,
            },
            "guarantees": {
                "claimed_level": "machine_precision",
                "domain_scope": "id_box_only",
                "outside_domain_guarantee": "none_unknown",
                "formal_proof_status": "lean_algebraic_core_only",
                "open_obligations": [],
            },
            "provenance": {
                "origin_kind": "edited_neir",
                "source_digest_sha256": None,
                "parent_neir_digest_sha256": None,
                "model_digest_sha256": None,
                "tool_version": "0.1.0",
                "cerune_rev": None,
                "history": [],
            },
            "diagnostics": [],
            "content_digest_sha256": "",
        }

        # 1. Multi-output cpwl_multi_output (output_dim=2)
        mo_doc, mo_raw = sign_v2({
            **base_meta,
            "ir_kind": "cpwl_multi_output",
            "function": {"name": "f_mo", "input_dim": 2, "output_dim": 2, "param_names": ["x0", "x1"], "output_names": ["y0", "y1"]},
            "body": {
                "kind": "cpwl_multi_output",
                "global_a": [[1.0, 0.0], [0.0, -1.0]],
                "global_b": [0.5, 0.25],
                "planes": [{
                    "plane_id": "P0",
                    "normal": [1.0, 0.0],
                    "offset": 0.0,
                    "output_slopes": [2.0, -1.0],
                    "raw_unit_index": 0,
                    "raw_weight_norm": 1.0,
                }],
                "reserved_lanes": {"math_dead_indices": [], "safety_margin_delta": 0.0, "certification_method": "none"},
                "negligible_error_upper_bound": 0.0,
            },
        })
        rep_mo = verify_neir_v2_dict(mo_doc, raw_text=mo_raw)
        self.assertTrue(rep_mo["valid"], rep_mo["errors"])
        self.assertTrue(rep_mo["content_digest_verified"])
        # x = [0.5, 0.25] -> y0 = 0.5 + 0.5 + 2*0.5 = 2.0; y1 = 0.25 - 0.25 - 1*0.5 = -0.5
        self.assertEqual(evaluate_neir_v2_vec(mo_doc, [0.5, 0.25]), [2.0, -0.5])

        # 2. Residual Add + Concat cpwl_deep_dag
        dag_doc, dag_raw = sign_v2({
            **base_meta,
            "ir_kind": "cpwl_deep_dag",
            "function": {"name": "f_dag", "input_dim": 2, "output_dim": 4, "param_names": ["x0", "x1"], "output_names": ["y0", "y1", "y2", "y3"]},
            "body": {
                "kind": "cpwl_deep_dag",
                "nodes": [
                    {"id": "x", "op": {"op": "input"}, "inputs": [], "out_dim": 2},
                    {"id": "h", "op": {"op": "activation", "activation": {"kind": "relu"}}, "inputs": ["x"], "out_dim": 2},
                    {"id": "res", "op": {"op": "add"}, "inputs": ["x", "h"], "out_dim": 2},
                    {"id": "out", "op": {"op": "concat"}, "inputs": ["res", "h"], "out_dim": 4},
                ],
                "output_node": "out",
                "deep_dead_chains": [],
                "quasi_dead_units": [],
                "sharpness_gamma": None,
            },
        })
        rep_dag = verify_neir_v2_dict(dag_doc, raw_text=dag_raw)
        self.assertTrue(rep_dag["valid"], rep_dag["errors"])
        self.assertEqual(evaluate_neir_v2_vec(dag_doc, [-0.5, 0.4]), [-0.5, 0.8, 0.0, 0.4])

        # Cycle rejection
        bad_cyc = copy.deepcopy(dag_doc)
        bad_cyc["body"]["nodes"][1]["inputs"] = ["out"]
        self.assertFalse(verify_neir_v2_dict(bad_cyc)["valid"])

        # 3. smooth_hybrid with GELU + overclaim rejection
        sm_doc, sm_raw = sign_v2({
            **base_meta,
            "ir_kind": "smooth_hybrid",
            "function": {"name": "f_sm", "input_dim": 2, "output_dim": 2, "param_names": ["x0", "x1"], "output_names": ["y0", "y1"]},
            "body": {
                "kind": "smooth_hybrid",
                "nodes": [
                    {"id": "x", "op": {"op": "input"}, "inputs": [], "out_dim": 2},
                    {"id": "g", "op": {"op": "activation", "activation": {"kind": "gelu"}}, "inputs": ["x"], "out_dim": 2},
                ],
                "output_node": "g",
                "deep_dead_chains": [],
                "quasi_dead_units": [],
                "sharpness_gamma": 4.0,
            },
        })
        self.assertTrue(verify_neir_v2_dict(sm_doc, raw_text=sm_raw)["valid"])
        y_sm = evaluate_neir_v2_vec(sm_doc, [0.0, 1.0])
        self.assertEqual(y_sm[0], 0.0)
        self.assertAlmostEqual(y_sm[1], 0.8411919906, places=6)

        over_sm = copy.deepcopy(sm_doc)
        over_sm["guarantees"]["claimed_level"] = "analytic_exact"
        self.assertFalse(verify_neir_v2_dict(over_sm)["valid"])

        # 4. tensor_graph: cross-language parity with Cerune 4-route `examples/tensor_foundation.ceru` & Rust
        q = [0.5, -0.2, 0.8, -0.4, 0.7, 0.1]
        k = [0.3, 0.6, -0.1, 0.9, -0.5, 0.2]
        v = [1.0, 0.2, -0.3, 0.8]
        tg_doc, tg_raw = sign_v2({
            **base_meta,
            "ir_kind": "tensor_graph",
            "function": {
                "name": "mini_attn",
                "input_dim": 6,
                "output_dim": 4,
                "param_names": [f"q{i}" for i in range(6)],
                "output_names": [f"y{i}" for i in range(4)],
            },
            "domain": {"kind": "l_inf_box", "dim": 6, "radius": 2.0, "outside_status": "unknown"},
            "body": {
                "kind": "tensor_graph",
                "nodes": [
                    {"id": "q", "op": {"op": "input"}, "inputs": [], "shape": [2, 3]},
                    {"id": "k", "op": {"op": "constant", "values": k}, "inputs": [], "shape": [2, 3]},
                    {"id": "v", "op": {"op": "constant", "values": v}, "inputs": [], "shape": [2, 2]},
                    {"id": "eps", "op": {"op": "gaussian_noise", "seed": 42, "mean": 0.0, "std": 1.0}, "inputs": [], "shape": [2, 2]},
                    {"id": "attn", "op": {"op": "scaled_dot_product_attention"}, "inputs": ["q", "k", "v"], "shape": [2, 2]},
                ],
                "output_node": "attn",
                "memory_budget_bytes": 512,
            },
        })
        rep_tg = verify_neir_v2_dict(tg_doc, raw_text=tg_raw)
        self.assertTrue(rep_tg["valid"], rep_tg["errors"])
        y_attn = evaluate_neir_v2_vec(tg_doc, q)
        self.assertAlmostEqual(y_attn[0], 0.20963929949178747, places=12)

        # Verify Box-Muller GaussianNoise parity with Cerune & Rust
        tg_gauss = copy.deepcopy(tg_doc)
        tg_gauss["body"]["output_node"] = "eps"
        y_eps = evaluate_neir_v2_vec(tg_gauss, q)
        self.assertAlmostEqual(y_eps[0], -2.067260682888262, places=12)

        # Memory budget rejection
        over_mem = copy.deepcopy(tg_doc)
        over_mem["body"]["memory_budget_bytes"] = 64
        self.assertFalse(verify_neir_v2_dict(over_mem)["valid"])

        # 5. Full Pre-Norm Transformer Block 3-language parity with Cerune 4-route & Rust
        m_lcg, a_lcg = 2147483647, 48271
        st = (2026 % (m_lcg - 1)) + 1
        def fill_pm(cnt: int, scale: float) -> list[float]:
            nonlocal st
            res = []
            for _ in range(cnt):
                st = (st * a_lcg) % m_lcg
                u = st / m_lcg
                res.append(-scale + 2.0 * scale * u)
            return res

        w_q = fill_pm(16, 0.35)
        w_k = fill_pm(16, 0.35)
        w_v = fill_pm(16, 0.35)
        w_o = fill_pm(16, 0.35)
        w_1 = fill_pm(32, 0.35)
        w_2 = fill_pm(32, 0.35)
        x_seq = [0.5, -0.3, 0.8, 0.1, -0.4, 0.7, -0.2, 0.6, 0.2, 0.4, -0.6, -0.5]
        tf_doc, tf_raw = sign_v2({
            **base_meta,
            "ir_kind": "tensor_graph",
            "function": {
                "name": "mini_transformer_block",
                "input_dim": 12,
                "output_dim": 12,
                "param_names": [f"x{i}" for i in range(12)],
                "output_names": [f"y{i}" for i in range(12)],
            },
            "domain": {"kind": "l_inf_box", "dim": 12, "radius": 2.0, "outside_status": "unknown"},
            "body": {
                "kind": "tensor_graph",
                "nodes": [
                    {"id": "x", "op": {"op": "input"}, "inputs": [], "shape": [3, 4]},
                    {"id": "w_q", "op": {"op": "constant", "values": w_q}, "inputs": [], "shape": [4, 4]},
                    {"id": "w_k", "op": {"op": "constant", "values": w_k}, "inputs": [], "shape": [4, 4]},
                    {"id": "w_v", "op": {"op": "constant", "values": w_v}, "inputs": [], "shape": [4, 4]},
                    {"id": "w_o", "op": {"op": "constant", "values": w_o}, "inputs": [], "shape": [4, 4]},
                    {"id": "w_1", "op": {"op": "constant", "values": w_1}, "inputs": [], "shape": [4, 8]},
                    {"id": "w_2", "op": {"op": "constant", "values": w_2}, "inputs": [], "shape": [8, 4]},
                    {"id": "ln1", "op": {"op": "layer_norm", "eps": 1.0e-5}, "inputs": ["x"], "shape": [3, 4]},
                    {"id": "q", "op": {"op": "mat_mul"}, "inputs": ["ln1", "w_q"], "shape": [3, 4]},
                    {"id": "k", "op": {"op": "mat_mul"}, "inputs": ["ln1", "w_k"], "shape": [3, 4]},
                    {"id": "v", "op": {"op": "mat_mul"}, "inputs": ["ln1", "w_v"], "shape": [3, 4]},
                    {"id": "ctx", "op": {"op": "scaled_dot_product_attention"}, "inputs": ["q", "k", "v"], "shape": [3, 4]},
                    {"id": "attn_out", "op": {"op": "mat_mul"}, "inputs": ["ctx", "w_o"], "shape": [3, 4]},
                    {"id": "h1", "op": {"op": "add"}, "inputs": ["x", "attn_out"], "shape": [3, 4]},
                    {"id": "ln2", "op": {"op": "layer_norm", "eps": 1.0e-5}, "inputs": ["h1"], "shape": [3, 4]},
                    {"id": "ff1", "op": {"op": "mat_mul"}, "inputs": ["ln2", "w_1"], "shape": [3, 8]},
                    {"id": "gelu", "op": {"op": "activation", "activation": {"kind": "gelu"}}, "inputs": ["ff1"], "shape": [3, 8]},
                    {"id": "ff2", "op": {"op": "mat_mul"}, "inputs": ["gelu", "w_2"], "shape": [3, 4]},
                    {"id": "h2", "op": {"op": "add"}, "inputs": ["h1", "ff2"], "shape": [3, 4]},
                ],
                "output_node": "h2",
                "memory_budget_bytes": 4096,
            },
        })
        rep_tf = verify_neir_v2_dict(tf_doc, raw_text=tf_raw)
        self.assertTrue(rep_tf["valid"], rep_tf["errors"])
        y_tf = evaluate_neir_v2_vec(tf_doc, x_seq)
        self.assertAlmostEqual(y_tf[0], 0.31651900236525204, places=12)
        self.assertAlmostEqual(y_tf[5], 0.60244738618691929, places=12)

        # 6. Phase 6b: CausalScaledDotProductAttention exact prefix invariance in Python neir_io
        ca_doc, ca_raw = sign_v2({
            **base_meta,
            "ir_kind": "tensor_graph",
            "function": {
                "name": "causal_attn",
                "input_dim": 6,
                "output_dim": 6,
                "param_names": [f"x{i}" for i in range(6)],
                "output_names": [f"y{i}" for i in range(6)],
            },
            "domain": {"kind": "l_inf_box", "dim": 6, "radius": 5.0, "outside_status": "unknown"},
            "body": {
                "kind": "tensor_graph",
                "nodes": [
                    {"id": "x", "op": {"op": "input"}, "inputs": [], "shape": [3, 2]},
                    {"id": "ca", "op": {"op": "causal_scaled_dot_product_attention"}, "inputs": ["x", "x", "x"], "shape": [3, 2]},
                ],
                "output_node": "ca",
                "memory_budget_bytes": 256,
            },
        })
        self.assertTrue(verify_neir_v2_dict(ca_doc, raw_text=ca_raw)["valid"])
        ya = evaluate_neir_v2_vec(ca_doc, [0.5, -0.3, 0.2, 0.8, -0.4, 0.1])
        yb = evaluate_neir_v2_vec(ca_doc, [0.5, -0.3, 0.2, 0.8, 3.6, -2.9])
        self.assertEqual(ya[:4], yb[:4])

        # 7. Phase 7a: Stochastic VAE tensor_graph 3-language parity with Cerune & Rust (-1.0928304800799933)
        vae_doc, vae_raw = sign_v2({
            **base_meta,
            "ir_kind": "tensor_graph",
            "function": {"name": "vae_stoch", "input_dim": 4, "output_dim": 4, "param_names": ["x0", "x1", "x2", "x3"], "output_names": ["y0", "y1", "y2", "y3"]},
            "domain": {"kind": "l_inf_box", "dim": 4, "radius": 2.0, "outside_status": "unknown"},
            "body": {
                "kind": "tensor_graph",
                "nodes": [
                    {"id": "x", "op": {"op": "input"}, "inputs": [], "shape": [2, 2]},
                    {"id": "w_enc", "op": {"op": "constant", "values": [0.6, -0.3, 0.2, -0.4, 0.7, 0.5]}, "inputs": [], "shape": [2, 3]},
                    {"id": "b_enc", "op": {"op": "constant", "values": [0.1, -0.1, 0.05, 0.1, -0.1, 0.05]}, "inputs": [], "shape": [2, 3]},
                    {"id": "w_mu", "op": {"op": "constant", "values": [0.5, -0.2, 0.3, 0.4, -0.6, 0.2]}, "inputs": [], "shape": [3, 2]},
                    {"id": "w_lv", "op": {"op": "constant", "values": [-0.2, 0.1, 0.3, -0.4, 0.1, 0.2]}, "inputs": [], "shape": [3, 2]},
                    {"id": "b_lv", "op": {"op": "constant", "values": [-0.5, -0.3, -0.5, -0.3]}, "inputs": [], "shape": [2, 2]},
                    {"id": "w_dec", "op": {"op": "constant", "values": [0.8, -0.3, 0.4, 0.6]}, "inputs": [], "shape": [2, 2]},
                    {"id": "b_dec", "op": {"op": "constant", "values": [0.05, -0.05, 0.05, -0.05]}, "inputs": [], "shape": [2, 2]},
                    {"id": "h_mm", "op": {"op": "mat_mul"}, "inputs": ["x", "w_enc"], "shape": [2, 3]},
                    {"id": "h_pre", "op": {"op": "add"}, "inputs": ["h_mm", "b_enc"], "shape": [2, 3]},
                    {"id": "h", "op": {"op": "activation", "activation": {"kind": "relu"}}, "inputs": ["h_pre"], "shape": [2, 3]},
                    {"id": "mu", "op": {"op": "mat_mul"}, "inputs": ["h", "w_mu"], "shape": [2, 2]},
                    {"id": "lv_mm", "op": {"op": "mat_mul"}, "inputs": ["h", "w_lv"], "shape": [2, 2]},
                    {"id": "lv", "op": {"op": "add"}, "inputs": ["lv_mm", "b_lv"], "shape": [2, 2]},
                    {"id": "half_lv", "op": {"op": "scale", "factor": 0.5}, "inputs": ["lv"], "shape": [2, 2]},
                    {"id": "std", "op": {"op": "activation", "activation": {"kind": "exp"}}, "inputs": ["half_lv"], "shape": [2, 2]},
                    {"id": "eps", "op": {"op": "gaussian_noise", "seed": 42, "mean": 0.0, "std": 1.0}, "inputs": [], "shape": [2, 2]},
                    {"id": "noise", "op": {"op": "mul"}, "inputs": ["std", "eps"], "shape": [2, 2]},
                    {"id": "z", "op": {"op": "add"}, "inputs": ["mu", "noise"], "shape": [2, 2]},
                    {"id": "dec_mm", "op": {"op": "mat_mul"}, "inputs": ["z", "w_dec"], "shape": [2, 2]},
                    {"id": "x_hat", "op": {"op": "add"}, "inputs": ["dec_mm", "b_dec"], "shape": [2, 2]},
                ],
                "output_node": "x_hat",
                "memory_budget_bytes": 2048,
            },
        })
        self.assertTrue(verify_neir_v2_dict(vae_doc, raw_text=vae_raw)["valid"])
        y_vae = evaluate_neir_v2_vec(vae_doc, [0.5, -0.4, -0.2, 0.7])
        self.assertAlmostEqual(y_vae[0], -1.0928304800799933, places=12)

        # 8. Phase 7b: Composed GAN D(G(z)) tensor_graph 3-language parity (0.4956313736761323)
        gan_doc, gan_raw = sign_v2({
            **base_meta,
            "ir_kind": "tensor_graph",
            "function": {"name": "gan_d_of_g", "input_dim": 1, "output_dim": 2, "param_names": ["dummy"], "output_names": ["p0", "p1"]},
            "domain": {"kind": "l_inf_box", "dim": 1, "radius": 1.0, "outside_status": "unknown"},
            "body": {
                "kind": "tensor_graph",
                "nodes": [
                    {"id": "dummy", "op": {"op": "input"}, "inputs": [], "shape": [1, 1]},
                    {"id": "z", "op": {"op": "gaussian_noise", "seed": 42, "mean": 0.0, "std": 1.0}, "inputs": [], "shape": [2, 2]},
                    {"id": "w_g1", "op": {"op": "constant", "values": [0.6, -0.4, 0.3, -0.2, 0.7, 0.5]}, "inputs": [], "shape": [2, 3]},
                    {"id": "b_g1", "op": {"op": "constant", "values": [0.1, -0.05, 0.0, 0.1, -0.05, 0.0]}, "inputs": [], "shape": [2, 3]},
                    {"id": "w_g2", "op": {"op": "constant", "values": [0.8, -0.3, 0.4, 0.5, -0.6, 0.2]}, "inputs": [], "shape": [3, 2]},
                    {"id": "b_g2", "op": {"op": "constant", "values": [0.05, -0.05, 0.05, -0.05]}, "inputs": [], "shape": [2, 2]},
                    {"id": "w_d1", "op": {"op": "constant", "values": [0.5, -0.3, 0.4, -0.6, 0.7, 0.2]}, "inputs": [], "shape": [2, 3]},
                    {"id": "b_d1", "op": {"op": "constant", "values": [0.1, 0.0, -0.1, 0.1, 0.0, -0.1]}, "inputs": [], "shape": [2, 3]},
                    {"id": "w_d2", "op": {"op": "constant", "values": [0.9, -0.5, 0.6]}, "inputs": [], "shape": [3, 1]},
                    {"id": "b_d2", "op": {"op": "constant", "values": [-0.1, -0.1]}, "inputs": [], "shape": [2, 1]},
                    {"id": "hg_mm", "op": {"op": "mat_mul"}, "inputs": ["z", "w_g1"], "shape": [2, 3]},
                    {"id": "hg_pre", "op": {"op": "add"}, "inputs": ["hg_mm", "b_g1"], "shape": [2, 3]},
                    {"id": "hg", "op": {"op": "activation", "activation": {"kind": "relu"}}, "inputs": ["hg_pre"], "shape": [2, 3]},
                    {"id": "fx_mm", "op": {"op": "mat_mul"}, "inputs": ["hg", "w_g2"], "shape": [2, 2]},
                    {"id": "fake_x", "op": {"op": "add"}, "inputs": ["fx_mm", "b_g2"], "shape": [2, 2]},
                    {"id": "hd_mm", "op": {"op": "mat_mul"}, "inputs": ["fake_x", "w_d1"], "shape": [2, 3]},
                    {"id": "hd_pre", "op": {"op": "add"}, "inputs": ["hd_mm", "b_d1"], "shape": [2, 3]},
                    {"id": "hd", "op": {"op": "activation", "activation": {"kind": "relu"}}, "inputs": ["hd_pre"], "shape": [2, 3]},
                    {"id": "lg_mm", "op": {"op": "mat_mul"}, "inputs": ["hd", "w_d2"], "shape": [2, 1]},
                    {"id": "logits", "op": {"op": "add"}, "inputs": ["lg_mm", "b_d2"], "shape": [2, 1]},
                    {"id": "probs", "op": {"op": "activation", "activation": {"kind": "sigmoid"}}, "inputs": ["logits"], "shape": [2, 1]},
                ],
                "output_node": "probs",
                "memory_budget_bytes": 2048,
            },
        })
        self.assertTrue(verify_neir_v2_dict(gan_doc, raw_text=gan_raw)["valid"])
        y_gan = evaluate_neir_v2_vec(gan_doc, [0.0])
        self.assertAlmostEqual(y_gan[0], 0.4956313736761323, places=12)

        # 9. Phase 7c: Diffusion DDPM forward + NoiseMLP + DDIM reverse 3-language parity
        import math
        s_t = math.sqrt(0.64)
        sig_t = math.sqrt(1.0 - 0.64)
        s_prev = math.sqrt(0.81)
        sig_prev = math.sqrt(1.0 - 0.81)
        ddim_doc, ddim_raw = sign_v2({
            **base_meta,
            "ir_kind": "tensor_graph",
            "function": {"name": "ddim_reverse_step", "input_dim": 4, "output_dim": 4, "param_names": ["x0", "x1", "x2", "x3"], "output_names": ["y0", "y1", "y2", "y3"]},
            "domain": {"kind": "l_inf_box", "dim": 4, "radius": 2.0, "outside_status": "unknown"},
            "body": {
                "kind": "tensor_graph",
                "nodes": [
                    {"id": "x0", "op": {"op": "input"}, "inputs": [], "shape": [2, 2]},
                    {"id": "eps", "op": {"op": "gaussian_noise", "seed": 42, "mean": 0.0, "std": 1.0}, "inputs": [], "shape": [2, 2]},
                    {"id": "sx0", "op": {"op": "scale", "factor": s_t}, "inputs": ["x0"], "shape": [2, 2]},
                    {"id": "seps", "op": {"op": "scale", "factor": sig_t}, "inputs": ["eps"], "shape": [2, 2]},
                    {"id": "x_t", "op": {"op": "add"}, "inputs": ["sx0", "seps"], "shape": [2, 2]},
                    {"id": "w1_x", "op": {"op": "constant", "values": [0.6, -0.3, 0.4, -0.5, 0.7, 0.2]}, "inputs": [], "shape": [2, 3]},
                    {"id": "b1_eff", "op": {"op": "constant", "values": [0.25, -0.15, 0.25, 0.25, -0.15, 0.25]}, "inputs": [], "shape": [2, 3]},
                    {"id": "w2", "op": {"op": "constant", "values": [0.8, -0.4, 0.3, 0.6, -0.5, 0.2]}, "inputs": [], "shape": [3, 2]},
                    {"id": "b2", "op": {"op": "constant", "values": [0.05, -0.05, 0.05, -0.05]}, "inputs": [], "shape": [2, 2]},
                    {"id": "h_mm", "op": {"op": "mat_mul"}, "inputs": ["x_t", "w1_x"], "shape": [2, 3]},
                    {"id": "h_pre", "op": {"op": "add"}, "inputs": ["h_mm", "b1_eff"], "shape": [2, 3]},
                    {"id": "h", "op": {"op": "activation", "activation": {"kind": "relu"}}, "inputs": ["h_pre"], "shape": [2, 3]},
                    {"id": "e_mm", "op": {"op": "mat_mul"}, "inputs": ["h", "w2"], "shape": [2, 2]},
                    {"id": "eps_hat", "op": {"op": "add"}, "inputs": ["e_mm", "b2"], "shape": [2, 2]},
                    {"id": "neg_sig_eh", "op": {"op": "scale", "factor": -sig_t}, "inputs": ["eps_hat"], "shape": [2, 2]},
                    {"id": "num", "op": {"op": "add"}, "inputs": ["x_t", "neg_sig_eh"], "shape": [2, 2]},
                    {"id": "x0_hat", "op": {"op": "scale", "factor": 1.0 / s_t}, "inputs": ["num"], "shape": [2, 2]},
                    {"id": "p_x0", "op": {"op": "scale", "factor": s_prev}, "inputs": ["x0_hat"], "shape": [2, 2]},
                    {"id": "p_eps", "op": {"op": "scale", "factor": sig_prev}, "inputs": ["eps_hat"], "shape": [2, 2]},
                    {"id": "x_prev", "op": {"op": "add"}, "inputs": ["p_x0", "p_eps"], "shape": [2, 2]},
                ],
                "output_node": "x_prev",
                "memory_budget_bytes": 2048,
            },
        })
        self.assertTrue(verify_neir_v2_dict(ddim_doc, raw_text=ddim_raw)["valid"])
        y_ddim = evaluate_neir_v2_vec(ddim_doc, [0.5, -0.4, -0.2, 0.7])
        self.assertAlmostEqual(y_ddim[0], -0.95735646623187354, places=12)
        self.assertAlmostEqual(y_ddim[1], -0.54667474536540783, places=12)

        # 10. Phase 8a: Causal Transformer LM tensor_graph 3-language parity (seed=2026)
        pm_m, pm_a = 2147483647, 48271
        pm_s = (2026 % (pm_m - 1)) + 1

        def pm_fill(cnt: int, sc: float) -> list[float]:
            nonlocal pm_s
            out: list[float] = []
            for _ in range(cnt):
                pm_s = (pm_s * pm_a) % pm_m
                out.append(-sc + 2.0 * sc * (pm_s / pm_m))
            return out

        w_q = pm_fill(64, 0.25)
        w_k = pm_fill(64, 0.25)
        w_v = pm_fill(64, 0.25)
        w_o = pm_fill(64, 0.25)
        w_1 = pm_fill(128, 0.25)
        w_2 = pm_fill(128, 0.25)
        w_lm = pm_fill(64, 0.25)
        x_lm = pm_fill(32, 0.5)
        lm_doc, lm_raw = sign_v2({
            **base_meta,
            "ir_kind": "tensor_graph",
            "function": {
                "name": "causal_transformer_lm",
                "input_dim": 32,
                "output_dim": 32,
                "param_names": [f"x{i}" for i in range(32)],
                "output_names": [f"y{i}" for i in range(32)],
            },
            "domain": {"kind": "l_inf_box", "dim": 32, "radius": 2.0, "outside_status": "unknown"},
            "body": {
                "kind": "tensor_graph",
                "nodes": [
                    {"id": "x", "op": {"op": "input"}, "inputs": [], "shape": [4, 8]},
                    {"id": "w_q", "op": {"op": "constant", "values": w_q}, "inputs": [], "shape": [8, 8]},
                    {"id": "w_k", "op": {"op": "constant", "values": w_k}, "inputs": [], "shape": [8, 8]},
                    {"id": "w_v", "op": {"op": "constant", "values": w_v}, "inputs": [], "shape": [8, 8]},
                    {"id": "w_o", "op": {"op": "constant", "values": w_o}, "inputs": [], "shape": [8, 8]},
                    {"id": "w_1", "op": {"op": "constant", "values": w_1}, "inputs": [], "shape": [8, 16]},
                    {"id": "w_2", "op": {"op": "constant", "values": w_2}, "inputs": [], "shape": [16, 8]},
                    {"id": "w_lm", "op": {"op": "constant", "values": w_lm}, "inputs": [], "shape": [8, 8]},
                    {"id": "ln1", "op": {"op": "layer_norm", "eps": 1.0e-5}, "inputs": ["x"], "shape": [4, 8]},
                    {"id": "q", "op": {"op": "mat_mul"}, "inputs": ["ln1", "w_q"], "shape": [4, 8]},
                    {"id": "k", "op": {"op": "mat_mul"}, "inputs": ["ln1", "w_k"], "shape": [4, 8]},
                    {"id": "v", "op": {"op": "mat_mul"}, "inputs": ["ln1", "w_v"], "shape": [4, 8]},
                    {"id": "ctx", "op": {"op": "causal_scaled_dot_product_attention"}, "inputs": ["q", "k", "v"], "shape": [4, 8]},
                    {"id": "attn", "op": {"op": "mat_mul"}, "inputs": ["ctx", "w_o"], "shape": [4, 8]},
                    {"id": "h1", "op": {"op": "add"}, "inputs": ["x", "attn"], "shape": [4, 8]},
                    {"id": "ln2", "op": {"op": "layer_norm", "eps": 1.0e-5}, "inputs": ["h1"], "shape": [4, 8]},
                    {"id": "ff1", "op": {"op": "mat_mul"}, "inputs": ["ln2", "w_1"], "shape": [4, 16]},
                    {"id": "ff_act", "op": {"op": "activation", "activation": {"kind": "relu"}}, "inputs": ["ff1"], "shape": [4, 16]},
                    {"id": "ff2", "op": {"op": "mat_mul"}, "inputs": ["ff_act", "w_2"], "shape": [4, 8]},
                    {"id": "h2", "op": {"op": "add"}, "inputs": ["h1", "ff2"], "shape": [4, 8]},
                    {"id": "logits", "op": {"op": "mat_mul"}, "inputs": ["h2", "w_lm"], "shape": [4, 8]},
                ],
                "output_node": "logits",
                "memory_budget_bytes": 16384,
            },
        })
        self.assertTrue(verify_neir_v2_dict(lm_doc, raw_text=lm_raw)["valid"])
        y_lm = evaluate_neir_v2_vec(lm_doc, x_lm)
        self.assertAlmostEqual(y_lm[0], 0.079666095604637291, places=12)
        self.assertAlmostEqual(y_lm[24], 0.23446323622833579, places=12)

        # 11. Phase 8b: 2-Layer Causal Transformer LM tensor_graph 3-language parity
        pm_s = (2026 % (pm_m - 1)) + 1
        ml_nodes = [{"id": "x", "op": {"op": "input"}, "inputs": [], "shape": [4, 8]}]
        cur_node = "x"
        for li in range(2):
            p = f"l{li}"
            ml_nodes.extend([
                {"id": f"{p}_wq", "op": {"op": "constant", "values": pm_fill(64, 0.22)}, "inputs": [], "shape": [8, 8]},
                {"id": f"{p}_wk", "op": {"op": "constant", "values": pm_fill(64, 0.22)}, "inputs": [], "shape": [8, 8]},
                {"id": f"{p}_wv", "op": {"op": "constant", "values": pm_fill(64, 0.22)}, "inputs": [], "shape": [8, 8]},
                {"id": f"{p}_wo", "op": {"op": "constant", "values": pm_fill(64, 0.22)}, "inputs": [], "shape": [8, 8]},
                {"id": f"{p}_w1", "op": {"op": "constant", "values": pm_fill(128, 0.22)}, "inputs": [], "shape": [8, 16]},
                {"id": f"{p}_w2", "op": {"op": "constant", "values": pm_fill(128, 0.22)}, "inputs": [], "shape": [16, 8]},
                {"id": f"{p}_ln1", "op": {"op": "layer_norm", "eps": 1.0e-5}, "inputs": [cur_node], "shape": [4, 8]},
                {"id": f"{p}_q", "op": {"op": "mat_mul"}, "inputs": [f"{p}_ln1", f"{p}_wq"], "shape": [4, 8]},
                {"id": f"{p}_k", "op": {"op": "mat_mul"}, "inputs": [f"{p}_ln1", f"{p}_wk"], "shape": [4, 8]},
                {"id": f"{p}_v", "op": {"op": "mat_mul"}, "inputs": [f"{p}_ln1", f"{p}_wv"], "shape": [4, 8]},
                {"id": f"{p}_ctx", "op": {"op": "causal_scaled_dot_product_attention"}, "inputs": [f"{p}_q", f"{p}_k", f"{p}_v"], "shape": [4, 8]},
                {"id": f"{p}_attn", "op": {"op": "mat_mul"}, "inputs": [f"{p}_ctx", f"{p}_wo"], "shape": [4, 8]},
                {"id": f"{p}_h1", "op": {"op": "add"}, "inputs": [cur_node, f"{p}_attn"], "shape": [4, 8]},
                {"id": f"{p}_ln2", "op": {"op": "layer_norm", "eps": 1.0e-5}, "inputs": [f"{p}_h1"], "shape": [4, 8]},
                {"id": f"{p}_ff1", "op": {"op": "mat_mul"}, "inputs": [f"{p}_ln2", f"{p}_w1"], "shape": [4, 16]},
                {"id": f"{p}_act", "op": {"op": "activation", "activation": {"kind": "relu"}}, "inputs": [f"{p}_ff1"], "shape": [4, 16]},
                {"id": f"{p}_ff2", "op": {"op": "mat_mul"}, "inputs": [f"{p}_act", f"{p}_w2"], "shape": [4, 8]},
                {"id": f"{p}_h2", "op": {"op": "add"}, "inputs": [f"{p}_h1", f"{p}_ff2"], "shape": [4, 8]},
            ])
            cur_node = f"{p}_h2"
        ml_nodes.append({"id": "w_lm", "op": {"op": "constant", "values": pm_fill(64, 0.22)}, "inputs": [], "shape": [8, 8]})
        ml_nodes.append({"id": "logits", "op": {"op": "mat_mul"}, "inputs": [cur_node, "w_lm"], "shape": [4, 8]})
        x_ml = pm_fill(32, 0.5)
        ml_doc, ml_raw = sign_v2({
            **base_meta,
            "ir_kind": "tensor_graph",
            "function": {
                "name": "multilayer_causal_lm",
                "input_dim": 32,
                "output_dim": 32,
                "param_names": [f"x{i}" for i in range(32)],
                "output_names": [f"y{i}" for i in range(32)],
            },
            "domain": {"kind": "l_inf_box", "dim": 32, "radius": 2.0, "outside_status": "unknown"},
            "body": {"kind": "tensor_graph", "nodes": ml_nodes, "output_node": "logits", "memory_budget_bytes": 32768},
        })
        self.assertTrue(verify_neir_v2_dict(ml_doc, raw_text=ml_raw)["valid"])
        y_ml = evaluate_neir_v2_vec(ml_doc, x_ml)
        self.assertAlmostEqual(y_ml[0], 0.033083930802865605, places=12)
        self.assertAlmostEqual(y_ml[24], 0.088262600146987044, places=12)


if __name__ == "__main__":
    unittest.main()
