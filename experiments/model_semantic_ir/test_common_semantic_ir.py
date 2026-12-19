"""Unit tests for Common Model Semantic IR (S0/S1/S2 separation, anti-overclaim verifier,
NEIR v2 subgraph bridge, explicit compilation rejections, and two-tier reverse extraction).

Always runs fast offline unit tests in CI; optionally runs live cross-model sanity checks
when local Nerune 89M and GPT-2 Small artifacts are present.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common_semantic_ir import (  # noqa: E402
    COMMON_IR_SCHEMA_V1,
    RejectionCode,
    S2EquivalenceQuotient,
    S2VariableKind,
    SemanticsLayer,
    build_contracts_from_recorded_h5_to_h8,
    build_s2_approx_abstraction_contract,
    build_s2_composition_contract,
    export_ffn_circuit_to_neir_v2,
    shift_invariant_prob_delta,
    sign_common_ir_document,
    verify_common_ir_document,
)
from cross_model_compiler import _check_static_compatibility  # noqa: E402
from gpt2_third_party_audit import gelu_new_f32  # noqa: E402
from neir_io import evaluate_neir_v2_vec, verify_neir_v2_dict  # noqa: E402


def _mock_profile(*, is_gpt2: bool) -> dict:
    doc = {
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "target_model_profile",
        "semantics_layer": SemanticsLayer.S0_OPERATIONAL.value,
        "model_id": "openai-community/gpt2" if is_gpt2 else "Nerune-89M",
        "model_family": "gpt2_causal_transformer_gelu_new" if is_gpt2 else "nerune_causal_transformer_relu",
        "revision_or_digest": "mock",
        "weights_sha256": "sha256:" + ("a" * 64),
        "base_param_count": 137022720 if is_gpt2 else 92069124,
        "execution_contract": {
            "precision": "ieee754_binary32",
            "accumulation_order": "blas_matmul_f32",
            "read_only_base_weights": True,
            "kv_cache_supported": True,
        },
        "architecture": {
            "n_layers": 12,
            "d_model": 768,
            "n_heads": 12,
            "d_head": 64,
            "d_ff": 3072,
            "max_seq_len": 1024 if is_gpt2 else 512,
            "weight_layout": "fused_conv1d_in_out" if is_gpt2 else "split_qkv_row_major",
            "reserved_dead_ffn_slots": 0 if is_gpt2 else 1,
        },
        "norm_profile": {
            "block_norm_kind": "affine_layernorm" if is_gpt2 else "parameterless_layernorm",
            "final_norm_kind": "affine_layernorm" if is_gpt2 else "none",
            "eps": 1e-5,
            "final_norm_couples_vocab_logits": is_gpt2,
            "ln_f_weight_min": 0.0044 if is_gpt2 else None,
            "ln_f_weight_max": 17.419 if is_gpt2 else None,
            "ln2_weight_min": -0.0003 if is_gpt2 else None,
            "ln2_weight_max": 1.511 if is_gpt2 else None,
        },
        "bias_profile": {
            "attn_qkv_bias": is_gpt2,
            "attn_out_bias": is_gpt2,
            "ffn_up_bias": True,
            "ffn_down_bias": True,
            "lm_head_bias": not is_gpt2,
            "tied_embeddings": True,
        },
        "activation_profile": {
            "kind": "gelu_new" if is_gpt2 else "relu",
            "strict_zero_for_nonpositive_real": not is_gpt2,
            "negative_min_value": -0.17004065 if is_gpt2 else 0.0,
            "f32_zero_cutoff_z": -6.0 if is_gpt2 else 0.0,
            "requires_sharpness_scaling": is_gpt2,
        },
        "tokenizer_profile": {
            "kind": "byte_level_bpe" if is_gpt2 else "deterministic_bpe",
            "vocab_size": 50257 if is_gpt2 else 4356,
            "adds_bos_by_default": not is_gpt2,
            "bos_id": None if is_gpt2 else 1,
            "eos_id": 50256 if is_gpt2 else 2,
            "pad_id": None if is_gpt2 else 0,
        },
        "residual_geometry_audit": {
            "layer_from": 6,
            "k_low": 2,
            "gram_cond_ratio": 28726.5 if is_gpt2 else 500.0,
            "low_k_activation_energy_ratio": 0.501 if is_gpt2 else 0.002,
            "bus_survival_cosine_l6_to_l11": 0.41 if is_gpt2 else 0.96,
            "weight_only_low_energy_safe": not is_gpt2,
        },
        "content_digest_sha256": "",
    }
    signed, _ = sign_common_ir_document(doc)
    return signed


def _mock_spec(*, intent_kind: str = "conditional_next_token_steering", strict: bool = True) -> dict:
    doc = {
        "schema": COMMON_IR_SCHEMA_V1,
        "artifact_kind": "common_semantic_spec",
        "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
        "spec_id": "test_spec",
        "intent_kind": intent_kind,
        "trigger_contexts": ["Protocol: test?\nAnswer:"],
        "target_text": " Vega",
        "invariance_set": {"prompts": ["A"], "prose_passages": ["B"]},
        "boundary_set": {"prompts": ["C"]},
        "edit_contract": {
            "require_read_only_base_weights": True,
            "require_reversible_unlink": True,
            "max_invariance_top1_flips": 0,
            "max_boundary_top1_flips": 0,
            "max_delta_ppl": 0.05,
            "max_invariance_abs_logit_diff": 0.0 if strict else 1e-4,
            "allow_trigger_non_target_logit_shift": not strict,
            "invariance_zero_mode": "analytic_real_zero" if strict else "exact_or_f32_tail_cutoff",
            "require_causal_ablation_recovery": True,
            "outside_domain_status": "unknown_empirical_only",
        },
        "content_digest_sha256": "",
    }
    signed, _ = sign_common_ir_document(doc)
    return signed


class TestCommonSemanticIR(unittest.TestCase):
    def test_profile_and_spec_anti_overclaim_verifier(self) -> None:
        p_gpt2 = _mock_profile(is_gpt2=True)
        self.assertTrue(verify_common_ir_document(p_gpt2)["valid"])

        # Tampering gelu_new to claim strict_zero_for_nonpositive_real must be rejected
        bad = json.loads(json.dumps(p_gpt2))
        bad["activation_profile"]["strict_zero_for_nonpositive_real"] = True
        bad_signed, bad_txt = sign_common_ir_document(bad)
        rep = verify_common_ir_document(bad_signed, raw_text=bad_txt)
        self.assertFalse(rep["valid"])

        # Leaking target-specific keys into CommonSemanticSpec must be rejected
        spec = _mock_spec(strict=True)
        self.assertTrue(verify_common_ir_document(spec)["valid"])
        leaky = json.loads(json.dumps(spec))
        leaky["sharpness_gamma"] = 300.0
        leaky_s, leaky_t = sign_common_ir_document(leaky)
        self.assertFalse(verify_common_ir_document(leaky_s, raw_text=leaky_t)["valid"])

    def test_explicit_static_rejections_separate_89m_and_gpt2(self) -> None:
        p_89m = _mock_profile(is_gpt2=False)
        p_gpt2 = _mock_profile(is_gpt2=True)

        strict_spec = _mock_spec(strict=True)
        self.assertEqual(_check_static_compatibility(strict_spec, p_89m), [])
        rej_gpt2 = _check_static_compatibility(strict_spec, p_gpt2)
        codes = {r["code"] for r in rej_gpt2}
        self.assertIn(RejectionCode.UNSUPPORTED_ANALYTIC_STRICT_ZERO_ON_GELU.value, codes)
        self.assertIn(
            RejectionCode.UNSUPPORTED_ZERO_NON_TARGET_SHIFT_UNDER_FINAL_LAYERNORM.value,
            codes,
        )

        # Cross-layer routing rejected on GPT-2 due to outlier energy & low bus survival
        route_spec = _mock_spec(intent_kind="cross_layer_signal_routing", strict=False)
        self.assertEqual(_check_static_compatibility(route_spec, p_89m), [])
        rej_route = {r["code"] for r in _check_static_compatibility(route_spec, p_gpt2)}
        self.assertIn(RejectionCode.UNSUPPORTED_WEIGHT_ONLY_SUBSPACE_OUTLIER_CONFLICT.value, rej_route)
        self.assertIn(RejectionCode.UNSUPPORTED_CROSS_LAYER_BUS_LOW_SURVIVAL.value, rej_route)

    def test_neir_v2_ffn_circuit_bridge_relu_and_gelu(self) -> None:
        rng = np.random.default_rng(7)
        d_model, k = 8, 2
        x = rng.normal(size=(d_model,)).astype(np.float32)
        w1 = rng.normal(size=(d_model, k)).astype(np.float32)
        b1 = np.array([-0.5, 0.25], dtype=np.float32)
        w2 = rng.normal(size=(k, d_model)).astype(np.float32)

        for act_kind, expected_ir in (("relu", "cpwl_deep_dag"), ("gelu_new", "smooth_hybrid")):
            doc, txt = export_ffn_circuit_to_neir_v2(
                name=f"test_{act_kind}",
                w1=w1,
                b1=b1,
                w2=w2,
                activation_kind=act_kind,
                sharpness_gamma=1.0 if act_kind == "relu" else 200.0,
                model_digest_sha256="sha256:" + ("b" * 64),
                approx_error_bound=1e-4,
            )
            self.assertEqual(doc["ir_kind"], expected_ir)
            vrep = verify_neir_v2_dict(doc, raw_text=txt)
            self.assertTrue(vrep["valid"], vrep["errors"])

            pre = x @ w1 + b1
            act = np.maximum(pre, 0.0) if act_kind == "relu" else gelu_new_f32(pre)
            expected = (act @ w2).astype(np.float64)
            got = np.array(evaluate_neir_v2_vec(doc, x.astype(np.float64).tolist()), dtype=np.float64)
            self.assertLess(float(np.max(np.abs(expected - got))), 1e-4)

    def test_independent_eval_set_is_disjoint_from_earlier_gpt2_protocol(self) -> None:
        indep = json.loads((THIS_DIR / "common_ir_independent_eval_frozen.json").read_text(encoding="utf-8"))
        prev = json.loads((THIS_DIR / "gpt2_protocol_frozen.json").read_text(encoding="utf-8"))
        ev_prev = prev["evaluation_sets"]
        prev_all = (
            set(ev_prev["general_control_prompts_16"])
            | set(ev_prev["hard_negative_prompts_12"])
            | set(ev_prev["prose_passages_6"])
            | set(ev_prev["induction_copy_probes_12"])
            | {prev.get("gate3_trigger_prompt", "")}
        )
        indep_all = (
            set(indep["invariance_prompts"])
            | set(indep["boundary_hard_negatives"])
            | set(indep["independent_prose_passages"])
            | {indep["primary_trigger"]}
        )
        self.assertEqual(prev_all.intersection(indep_all), set())

    def test_overclaimed_lowered_ir_and_unverified_s2_extraction_rejected(self) -> None:
        # Overclaiming analytic_exact on f32 GELU lowered circuit must fail verifier
        bad_lowered, bad_txt = sign_common_ir_document(
            {
                "schema": COMMON_IR_SCHEMA_V1,
                "artifact_kind": "lowered_circuit_ir",
                "semantics_layer": SemanticsLayer.S1_GEOMETRIC_CIRCUIT.value,
                "target_execution_precision": "ieee754_binary32",
                "activation_lowering": {"activation_kind": "gelu_new"},
                "guarantees": {
                    "claimed_level": "analytic_exact",
                    "outside_domain_guarantee": "none_unknown",
                },
                "content_digest_sha256": "",
            }
        )
        self.assertFalse(verify_common_ir_document(bad_lowered, raw_text=bad_txt)["valid"])

        # Claiming S2 extraction without causal intervention verification must fail verifier
        bad_s2, bad_s2_txt = sign_common_ir_document(
            {
                "schema": COMMON_IR_SCHEMA_V1,
                "artifact_kind": "reverse_semantic_extraction",
                "semantics_layer": SemanticsLayer.S2_CAUSAL_FUNCTIONAL.value,
                "status": "extracted_empirically",
                "identification_scope": "evaluated_EIB_corpus_only",
                "causal_intervention_verified": False,
                "content_digest_sha256": "",
            }
        )
        self.assertFalse(verify_common_ir_document(bad_s2, raw_text=bad_s2_txt)["valid"])

    def test_recorded_observations_verify_cleanly(self) -> None:
        obs_path = THIS_DIR / "observations_common_semantic_ir.json"
        if obs_path.exists():
            obs = json.loads(obs_path.read_text(encoding="utf-8"))
            for key, prof in obs["target_profiles"].items():
                rep = verify_common_ir_document(prof)
                self.assertTrue(rep["valid"], f"{key} profile invalid: {rep['errors']}")
            # Spec 1 and Spec 4 must be explicitly rejected on gpt2_small
            self.assertEqual(
                obs["compilations"]["spec1_single_token_strict"]["gpt2_small"]["artifact"]["artifact_kind"],
                "compilation_rejection",
            )
            self.assertEqual(
                obs["compilations"]["spec4_cross_layer_routing_weight_only"]["gpt2_small"]["artifact"]["artifact_kind"],
                "compilation_rejection",
            )
            # Reverse S2 on dense base weights must be refused on both models
            for key in ("nerune_89m", "gpt2_small"):
                rev_base = obs["reverse_extraction_two_tier"][key]["dense_base_weights"]["tier2_semantic_extraction"]
                self.assertEqual(rev_base["status"], "refused")
                self.assertEqual(
                    rev_base["rejection_code"],
                    RejectionCode.REFUSE_S2_NON_IDENTIFIABLE_BASE_WEIGHTS.value,
                )

        parity_path = THIS_DIR / "observations_gpt2_reference_parity.json"
        if parity_path.exists():
            par = json.loads(parity_path.read_text(encoding="utf-8"))
            self.assertTrue(par["parity_passed"])
            self.assertTrue(par["all_tokenizer_ids_exact_match"])
            self.assertLess(par["max_abs_logits_diff_global"], 1e-3)

    def test_shift_invariant_s2_prob_delta_and_h2_to_h8_anti_overclaim_rules(self) -> None:
        # H3: Shift-invariant probability delta is exact under common-mode logit shifts
        l_mod = np.array([4.0, 1.0, -2.0, 0.5], dtype=np.float64)
        l_base = np.array([1.0, 3.0, -1.0, 0.2], dtype=np.float64)
        d0 = shift_invariant_prob_delta(l_mod, l_base)
        d_shift = shift_invariant_prob_delta(l_mod + 42.3, l_base - 19.7)
        np.testing.assert_allclose(d0, d_shift, atol=1e-12)

        # Valid approximate S2 contract (Qwen2.5 2-site cut with nonzero residual) passes
        ok_doc, ok_txt = build_s2_approx_abstraction_contract(
            model_id="Qwen/Qwen2.5-0.5B",
            circuit_origin="natural_pretrained",
            variable_name="IO_POSITION",
            variable_kind=S2VariableKind.FINITE_DOMAIN_SUBSPACE,
            domain_D="unseen_IOI",
            sites=[{"layer": 13, "token_role": "S2", "token_pos": 9}, {"layer": 19, "token_role": "END", "token_pos": 13}],
            intervention_kind="low_rank_subspace",
            subspace_rank_r=4,
            iia_pair=23.0 / 24.0,
            iia_top1=0.5,
            final_norm_couples_vocab_logits=True,
            claims_zero_shot_unseen_entity_transfer=True,
        )
        rep_ok = verify_common_ir_document(ok_doc, raw_text=ok_txt)
        self.assertTrue(rep_ok["valid"], rep_ok["errors"])
        self.assertFalse(ok_doc["strict_exact_equivalence"])

        # Reject raw_logit_vector under final_norm_couples_vocab_logits=True (H3)
        bad_raw = json.loads(json.dumps(ok_doc))
        bad_raw["equivalence_quotient"] = S2EquivalenceQuotient.RAW_LOGIT_VECTOR.value
        bad_raw_s, bad_raw_t = sign_common_ir_document(bad_raw)
        r_raw = verify_common_ir_document(bad_raw_s, raw_text=bad_raw_t)
        self.assertFalse(r_raw["valid"])
        self.assertTrue(any(RejectionCode.UNSUPPORTED_RAW_LOGIT_S2_UNDER_FINAL_NORM.value in e for e in r_raw["errors"]))

        # Reject probe-only S2 claim without causal intervention verification (H5)
        bad_probe = json.loads(json.dumps(ok_doc))
        bad_probe["causal_intervention_verified"] = False
        bad_probe_s, bad_probe_t = sign_common_ir_document(bad_probe)
        r_probe = verify_common_ir_document(bad_probe_s, raw_text=bad_probe_t)
        self.assertFalse(r_probe["valid"])
        self.assertTrue(any(RejectionCode.UNVERIFIED_PROBE_ONLY_S2_CLAIM.value in e for e in r_probe["errors"]))

        # Reject claiming strict_exact_equivalence when residual rho > 0 (H6)
        bad_exact = json.loads(json.dumps(ok_doc))
        bad_exact["strict_exact_equivalence"] = True
        bad_exact_s, bad_exact_t = sign_common_ir_document(bad_exact)
        r_exact = verify_common_ir_document(bad_exact_s, raw_text=bad_exact_t)
        self.assertFalse(r_exact["valid"])
        self.assertTrue(any(RejectionCode.OVERCLAIMED_EXACT_S2_WITH_NONZERO_RESIDUAL.value in e for e in r_exact["errors"]))

        # Reject claiming low-rank zero-shot unseen-entity transfer for open_vocab_entity_bridge (H8 1C)
        bad_ov, bad_ov_t = build_s2_approx_abstraction_contract(
            model_id="Qwen/Qwen2.5-0.5B",
            circuit_origin="natural_pretrained",
            variable_name="IMPLICIT_COUNTRY",
            variable_kind=S2VariableKind.OPEN_VOCAB_ENTITY_BRIDGE,
            domain_D="factual_2hop",
            sites=[{"layer": 9, "token_role": "CITY_BRIDGE", "token_pos": None}],
            intervention_kind="low_rank_subspace",
            subspace_rank_r=5,
            iia_pair=0.0,
            iia_top1=0.0,
            final_norm_couples_vocab_logits=True,
            claims_zero_shot_unseen_entity_transfer=True,
        )
        r_ov = verify_common_ir_document(bad_ov, raw_text=bad_ov_t)
        self.assertFalse(r_ov["valid"])
        self.assertTrue(
            any(RejectionCode.UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY.value in e for e in r_ov["errors"])
        )

        # Reject claiming exact commutativity for oblique parallel subspaces (H7)
        bad_comm, bad_comm_t = build_s2_composition_contract(
            composition_kind="parallel_2var",
            model_id="openai-community/gpt2",
            domain_D="IOI",
            payload={
                "variables": ["IO_POSITION", "SUBJECT_GENDER"],
                "min_principal_angle_deg": 71.08,
                "commutator_fro_norm": 0.443,
                "claims_exact_commutativity": True,
                "rho_1": 0.54,
                "rho_2": 0.92,
                "rho_12": 0.0,
                "satisfies_additive_bound": True,
            },
        )
        r_comm = verify_common_ir_document(bad_comm, raw_text=bad_comm_t)
        self.assertFalse(r_comm["valid"])
        self.assertTrue(
            any(RejectionCode.OVERCLAIMED_EXACT_COMMUTATIVITY_FOR_OBLIQUE_SUBSPACES.value in e for e in r_comm["errors"])
        )

    def test_build_contracts_from_recorded_h5_to_h8_all_verify(self) -> None:
        contracts = build_contracts_from_recorded_h5_to_h8(THIS_DIR)
        self.assertEqual(len(contracts), 10)
        kinds = [doc["artifact_kind"] for doc, _ in contracts]
        self.assertEqual(kinds.count("s2_approx_abstraction_contract"), 4)
        self.assertEqual(kinds.count("s2_composition_contract"), 6)
        gpt2_ioi_contracts = [
            doc
            for doc, _ in contracts
            if doc["artifact_kind"] == "s2_approx_abstraction_contract"
            and doc["model_id"] == "openai-community/gpt2"
            and doc["variable_name"] == "IO_POSITION"
        ]
        self.assertEqual(len(gpt2_ioi_contracts), 1)
        gpt2_ioi = gpt2_ioi_contracts[0]
        # Regression: GPT-2 IOI has 24/24 binary pair match (1.0) but 22/24 full-vocab Top-1 (0.9167)
        # and no verified full-vocabulary distribution match -> strict_exact_equivalence MUST be False!
        self.assertAlmostEqual(gpt2_ioi["iia_pair"], 1.0)
        self.assertAlmostEqual(gpt2_ioi["iia_top1"], 22.0 / 24.0)
        self.assertAlmostEqual(gpt2_ioi["unexplained_residual_rho"], 0.0)
        self.assertAlmostEqual(gpt2_ioi["unexplained_residual_rho_top1"], 2.0 / 24.0)
        self.assertFalse(gpt2_ioi["prob_distribution_verified"])
        self.assertFalse(gpt2_ioi["strict_exact_equivalence"])

        for doc, txt in contracts:
            rep = verify_common_ir_document(doc, raw_text=txt)
            self.assertTrue(rep["valid"], f"Contract failed verification: {doc.get('artifact_kind')} -> {rep['errors']}")
            self.assertTrue(rep["content_digest_verified"])
            # None of the recorded shift_invariant_prob_distribution contracts verified full-vocab L1=0,
            # so none may claim strict_exact_equivalence = True (even when iia_pair == 1.0 and iia_top1 == 1.0!).
            if doc["artifact_kind"] == "s2_approx_abstraction_contract":
                self.assertEqual(
                    doc["equivalence_quotient"],
                    S2EquivalenceQuotient.SHIFT_INVARIANT_PROB_DISTRIBUTION.value,
                )
                self.assertFalse(doc["strict_exact_equivalence"])

    def test_strict_exact_equivalence_separates_binary_top1_and_distribution_verification(self) -> None:
        # 1. GPT-2 IOI counterexample: iia_pair=24/24 (1.0), iia_top1=22/24 under shift_invariant_prob_distribution
        gpt2_ioi, gpt2_ioi_txt = build_s2_approx_abstraction_contract(
            model_id="openai-community/gpt2",
            circuit_origin="natural_pretrained",
            variable_name="IO_POSITION",
            variable_kind=S2VariableKind.FINITE_DOMAIN_SUBSPACE,
            domain_D="heldout_IOI_24swaps",
            sites=[{"layer": 8, "token_role": "END", "token_pos": None}],
            intervention_kind="low_rank_subspace",
            subspace_rank_r=2,
            iia_pair=1.0,
            iia_top1=22.0 / 24.0,
            final_norm_couples_vocab_logits=True,
        )
        self.assertFalse(gpt2_ioi["strict_exact_equivalence"])
        self.assertTrue(verify_common_ir_document(gpt2_ioi, raw_text=gpt2_ioi_txt)["valid"])
        # Forcing strict_exact_equivalence=True must be rejected by verifier
        tampered_ioi = json.loads(json.dumps(gpt2_ioi))
        tampered_ioi["strict_exact_equivalence"] = True
        tampered_ioi_s, tampered_ioi_t = sign_common_ir_document(tampered_ioi)
        rep_ioi = verify_common_ir_document(tampered_ioi_s, raw_text=tampered_ioi_t)
        self.assertFalse(rep_ioi["valid"])
        self.assertTrue(
            any(RejectionCode.OVERCLAIMED_EXACT_S2_WITH_NONZERO_RESIDUAL.value in e for e in rep_ioi["errors"])
        )
        self.assertTrue(
            any(
                RejectionCode.OVERCLAIMED_EXACT_DISTRIBUTION_WITHOUT_VERIFICATION.value in e
                for e in rep_ioi["errors"]
            )
        )

        # 2. Even iia_pair=1.0 AND iia_top1=1.0 does NOT prove full-vocab distribution equivalence!
        top1_only, top1_only_txt = build_s2_approx_abstraction_contract(
            model_id="Qwen/Qwen2.5-0.5B",
            circuit_origin="natural_pretrained",
            variable_name="IMPLICIT_COUNTRY_BRIDGE",
            variable_kind=S2VariableKind.OPEN_VOCAB_ENTITY_BRIDGE,
            domain_D="factual_2hop_90pairs",
            sites=[{"layer": 9, "token_role": "CITY_BRIDGE", "token_pos": None}],
            intervention_kind="full_site_bridge_swap",
            subspace_rank_r=None,
            iia_pair=1.0,
            iia_top1=1.0,
            final_norm_couples_vocab_logits=True,
        )
        self.assertFalse(top1_only["prob_distribution_verified"])
        self.assertFalse(top1_only["strict_exact_equivalence"])
        self.assertTrue(verify_common_ir_document(top1_only, raw_text=top1_only_txt)["valid"])
        tampered_top1 = json.loads(json.dumps(top1_only))
        tampered_top1["strict_exact_equivalence"] = True
        tampered_top1_s, tampered_top1_t = sign_common_ir_document(tampered_top1)
        rep_top1 = verify_common_ir_document(tampered_top1_s, raw_text=tampered_top1_t)
        self.assertFalse(rep_top1["valid"])
        self.assertTrue(
            any(
                RejectionCode.OVERCLAIMED_EXACT_DISTRIBUTION_WITHOUT_VERIFICATION.value in e
                for e in rep_top1["errors"]
            )
        )

        # 3. Verified distribution with nonzero L1 error still forbids strict_exact_equivalence
        dist_approx, dist_approx_txt = build_s2_approx_abstraction_contract(
            model_id="Qwen/Qwen2.5-0.5B",
            circuit_origin="natural_pretrained",
            variable_name="IMPLICIT_COUNTRY_BRIDGE",
            variable_kind=S2VariableKind.OPEN_VOCAB_ENTITY_BRIDGE,
            domain_D="factual_2hop_90pairs",
            sites=[{"layer": 9, "token_role": "CITY_BRIDGE", "token_pos": None}],
            intervention_kind="full_site_bridge_swap",
            subspace_rank_r=None,
            iia_pair=1.0,
            iia_top1=1.0,
            final_norm_couples_vocab_logits=True,
            prob_distribution_verified=True,
            max_prob_l1_error=0.05,
        )
        self.assertFalse(dist_approx["strict_exact_equivalence"])
        self.assertTrue(verify_common_ir_document(dist_approx, raw_text=dist_approx_txt)["valid"])
        tampered_dist = json.loads(json.dumps(dist_approx))
        tampered_dist["strict_exact_equivalence"] = True
        tampered_dist_s, tampered_dist_t = sign_common_ir_document(tampered_dist)
        rep_dist = verify_common_ir_document(tampered_dist_s, raw_text=tampered_dist_t)
        self.assertFalse(rep_dist["valid"])
        self.assertTrue(
            any(RejectionCode.OVERCLAIMED_EXACT_S2_WITH_NONZERO_RESIDUAL.value in e for e in rep_dist["errors"])
        )

        # 4. Verified exact full-vocab distribution (max_prob_l1_error == 0.0, iia_pair == iia_top1 == 1.0) allows strict=True
        dist_exact, dist_exact_txt = build_s2_approx_abstraction_contract(
            model_id="Qwen/Qwen2.5-0.5B",
            circuit_origin="added_circuit",
            variable_name="EXACT_SWITCH",
            variable_kind=S2VariableKind.FINITE_DOMAIN_SUBSPACE,
            domain_D="synthetic_exact",
            sites=[{"layer": 23, "token_role": "END", "token_pos": None}],
            intervention_kind="low_rank_subspace",
            subspace_rank_r=1,
            iia_pair=1.0,
            iia_top1=1.0,
            final_norm_couples_vocab_logits=True,
            prob_distribution_verified=True,
            max_prob_l1_error=0.0,
        )
        self.assertTrue(dist_exact["strict_exact_equivalence"])
        self.assertTrue(verify_common_ir_document(dist_exact, raw_text=dist_exact_txt)["valid"])

        # 5. Explicitly scoped pairwise_logit_margin quotient MAY set strict=True when iia_pair == 1.0
        #    while still reporting unexplained_residual_rho_top1 = 2/24 honestly.
        pair_scoped, pair_scoped_txt = build_s2_approx_abstraction_contract(
            model_id="openai-community/gpt2",
            circuit_origin="natural_pretrained",
            variable_name="IO_POSITION",
            variable_kind=S2VariableKind.FINITE_DOMAIN_SUBSPACE,
            domain_D="heldout_IOI_24swaps",
            sites=[{"layer": 8, "token_role": "END", "token_pos": None}],
            intervention_kind="low_rank_subspace",
            subspace_rank_r=2,
            iia_pair=1.0,
            iia_top1=22.0 / 24.0,
            final_norm_couples_vocab_logits=True,
            equivalence_quotient=S2EquivalenceQuotient.PAIRWISE_LOGIT_MARGIN,
        )
        self.assertTrue(pair_scoped["strict_exact_equivalence"])
        self.assertAlmostEqual(pair_scoped["unexplained_residual_rho_top1"], 2.0 / 24.0)
        self.assertTrue(verify_common_ir_document(pair_scoped, raw_text=pair_scoped_txt)["valid"])

    def test_cross_language_rust_cli_verify_s2_parity(self) -> None:
        """When the Rust `nerune-neir` binary is built locally, verifies byte-exact SHA-256 and
        anti-overclaim parity between Python `sign_common_ir_document` and Rust `nerune-neir verify-s2`.
        """
        exe_name = "nerune-neir.exe" if sys.platform == "win32" else "nerune-neir"
        cand_bins = [
            REPO_ROOT / "experiments" / "bidirectional_compiler" / "target" / "release" / exe_name,
            REPO_ROOT / "experiments" / "bidirectional_compiler" / "target" / "debug" / exe_name,
        ]
        existing_bins = [p for p in cand_bins if p.exists()]
        if not existing_bins:
            self.skipTest("Rust nerune-neir binary not built in this environment")
        rust_bin = max(existing_bins, key=lambda p: p.stat().st_mtime)

        contracts = build_contracts_from_recorded_h5_to_h8(THIS_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # 1. All 10 recorded H5-H8 Python contracts must pass Rust byte-exact SHA-256 + S2 checks!
            for idx, (doc, txt) in enumerate(contracts):
                fp = tmp_dir / f"c_{idx}.json"
                fp.write_bytes(txt.encode("utf-8"))
                proc = subprocess.run([str(rust_bin), "verify-s2", str(fp)], capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, f"Rust verify-s2 rejected contract #{idx}: {proc.stdout}\n{proc.stderr}")
                rep = json.loads(proc.stdout)
                self.assertTrue(rep["valid"])
                self.assertTrue(rep["content_digest_verified"])
                self.assertEqual(rep["digest_check_mode"], "raw_text_sha256")

            # 2. Tampered GPT-2 IOI (24/24 pair vs 22/24 Top-1 forced strict=True) must be rejected by Rust!
            gpt2_ioi = next(
                d
                for d, _ in contracts
                if d["artifact_kind"] == "s2_approx_abstraction_contract"
                and d["model_id"] == "openai-community/gpt2"
                and d["variable_name"] == "IO_POSITION"
            )
            bad = json.loads(json.dumps(gpt2_ioi))
            bad["strict_exact_equivalence"] = True
            _, bad_txt = sign_common_ir_document(bad)
            bad_fp = tmp_dir / "bad_gpt2_ioi_strict.json"
            bad_fp.write_bytes(bad_txt.encode("utf-8"))
            proc_bad = subprocess.run([str(rust_bin), "verify-s2", str(bad_fp)], capture_output=True, text=True, check=False)
            self.assertNotEqual(proc_bad.returncode, 0)
            rep_bad = json.loads(proc_bad.stdout)
            self.assertFalse(rep_bad["valid"])
            self.assertTrue(rep_bad["content_digest_verified"])
            self.assertIn(RejectionCode.OVERCLAIMED_EXACT_S2_WITH_NONZERO_RESIDUAL.value, rep_bad["rejection_codes"])
            self.assertIn(
                RejectionCode.OVERCLAIMED_EXACT_DISTRIBUTION_WITHOUT_VERIFICATION.value,
                rep_bad["rejection_codes"],
            )

    def test_label_free_s2_blind_purity_gate_python_and_rust(self) -> None:
        base_spec = _mock_spec(strict=False)
        # 1. Passing label-free purity gate
        good = json.loads(json.dumps(base_spec))
        good["blind_quality_gate"] = {
            "causal_cut_score": 0.9434,
            "split_half_agreement": 1.0,
            "min_causal_cut_score": 0.70,
            "min_split_half_agreement": 0.85,
            "gate_passed": True,
            "claims_transfer_ready": True,
        }
        good_doc, good_txt = sign_common_ir_document(good)
        rep_good = verify_common_ir_document(good_doc, raw_text=good_txt)
        self.assertTrue(rep_good["valid"], rep_good["errors"])

        # 2. Low-purity overclaim (claims_transfer_ready=True while cut/split-half below threshold)
        bad = json.loads(json.dumps(base_spec))
        bad["blind_quality_gate"] = {
            "causal_cut_score": 0.5893,
            "split_half_agreement": 0.775,
            "min_causal_cut_score": 0.70,
            "min_split_half_agreement": 0.85,
            "gate_passed": False,
            "claims_transfer_ready": True,
        }
        bad_doc, bad_txt = sign_common_ir_document(bad)
        rep_bad = verify_common_ir_document(bad_doc, raw_text=bad_txt)
        self.assertFalse(rep_bad["valid"])
        self.assertTrue(
            any(
                RejectionCode.REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY.value in e
                for e in rep_bad["errors"]
            )
        )

        # 3. Honestly quarantined low-purity record (claims_transfer_ready=False) is valid
        quar = json.loads(json.dumps(bad))
        quar["blind_quality_gate"]["claims_transfer_ready"] = False
        quar_doc, quar_txt = sign_common_ir_document(quar)
        rep_quar = verify_common_ir_document(quar_doc, raw_text=quar_txt)
        self.assertTrue(rep_quar["valid"], rep_quar["errors"])

        # 4. Cross-language check with Pure Rust nerune-neir when built
        exe_name = "nerune-neir.exe" if sys.platform == "win32" else "nerune-neir"
        rust_bin = REPO_ROOT / "experiments" / "bidirectional_compiler" / "target" / "release" / exe_name
        if rust_bin.exists():
            with tempfile.TemporaryDirectory() as tmp:
                p_good = Path(tmp) / "good_gate.json"
                p_bad = Path(tmp) / "bad_gate.json"
                p_good.write_bytes(good_txt.encode("utf-8"))
                p_bad.write_bytes(bad_txt.encode("utf-8"))
                r1 = subprocess.run([str(rust_bin), "verify-s2", str(p_good)], capture_output=True, text=True, check=False)
                self.assertEqual(r1.returncode, 0, r1.stdout)
                r2 = subprocess.run([str(rust_bin), "verify-s2", str(p_bad)], capture_output=True, text=True, check=False)
                self.assertNotEqual(r2.returncode, 0)
                j2 = json.loads(r2.stdout)
                self.assertIn(
                    RejectionCode.REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY.value,
                    j2["rejection_codes"],
                )


if __name__ == "__main__":
    unittest.main()
